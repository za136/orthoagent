"""Dense-prediction networks written by us: a ResNet encoder + U-Net style decoder at stride 4,
with a CenterNet detection head (T-023) or a segmentation head (T-024).

    image [B,1,H,W] -> GrayToImageNet -> resnet stem/layer1..4 (strides 4, 4, 8, 16, 32)
        -> decoder: upsample x2 + concat skip + 2x conv-BN-ReLU, three times -> stride 4, 64 ch
        -> CenterNet: heatmap (1 class, sigmoid), box size (w, h) and centre offset per pixel
        -> Segmentation: 1 logit per pixel, bilinearly upsampled x4 to the input size

Why stride 4: FracAtlas fractures are small (often 15-40 px at 448), so stride 32 features alone
cannot localise them. CenterNet ("Objects as Points", Zhou et al. 2019) predicts at stride 4 too.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
STRIDE = 4


def _conv_bn_relu(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)
    )


class _Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int) -> None:
        super().__init__()
        self.block = nn.Sequential(_conv_bn_relu(cin + cskip, cout), _conv_bn_relu(cout, cout))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], 1))


class ResNetUNet(nn.Module):
    """ResNet-18/34 encoder (torchvision, optionally ImageNet weights) + decoder to stride 4."""

    def __init__(self, backbone: str = "resnet18", pretrained: bool = False) -> None:
        super().__init__()
        import torchvision.models as tvm

        if backbone not in ("resnet18", "resnet34"):
            raise ValueError(f"dense backbone must be resnet18|resnet34, got {backbone!r}")
        r = getattr(tvm, backbone)(weights="DEFAULT" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)  # stride 4, 64 ch
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.up3 = _Up(512, 256, 256)  # -> stride 16
        self.up2 = _Up(256, 128, 128)  # -> stride 8
        self.up1 = _Up(128, 64, 64)  # -> stride 4
        self.out_channels = 64
        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        c1 = self.layer1(self.stem(x))
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        return self.up1(self.up2(self.up3(c4, c3), c2), c1)


def _head(cin: int, cout: int, bias: float = 0.0) -> nn.Sequential:
    h = nn.Sequential(
        nn.Conv2d(cin, cin, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(cin, cout, 1)
    )
    nn.init.constant_(h[-1].bias, bias)
    return h


class CenterNet(nn.Module):
    """-> {"hm": heatmap logits [B,1,h,w], "wh": box w,h in input px [B,2,h,w],
    "off": sub-pixel centre offset in feature px [B,2,h,w]} with h, w = H/4, W/4."""

    def __init__(self, backbone: str = "resnet18", pretrained: bool = False) -> None:
        super().__init__()
        self.body = ResNetUNet(backbone, pretrained)
        c = self.body.out_channels
        # prior 0.1 for a centre pixel: avoids a huge focal loss at the start (CenterNet paper)
        self.hm = _head(c, 1, bias=-math.log((1 - 0.1) / 0.1))
        self.wh = _head(c, 2)
        self.off = _head(c, 2)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.body(x)
        return {"hm": self.hm(f), "wh": self.wh(f), "off": self.off(f)}


class SegNet(nn.Module):
    """-> mask logits [B,classes,H,W] (decoder at stride 4, bilinear x4 upsample). One sigmoid
    per channel (channels may overlap): 1 for fracture regions (T-024), 4 fragment-axis lines
    for T-026."""

    def __init__(
        self, backbone: str = "resnet18", pretrained: bool = False, classes: int = 1
    ) -> None:
        super().__init__()
        self.body = ResNetUNet(backbone, pretrained)
        self.head = _head(self.body.out_channels, classes, bias=-math.log((1 - 0.01) / 0.01))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.head(self.body(x))
        return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)


@torch.no_grad()
def decode_centernet(
    out: dict[str, torch.Tensor], *, k: int = 10, stride: int = STRIDE
) -> list[torch.Tensor]:
    """Heatmap peaks -> boxes. Returns per image a [k, 5] tensor (x0, y0, x1, y1, score),
    sorted by score, in input pixels. Peak finding = 3x3 max-pool NMS (no box NMS needed)."""
    hm = out["hm"].float().sigmoid()
    keep = (F.max_pool2d(hm, 3, stride=1, padding=1) == hm).float()
    b, _, h, w = hm.shape
    scores, idx = (hm * keep).view(b, -1).topk(min(k, h * w))
    ys, xs = (idx // w).float(), (idx % w).float()
    wh = out["wh"].float().view(b, 2, -1)
    off = out["off"].float().view(b, 2, -1)
    res = []
    for i in range(b):
        ww = wh[i, 0, idx[i]].clamp(min=0)
        hh = wh[i, 1, idx[i]].clamp(min=0)
        cx = (xs[i] + off[i, 0, idx[i]]) * stride
        cy = (ys[i] + off[i, 1, idx[i]]) * stride
        res.append(torch.stack([cx - ww / 2, cy - hh / 2, cx + ww / 2, cy + hh / 2, scores[i]], 1))
    return res
