"""3D U-Net written by us for knee MRI segmentation (T-041), nnU-Net-style building blocks.

    [conv3d - InstanceNorm - LeakyReLU] x 2 per level, strided pooling, transposed-conv upsampling,
    skip concatenation, 1x1x1 output head (6 classes for OAIZIB-CM).

Anisotropy: OAI DESS voxels are 0.7 x 0.36 x 0.36 mm (axis 0 coarse). The first `aniso_levels`
pools only halve axes 1-2, so after them voxels are roughly isotropic (0.7 x 0.73 x 0.73 mm).

Gradient checkpointing (T-042): with `checkpointing=True`, each encoder/decoder block recomputes
its activations in the backward pass instead of storing them: less memory, ~30% more compute.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class _Block(nn.Sequential):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__(
            nn.Conv3d(cin, cout, 3, padding=1, bias=False),
            nn.InstanceNorm3d(cout, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False),
            nn.InstanceNorm3d(cout, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )


class UNet3D(nn.Module):
    def __init__(
        self,
        in_ch: int = 1,
        n_classes: int = 6,
        base: int = 16,
        depth: int = 4,
        aniso_levels: int = 1,
        max_ch: int = 256,
        checkpointing: bool = False,
    ) -> None:
        super().__init__()
        chans = [min(base * 2**i, max_ch) for i in range(depth + 1)]
        self.strides = [(1, 2, 2) if i < aniso_levels else (2, 2, 2) for i in range(depth)]
        self.enc = nn.ModuleList([_Block(in_ch, chans[0])])
        self.down = nn.ModuleList()
        for i in range(depth):
            self.down.append(nn.MaxPool3d(self.strides[i], self.strides[i]))
            self.enc.append(_Block(chans[i], chans[i + 1]))
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in reversed(range(depth)):
            self.up.append(
                nn.ConvTranspose3d(chans[i + 1], chans[i], self.strides[i], self.strides[i])
            )
            self.dec.append(_Block(2 * chans[i], chans[i]))
        self.head = nn.Conv3d(chans[0], n_classes, 1)
        self.checkpointing = checkpointing

    @property
    def divisor(self) -> tuple[int, int, int]:
        """Input sizes must be multiples of this per axis."""
        d = [1, 1, 1]
        for s in self.strides:
            d = [a * b for a, b in zip(d, s, strict=True)]
        return tuple(d)

    def _run(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.checkpointing and self.training and x.requires_grad:
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        x = self._run(self.enc[0], x)
        for down, enc in zip(self.down, self.enc[1:], strict=True):
            skips.append(x)
            x = self._run(enc, down(x))
        for up, dec in zip(self.up, self.dec, strict=True):
            x = self._run(dec, torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


def gaussian_weight(patch: tuple[int, int, int], sigma_frac: float = 0.125) -> torch.Tensor:
    """Importance map for sliding-window fusion: centre voxels count more than borders."""
    axes = []
    for n in patch:
        c = (n - 1) / 2
        g = torch.exp(-((torch.arange(n) - c) ** 2) / (2 * (sigma_frac * n) ** 2))
        axes.append(g)
    w = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    return (w / w.max()).clamp(min=1e-3)


def _starts(size: int, patch: int, step: int) -> list[int]:
    if size <= patch:
        return [0]
    s = list(range(0, size - patch + 1, step))
    if s[-1] != size - patch:
        s.append(size - patch)
    return s


@torch.no_grad()
def sliding_window(
    model: nn.Module,
    volume: torch.Tensor,
    patch: tuple[int, int, int],
    *,
    n_classes: int,
    overlap: float = 0.5,
    batch: int = 2,
    autocast=None,
) -> torch.Tensor:
    """volume [1, D, H, W] (on the model's device) -> class probabilities [C, D, H, W] (float32,
    on the same device). Pads to at least the patch size; Gaussian-weighted overlap fusion."""
    _, d, h, w = volume.shape
    pads = [max(0, p - s) for p, s in zip(patch, (d, h, w), strict=True)]
    if any(pads):
        volume = torch.nn.functional.pad(volume, (0, pads[2], 0, pads[1], 0, pads[0]))
    _, D, H, W = volume.shape
    wmap = gaussian_weight(patch).to(volume.device)
    acc = torch.zeros((n_classes, D, H, W), device=volume.device)
    norm = torch.zeros((D, H, W), device=volume.device)
    steps = [max(1, int(p * (1 - overlap))) for p in patch]
    coords = [
        (z, y, x)
        for z in _starts(D, patch[0], steps[0])
        for y in _starts(H, patch[1], steps[1])
        for x in _starts(W, patch[2], steps[2])
    ]
    for i in range(0, len(coords), batch):
        chunk = coords[i : i + batch]
        xb = torch.stack(
            [volume[:, z : z + patch[0], y : y + patch[1], x : x + patch[2]] for z, y, x in chunk]
        )
        if autocast is not None:
            with autocast:
                logits = model(xb)
        else:
            logits = model(xb)
        probs = logits.float().softmax(1)
        for (z, y, x), p in zip(chunk, probs, strict=True):
            acc[:, z : z + patch[0], y : y + patch[1], x : x + patch[2]] += p * wmap
            norm[z : z + patch[0], y : y + patch[1], x : x + patch[2]] += wmap
    out = acc / norm
    return out[:, :d, :h, :w]
