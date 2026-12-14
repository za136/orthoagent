"""Image classifiers: a tiny CNN for CPU smoke tests and torchvision backbones for real runs.

All models take grayscale [B, 1, H, W] in [0, 1] and return logits [B, num_classes].
Pretrained torchvision backbones expect 3-channel ImageNet-normalised input; GrayToImageNet
does that conversion inside the model so datasets stay backbone-agnostic.
"""

from __future__ import annotations

import torch
from torch import nn

from orthoagent.core.config import ModelConfig

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class TinyCNN(nn.Module):
    """~25k parameters: trains in seconds on a laptop CPU. For plumbing tests, not accuracy."""

    def __init__(self, num_classes: int, dropout: float = 0.0) -> None:
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(1, 16),
            nn.MaxPool2d(2),
            block(16, 32),
            nn.MaxPool2d(2),
            block(32, 64),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class GrayToImageNet(nn.Module):
    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.expand(-1, 3, -1, -1)
        return self.backbone((x - self.mean) / self.std)


# SKELEX encoder (skhoha/SKELEX config.json, 2026-12-10): ViT-L/16 MAE at 224 px
SKELEX_REPO = "skhoha/SKELEX"
SKELEX_ARCH = {
    "hidden_size": 1024,
    "num_hidden_layers": 24,
    "num_attention_heads": 16,
    "intermediate_size": 4096,
    "hidden_act": "gelu",
    "layer_norm_eps": 1e-12,
    "image_size": 224,
    "patch_size": 16,
    "num_channels": 3,
    "qkv_bias": True,
}


class SkelexClassifier(nn.Module):
    """T-022 research-only baseline (D-024): the SKELEX encoder (MAE pretraining on skeletal
    radiographs; weights CC BY-NC-ND 4.0, so a fine-tuned copy is never pushed anywhere), the
    MAE fine-tuning head: mean of the patch tokens -> LayerNorm -> linear. Masking is off and
    the patch order fixed (MAE's random shuffle is replaced by an identity `noise`).
    Expects 3-channel ImageNet-normalised input (wrap in GrayToImageNet)."""

    def __init__(
        self, num_classes: int, dropout: float, pretrained: bool, config: object | None = None
    ) -> None:
        super().__init__()
        from transformers import ViTMAEConfig, ViTMAEModel

        if pretrained:
            self.encoder = ViTMAEModel.from_pretrained(SKELEX_REPO, mask_ratio=0.0)
        else:  # architecture only (weights come from our checkpoint)
            self.encoder = ViTMAEModel(config or ViTMAEConfig(**SKELEX_ARCH, mask_ratio=0.0))
        h = self.encoder.config.hidden_size
        self.norm, self.drop = nn.LayerNorm(h), nn.Dropout(dropout)
        self.head = nn.Linear(h, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n = x.shape[0], self.encoder.embeddings.patch_embeddings.num_patches
        noise = torch.arange(n, device=x.device, dtype=torch.float32).expand(b, n)
        tokens = self.encoder(pixel_values=x, noise=noise).last_hidden_state
        return self.head(self.drop(self.norm(tokens[:, 1:].mean(dim=1))))


def build_classifier(cfg: ModelConfig) -> nn.Module:
    if cfg.name == "tiny_cnn":
        return TinyCNN(cfg.num_classes, cfg.dropout)
    if cfg.name == "skelex":
        return GrayToImageNet(SkelexClassifier(cfg.num_classes, cfg.dropout, cfg.pretrained))

    import torchvision.models as tvm

    weights = "DEFAULT" if cfg.pretrained else None
    if cfg.name in ("resnet18", "resnet50"):
        m = getattr(tvm, cfg.name)(weights=weights)
        m.fc = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(m.fc.in_features, cfg.num_classes))
    elif cfg.name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=weights)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, cfg.num_classes)
    elif cfg.name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=weights)
        m.classifier[0] = nn.Dropout(cfg.dropout)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, cfg.num_classes)
    else:  # pragma: no cover - guarded by the config Literal
        raise ValueError(cfg.name)
    return GrayToImageNet(m)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
