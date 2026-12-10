"""T-026: fragment-axis line segmentation on real wrist radiographs (D-023, docs/modules/A).

    model     our U-Net (models/dense.py SegNet) with one sigmoid channel per
              fracture_axes.CHANNELS entry: radius proximal/distal, ulna proximal/distal
    target    each labelled fragment axis drawn as a ~5 px wide line (data/datasets.AxisDataset)
    loss      BCE + soft Dice per channel (lines are ~1% of pixels: Dice keeps them from vanishing);
              with data.axis_unlabelled "unknown", a batch "weight" [B, C] leaves out the
              channels of bones whose "no line" is not known (A-x15)
    metric    the paper's: per bone, the acute angle between the PCA axes of the cleaned proximal
              and distal masks vs the label angle; per image the mean |error| over its labelled
              bones. Coverage = labelled bones that got an angle at all (the paper's mean skips
              misses; the agent must report NO_FRAGMENTS for them instead).

Post-processing and metric live in data/fracture_axes.py (torch-free): the agent tool runs the
same code, so the training metric is the tool's accuracy.
"""

from __future__ import annotations

from contextlib import AbstractContextManager

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from orthoagent.core.config import RunConfig
from orthoagent.data.datasets import build_axis_datasets
from orthoagent.data.fracture_axes import (
    CHANNELS,
    angle_errors,
    predicted_angles,
    summarize_errors,
)
from orthoagent.models.dense import SegNet
from orthoagent.train.tasks_dense import dice

THRESHOLD = 0.5
__all__ = ["AxisTask", "angle_errors", "predicted_angles", "summarize_errors"]


class AxisTask:
    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg

    def build_datasets(self) -> tuple[Dataset, Dataset]:
        return build_axis_datasets(self.cfg.data, self.cfg.seed)

    def build_model(self) -> nn.Module:
        backbone = self.cfg.model.name.removeprefix("unet_")
        return SegNet(backbone, self.cfg.model.pretrained, classes=len(CHANNELS))

    @staticmethod
    def _loss(
        logits: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor | None = None
    ) -> torch.Tensor:
        logits = logits.float()
        p = logits.sigmoid()
        if weight is None:  # the T-026 runs: every channel supervised
            bce = F.binary_cross_entropy_with_logits(logits, mask)
            inter = (p * mask).sum(dim=(0, 2, 3))
            denom = p.sum(dim=(0, 2, 3)) + mask.sum(dim=(0, 2, 3))
        else:  # weight [B, C]: 0 = this image's channel is unknown, left out of both terms
            w = weight.float()[:, :, None, None]
            per_px = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
            bce = (per_px * w).sum() / (w.sum() * logits.shape[2] * logits.shape[3]).clamp_min(1)
            inter = (p * mask * w).sum(dim=(0, 2, 3))
            denom = (p * w).sum(dim=(0, 2, 3)) + (mask * w).sum(dim=(0, 2, 3))
        soft_dice = 1 - ((2 * inter + 1) / (denom + 1)).mean()
        return bce + soft_dice

    def loss(self, model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self._loss(model(batch["image"]), batch["mask"], batch.get("weight"))

    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        loader: DataLoader,
        device: torch.device,
        autocast: AbstractContextManager,
    ) -> dict[str, float]:
        was_training = model.training
        model.eval()
        losses, per_image, dices = [], [], []
        for batch in loader:
            x, m = batch["image"].to(device), batch["mask"].to(device)
            with autocast:
                logits = model(x)
            w = batch["weight"].to(device) if "weight" in batch else None
            losses.append(float(self._loss(logits, m, w)))
            prob = logits.float().sigmoid().cpu().numpy()
            gt = m.cpu().numpy() > 0.5
            for i in range(len(prob)):
                per_image.append(angle_errors(prob[i], batch["angles"][i].numpy()))
                for k in range(len(CHANNELS)):
                    if gt[i, k].any():
                        dices.append(dice(prob[i, k] >= THRESHOLD, gt[i, k]))
        model.train(was_training)
        s = summarize_errors(per_image)
        out = {"val_loss": float(np.mean(losses)), "val_dice": float(np.mean(dices))}
        out.update({f"val_{k}": v for k, v in s.items()})
        return out
