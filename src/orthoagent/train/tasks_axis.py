"""T-026: fragment-axis line segmentation on real wrist radiographs (D-023, docs/modules/A).

    model     our U-Net (models/dense.py SegNet) with one sigmoid channel per
              fracture_axes.CHANNELS entry: radius proximal/distal, ulna proximal/distal
    target    each labelled fragment axis drawn as a ~5 px wide line (data/datasets.AxisDataset)
    loss      BCE + soft Dice per channel (lines are ~1% of pixels: Dice keeps them from vanishing)
    metric    the paper's: per bone, the acute angle between the PCA axes of the cleaned proximal
              and distal masks vs the label angle; per image the mean |error| over its labelled
              bones. Coverage = labelled bones that got an angle at all (the paper's mean skips
              misses; the agent must report NO_FRAGMENTS for them instead).

Post-processing (fracture_axes.clean_mask: opening + closing + largest component, then PCA) is
the same code the agent tool runs, so the training metric is the tool's accuracy.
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
    BONES,
    CHANNELS,
    angle_between_deg,
    clean_mask,
    principal_direction,
)
from orthoagent.models.dense import SegNet
from orthoagent.train.tasks_dense import dice

THRESHOLD = 0.5


def predicted_angles(prob: np.ndarray, threshold: float = THRESHOLD) -> dict[str, float | None]:
    """prob [len(CHANNELS), H, W] -> bone -> angulation (deg), or None when a fragment of that
    bone has no usable mask."""
    dirs = {}
    for k, key in enumerate(CHANNELS):
        dirs[key] = principal_direction(clean_mask(prob[k] >= threshold))
    out: dict[str, float | None] = {}
    for bone in BONES:
        u, v = dirs[(bone, "proximal")], dirs[(bone, "distal")]
        out[bone] = None if u is None or v is None else angle_between_deg(u, v)
    return out


def angle_errors(prob: np.ndarray, gt_angles: np.ndarray) -> dict[str, float | None]:
    """bone -> |predicted - label| (deg); NaN = no label (not scored); None = labelled but the
    model gave no angle (a miss)."""
    pred = predicted_angles(prob)
    out: dict[str, float | None] = {}
    for b, bone in enumerate(BONES):
        if np.isnan(gt_angles[b]):
            out[bone] = float("nan")
        elif pred[bone] is None:
            out[bone] = None
        else:
            out[bone] = abs(pred[bone] - float(gt_angles[b]))
    return out


def summarize_errors(per_image: list[dict[str, float | None]]) -> dict[str, float]:
    """Paper-style aggregate: per image the mean over its scored bones; then mean/median."""
    img_err, scored, labelled = [], 0, 0
    by_bone: dict[str, list[float]] = {b: [] for b in BONES}
    for e in per_image:
        vals = []
        for bone, v in e.items():
            if v is None:
                labelled += 1
            elif not np.isnan(v):
                labelled += 1
                scored += 1
                vals.append(v)
                by_bone[bone].append(v)
        if vals:
            img_err.append(float(np.mean(vals)))
    nan = float("nan")
    out = {
        "angle_mae": float(np.mean(img_err)) if img_err else nan,
        "angle_median": float(np.median(img_err)) if img_err else nan,
        "angle_sd": float(np.std(img_err)) if img_err else nan,
        "coverage": scored / labelled if labelled else nan,
        "n_images": float(len(img_err)),
    }
    for bone, vals in by_bone.items():
        out[f"angle_mae_{bone}"] = float(np.mean(vals)) if vals else nan
    return out


class AxisTask:
    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg

    def build_datasets(self) -> tuple[Dataset, Dataset]:
        return build_axis_datasets(self.cfg.data, self.cfg.seed)

    def build_model(self) -> nn.Module:
        backbone = self.cfg.model.name.removeprefix("unet_")
        return SegNet(backbone, self.cfg.model.pretrained, classes=len(CHANNELS))

    @staticmethod
    def _loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, mask)
        p = logits.sigmoid()
        inter = (p * mask).sum(dim=(0, 2, 3))
        denom = p.sum(dim=(0, 2, 3)) + mask.sum(dim=(0, 2, 3))
        soft_dice = 1 - ((2 * inter + 1) / (denom + 1)).mean()
        return bce + soft_dice

    def loss(self, model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self._loss(model(batch["image"]), batch["mask"])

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
            losses.append(float(self._loss(logits, m)))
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
