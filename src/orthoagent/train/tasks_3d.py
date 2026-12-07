"""3D knee segmentation task on OAIZIB-CM (T-041): our 3D U-Net, Dice + CE, sliding-window eval.

loss     cross-entropy + soft Dice averaged over the 5 foreground classes (batch Dice, so a
         patch without some class is fine)
metrics  per-structure Dice on whole val volumes (sliding window, Gaussian fusion, argmax);
         val_dice_cartilage = mean over the three cartilage classes (the number that matters)
"""

from __future__ import annotations

from contextlib import AbstractContextManager

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from orthoagent.core.config import RunConfig
from orthoagent.data.datasets import build_seg3d_datasets
from orthoagent.data.oaizib import CARTILAGE, LABELS
from orthoagent.models.unet3d import UNet3D, sliding_window

N_CLASSES = len(LABELS)


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, n_classes: int) -> torch.Tensor:
    p = logits.float().softmax(1)
    oh = F.one_hot(target, n_classes).permute(0, 4, 1, 2, 3).float()
    dims = (0, 2, 3, 4)
    inter = (p * oh).sum(dims)
    denom = p.sum(dims) + oh.sum(dims)
    dice = (2 * inter + 1) / (denom + 1)
    return 1 - dice[1:].mean()


def dice_per_class(pred: np.ndarray, gt: np.ndarray, n_classes: int) -> dict[int, float]:
    out = {}
    for c in range(1, n_classes):
        a, b = pred == c, gt == c
        denom = a.sum() + b.sum()
        out[c] = float(2 * (a & b).sum() / denom) if denom else float("nan")
    return out


class Seg3DTask:
    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg

    def build_datasets(self) -> tuple[Dataset, Dataset]:
        return build_seg3d_datasets(self.cfg.data, self.cfg.seed)

    def build_model(self) -> nn.Module:
        m = self.cfg.model
        return UNet3D(n_classes=N_CLASSES, base=m.base_channels, checkpointing=m.checkpointing)

    def loss(self, model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        logits = model(batch["image"])
        y = batch["label"]
        return F.cross_entropy(logits.float(), y) + soft_dice_loss(logits, y, N_CLASSES)

    @torch.no_grad()
    def predict_volume(
        self, model: nn.Module, image: torch.Tensor, device: torch.device, autocast=None
    ) -> np.ndarray:
        probs = sliding_window(
            model,
            image.to(device),
            tuple(self.cfg.data.patch_size),
            n_classes=N_CLASSES,
            autocast=autocast,
        )
        return probs.argmax(0).to(torch.uint8).cpu().numpy()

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
        per = {c: [] for c in range(1, N_CLASSES)}
        for item in loader.dataset:  # one whole volume at a time
            pred = self.predict_volume(model, item["image"], device, autocast)
            for c, d in dice_per_class(pred, item["label"].numpy(), N_CLASSES).items():
                per[c].append(d)
        model.train(was_training)
        out = {f"val_dice_{LABELS[c]}": float(np.nanmean(v)) for c, v in per.items()}
        out["val_dice_cartilage"] = float(
            np.mean([out[f"val_dice_{LABELS[c]}"] for c in CARTILAGE])
        )
        out["val_dice_bone"] = float(np.mean([out["val_dice_femur"], out["val_dice_tibia"]]))
        return out
