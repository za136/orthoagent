"""Tasks: what to train (datasets, model, loss, metrics). The Trainer handles how.

To add a task (detection, segmentation, landmarks, 3D cartilage...): implement the Task
protocol and register it in build_task. The trainer, checkpointing, DDP and cloud seam are
shared and need no changes. See docs/ARCHITECTURE.md "Adding a task".
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from orthoagent.core.config import RunConfig
from orthoagent.data.datasets import build_classification_datasets
from orthoagent.data.fracatlas import REGIONS
from orthoagent.models.classifier import build_classifier


class Task(Protocol):
    def build_datasets(self) -> tuple[Dataset, Dataset]: ...

    def build_model(self) -> nn.Module: ...

    def loss(self, model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor: ...

    def evaluate(
        self,
        model: nn.Module,
        loader: DataLoader,
        device: torch.device,
        autocast: AbstractContextManager,
    ) -> dict[str, float]: ...


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve via the rank-sum (Mann-Whitney U) identity; ties averaged."""
    pos, neg = int(labels.sum()), int((1 - labels).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):  # average ranks over ties
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def sensitivity_at_specificity(scores: np.ndarray, labels: np.ndarray, spec: float) -> float:
    """Share of positives above the threshold that keeps >= `spec` of negatives below it."""
    neg, pos = np.sort(scores[labels == 0]), scores[labels == 1]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    k = min(len(neg) - 1, int(np.ceil(spec * len(neg))) - 1)
    return float((pos > neg[k]).mean())


def classification_metrics(
    scores: np.ndarray, labels: np.ndarray, groups: np.ndarray | None, names: tuple[str, ...]
) -> dict[str, float]:
    """AUROC, accuracy@0.5, sensitivity at 90% specificity; AUROC per group (body region)."""
    out = {
        "val_acc": float(((scores >= 0.5).astype(int) == labels).mean()),
        "val_auroc": binary_auroc(scores, labels),
        "val_sens_at_spec90": sensitivity_at_specificity(scores, labels, 0.9),
    }
    if groups is not None:
        for g, name in enumerate(names):
            sel = groups == g
            if sel.any():
                out[f"val_auroc_{name}"] = binary_auroc(scores[sel], labels[sel])
    return out


class ClassificationTask:
    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg

    def build_datasets(self) -> tuple[Dataset, Dataset]:
        return build_classification_datasets(self.cfg.data, self.cfg.seed)

    def build_model(self) -> nn.Module:
        return build_classifier(self.cfg.model)

    def loss(self, model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return F.cross_entropy(model(batch["image"]), batch["label"])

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
        losses, scores, labels, groups = [], [], [], []
        for batch in loader:
            x, y = batch["image"].to(device), batch["label"].to(device)
            with autocast:
                logits = model(x)
            logits = logits.float()
            losses.append(F.cross_entropy(logits, y, reduction="sum").item())
            scores.append(logits.softmax(-1).cpu().numpy())
            labels.append(y.cpu().numpy())
            if "region" in batch:
                groups.append(batch["region"].numpy())
        model.train(was_training)
        probs, lab = np.concatenate(scores), np.concatenate(labels)
        if probs.shape[1] > 2:  # ordinal grades (KL 0-4, T-044)
            from orthoagent.train.metrics_ordinal import ordinal_metrics

            return {"val_loss": sum(losses) / len(lab), **ordinal_metrics(probs, lab)}
        g = np.concatenate(groups) if groups else None
        return {
            "val_loss": sum(losses) / len(lab),
            **classification_metrics(probs[:, 1], lab, g, REGIONS),
        }


def build_task(cfg: RunConfig) -> Task:
    if cfg.task == "classification":
        return ClassificationTask(cfg)
    if cfg.task == "segmentation3d":
        from orthoagent.train.tasks_3d import Seg3DTask

        if cfg.model.name != "unet3d":
            raise ValueError(f"task segmentation3d needs model unet3d, not {cfg.model.name}")
        return Seg3DTask(cfg)
    if cfg.task == "axis":
        from orthoagent.train.tasks_axis import AxisTask

        if not cfg.model.name.startswith("unet_"):
            raise ValueError(f"task axis needs a model named unet_*, not {cfg.model.name}")
        return AxisTask(cfg)
    if cfg.task in ("detection", "segmentation"):
        from orthoagent.train.tasks_dense import DetectionTask, SegmentationTask

        prefix = "centernet_" if cfg.task == "detection" else "unet_"
        if not cfg.model.name.startswith(prefix):
            raise ValueError(f"task {cfg.task} needs a model named {prefix}*, not {cfg.model.name}")
        return DetectionTask(cfg) if cfg.task == "detection" else SegmentationTask(cfg)
    raise ValueError(f"unknown task {cfg.task!r}")
