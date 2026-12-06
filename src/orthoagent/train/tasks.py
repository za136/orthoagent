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
        losses, scores, labels = [], [], []
        for batch in loader:
            x, y = batch["image"].to(device), batch["label"].to(device)
            with autocast:
                logits = model(x)
            logits = logits.float()
            losses.append(F.cross_entropy(logits, y, reduction="sum").item())
            scores.append(logits.softmax(-1)[:, 1].cpu().numpy())
            labels.append(y.cpu().numpy())
        model.train(was_training)
        s, lab = np.concatenate(scores), np.concatenate(labels)
        return {
            "val_loss": sum(losses) / len(lab),
            "val_acc": float(((s >= 0.5).astype(int) == lab).mean()),
            "val_auroc": binary_auroc(s, lab),
        }


def build_task(cfg: RunConfig) -> Task:
    if cfg.task == "classification":
        return ClassificationTask(cfg)
    raise ValueError(f"unknown task {cfg.task!r}")
