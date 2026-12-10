"""Probability calibration for our classifiers (T-049, IDEAS A-x9): temperature scaling.

Trained with cross-entropy, our classifiers are overconfident. The FracAtlas resnet18 put 271
of 359 test images below p = 0.01, and 12 of those were fractured. One scalar T fitted on val
divides the logits: p_T = sigmoid(logit(p) / T) (Guo et al. 2017, "On Calibration of Modern
Neural Networks"). The ranking (AUROC) and the 0.5 point do not change. For two classes
logit(softmax[1]) = z1 - z0, so T can be fitted from stored probabilities (eval-model JSONL).
Torch-free.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

_EPS = 1e-12  # float32 softmax saturates to exactly 1.0: keep its logit finite


def _logit(p: Any) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p) - np.log1p(-p)


def temperature_scale(p: Any, t: float) -> Any:
    """sigmoid(logit(p) / t): a float for a scalar, an array for an array."""
    q = 1 / (1 + np.exp(-_logit(p) / t))
    return float(q) if np.ndim(q) == 0 else q


def _nll(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, _EPS, 1 - _EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def fit_temperature(p: Any, y: Any, lo: float = 0.05, hi: float = 50.0) -> float:
    """The T in [lo, hi] that minimises the NLL. NLL is convex in 1/T (a one-feature logistic
    regression without intercept), so a golden-section search on 1/T finds the global minimum."""
    z, yy = _logit(p), np.asarray(y, dtype=float)

    def loss(beta: float) -> float:
        return _nll(1 / (1 + np.exp(-beta * z)), yy)

    a, b = 1 / hi, 1 / lo
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = loss(c), loss(d)
    for _ in range(200):
        if b - a < 1e-9:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = loss(d)
    return 2 / (a + b)


def calibration_metrics(p: Any, y: Any, bins: int = 10) -> dict[str, Any]:
    """ECE (equal-width bins), NLL, Brier, mean predicted vs observed rate, and how many
    confident negatives (p < 0.01) were in fact positive."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    ece = sum(
        (idx == k).mean() * abs(p[idx == k].mean() - y[idx == k].mean())
        for k in range(bins)
        if (idx == k).any()
    )
    low = p < 0.01
    return {
        "n": int(p.size),
        "ece": float(ece),
        "nll": _nll(p, y),
        "brier": float(np.mean((p - y) ** 2)),
        "mean_p": float(p.mean()),
        "rate": float(y.mean()),
        "confident_negatives": {"below": 0.01, "n": int(low.sum()), "positive": int(y[low].sum())},
    }


def fit_classifier_calibration(
    rows: Sequence[dict[str, Any]], *, run_id: str, split: str = "val"
) -> dict[str, Any]:
    """The calibration file of one classifier run, fitted on eval-model rows of `split`."""
    p = [r["score"] for r in rows]
    y = [r["label"] for r in rows]
    return {
        "run_id": run_id,
        "fitted_on": split,
        "n": len(rows),
        "method": "temperature",
        "temperature": round(fit_temperature(p, y), 4),
    }
