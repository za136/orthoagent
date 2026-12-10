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


def _golden_inverse_t(loss, lo: float, hi: float) -> float:
    """argmin over T in [lo, hi] of loss(1/T), for a loss convex in 1/T: golden-section search."""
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


def fit_temperature(p: Any, y: Any, lo: float = 0.05, hi: float = 50.0) -> float:
    """Binary: the T in [lo, hi] that minimises the NLL of the stored probabilities. NLL is
    convex in 1/T (a one-feature logistic regression without intercept)."""
    z, yy = _logit(p), np.asarray(y, dtype=float)
    return _golden_inverse_t(lambda beta: _nll(1 / (1 + np.exp(-beta * z)), yy), lo, hi)


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def fit_temperature_logits(logits: Any, y: Any, lo: float = 0.05, hi: float = 50.0) -> float:
    """Multi-class (e.g. the 5 KL grades): the T minimising the NLL of softmax(logits / T),
    also convex in 1/T. Fit on logits, not on rounded probabilities (zeros lose information)."""
    z, yy = np.asarray(logits, dtype=float), np.asarray(y, dtype=int)
    idx = np.arange(len(yy))
    return _golden_inverse_t(lambda beta: float(-_log_softmax(beta * z)[idx, yy].mean()), lo, hi)


def softmax_t(logits: Any, t: float = 1.0) -> np.ndarray:
    return np.exp(_log_softmax(np.asarray(logits, dtype=float) / t))


def multiclass_metrics(probs: Any, y: Any, bins: int = 10) -> dict[str, Any]:
    """NLL, top-label ECE (confidence of the predicted class vs its accuracy), multi-class
    Brier, mean confidence and accuracy."""
    p, y = np.asarray(probs, dtype=float), np.asarray(y, dtype=int)
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    acc = (pred == y).astype(float)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    ece = sum(
        (idx == k).mean() * abs(conf[idx == k].mean() - acc[idx == k].mean())
        for k in range(bins)
        if (idx == k).any()
    )
    onehot = np.eye(p.shape[1])[y]
    return {
        "n": int(len(y)),
        "nll": float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], _EPS, 1)))),
        "ece": float(ece),
        "brier": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
        "mean_confidence": float(conf.mean()),
        "accuracy": float(acc.mean()),
    }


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
    """The calibration file of one classifier run, fitted on eval-model rows of `split`:
    multi-class rows carry `logits` (KL grades), binary rows a `score` (fracture)."""
    y = [r["label"] for r in rows]
    if "logits" in rows[0]:
        t = fit_temperature_logits([r["logits"] for r in rows], y)
    else:
        t = fit_temperature([r["score"] for r in rows], y)
    return {
        "run_id": run_id,
        "fitted_on": split,
        "n": len(rows),
        "method": "temperature",
        "temperature": round(t, 4),
    }


def report_metrics(rows: Sequence[dict[str, Any]], t: float) -> dict[str, Any]:
    """Raw vs calibrated metrics of eval-model rows (binary or multi-class) at temperature t."""
    y = np.array([r["label"] for r in rows])
    if "logits" in rows[0]:
        z = np.array([r["logits"] for r in rows], dtype=float)
        return {
            "raw": multiclass_metrics(softmax_t(z), y),
            "calibrated": multiclass_metrics(softmax_t(z, t), y),
        }
    p = np.array([r["score"] for r in rows], dtype=float)
    return {
        "raw": calibration_metrics(p, y),
        "calibrated": calibration_metrics(temperature_scale(p, t), y),
    }
