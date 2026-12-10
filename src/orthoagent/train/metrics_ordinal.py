"""Metrics for ordinal grades (T-044 Kellgren-Lawrence 0-4). Pure numpy.

QWK (quadratic weighted kappa) is the standard KL metric: agreement beyond chance, where a
disagreement costs (i - j)^2, so predicting KL 3 for a KL 4 knee costs far less than KL 0.
"""

from __future__ import annotations

import numpy as np

from orthoagent.train.tasks import binary_auroc


def quadratic_weighted_kappa(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    obs = np.zeros((k, k))
    np.add.at(obs, (y_true, y_pred), 1)
    w = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    den = (w * exp).sum()
    return float(1 - (w * obs).sum() / den) if den > 0 else float("nan")


def ordinal_metrics(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """probs [N, K] softmax; labels [N]. Prediction = argmax.

    val_auroc_kl2: P(grade >= 2) vs truth >= 2, i.e. radiographic osteoarthritis (the usual
    clinical cut-off), so the model can also be read as an OA detector.
    """
    k = probs.shape[1]
    pred = probs.argmax(1)
    return {
        "val_acc": float((pred == labels).mean()),
        "val_qwk": quadratic_weighted_kappa(labels, pred, k),
        "val_mae_grade": float(np.abs(pred - labels).mean()),
        "val_auroc_kl2": binary_auroc(probs[:, 2:].sum(1), (labels >= 2).astype(int)),
    }


def confusion(labels: np.ndarray, pred: np.ndarray, k: int) -> list[list[int]]:
    m = np.zeros((k, k), int)
    np.add.at(m, (np.asarray(labels, int), np.asarray(pred, int)), 1)
    return m.tolist()
