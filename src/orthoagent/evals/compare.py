"""Paired comparison of two scorers on the same images: DeLong's test for correlated AUROCs.

DeLong, DeLong & Clarke-Pearson 1988 (Biometrics 44:837), written with the structural
components V10 (one per positive) and V01 (one per negative). Used for "model A vs model B on
one test set" claims (T-021 convnext vs resnet18, T-022 ImageNet vs GRAZ init, the SKELEX row).
With 63 FracAtlas test positives, one AUROC has an SE of about 0.02. Two models scored on the
same images are correlated, and only a paired test accounts for that.

Input rows are `eval-model --out` JSONL rows: {"id", "label", "score", "region", "views",
"hardware"}. Torch-free (numpy only), like the rest of evals/.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

# the same group keys as train/evaluate.summarize, so the tables line up with eval-model's
GROUP_KEYS: dict[str, Callable[[dict], str]] = {
    "region": lambda r: r["region"],
    "view": lambda r: "+".join(r["views"]) or "none",
    "hardware": lambda r: "hardware" if r["hardware"] else "no_hardware",
}


SMALL = 10  # below this many positives (or negatives) a group's p and CI are only indicative


def _psi(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """[m, n] kernel: 1 where a positive outranks a negative, 0.5 on a tie, else 0."""
    d = pos[:, None] - neg[None, :]
    return (d > 0) + 0.5 * (d == 0)


def mann_whitney_auc(scores: Iterable[float], labels: Iterable[int]) -> float:
    s, y = np.asarray(scores, dtype=float), np.asarray(labels).astype(bool)
    if y.all() or not y.any():
        raise ValueError("AUROC needs both classes")
    return float(_psi(s[y], s[~y]).mean())


def delong_paired(
    labels: Sequence[int] | np.ndarray,
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """AUROC of a and b on the same cases, their difference a - b, its standard error, a 95%
    normal CI and the two-sided p-value of H0: equal AUROC."""
    y = np.asarray(labels).astype(bool)
    a, b = np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)
    if y.ndim != 1 or not (y.shape == a.shape == b.shape):
        raise ValueError("labels and both score arrays must be 1-D and the same length")
    m, n = int(y.sum()), int((~y).sum())
    if m < 2 or n < 2:
        raise ValueError("DeLong needs at least 2 positives and 2 negatives")
    kernels = [_psi(s[y], s[~y]) for s in (a, b)]
    v10 = np.stack([k.mean(axis=1) for k in kernels])  # [2, m]: one component per positive
    v01 = np.stack([k.mean(axis=0) for k in kernels])  # [2, n]: one per negative
    auc = v10.mean(axis=1)
    c = np.array([1.0, -1.0])
    var = float(c @ np.cov(v10) @ c / m + c @ np.cov(v01) @ c / n)
    se = math.sqrt(max(var, 0.0))
    delta = float(auc[0] - auc[1])
    p = 1.0 if delta == 0 else 0.0  # used when se == 0: both rank every pair the same way
    if se > 0:
        p = math.erfc(abs(delta) / se / math.sqrt(2))
    return {
        "auroc_a": float(auc[0]),
        "auroc_b": float(auc[1]),
        "delta": delta,
        "se": se,
        "ci95": [delta - 1.96 * se, delta + 1.96 * se],
        "p": p,
        "n_positive": m,
        "n_negative": n,
    }


def compare_rows(
    rows_a: list[dict], rows_b: list[dict], by: Sequence[str] = ("region", "view", "hardware")
) -> dict[str, Any]:
    """DeLong over the whole set and within each group of `by`. The two row lists must score
    the same ids with the same labels (same split, same cache). Order does not matter."""
    a = {r["id"]: r for r in rows_a}
    b = {r["id"]: r for r in rows_b}
    if len(a) != len(rows_a) or len(b) != len(rows_b):
        raise ValueError("duplicate ids in a row list")
    if set(a) != set(b):
        raise ValueError(f"the two lists score different ids ({len(set(a) ^ set(b))} differ)")
    ids = sorted(a)
    for i in ids:
        if int(a[i]["label"]) != int(b[i]["label"]):
            raise ValueError(f"label differs for {i}: the lists come from different splits")

    def test(sub: list[str]) -> dict[str, Any]:
        y = np.array([int(a[i]["label"]) for i in sub])
        npos = int(y.sum())
        if npos in (0, len(sub)):
            return {"n": len(sub), "n_positive": npos, "note": "one class only"}
        if npos < 2 or len(sub) - npos < 2:
            return {"n": len(sub), "n_positive": npos, "note": "fewer than 2 of a class"}
        sa = [a[i]["score"] for i in sub]
        sb = [b[i]["score"] for i in sub]
        res = {"n": len(sub), **delong_paired(y, sa, sb)}
        if min(npos, len(sub) - npos) < SMALL:
            res["caution"] = f"fewer than {SMALL} of a class: the normal approximation is rough"
        return res

    out: dict[str, Any] = {
        "n": len(ids),
        "n_positive": sum(int(a[i]["label"]) for i in ids),
        "overall": test(ids),
    }
    for g in by:
        key = GROUP_KEYS[g]
        out[f"by_{g}"] = {
            v: test([i for i in ids if key(a[i]) == v]) for v in sorted({key(a[i]) for i in ids})
        }
    return out
