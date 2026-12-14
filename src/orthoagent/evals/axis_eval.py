"""T-026: angulation accuracy of a per-bone axis segmenter against the D-023 labels (GRAZ wrists).

Scores exactly what the agent's measure_angulation tool would report: `bones_fn(case)` is a
segmenter's .bones (our model, or the label oracle), compared per bone with the label angle.
The aggregate is the paper's (data/fracture_axes.summarize_errors) plus coverage.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from orthoagent.data.fracture_axes import BONES, summarize_errors
from orthoagent.tools.xray_tools import Case, GrazCaseStore


def evaluate_axes(
    bones_fn: Callable[[Case], dict[str, dict]], store: GrazCaseStore, case_ids: list[str]
) -> dict[str, Any]:
    """-> {"summary": {...}, "rows": [one per case: label_/pred_/err_<bone>]}; err None = the
    bone is labelled but got no angle (a miss), NaN = the bone is not labelled."""
    rows, per_image = [], []
    for cid in case_ids:
        case = store.get(cid)
        gt = case.truth.bone_angles or {}
        pred = bones_fn(case)
        row: dict[str, Any] = {"case_id": cid}
        err: dict[str, float | None] = {}
        for b in BONES:
            p = pred.get(b) or {}
            ang = float(p["angulation_deg"]) if p.get("status") == "OK" else None
            if b not in gt:
                e: float | None = float("nan")
            elif ang is None:
                e = None
            else:
                e = abs(ang - gt[b])
            row.update({f"label_{b}": gt.get(b), f"pred_{b}": ang, f"err_{b}": e})
            err[b] = e
        rows.append(row)
        per_image.append(err)
    return {"summary": summarize_errors(per_image), "rows": rows}


def pool_summaries(rows_by_run: list[list[dict[str, Any]]]) -> dict[str, float]:
    """One summary over the images of several runs (e.g. folds 1-4 of D-023): the paper's
    aggregate on the union, not a mean of per-fold means."""
    errors = [{b: r[f"err_{b}"] for b in BONES} for rows in rows_by_run for r in rows]
    return summarize_errors(errors)
