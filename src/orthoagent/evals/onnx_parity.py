"""T-067: one model through two runtimes, case by case (D-044's criteria).

    compare_fracture(ref, others, store, ids)   detect_fracture's predictor: the classifier, the
                                                detector or the D-016 ensemble, at its threshold
    compare_axes(ref, others, store, ids)       measure_angulation's per-bone fragment axes

`ref` runs on PyTorch; `others` maps a variant (fp32, fp16w, int8w) to the same model on ONNX
Runtime. Each network runs once per case and the answer is made from those heads. A variant
passes when no decision or status flips, every angle stays within 0.25° (D-040), and for fp32,
the network as trained, every raw output stays within 1e-3.
"""

from __future__ import annotations

import numpy as np

MAX_ABS_HEADS = 1e-3  # fp32 only: the same network, other arithmetic order
MAX_D_ANGLE_DEG = 0.25  # D-040, every variant


def _max_abs(a: dict, b: dict) -> float:
    return max(float(np.max(np.abs(np.asarray(a[k], np.float64) - b[k]))) for k in a)


def _top(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r[key] is not None]
    return max(vals) if vals else None


def _pass(variant: str, flips: int, heads: float | None, angle: float | None = None) -> bool:
    return (
        flips == 0
        and (angle is None or angle < MAX_D_ANGLE_DEG)
        and (variant != "fp32" or heads is None or heads < MAX_ABS_HEADS)
    )


def compare_fracture(ref, others: dict, store, ids: list[str]) -> dict:
    """variant -> {"summary", "rows"}: per case a flip of fracture_present, |Δprobability|,
    the largest box-corner move (px, when both have a box) and the largest raw-output gap."""
    rows: dict[str, list[dict]] = {v: [] for v in others}
    for cid in ids:
        case = store.get(cid)
        h0 = ref.heads(case)
        a = ref.predict(case, heads=h0)
        for v, pred in others.items():
            h = pred.heads(case)
            b = pred.predict(case, heads=h)
            both = a["box_xyxy"] is not None and b["box_xyxy"] is not None
            box = np.abs(np.subtract(a["box_xyxy"], b["box_xyxy"])).max() if both else None
            rows[v].append({
                "case_id": cid,
                "flip": a["fracture_present"] != b["fracture_present"],
                "d_probability": abs(a["probability"] - b["probability"]),
                "d_box_px": None if box is None else float(box),
                "max_abs_heads": _max_abs(h0, h),
            })  # fmt: skip
    out = {}
    for v, r in rows.items():
        s = {
            "n_cases": len(r),
            "flips": sum(x["flip"] for x in r),
            "max_d_probability": _top(r, "d_probability"),
            "max_d_box_px": _top(r, "d_box_px"),
            "max_abs_heads": _top(r, "max_abs_heads"),
        }
        s["pass"] = _pass(v, s["flips"], s["max_abs_heads"])
        out[v] = {"summary": s, "rows": r}
    return out


def compare_axes(ref, others: dict, store, ids: list[str]) -> dict:
    """variant -> {"summary", "rows"}: per case and bone a status flip, |Δangle| and the
    largest axis-endpoint move (px) when both measured it, and the largest raw-output gap."""
    rows: dict[str, list[dict]] = {v: [] for v in others}
    for cid in ids:
        case = store.get(cid)
        h0 = ref.heads(case)
        a = ref.bones(case, heads=h0)
        for v, seg in others.items():
            h = seg.heads(case)
            b = seg.bones(case, heads=h)
            gap = _max_abs(h0, h)
            for bone, da in a.items():
                db = b.get(bone, {})
                both = da["status"] == db.get("status") == "OK"
                ends = (
                    np.abs(np.subtract([da["proximal_axis"], da["distal_axis"]],
                                       [db["proximal_axis"], db["distal_axis"]])).max()
                    if both else None
                )  # fmt: skip
                rows[v].append({
                    "case_id": cid,
                    "bone": bone,
                    "status": da["status"],
                    "flip": da["status"] != db.get("status"),
                    "d_angle_deg": (abs(da["angulation_deg"] - db["angulation_deg"])
                                    if both else None),
                    "d_axis_px": None if ends is None else float(ends),
                    "max_abs_heads": gap,
                })  # fmt: skip
    out = {}
    for v, r in rows.items():
        s = {
            "n_cases": len({x["case_id"] for x in r}),
            "n_measured": sum(x["status"] == "OK" for x in r),
            "status_flips": sum(x["flip"] for x in r),
            "max_d_angle_deg": _top(r, "d_angle_deg"),
            "max_d_axis_px": _top(r, "d_axis_px"),
            "max_abs_heads": _top(r, "max_abs_heads"),
        }
        s["pass"] = _pass(v, s["status_flips"], s["max_abs_heads"], s["max_d_angle_deg"])
        out[v] = {"summary": s, "rows": r}
    return out
