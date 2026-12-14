"""Module B agent eval (T-045): does the knee report state the right cartilage thickness?

For each case the agent runs end to end (any backend, any segmenter behind the tools). Truth =
the same thickness tool applied to the MANUAL labels, so the error isolates what the
segmentation (and the agent's copying) gets wrong:

    grounded_rate        share of reports the gate accepts
    coverage[plate]      share of cases whose report gives a mean thickness for the plate
    thickness_mae_mm     |reported mean - manual-label mean| per plate, over covered cases
    thickness_bias_mm    reported - manual, signed
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from orthoagent.agent.backends import KNEE_PLATES, LLMBackend
from orthoagent.agent.loop import KNEE_SYSTEM_PROMPT, run_agent
from orthoagent.agent.report import KneeReport
from orthoagent.tools.cartilage import cartilage_thickness
from orthoagent.tools.knee_tools import KneeCaseStore
from orthoagent.tools.registry import ToolRegistry


def evaluate_knee_agent(
    backend: LLMBackend,
    registry: ToolRegistry,
    store: KneeCaseStore,
    *,
    n: int | None = 10,
    split: str = "test",
    out_jsonl: str | Path | None = None,
    system_prompt: str = KNEE_SYSTEM_PROMPT,
    report_model=KneeReport,
) -> dict[str, Any]:
    rows = []
    for cid in store.case_ids(split, n or None):
        case = store.get(cid)
        truth = {
            p: cartilage_thickness(np.asarray(case.labels), case.spacing, p).get("mean_mm")
            for p in KNEE_PLATES
        }
        run = run_agent(
            backend,
            registry,
            f"Measure the cartilage thickness in knee MRI {cid}.",
            system_prompt=system_prompt,
            report_model=report_model,
        )
        reported = {}
        if isinstance(run.report, KneeReport):
            reported = {f.structure: f.mean_thickness_mm for f in run.report.findings}
        rows.append(
            {
                "case_id": cid,
                "grounded": run.grounded,
                "violations": [v.code for v in run.violations],
                "turns": run.turns,
                "tools_called": [r.tool for r in run.results.values()],
                **{f"true_{p}": truth[p] for p in KNEE_PLATES},
                **{f"pred_{p}": reported.get(p) for p in KNEE_PLATES},
            }
        )
    if out_jsonl:
        Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
        Path(out_jsonl).write_text("".join(json.dumps(r) + "\n" for r in rows))
    mae, bias, cov = {}, {}, {}
    for p in KNEE_PLATES:
        pairs = [
            (r[f"pred_{p}"], r[f"true_{p}"])
            for r in rows
            if r[f"pred_{p}"] is not None and r[f"true_{p}"] is not None
        ]
        cov[p] = len(pairs) / len(rows) if rows else float("nan")
        d = np.array([a - b for a, b in pairs]) if pairs else np.array([np.nan])
        mae[p], bias[p] = round(float(np.abs(d).mean()), 3), round(float(d.mean()), 3)
    return {
        "backend": backend.name,
        "n": len(rows),
        "grounded_rate": sum(r["grounded"] for r in rows) / len(rows) if rows else float("nan"),
        "coverage": cov,
        "thickness_mae_mm": mae,
        "thickness_bias_mm": bias,
        "mean_turns": sum(r["turns"] for r in rows) / len(rows) if rows else float("nan"),
    }


# --- T-048: thickness bias of a segmentation model, calibrated on val -------------------------
def _pairs(rows: list[dict], plate: str) -> tuple[np.ndarray, np.ndarray]:
    """(pred, manual) thickness of one plate over eval-knee's per-volume rows (both measured)."""
    ok = [
        r for r in rows
        if r.get(f"thick_pred_{plate}") is not None and r.get(f"thick_true_{plate}") is not None
    ]  # fmt: skip
    pred = np.array([r[f"thick_pred_{plate}"] for r in ok], dtype=float)
    true = np.array([r[f"thick_true_{plate}"] for r in ok], dtype=float)
    return pred, true


def fit_thickness_offsets(rows: list[dict], *, run_id: str, split: str) -> dict[str, Any]:
    """Per-plate additive bias mean(pred - manual) of a model's mean thickness, from eval-knee's
    per-volume rows on `split` (val: never test). The knee tool subtracts it from mean_mm."""
    offsets = {}
    for p in KNEE_PLATES:
        pred, true = _pairs(rows, p)
        if pred.size:
            offsets[p] = round(float(np.mean(pred - true)), 4)
    return {
        "run_id": run_id,
        "fitted_on": split,
        "n": len(rows),
        "method": "mean(pred - manual) of the per-volume mean thickness, per plate",
        "mean_offset_mm": offsets,
    }


def bland_altman(rows: list[dict], offsets: dict[str, float]) -> dict[str, dict[str, Any]]:
    """Per plate: bias (mean difference), SD, 95% limits of agreement and MAE of
    (pred - offset) vs manual; offsets {} = the raw model."""
    out = {}
    for p in KNEE_PLATES:
        pred, true = _pairs(rows, p)
        if not pred.size:
            continue
        d = pred - offsets.get(p, 0.0) - true
        bias, sd = float(d.mean()), float(d.std(ddof=1)) if d.size > 1 else 0.0
        out[p] = {
            "n": int(d.size),
            "bias_mm": round(bias, 4),
            "sd_mm": round(sd, 4),
            "loa_mm": [round(bias - 1.96 * sd, 4), round(bias + 1.96 * sd, 4)],
            "mae_mm": round(float(np.abs(d).mean()), 4),
            "bias_se_mm": round(sd / np.sqrt(d.size), 4),
        }
    return out
