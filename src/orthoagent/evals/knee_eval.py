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
