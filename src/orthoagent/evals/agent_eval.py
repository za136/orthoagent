"""Agent eval: run an agent over N synthetic cases and score it against ground truth.

Metrics (all in one dict, also written as JSONL per case):
    grounded_rate        share of runs with a parseable report and zero grounding violations
    detection_accuracy   report's fracture_present vs truth
    angulation_mae_deg   |reported angulation - true angulation| on true fractures with a value
    angulation_coverage  share of true fractures where the report gave an angulation
    mean_turns           backend calls per case (cost / latency proxy)

The rule baseline with oracle tools should score 1.0 / 1.0 / ~0 / 1.0. Any LLM agent is
compared against that floor; any trained model replacing an oracle shows its cost here.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from orthoagent.agent.backends import LLMBackend
from orthoagent.agent.loop import run_agent
from orthoagent.tools.registry import ToolRegistry
from orthoagent.tools.xray_tools import SyntheticCaseStore


def evaluate_agent(
    backend: LLMBackend,
    registry: ToolRegistry,
    store: SyntheticCaseStore,
    *,
    n: int = 50,
    split: str = "test",
    out_jsonl: str | Path | None = None,
) -> dict[str, float | int | dict]:
    rows = []
    for i in range(n):
        case_id = store.case_id(split, i)
        truth = store.get(case_id).truth
        assert truth is not None
        run = run_agent(backend, registry, f"Assess case {case_id}.")
        f = run.report.findings[0] if run.report and run.report.findings else None
        row = {
            "case_id": case_id,
            "grounded": run.grounded,
            "violations": [v.code for v in run.violations],
            "turns": run.turns,
            "true_fracture": truth.fracture_present,
            "pred_fracture": None if f is None else f.fracture_present,
            "true_angulation": truth.angulation_deg if truth.fracture_present else None,
            "pred_angulation": None if f is None else f.angulation_deg,
        }
        rows.append(row)

    if out_jsonl:
        Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
        Path(out_jsonl).write_text("".join(json.dumps(r) + "\n" for r in rows))

    frac = [r for r in rows if r["true_fracture"]]
    with_ang = [r for r in frac if r["pred_angulation"] is not None]
    return {
        "backend": backend.name,
        "n": n,
        "grounded_rate": sum(r["grounded"] for r in rows) / n,
        "detection_accuracy": sum(r["pred_fracture"] == r["true_fracture"] for r in rows) / n,
        "angulation_mae_deg": (
            sum(abs(r["pred_angulation"] - r["true_angulation"]) for r in with_ang) / len(with_ang)
            if with_ang
            else float("nan")
        ),
        "angulation_coverage": len(with_ang) / len(frac) if frac else float("nan"),
        "mean_turns": sum(r["turns"] for r in rows) / n,
        "violation_counts": dict(Counter(c for r in rows for c in r["violations"])),
    }
