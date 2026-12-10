"""Agent eval: run an agent over N cases and score it against ground truth.

Works on any CaseStore with truth: synthetic (exact angulation) or FracAtlas (labels + boxes,
no angulation truth). Metrics (all in one dict, also written as JSONL per case):
    grounded_rate        share of runs with a parseable report and zero grounding violations
    detection_accuracy   report's fracture_present vs truth (missing report = wrong)
    sensitivity          ... on true fractures;  specificity: on true negatives
    angulation_mae_deg   |reported angulation - true angulation| on true fractures with a value
    angulation_coverage  share of true fractures (with angulation truth) given an angulation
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
from orthoagent.tools.xray_tools import CaseStore


def image_level(report) -> tuple[bool | None, float | None]:
    """(fracture_present, angulation_deg) for the whole image: fractured if ANY finding says
    so (a report may list several regions); angulation = the first one on a fractured finding.
    (None, None) without a report or findings."""
    if report is None or not report.findings:
        return None, None
    frac = [f for f in report.findings if getattr(f, "fracture_present", False)]
    ang = next((a for f in frac if (a := getattr(f, "angulation_deg", None)) is not None), None)
    return bool(frac), ang


def evaluate_agent(
    backend: LLMBackend,
    registry: ToolRegistry,
    store: CaseStore,
    *,
    n: int | None = 50,
    split: str = "test",
    case_ids: list[str] | None = None,
    out_jsonl: str | Path | None = None,
) -> dict[str, float | int | dict]:
    rows = []
    ids = case_ids if case_ids is not None else store.case_ids(split, n)
    n = len(ids)
    for case_id in ids:
        truth = store.get(case_id).truth
        assert truth is not None
        run = run_agent(backend, registry, f"Assess case {case_id}.")
        pred_fracture, pred_angulation = image_level(run.report)
        row = {
            "case_id": case_id,
            "grounded": run.grounded,
            "violations": [v.code for v in run.violations],
            "turns": run.turns,
            "true_fracture": truth.fracture_present,
            "pred_fracture": pred_fracture,
            "true_angulation": (
                truth.angulation_deg
                if truth.fracture_present and truth.angulation_deg is not None
                else None
            ),
            "pred_angulation": pred_angulation,
        }
        rows.append(row)

    if out_jsonl:
        Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
        Path(out_jsonl).write_text("".join(json.dumps(r) + "\n" for r in rows))

    pos = [r for r in rows if r["true_fracture"]]
    neg = [r for r in rows if not r["true_fracture"]]
    frac = [r for r in pos if r["true_angulation"] is not None]
    with_ang = [r for r in frac if r["pred_angulation"] is not None]
    return {
        "backend": backend.name,
        "n": n,
        "grounded_rate": sum(r["grounded"] for r in rows) / n,
        "detection_accuracy": sum(r["pred_fracture"] == r["true_fracture"] for r in rows) / n,
        "sensitivity": (
            sum(r["pred_fracture"] is True for r in pos) / len(pos) if pos else float("nan")
        ),
        "specificity": (
            sum(r["pred_fracture"] is False for r in neg) / len(neg) if neg else float("nan")
        ),
        "angulation_mae_deg": (
            sum(abs(r["pred_angulation"] - r["true_angulation"]) for r in with_ang) / len(with_ang)
            if with_ang
            else float("nan")
        ),
        "angulation_coverage": len(with_ang) / len(frac) if frac else float("nan"),
        "mean_turns": sum(r["turns"] for r in rows) / n,
        "violation_counts": dict(Counter(c for r in rows for c in r["violations"])),
    }
