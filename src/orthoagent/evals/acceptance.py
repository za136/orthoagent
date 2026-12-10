"""D-031: noise-aware acceptance of a fine-tuned LLM against a comparator (base or an earlier
fine-tune), on the T-032 scenario cells.

A cell is one condition (prompt × dataset, e.g. `nothink-combined-fracatlas`) × one scenario,
usually 20 cases. With n = 20, "≥ the comparator in every cell" fails a model that is truly
better whenever it loses one case anywhere: at a 98% true pass rate, keeping fifteen 20/20
cells perfect has probability 0.98^300 ≈ 0.2%. So:

    regression  the candidate's pass rate is more than `max_drop` (default 0.10) below the
                comparator's in a cell: with n = 20, a drop of 3 or more cases
    accept      no regression in any shared cell AND pooled pass rate ≥ the comparator's

SFT v2 under the X-ray prompt (unknown_case 7/20 vs 20/20) is rejected under this rule as it
was under the old one. One- or two-case differences are noise at this n. Torch-free.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

Cells = dict[str, dict[str, tuple[int, int]]]


def cells_from_rows(rows_by_condition: Mapping[str, list[dict]]) -> Cells:
    """{condition: rows with "scenario" and "passed"} -> {condition: {scenario: (passed, n)}}."""
    out: Cells = {}
    for cond, rows in rows_by_condition.items():
        cells: dict[str, list[int]] = {}
        for r in rows:
            c = cells.setdefault(r["scenario"], [0, 0])
            c[0] += bool(r["passed"])
            c[1] += 1
        out[cond] = {s: (p, n) for s, (p, n) in cells.items()}
    return out


def compare_cells(candidate: Cells, comparator: Cells, max_drop: float = 0.10) -> dict[str, Any]:
    shared, missing, regressions = [], [], []
    pc = nc = pb = nb = 0
    for cond, scen in sorted(candidate.items()):
        for s, (p, n) in sorted(scen.items()):
            if s not in comparator.get(cond, {}):
                missing.append([cond, s])
                continue
            q, m = comparator[cond][s]
            shared.append([cond, s])
            pc, nc, pb, nb = pc + p, nc + n, pb + q, nb + m
            if n and m and q / m - p / n > max_drop + 1e-9:
                regressions.append(
                    {
                        "condition": cond,
                        "scenario": s,
                        "candidate": [p, n],
                        "comparator": [q, m],
                        "drop": q - p if n == m else None,
                    }
                )
    pooled_c = pc / nc if nc else float("nan")
    pooled_b = pb / nb if nb else float("nan")
    return {
        "shared": shared,
        "missing_in_comparator": missing,
        "regressions": regressions,
        "pooled_candidate": pooled_c,
        "pooled_comparator": pooled_b,
        "max_drop": max_drop,
        "accept": bool(shared) and not regressions and pooled_c >= pooled_b,
    }
