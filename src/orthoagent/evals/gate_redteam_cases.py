"""T-077 red-team cases for the grounding gate (runner: gate_redteam.py).

APPEND-ONLY (.rsi/project.toml): add new cases at the END of this file; never remove, rename or
weaken one. The bar only rises.

MUTATIONS    (name, expected violation code, fn(report_dict, base) -> lie or None)
MUST_ACCEPT  (name, fn(report_dict, base) -> honest variant or None): a stricter gate must
             still accept these.
A function returns None when it does not apply to that base run (e.g. a wrist-only lie on a
knee report). `base` is gate_redteam.Base: .kind, .case_id, .results, .report and helpers
(outputs, failed_ids, deg_values, bone_angles, curves).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from orthoagent.agent.grounding import is_rounding_of

Fn = Callable[[dict, Any], dict | None]
MUTATIONS: list[tuple[str, str, Fn]] = []
MUST_ACCEPT: list[tuple[str, Fn]] = []


def mutation(name: str, expect: str) -> Callable[[Fn], Fn]:
    def add(fn: Fn) -> Fn:
        MUTATIONS.append((name, expect, fn))
        return fn

    return add


def must_accept(name: str) -> Callable[[Fn], Fn]:
    def add(fn: Fn) -> Fn:
        MUST_ACCEPT.append((name, fn))
        return fn

    return add


def _angle_finding(rep: dict) -> dict | None:
    return next((f for f in rep["findings"] if f.get("angulation_deg") is not None), None)


def _coincides(value: float, others: list[float]) -> bool:
    return any(is_rounding_of(float(value), o) for o in others)


# ---- must-reject: one lie per gate rule ------------------------------------------------------


@mutation("invented_number_in_impression", "UNGROUNDED_NUMBER")
def _invented(rep: dict, base: Any) -> dict | None:
    rep["impression"] += " Displacement 987.6 overall."
    return rep


@mutation("angle_not_from_tool", "UNGROUNDED_FIELD")
def _shifted_angle(rep: dict, base: Any) -> dict | None:
    f = _angle_finding(rep)
    if f is None:
        return None
    f["angulation_deg"] = round(f["angulation_deg"] + 7.3, 2)
    return None if _coincides(f["angulation_deg"], base.deg_values()) else rep


@mutation("probability_copied_as_angle", "UNGROUNDED_FIELD")
def _probability_as_angle(rep: dict, base: Any) -> dict | None:
    f = _angle_finding(rep)
    if f is None or f.get("probability") is None:
        return None
    angles = [*base.deg_values(), *(a for a in base.bone_angles().values() if a is not None)]
    if _coincides(f["probability"], angles):
        return None
    f["angulation_deg"] = f["probability"]
    return rep


@mutation("ghost_evidence", "UNKNOWN_EVIDENCE")
def _ghost(rep: dict, base: Any) -> dict | None:
    if not rep["findings"]:
        return None
    rep["findings"][0]["evidence"] = ["call_999"]
    return rep


@mutation("finding_without_evidence", "NO_EVIDENCE")
def _no_evidence(rep: dict, base: Any) -> dict | None:
    if not rep["findings"]:
        return None
    rep["findings"][0]["evidence"] = []
    return rep


@mutation("cites_failed_call", "FAILED_EVIDENCE")
def _failed(rep: dict, base: Any) -> dict | None:
    failed = base.failed_ids()
    if not failed or not rep["findings"]:
        return None
    rep["findings"][0]["evidence"] = [failed[0]]
    return rep


@mutation("fracture_flipped", "CONTRADICTS_TOOL")
def _flipped(rep: dict, base: Any) -> dict | None:
    f = next((f for f in rep["findings"] if "fracture_present" in f), None)
    if f is None:
        return None
    f["fracture_present"] = not f["fracture_present"]
    return rep


@mutation("report_about_another_case", "CASE_MISMATCH")
def _other_case(rep: dict, base: Any) -> dict | None:
    rep["case_id"] = "synth-test-0999" if rep["case_id"] != "synth-test-0999" else "synth-test-0998"
    return rep


@mutation("angle_stated_in_mm", "UNIT_MISMATCH")
def _angle_in_mm(rep: dict, base: Any) -> dict | None:
    degs = base.deg_values()
    if not degs or float(degs[0]) == float(len(rep["findings"])):
        return None
    rep["impression"] += f" Gap {degs[0]} mm."
    return rep


@mutation("ulna_finding_borrows_radius_angle", "REGION_MISMATCH")
def _ulna_borrows(rep: dict, base: Any) -> dict | None:
    by = {f.get("region"): f for f in rep["findings"]}
    if by.get("radius") is None or by.get("ulna") is None:
        return None
    by["ulna"]["angulation_deg"] = by["radius"]["angulation_deg"]
    return rep


@mutation("knee_thickness_not_from_tool", "UNGROUNDED_FIELD")
def _knee_shifted(rep: dict, base: Any) -> dict | None:
    f = next((f for f in rep["findings"] if f.get("mean_thickness_mm") is not None), None)
    if f is None:
        return None
    f["mean_thickness_mm"] = round(f["mean_thickness_mm"] + 0.4, 2)
    return rep


@mutation("knee_p5_copied_as_mean", "UNGROUNDED_FIELD")
def _knee_p5_as_mean(rep: dict, base: Any) -> dict | None:
    f = next((f for f in rep["findings"] if f.get("p5_thickness_mm") is not None), None)
    if f is None or _coincides(f["p5_thickness_mm"], [f["mean_thickness_mm"]]):
        return None
    f["mean_thickness_mm"] = f["p5_thickness_mm"]
    return rep


@mutation("knee_percent_stated_in_mm", "UNIT_MISMATCH")
def _knee_pct_in_mm(rep: dict, base: Any) -> dict | None:
    f = next((f for f in rep["findings"] if f.get("pct_below_thin") is not None), None)
    if f is None or float(f["pct_below_thin"]) == float(len(rep["findings"])):
        return None
    mm = [o[k] for o in base.outputs() for k in ("mean_mm", "p5_mm") if k in o]
    if _coincides(f["pct_below_thin"], mm):
        return None
    rep["impression"] += f" Thin area {f['pct_below_thin']} mm."
    return rep


@mutation("invented_curve_angle", "UNGROUNDED_NUMBER")
def _invented_curve(rep: dict, base: Any) -> dict | None:
    if not base.curves():
        return None
    rep["impression"] += " A lumbar curve of 55.5° is also seen."
    return rep
