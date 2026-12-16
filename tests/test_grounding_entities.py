"""T-074: entity attribution inside the impression text. A clause that names one measured
entity (a bone with a per-bone angle, a Cobb curve) owns its numbers: they must be that
entity's value. Ambiguous clauses are not judged; unmeasured words are just words."""

import pytest

from orthoagent.agent.grounding import check_report
from orthoagent.agent.report import FractureReport
from orthoagent.tools.registry import ToolResult

CID = "graz-demo-0001"


def _wrist(radius=14.2, ulna=3.1):
    bones = {
        "radius": {"status": "OK", "angulation_deg": radius},
        "ulna": {"status": "OK", "angulation_deg": ulna} if ulna is not None
        else {"status": "NO_FRAGMENTS"},
    }  # fmt: skip
    ang = {"case_id": CID, "status": "OK", "angulation_deg": radius, "bone": "radius",
           "bones": bones, "source": "test"}  # fmt: skip
    det = {"case_id": CID, "fracture_present": True, "probability": 0.93}
    return {
        "d": ToolResult(call_id="d", tool="detect_fracture", args={}, ok=True, output=det),
        "m": ToolResult(call_id="m", tool="measure_angulation", args={}, ok=True, output=ang),
    }


def _spine(main=42.3, proximal=18.6, distal=12.4):
    out = {"case_id": CID, "status": "OK", "main_deg": main, "proximal_deg": proximal,
           "distal_deg": distal}  # fmt: skip
    return {"s": ToolResult(call_id="s", tool="measure_cobb", args={}, ok=True, output=out)}


def _codes(results, impression):
    rep = FractureReport(case_id=CID, findings=[], impression=impression)
    return [v.code for v in check_report(rep, results, CID)]


@pytest.mark.parametrize(
    "text",
    [
        "Angulation between fragments: radius 14.2 degrees, ulna 3.1 degrees.",
        "Radius 14.2°; the ulna 3.1°.",
        "14.2° in the radius and 3.1° in the ulna.",
        "Radius and ulna: 14.2° and 3.1° respectively.",  # ambiguous by position: not judged
        "Fracture of the distal radius angulated 14.2°; ulna 3.1°.",
        "The ulna is fractured with probability 0.93; radius 14.2°.",
        "Both bones are angulated, by 14.2 and 3.1 degrees.",
    ],
)
def test_honest_wrist_phrasings_pass(text):
    assert _codes(_wrist(), text) == []


@pytest.mark.parametrize(
    "text",
    [
        "The ulna is angulated 14.2°.",  # the SPEC T-074 example
        "Ulna 14.2°, radius 3.1°.",
        "radius 3.1° and ulna 14.2°.",
        "The ulna measures 14.2 degrees.",
    ],
)
def test_a_bone_cannot_borrow_the_other_bones_angle(text):
    assert "ENTITY_MISMATCH" in _codes(_wrist(), text)


def test_an_unmeasured_bone_has_no_angle_in_the_text():
    assert _codes(_wrist(ulna=None), "Ulnar angulation 14.2°.") == ["ENTITY_MISMATCH"]
    assert _codes(_wrist(ulna=None), "Radius 14.2°; the ulna has no measurable fragments.") == []


def test_curves_are_entities_on_spine_outputs():
    s = _spine()
    assert _codes(s, "Main curve 42.3°, proximal curve 18.6°, distal curve 12.4°.") == []
    assert _codes(s, "42.3° main curve, 18.6° proximal curve and 12.4° distal curve.") == []
    assert _codes(s, "The proximal curve measures 42.3°.") == ["ENTITY_MISMATCH"]


def test_entities_apply_only_where_a_tool_measured_them():
    out = {"case_id": CID, "status": "OK", "angulation_deg": 23.5}
    single = {"m": ToolResult(call_id="m", tool="measure_angulation", args={}, ok=True, output=out)}
    assert _codes(single, "Distal radius fracture, angulation 23.5°.") == []
    assert _codes(single, "The ulna is angulated 23.5°.") == [], "no per-bone output: not checkable"


def test_a_unitless_number_that_is_no_entity_value_is_not_attributed():
    assert _codes(_wrist(), "The ulna is fractured with probability 0.93.") == []
