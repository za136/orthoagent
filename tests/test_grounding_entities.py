"""T-074: entity attribution inside the impression text. A clause that names one measured
entity (a bone with a per-bone angle, a Cobb curve) owns its numbers: they must be that
entity's value. Ambiguous clauses are not judged. That a bone may be named at all needs a tool
too (T-083, test_grounding_words.py)."""

import pytest

from orthoagent.agent.grounding import check_report
from orthoagent.agent.report import Finding, FractureReport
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
    assert _codes(single, "Fracture, angulation 23.5°.") == []
    # no per-bone output: the number belongs to no bone, and the bone has no source (T-083)
    assert _codes(single, "Distal radius fracture, angulation 23.5°.") == ["UNGROUNDED_WORD"]
    assert _codes(single, "The ulna is angulated 23.5°.") == ["UNGROUNDED_WORD"]


@pytest.mark.parametrize(
    ("text", "codes"),
    [
        ("Compared with the ulna, the radius is more angulated (14.2° against 3.1°).", []),
        ("Compared with the radius, the ulna is straighter: 3.1° versus 14.2°.", []),
        ("The ulna is angulated more than 14.2°.", ["ENTITY_MISMATCH"]),
        ("Unlike the radius, the ulna is angulated more than 14.2°.", ["ENTITY_MISMATCH"]),
        ("The radius is fractured. The ulna is worse than 14.2°.", ["ENTITY_MISMATCH"]),
        ("Compared with the ulna, the radius is worse (3.1° against 14.2°).", ["ENTITY_MISMATCH"]),
    ],
)
def test_a_compared_number_belongs_to_the_other_bone_of_the_sentence(text, codes):
    """T-083: "against 3.1°" is the value of the bone it is compared with, if the sentence names
    that bone. Otherwise the number stays with the bone the clause is about."""
    assert _codes(_wrist(), text) == codes


def test_a_unitless_number_that_is_no_entity_value_is_not_attributed():
    assert _codes(_wrist(), "The ulna is fractured with probability 0.93.") == []


# ---- T-079 (RSI it-0004): the three holes pinned by it-0003 ----------------------------------


def _two_findings(impression):
    findings = [
        Finding(region=b, fracture_present=True, angulation_deg=a, evidence=["m"])
        for b, a in (("radius", 14.2), ("ulna", 3.1))
    ]
    rep = FractureReport(case_id=CID, findings=findings, impression=impression)
    return [v.code for v in check_report(rep, _wrist(), CID)]


def test_a_number_with_a_unit_is_never_a_finding_count():
    assert _two_findings("Fractures in 2 bones: radius 14.2°, ulna 3.1°.") == []
    assert _two_findings("Overall angulation 2°.") == ["UNGROUNDED_NUMBER"]
    assert _codes(_wrist(), "Overall angulation 0°.") == ["UNGROUNDED_NUMBER"]


def test_respectively_pairs_entities_with_numbers_by_position():
    w, s = _wrist(), _spine()
    assert set(_codes(w, "Radius and ulna: 3.1° and 14.2° respectively.")) == {"ENTITY_MISMATCH"}
    assert set(_codes(w, "Radius and ulna, 3.1° and 14.2°, respectively.")) == {"ENTITY_MISMATCH"}
    assert _codes(w, "Radius and ulna, 14.2° and 3.1°, respectively.") == []
    assert _codes(w, "Angulation of 3.1° and 14.2° in the ulna and radius respectively.") == []
    curves = "Main, proximal and distal curves: {}°, {}° and {}° respectively."
    assert _codes(s, curves.format(42.3, 18.6, 12.4)) == []
    assert "ENTITY_MISMATCH" in _codes(s, curves.format(18.6, 42.3, 12.4))


@pytest.mark.parametrize(
    "text",
    [
        "Radius and ulna (probability 0.93) angulated 14.2° and 3.1° respectively.",
        "Fractures of the ulna and radius: radius 14.2° and ulna 3.1° respectively.",
    ],
)
def test_a_respectively_sentence_whose_counts_differ_is_not_judged(text):
    assert _codes(_wrist(), text) == []


def test_a_bare_entity_label_owns_the_number_after_its_comma():
    w = _wrist()
    assert _codes(w, "Radius, 14.2°; ulna, 3.1°.") == []
    assert _codes(w, "Radius, 14.2°, ulna, 3.1°.") == []
    assert _codes(w, "Radius, 14.2°; ulna, 14.2°.") == ["ENTITY_MISMATCH"]
    assert _codes(w, "The ulna, distal third, 14.2°.") == ["ENTITY_MISMATCH"]
    assert _codes(_spine(), "Main curve, 42.3°; proximal curve, 42.3°.") == ["ENTITY_MISMATCH"]


def test_an_entity_clause_with_a_predicate_owns_no_later_number():
    # 'intact' makes the clause a statement of its own; the angle after it is the unnamed radius's
    assert _codes(_wrist(ulna=None), "Ulna intact, angulation 14.2°.") == []


# ---- RSI it-0006: hyphenated numbers and the list before "respectively" ----------------------


def test_hyphenated_angles_are_attributed_like_any_other():
    w = _wrist()
    assert _codes(w, "The ulna shows a 14.2-degree angulation.") == ["ENTITY_MISMATCH"]
    assert _codes(w, "The radius shows a 14.2-degree angulation; the ulna a 3.1-degree one.") == []


def test_respectively_pairs_the_number_list_that_ends_at_the_word():
    w = _wrist()
    swap = "Radius and ulna (probability 0.93): 3.1° and 14.2° respectively."
    assert set(_codes(w, swap)) == {"ENTITY_MISMATCH"}
    assert _codes(w, "Radius and ulna (probability 0.93): 14.2° and 3.1° respectively.") == []
    assert _codes(w, "Radius and ulna are angulated 14.2 and 3.1 degrees respectively.") == []
    swap = "Radius and ulna are angulated 3.1 and 14.2 degrees respectively."
    assert set(_codes(w, swap)) == {"ENTITY_MISMATCH"}
    # the word before the numbers: the list rule does not apply, all numbers still pair
    assert _codes(w, "The radius and ulna respectively measure 14.2° and 3.1°.") == []
