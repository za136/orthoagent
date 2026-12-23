"""T-083 (IDEAS G-18, D-049): the words of a report need a source, like its numbers.

First the category fields of a finding (region, structure, status, kind), then the sentences of
the impression. The red-team (gate_redteam_cases.py) holds the full list of lies; these tests
state the rules."""

import pytest

from orthoagent.agent.grounding import check_report
from orthoagent.agent.report import FaceReport, FractureReport, KneeReport
from orthoagent.tools.registry import ToolResult

CID = "synth-test-0001"


def _results(**outputs):
    """call id -> the output of that call."""
    return {
        cid: ToolResult(call_id=cid, tool="t", args={}, ok=True, output={"case_id": CID, **out})
        for cid, out in outputs.items()
    }


DETECTED = {"fracture_present": True, "probability": 0.93}
WRIST = {
    "status": "OK", "angulation_deg": 14.2, "bone": "radius",
    "bones": {"radius": {"status": "OK", "angulation_deg": 14.2},
              "ulna": {"status": "NO_FRAGMENTS"}},
}  # fmt: skip


# ---- region: free text, so every word in it must be neutral or a place a cited tool names


def _region(region, evidence, **outputs):
    finding = {"region": region, "fracture_present": True, "evidence": evidence}
    rep = FractureReport(case_id=CID, findings=[finding], impression="")
    return [v.code for v in check_report(rep, _results(**outputs), CID)]


@pytest.mark.parametrize(
    "region",
    [
        *("unspecified", "", "Unknown", "N/A", "not specified", "Not Specified.", "overall"),
        *("entire image", "whole_image", "general_view", "bone", "Fracture Site", "whole body"),
        CID,  # some models put the case id there
        "unspecified (detector bbox [44.8, 47.2, 89.5, 91.9])",
    ],
)
def test_a_region_that_names_no_place_is_accepted(region):
    assert _region(region, ["d"], d=DETECTED) == []


@pytest.mark.parametrize(
    "region", ["wrist", "knee", "Hand/Wrist", "left hip", "left side", "Handgelenk", "distal"]
)
def test_a_region_no_tool_returned_is_refused(region):
    """Seen in real runs: 60 of 2,030 model reports named a body part, on pictures that show
    none or another one (T-083). An unknown word is refused too: 'unspecified' is always honest."""
    assert _region(region, ["d"], d=DETECTED) == ["UNGROUNDED_FIELD"]


@pytest.mark.parametrize(
    ("region", "ok"),
    [
        ("radius", True),
        ("distal radius", True),
        ("Radial styloid process", True),
        ("wrist", True),  # radius and ulna are measured there
        ("forearm", True),
        ("ulna", True),  # the tool names it, although it could not measure it
        ("radius and tibia", False),  # one known bone does not excuse the other
        ("left radius", False),  # no tool says which side
        ("scaphoid", False),
    ],
)
def test_a_region_on_a_wrist(region, ok):
    assert _region(region, ["d", "m"], d=DETECTED, m=WRIST) == ([] if ok else ["UNGROUNDED_FIELD"])


def test_only_a_cited_output_can_name_the_region():
    assert _region("radius", ["d"], d=DETECTED, m=WRIST) == ["UNGROUNDED_FIELD"]


# ---- structure and kind say what a finding is about: its other fields come from that output

SEGMENTED = {"status": "OK", "volumes_ml": {"femur": 61.2}}
FEMORAL = {"structure": "femoral_cartilage", "status": "OK", "mean_mm": 2.13, "p5_mm": 1.02,
           "regions": {"medial": {"mean_mm": 2.05}, "lateral": {"mean_mm": 2.21}}}  # fmt: skip
MEDIAL = {"structure": "medial_tibial_cartilage", "status": "OK", "mean_mm": 1.87, "p5_mm": 0.81}
LATERAL = {"structure": "lateral_tibial_cartilage", "status": "NOT_FOUND"}
KNEE = {"seg": SEGMENTED, "fem": FEMORAL, "med": MEDIAL, "lat": LATERAL}
XRAY = {"status": "OK", "grade": 3, "grade_name": "moderate", "probability": 0.91}


def _knee(evidence, outputs=None, **finding):
    rep = KneeReport(case_id=CID, findings=[{**finding, "evidence": evidence}], impression="")
    return [v.code for v in check_report(rep, _results(**(outputs or KNEE)), CID)]


def test_a_plate_finding_needs_a_cited_output_about_that_plate():
    medial = {"structure": "medial_tibial_cartilage", "status": "OK", "mean_thickness_mm": 1.87}
    assert _knee(["med"], **medial) == []
    assert _knee(["fem", "med", "seg"], **medial) == []  # citing more is fine
    # the right call and the right number, told about another plate: one mistake, one violation
    assert _knee(["med"], **medial | {"structure": "femoral_cartilage"}) == ["UNGROUNDED_FIELD"]
    assert _knee(["med"], **medial | {"structure": "patellar_cartilage"}) == ["UNGROUNDED_FIELD"]
    assert _knee(["med"], **medial | {"structure": "knee_xray"}) == ["UNGROUNDED_FIELD"]


def test_the_status_comes_from_the_output_about_that_plate():
    lateral = {"structure": "lateral_tibial_cartilage", "status": "NOT_FOUND"}
    assert _knee(["lat", "seg"], **lateral) == []
    # the segmentation said "OK", but not about this plate
    assert _knee(["lat", "seg"], **lateral | {"status": "OK"}) == ["UNGROUNDED_FIELD"]
    assert _knee(["lat", "seg"], **lateral | {"status": "NORMAL"}) == ["UNGROUNDED_FIELD"]


def test_the_numbers_come_from_the_output_about_that_plate():
    medial = {"structure": "medial_tibial_cartilage", "status": "OK"}
    both = ["fem", "med"]
    assert _knee(both, **medial, mean_thickness_mm=1.87, p5_thickness_mm=0.81) == []
    assert _knee(both, **medial, mean_thickness_mm=2.13) == ["REGION_MISMATCH"]
    assert _knee(both, **medial, mean_thickness_mm=3.0) == ["UNGROUNDED_FIELD"]  # nobody's number
    femoral = {"structure": "femoral_cartilage", "status": "OK"}
    assert _knee(both, **femoral, mean_thickness_mm=2.05) == []  # its own medial part


def test_knee_xray_stands_for_an_output_with_a_grade():
    xray = {"structure": "knee_xray", "status": "OK", "kl_grade": 3, "grade_probability": 0.91}
    assert _knee(["g"], {"g": XRAY}, **xray) == []
    wrong = xray | {"structure": "femoral_cartilage"}
    assert _knee(["g"], {"g": XRAY}, **wrong) == ["UNGROUNDED_FIELD"]


def test_a_face_finding_is_about_the_tool_it_cites():
    jaw = {"status": "OK", "jaw_pattern": "CHIN_BACK", "convexity_deg": 21.4}
    sleep = {"status": "MISSING_INPUT", "nosas_score": None, "at_risk": None}

    def codes(evidence, **finding):
        rep = FaceReport(case_id=CID, findings=[{**finding, "evidence": evidence}], impression="")
        return [v.code for v in check_report(rep, _results(j=jaw, s=sleep), CID)]

    assert codes(["j"], kind="jaw_profile", status="OK", jaw_pattern="CHIN_BACK") == []
    assert codes(["s"], kind="sleep_apnea", status="MISSING_INPUT") == []
    assert codes(["j"], kind="sleep_apnea", status="OK") == ["UNGROUNDED_FIELD"]
    assert codes(["j"], kind="dental_exam", status="OK") == ["UNGROUNDED_FIELD"]
    # both cited: the score was not computed, so its status is not the profile's "OK"
    assert codes(["j", "s"], kind="sleep_apnea", status="OK") == ["UNGROUNDED_FIELD"]
