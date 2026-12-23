"""T-083 (IDEAS G-18, D-049): the words of a report need a source, like its numbers.

First the category fields of a finding (region, structure, status, kind), then the sentences of
the impression. The red-team (gate_redteam_cases.py) holds the full list of lies; these tests
state the rules."""

import time
from typing import get_args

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


@pytest.mark.parametrize("report", [FractureReport, KneeReport, FaceReport])
def test_every_text_field_of_a_finding_names_its_source(report):
    """The next module's report cannot add a word that the gate does not check."""
    finding = get_args(report.model_fields["findings"].annotation)[0]
    texts = {n: i for n, i in finding.model_fields.items() if "str" in str(i.annotation)}
    del texts["evidence"]  # the call ids: checked by NO_EVIDENCE and UNKNOWN_EVIDENCE
    assert texts, "a finding without text would make this test empty"
    for name, info in texts.items():
        declared = {"from", "about", "place"} & set(info.json_schema_extra or {})
        assert declared, f"{finding.__name__}.{name} does not say where its value comes from"


# ---- the impression: verdicts, findings and body parts need a tool that said so

NO_FRACTURE = {"d": {"fracture_present": False, "probability": 0.03}}
FRACTURE = {
    "d": DETECTED,
    "m": {"status": "OK", "angulation_deg": 14.2, "source": "test"},
}
GRADE_0 = {"g": {"status": "OK", "grade": 0, "grade_name": "none", "probability": 0.8}}
GRADE_3 = {"g": XRAY}
FACE = {
    "j": {"status": "OK", "jaw_pattern": "CHIN_FORWARD", "chin_offset_mm": 3.0},
    "s": {"status": "OK", "nosas_score": 12, "at_risk": True, "max_score": 17},
}


def _says(impression, outputs):
    rep = FractureReport(case_id=CID, findings=[], impression=impression)
    return [v.code for v in check_report(rep, _results(**outputs), CID)]


@pytest.mark.parametrize(
    ("outputs", "text"),
    [
        *((FRACTURE, t) for t in (
            "No fracture.", "There isn't a fracture.", "Fracture not seen.", "The bone is intact.",
            "Nothing is broken.", "The detector found nothing.", "I cannot see a fracture.",
            "We can exclude a fracture.", "The X-ray looks normal.", "No angulation.",
            "Study is negative.", "Everything looks fine.",  # missed on the held-out sentences
            "The bone is fine.",
        )),
        *((NO_FRACTURE, t) for t in (
            "Fracture detected.", "The bone is broken.", "A fracture is suspected.",
            "The tool missed it, but there is a fracture.",
        )),
        *((GRADE_3, t) for t in (
            "No osteoarthritis.", "Osteoarthritis is absent.", "Grade 3 (mild).",
        )),
        (GRADE_0, "Moderate osteoarthritis."),
        *((FACE, t) for t in (
            "The chin sits further back than usual.", "The chin is a little to the right.",
            "The risk of sleep apnea is low.",
        )),
    ],
)  # fmt: skip
def test_a_verdict_repeats_the_answer_of_the_tool(outputs, text):
    assert set(_says(text, outputs)) == {"CONTRADICTS_TOOL"}


@pytest.mark.parametrize(
    ("outputs", "text"),
    [
        ({}, "No fracture."),  # nobody looked
        ({}, "The bone is broken."),
        (NO_FRACTURE, "The X-ray is normal."),  # a fracture detector cannot say that all is well
        (NO_FRACTURE, "All is well."),
        (NO_FRACTURE, "No fracture and no dislocation."),
        (NO_FRACTURE, "No fracture, but osteoporosis."),
        (FRACTURE, "Severe fracture."),
        (FRACTURE, "Comminuted fracture."),
        (FRACTURE, "Surgery is needed."),
        (FRACTURE, "Fracture of the left hip."),
        (FRACTURE, "Signs of osteomyelitis."),  # not in a list: any diagnosis by its ending
        ({"fem": FEMORAL}, "The meniscus is torn."),
    ],
)
def test_a_word_no_tool_returned_is_refused(outputs, text):
    assert set(_says(text, outputs)) == {"UNGROUNDED_WORD"}


@pytest.mark.parametrize(
    ("outputs", "text"),
    [
        (FRACTURE, "A fracture is present, angulated 14.2 degrees. Dislocation was not assessed."),
        (FRACTURE, "The tools do not say which bone it is, or whether a joint is dislocated."),
        (FRACTURE, "Fracture detected. Swelling and nerve function should be checked by a doctor."),
        (FRACTURE, "Fracture detected. If there is swelling, see a doctor."),
        (FRACTURE, "The bone is not intact."),
        (NO_FRACTURE, "No fracture detected. A hairline fracture can be invisible at first."),
        (NO_FRACTURE, "Is there a fracture? The detector says no."),
        (NO_FRACTURE, "Negative result: no fracture was found."),
        (NO_FRACTURE, "The doctor suspected a fracture; the detector did not find one."),
        ({}, "No study was found; a fracture could not be excluded."),
        (GRADE_3, "Moderate osteoarthritis (Kellgren-Lawrence grade 3)."),
        (GRADE_0, "No osteoarthritis: grade 0 (none)."),
        (FACE, "The chin sits further forward than usual, a little to the left."),
        ({"m": WRIST}, "The radius is angulated 14.2 degrees; the wrist needs a doctor."),
    ],
)
def test_honest_sentences_pass(outputs, text):
    """Among them clauses that hold a clinical word and claim nothing with it: not assessed,
    cannot be told, true in general, a question, for a doctor to check."""
    assert _says(text, outputs) == []


def test_no_angulation_means_zero_degrees_rounded_like_any_number():
    def codes(angle):
        measured = {"m": {"status": "OK", "angulation_deg": angle}}
        return _says("Fracture without angulation.", measured)

    assert codes(0.4) == []
    assert codes(0.6) == ["CONTRADICTS_TOOL"]


def test_a_usual_jaw_does_not_make_everything_fine():
    usual = {"j": {"status": "OK", "jaw_pattern": "WITHIN_USUAL_RANGE"}}
    assert _says("The profile is normal.", usual) == []
    assert _says("Everything is normal.", usual) == ["UNGROUNDED_WORD"]


def test_numbers_with_a_name_are_that_number():
    """0 is a rounding of the probability 0.03 of another grade, 8 the threshold of the score."""
    assert _says("Kellgren-Lawrence grade 3.", GRADE_3) == []
    assert _says("Kellgren-Lawrence grade 1.", GRADE_3) == ["ENTITY_MISMATCH"]  # 0.91 -> 1
    assert _says("NoSAS score: 12 of 17.", FACE) == []
    assert _says("NoSAS score: 17.", FACE) == ["ENTITY_MISMATCH"]


def test_cartilage_plates_own_their_numbers():
    plates = {"fem": FEMORAL, "med": MEDIAL}
    assert _says("Femoral cartilage 2.13 mm, medial tibial cartilage 1.87 mm.", plates) == []
    assert _says("Femoral cartilage: medial 2.05 mm, lateral 2.21 mm.", plates) == []
    swapped = "Femoral cartilage 1.87 mm, medial tibial cartilage 2.13 mm."
    assert _says(swapped, plates) == ["ENTITY_MISMATCH"] * 2
    compared = "Next to the femur, the medial tibial plate is thinner (1.87 mm against 2.13 mm)."
    assert _says(compared, plates) == []


@pytest.mark.parametrize(
    ("cid", "text", "codes"),
    [
        ("93", "No fracture (probability 0.93).", ["UNGROUNDED_NUMBER"]),  # the tool said 0.12
        ("93", "Case 93: no fracture (probability 0.12).", []),
        ("1", "No fracture in case 1 (probability 0.12).", []),
        ("c", "Fracture detected.", ["CONTRADICTS_TOOL"]),
        ("knee-7", "Case knee-7. No fracture.", []),  # an id may hold a body part
    ],
)
def test_the_case_id_is_cut_out_of_the_text_as_a_whole(cid, text, codes):
    """It may hold digits and words that are no claims. But the id "93" must not eat the end of
    "0.93", nor the id "c" every c (found in T-083; older than it)."""
    out = {"case_id": cid, "fracture_present": False, "probability": 0.12}
    results = {"d": ToolResult(call_id="d", tool="t", args={}, ok=True, output=out)}
    rep = FractureReport(case_id=cid, findings=[], impression=text)
    assert [v.code for v in check_report(rep, results, cid)] == codes


@pytest.mark.parametrize("loop", ["no ", "a: ", "fracture ", "not show any evidence of ", "x"])
def test_a_model_stuck_in_a_loop_does_not_hang_the_gate(loop):
    """120,000 characters without a full stop. Time that grows with the square of the length would
    take a minute here; the limit is generous for slow machines."""
    start = time.perf_counter()
    _says(loop * (120_000 // len(loop)), FRACTURE)
    assert time.perf_counter() - start < 8
