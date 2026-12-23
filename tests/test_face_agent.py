"""T-080: from head files to a report that passes the gate, and to lines on the user's own photo.

head files + the user's answers ─► FaceRuleBackend ─► tools ─► FaceReport ─► gate
                                                         └─► receipts ─► overlay on the photo
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from orthoagent.agent.backends import FaceRuleBackend, find_case_id
from orthoagent.agent.grounding import check_report
from orthoagent.agent.loop import run_agent
from orthoagent.agent.report import FaceReport
from orthoagent.cli import main
from orthoagent.tools.clinical import build_clinical_registry
from orthoagent.tools.face_tools import FaceCaseStore, build_face_registry
from orthoagent.tools.receipts import E_LINE, PROFILE, receipts, render_overlay
from orthoagent.tools.registry import merge_registries
from tests.test_face import CHAIN
from tests.test_face_tools import CHIN_POINTS, _reference, write_head

ANSWERS = dict(neck_cm=43.0, bmi=27.0, snores=True, age_years=60, sex="male")
FORWARD = {k: (x + 18, y) for k, (x, y) in CHAIN.items() if k in CHIN_POINTS}


def _run(*paths, answers=None):
    store = FaceCaseStore()
    case_id, _ = store.add(*paths)
    reg = merge_registries(build_face_registry(store, _reference()), build_clinical_registry())
    return run_agent(
        FaceRuleBackend(answers), reg, f"Assess case {case_id}.", report_model=FaceReport
    )


def test_a_face_case_id_is_recognised_anywhere_in_the_request():
    assert find_case_id("please look at face-0123456789ab, thanks") == "face-0123456789ab"


def test_a_chin_that_sits_forward_is_reported_and_grounded(tmp_path):
    run = _run(write_head(tmp_path / "s.npz", **FORWARD))
    assert run.grounded, run.violations
    (f,) = run.report.findings
    assert (f.kind, f.status, f.jaw_pattern) == ("jaw_profile", "OK", "CHIN_FORWARD")
    assert f.convexity_deg == 2.2 and f.convexity_percentile == 7 and f.nosas_score is None
    text = run.report.impression
    assert "2.2 degrees" in text and "further forward" in text and "underbite" in text
    assert [r.tool for r in run.results.values()] == ["measure_face_profile"]


@pytest.mark.parametrize(
    ("field", "lie", "code"),
    [
        ("convexity_deg", 9.9, "UNGROUNDED_FIELD"),
        ("lower_lip_to_e_line_mm", 2.2, "UNGROUNDED_FIELD"),  # the chin angle's number, as mm
        ("convexity_percentile", 50, "UNGROUNDED_FIELD"),
        ("jaw_pattern", "WITHIN_USUAL_RANGE", "UNGROUNDED_FIELD"),
        ("jaw_pattern", "chin_forward", "UNGROUNDED_FIELD"),  # the tool's word, not one like it
        ("status", "MOUTH_OPEN", "UNGROUNDED_FIELD"),
    ],
)
def test_the_gate_catches_a_changed_number_or_word(tmp_path, field, lie, code):
    run = _run(write_head(tmp_path / "s.npz", **FORWARD))
    f = run.report.findings[0].model_copy(update={field: lie})
    codes = {v.code for v in check_report(
        run.report.model_copy(update={"findings": [f]}), run.results, run.report.case_id
    )}  # fmt: skip
    assert codes == {code}


def test_a_word_from_another_field_of_the_same_tool_is_not_a_source(tmp_path):
    """The tool did say "OK", but as its status, not about the jaw."""
    run = _run(write_head(tmp_path / "s.npz", **FORWARD))
    f = run.report.findings[0].model_copy(update={"jaw_pattern": "OK"})
    lies = check_report(
        run.report.model_copy(update={"findings": [f]}), run.results, run.report.case_id
    )
    assert [v.code for v in lies] == ["UNGROUNDED_FIELD"]


def test_a_chin_off_to_one_side_is_put_into_words(tmp_path):
    """Only a front photo shows it. In the made-up table the front view may report it."""
    ref = _reference()
    ref["views"]["front"]["measurements"]["chin_offset_mm"] = {
        "explained": 0.54, "error": 1.3, "percentiles": [float(v) for v in range(-10, 11)],
    }  # fmt: skip
    store = FaceCaseStore()
    case_id, _ = store.add(write_head(tmp_path / "f.npz", yaw=0.0, jaw_left_mm=4.0))
    run = run_agent(FaceRuleBackend(), build_face_registry(store, ref), f"Assess case {case_id}.",
                    report_model=FaceReport)  # fmt: skip
    assert run.grounded, run.violations
    assert run.report.findings[0].chin_offset_mm == 4.0
    assert "4.0 mm beside the midline, towards the person's left" in run.report.impression


def test_the_angles_at_the_nose_and_the_neck_are_put_into_words(tmp_path):
    """The paper head: 45 + atan(10/4) = 113.2 deg and 90 + atan(4/35) + atan(1/44) = 97.8 deg."""
    ref = _reference()
    for name, error in (("nasolabial_deg", 5.1), ("neck_deg", 7.8)):
        ladder = [float(v) for v in range(80, 122, 2)]
        ref["views"]["side"]["measurements"][name] = {
            "explained": 0.52, "error": error, "percentiles": ladder,
        }  # fmt: skip
    store = FaceCaseStore()
    case_id, _ = store.add(write_head(tmp_path / "s.npz"))
    run = run_agent(FaceRuleBackend(), build_face_registry(store, ref), f"Assess case {case_id}.",
                    report_model=FaceReport)  # fmt: skip
    assert run.grounded, run.violations
    f = run.report.findings[0]
    assert (f.nasolabial_deg, f.neck_deg) == (113.2, 97.8)
    text = run.report.impression
    assert "nose and upper lip 113.2 degrees (typical error 5.1 degrees), percentile 83" in text
    assert "chin and neck 97.8 degrees (typical error 7.8 degrees), percentile 45" in text
    assert "changes when the head is bent" in text


@pytest.mark.parametrize(
    ("over", "words"),
    [
        ({"chin_sigma_px": 5.0}, "a beard or something else hides the chin"),
        ({"chin_at": (39, 400)}, "the photo cuts off part of the profile"),
    ],
)
def test_the_report_says_in_words_why_a_photo_was_refused(tmp_path, over, words):
    run = _run(write_head(tmp_path / "s.npz", **over))
    assert run.grounded, run.violations
    assert run.report.impression == f"The profile was not measured: {words}."


def test_a_usual_chin_is_never_presented_as_an_all_clear(tmp_path):
    """T-080: on 1,000 patients the outer-tenth rule finds about 1 in 5 of the class III jaws."""
    run = _run(write_head(tmp_path / "s.npz"))
    assert run.grounded and run.report.findings[0].jaw_pattern == "WITHIN_USUAL_RANGE"
    assert "does not rule out a jaw problem" in run.report.impression


def test_a_refused_photo_gives_a_finding_without_numbers(tmp_path):
    run = _run(write_head(tmp_path / "s.npz", yaw=45.0))
    (f,) = run.report.findings
    assert run.grounded and f.status == "UNSUPPORTED_VIEW"
    assert f.convexity_deg is None and f.jaw_pattern == "UNKNOWN"
    assert "side view" in run.report.impression


def test_sleep_apnea_comes_from_answers_never_from_the_face(tmp_path):
    side = write_head(tmp_path / "s.npz")
    without = _run(side)
    assert "sleep_apnea_score" not in [r.tool for r in without.results.values()]
    run = _run(side, answers=ANSWERS)
    f = run.report.findings[1]
    assert run.grounded and (f.kind, f.status, f.nosas_score) == ("sleep_apnea", "OK", 15)
    assert "sleep study" in run.report.impression
    partly = _run(side, answers={**ANSWERS, "neck_cm": None})
    f = partly.report.findings[1]
    assert partly.grounded and f.status == "MISSING_INPUT" and f.nosas_score is None
    assert "neck" in partly.report.impression


def test_a_failed_sleep_score_is_said_but_is_no_finding(tmp_path):
    run = _run(write_head(tmp_path / "s.npz"), answers={**ANSWERS, "sex": "unknown"})
    assert run.grounded, run.violations
    assert [f.kind for f in run.report.findings] == ["jaw_profile"]
    assert "No sleep apnea score" in run.report.impression


def test_an_unknown_case_ends_without_findings():
    store = FaceCaseStore()
    run = run_agent(
        FaceRuleBackend(), build_face_registry(store, _reference()),
        "Assess case face-0123456789ab.", report_model=FaceReport,
    )  # fmt: skip
    assert run.report.findings == [] and "not found" in run.report.impression


# ── receipts: the lines behind the numbers, on the photo ──────────────────────────────────


def test_the_lines_behind_the_numbers_become_receipts(tmp_path):
    run = _run(write_head(tmp_path / "s.npz"))
    calls = [{"call_id": r.call_id, "tool": r.tool, "output": r.output}
             for r in run.results.values()]  # fmt: skip
    rs = receipts(calls)
    assert [(r["role"], r["points"]) for r in rs] == [
        ("profile", [[300.0, 200.0], [280.0, 300.0]]),
        ("profile", [[280.0, 300.0], [300.0, 400.0]]),
        ("e_line", [[260.0, 280.0], [300.0, 400.0]]),
    ]
    assert all(r["call_id"] == "f1" and r["view"] == "side" for r in rs)
    assert rs[1]["value"] == 22.6 and rs[1]["label"] == "22.6° [f1]"
    img = render_overlay(np.full((800, 600), 0.5, np.float32), rs)
    assert tuple(img[250, 290]) == PROFILE and tuple(img[340, 280]) == E_LINE


def _photo(tmp_path, name="side.png", turned=False) -> str:
    """A grey 600 x 800 photo, on disk as it comes from a phone: on its side, with an EXIF tag."""
    from PIL import Image

    grey = np.tile(np.linspace(40, 200, 600).astype(np.uint8), (800, 1))
    im = Image.fromarray(np.repeat(grey[:, :, None], 3, axis=2))
    exif = Image.Exif()
    if turned:
        im = im.transpose(Image.Transpose.ROTATE_90)
        exif[0x0112] = 6  # "turn 90 degrees clockwise to see it"
    im.save(tmp_path / name, exif=exif)
    return str(tmp_path / name)


def _head_of(photo: str, path, **over) -> str:
    sha = hashlib.sha256(Path(photo).read_bytes()).hexdigest()
    return str(write_head(path, photo_sha256=sha, **over))


@pytest.fixture
def ref_file(tmp_path) -> str:
    (tmp_path / "ref.json").write_text(json.dumps(_reference()))
    return str(tmp_path / "ref.json")


@pytest.mark.parametrize("turned", [False, True])
def test_the_command_writes_a_grounded_report_and_draws_on_the_photo(
    tmp_path, ref_file, capsys, turned
):
    from PIL import Image

    photo = _photo(tmp_path, turned=turned)
    head, out = _head_of(photo, tmp_path / "s.npz"), tmp_path / "overlay.png"
    args = ["face", head, "--reference", ref_file, "--photo", photo, "--overlay", str(out)]
    assert main([*args, "--neck-cm", "43", "--bmi", "27", "--age", "60", "--sex", "male",
                 "--snores", "yes"]) == 0  # fmt: skip
    res = json.loads(capsys.readouterr().out)
    assert res["grounded"] and res["report"]["findings"][0]["convexity_deg"] == 22.6
    assert res["report"]["findings"][1]["nosas_score"] == 15
    assert res["overlay"] == str(out) and "not for diagnosis" in res["caution"]
    drawn = np.asarray(Image.open(out))
    assert drawn.shape == (800, 600, 3) and tuple(drawn[250, 290]) == PROFILE


def test_the_command_refuses_a_photo_the_head_was_not_made_from(tmp_path, ref_file, capsys):
    head = _head_of(_photo(tmp_path), tmp_path / "s.npz")
    other = _photo(tmp_path, "other.png", turned=True)
    args = ["face", head, "--reference", ref_file, "--photo", other]
    assert main([*args, "--overlay", str(tmp_path / "o.png")]) == 2
    err = capsys.readouterr().err
    assert "not the photo" in err and not (tmp_path / "o.png").exists()
    assert "PNG" in err  # photo_to_head.py saves one for an iPhone photo and for a video


def test_a_refused_photo_still_gives_a_report_but_nothing_to_draw(tmp_path, ref_file, capsys):
    photo = _photo(tmp_path)
    args = ["face", _head_of(photo, tmp_path / "s.npz", yaw=45.0), "--reference", ref_file]
    assert main(args) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["grounded"] and res["receipts"] == []
    assert res["report"]["findings"][0]["status"] == "UNSUPPORTED_VIEW"
    assert main([*args, "--photo", photo, "--overlay", str(tmp_path / "o.png")]) == 2
    assert "nothing to draw" in capsys.readouterr().err and not (tmp_path / "o.png").exists()


def test_the_command_refuses_a_file_that_is_not_a_head(tmp_path, ref_file, capsys):
    (tmp_path / "x.npz").write_text("nope")
    assert main(["face", str(tmp_path / "x.npz"), "--reference", ref_file]) == 2
    res = json.loads(capsys.readouterr().out)
    assert res["case_id"] is None and "x.npz" in res["problem"] and not res["grounded"]
