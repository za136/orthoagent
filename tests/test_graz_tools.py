"""T-026 in the agent: GRAZPEDWRI-DX cases, per-bone angulation tool, axis eval (torch-free)."""

from __future__ import annotations

import math

import pytest

from tests.test_grazpedwri import fake_axis_cache


@pytest.fixture
def store(tmp_path):
    from orthoagent.tools.xray_tools import GrazCaseStore

    return GrazCaseStore(str(fake_axis_cache(tmp_path)))


def test_graz_store_ids_truth_and_unknown_ids(store):
    from orthoagent.agent.backends import find_case_id

    ids = store.axis_case_ids()
    assert ids and all(c.startswith("graz-") for c in ids)
    assert set(store.axis_case_ids(fold=2)) < set(ids)
    case = store.get(ids[0])
    assert case.image.shape == (64, 64)
    assert set(case.truth.bone_angles) <= {"radius", "ulna"} and "radius" in case.truth.bone_angles
    assert len(case.truth.axes) in (2, 4)
    assert find_case_id(f"Please assess {ids[0]}.") == ids[0]
    with pytest.raises(KeyError, match="graz-"):
        store.get("graz-9999_1_01_WRI-L1_M001")
    with pytest.raises(KeyError):
        store.get("fracatlas-IMG0000019")


def test_measure_angulation_reports_each_bone_in_original_pixels(store):
    from orthoagent.tools.xray_tools import (
        OracleAxisSegmenter,
        OracleFracturePredictor,
        build_xray_registry,
    )

    reg = build_xray_registry(store, OracleFracturePredictor(), OracleAxisSegmenter())
    cid = store.axis_case_ids()[0]
    res = reg.call("measure_angulation", {"case_id": cid})
    assert res.ok, res.error
    out = res.output
    truth = store.get(cid).truth.bone_angles
    assert out["status"] == "OK" and out["bone"] == "radius"
    assert out["angulation_deg"] == out["bones"]["radius"]["angulation_deg"]
    assert out["angulation_deg"] == pytest.approx(truth["radius"], abs=1.5)
    if "ulna" in truth:
        assert out["bones"]["ulna"]["angulation_deg"] == pytest.approx(truth["ulna"], abs=1.5)
    else:
        assert out["bones"]["ulna"]["status"] == "NO_FRAGMENTS"
    # axes come back in ORIGINAL image pixels (the letterbox is undone)
    w, h = store.cache.items[store.cache.position(cid[5:])]["orig_wh"]
    (x0, y0), (x1, y1) = out["bones"]["radius"]["proximal_axis"]
    assert min(x0, x1) >= 0 and max(x0, x1) <= w
    assert min(y0, y1) >= 0 and max(y0, y1) <= h


class _Positive:  # every case "fractured": the fake cache's labels are random
    name = "stub"

    def predict(self, case):
        return {"fracture_present": True, "probability": 0.9, "box_xyxy": None}


def test_rule_agent_reports_the_tool_angle_and_passes_the_gate(store):
    from orthoagent.agent.backends import RuleBackend
    from orthoagent.agent.loop import run_agent
    from orthoagent.tools.xray_tools import OracleAxisSegmenter, build_xray_registry

    reg = build_xray_registry(store, _Positive(), OracleAxisSegmenter())
    cid = store.axis_case_ids()[0]
    run = run_agent(RuleBackend(), reg, f"Assess case {cid}.")
    assert run.grounded, run.violations
    ang = run.report.findings[0].angulation_deg
    assert ang == pytest.approx(store.get(cid).truth.bone_angles["radius"], abs=1.5)


def test_axis_eval_scores_an_oracle_near_zero_with_full_coverage(store):
    from orthoagent.evals.axis_eval import evaluate_axes
    from orthoagent.tools.xray_tools import OracleAxisSegmenter

    res = evaluate_axes(OracleAxisSegmenter().bones, store, store.axis_case_ids())
    s = res["summary"]
    assert s["coverage"] == 1.0 and s["angle_mae"] < 1.5 and len(res["rows"]) == s["n_images"]
    row = res["rows"][0]
    assert {"case_id", "label_radius", "pred_radius", "err_radius"} <= set(row)
    # a segmenter that never finds fragments: coverage 0, the mean is undefined (NaN), not 0
    none = evaluate_axes(lambda c: {b: {"status": "NO_FRAGMENTS"} for b in ("radius", "ulna")},
                         store, store.axis_case_ids())  # fmt: skip
    assert none["summary"]["coverage"] == 0.0 and math.isnan(none["summary"]["angle_mae"])


def test_cli_eval_axis_and_agent_on_graz_with_the_label_oracle(tmp_path, capsys):
    import json

    from orthoagent.cli import main

    root = fake_axis_cache(tmp_path)
    summary = tmp_path / "s.json"
    rows = tmp_path / "rows.jsonl"
    argv = ["eval-axis", "--run", "oracle", "--data-root", str(root), "--summary", str(summary)]
    assert main([*argv, "--out", str(rows)]) == 0
    res = json.loads(summary.read_text())
    assert res["variants"]["oracle"]["coverage"] == 1.0
    assert len(rows.read_text().splitlines()) == res["n_cases"] > 0
    from orthoagent.tools.xray_tools import GrazCaseStore

    cid = GrazCaseStore(str(root)).axis_case_ids()[0]
    capsys.readouterr()
    assert main(["agent", "--case", cid, "--dataset", "grazpedwri", "--data-root", str(root),
                 "--axis-model", "oracle"]) == 0  # fmt: skip
    assert cid in capsys.readouterr().out


def test_agent_eval_on_graz_scores_the_headline_angle(store):
    from orthoagent.agent.backends import RuleBackend
    from orthoagent.evals.agent_eval import evaluate_agent
    from orthoagent.tools.xray_tools import OracleAxisSegmenter, build_xray_registry

    cid = store.axis_case_ids()[0]
    t = store.get(cid).truth
    assert t.angulation_deg == t.bone_angles["radius"]  # headline = first labelled bone
    reg = build_xray_registry(store, _Positive(), OracleAxisSegmenter())
    res = evaluate_agent(RuleBackend(), reg, store, case_ids=store.axis_case_ids())
    assert res["grounded_rate"] == 1.0 and res["angulation_coverage"] == 1.0
    assert res["angulation_mae_deg"] < 1.5


def _wrist_results(ulna: dict | None = None):
    from orthoagent.tools.registry import ToolResult

    cid = "graz-0003_0662359226_01_WRI-R1_M011"
    bones = {"radius": {"status": "OK", "angulation_deg": 12.34},
             "ulna": ulna or {"status": "OK", "angulation_deg": 4.56}}  # fmt: skip
    det = {"case_id": cid, "fracture_present": True, "probability": 0.97}
    ang = {"case_id": cid, "status": "OK", "angulation_deg": 12.34, "bone": "radius",
           "bones": bones}  # fmt: skip
    return cid, {
        "d": ToolResult(call_id="d", tool="detect_fracture", args={}, ok=True, output=det),
        "m": ToolResult(call_id="m", tool="measure_angulation", args={}, ok=True, output=ang),
    }


def _codes(cid, results, region, angle):
    from orthoagent.agent.grounding import check_report
    from orthoagent.agent.report import FractureReport

    rep = FractureReport(case_id=cid, impression="Fracture.", findings=[
        {"region": region, "fracture_present": True, "probability": 0.97,
         "angulation_deg": angle, "evidence": ["d", "m"]}])  # fmt: skip
    return [v.code for v in check_report(rep, results, cid)]


@pytest.mark.parametrize(
    ("region", "angle", "ok"),
    [
        ("radius", 12.3, True),
        ("distal radius", 12.34, True),
        ("Ulnar shaft", 4.6, True),
        ("ulna", 12.3, False),  # the radius's angle attributed to the ulna
        ("radius", 4.56, False),
        ("unspecified", 4.56, True),  # no bone named: grounded by value, no attribution claimed
        ("wrist", 12.34, True),
    ],
)
def test_a_finding_naming_a_bone_must_cite_that_bones_angle(region, angle, ok):
    cid, results = _wrist_results()
    assert (_codes(cid, results, region, angle) == []) is ok
    if not ok:
        assert _codes(cid, results, region, angle) == ["REGION_MISMATCH"]


def test_a_bone_without_fragments_has_no_angle_to_cite():
    cid, results = _wrist_results(ulna={"status": "NO_FRAGMENTS"})
    assert _codes(cid, results, "ulna", 12.34) == ["REGION_MISMATCH"]
    assert _codes(cid, results, "radius", 12.34) == []


def test_rule_agent_writes_one_finding_per_measured_bone(store):
    from orthoagent.agent.backends import RuleBackend
    from orthoagent.agent.loop import run_agent
    from orthoagent.tools.xray_tools import OracleAxisSegmenter, build_xray_registry

    reg = build_xray_registry(store, _Positive(), OracleAxisSegmenter())
    for cid in store.axis_case_ids():
        truth = store.get(cid).truth.bone_angles
        run = run_agent(RuleBackend(), reg, f"Assess case {cid}.")
        assert run.grounded, run.violations
        regions = [f.region for f in run.report.findings]
        assert regions == [b for b in ("radius", "ulna") if b in truth]
        for f in run.report.findings:
            assert f.angulation_deg == pytest.approx(truth[f.region], abs=1.5)
            assert f"{f.region} {f.angulation_deg}" in run.report.impression
