"""T-045 knee agent: tools on OAIZIB cases, KneeReport contract, generic grounding, eval."""

import json

import pytest

from orthoagent.agent.backends import AssistantTurn, KneeRuleBackend, ScriptedBackend, ToolCall
from orthoagent.agent.grounding import check_report
from orthoagent.agent.loop import KNEE_SYSTEM_PROMPT, run_agent
from orthoagent.agent.report import KneeReport, parse_report
from orthoagent.data.oaizib import prepare
from orthoagent.evals.knee_eval import evaluate_knee_agent
from orthoagent.tools.knee_tools import KneeCaseStore, OracleKneeSegmenter, build_knee_registry
from tests.test_knee3d import make_fake_oaizib


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("oai-agent")
    prepare(make_fake_oaizib(tmp), tmp / "cache")
    return KneeCaseStore(str(tmp / "cache"))


def _reg(store):
    return build_knee_registry(store, OracleKneeSegmenter())


def test_tools_report_volumes_and_thickness(store):
    cid = store.case_ids("test")[0]
    reg = _reg(store)
    seg = reg.call("segment_knee", {"case_id": cid})
    assert seg.ok and seg.output["status"] == "OK"
    assert seg.output["volumes_ml"]["femur"] > 0 and seg.output["source"].startswith("oracle")
    th = reg.call("cartilage_thickness", {"case_id": cid, "structure": "medial_tibial_cartilage"})
    assert th.ok and th.output["status"] == "OK"
    assert th.output["mean_mm"] == pytest.approx(0.73, abs=0.05)  # fake plate = 2 voxels thick
    bad = reg.call("cartilage_thickness", {"case_id": cid, "structure": "meniscus"})
    assert not bad.ok and "invalid arguments" in bad.error  # schema enum, not a guess
    assert "unknown case" in reg.call("segment_knee", {"case_id": "oaizib_999"}).error


def test_rule_knee_agent_is_grounded(store):
    cid = store.case_ids("test")[0]
    run = run_agent(
        KneeRuleBackend(),
        _reg(store),
        f"Measure the cartilage in knee {cid}.",
        system_prompt=KNEE_SYSTEM_PROMPT,
        report_model=KneeReport,
    )
    assert run.grounded, run.violations
    assert isinstance(run.report, KneeReport)
    assert {f.structure for f in run.report.findings} == {
        "femoral_cartilage",
        "medial_tibial_cartilage",
        "lateral_tibial_cartilage",
    }
    tool_msgs = [m for m in run.messages if m["role"] == "tool"]
    assert all("call_id" in json.loads(m["content"]) for m in tool_msgs)


def test_gate_checks_every_numeric_knee_field(store):
    """The gate is generic: any number in a finding must come from the cited tool outputs."""
    cid = store.case_ids("test")[0]
    reg = _reg(store)
    turns = [
        AssistantTurn(
            tool_calls=[
                ToolCall(
                    id="t1",
                    name="cartilage_thickness",
                    arguments={"case_id": cid, "structure": "medial_tibial_cartilage"},
                )
            ]
        ),
        AssistantTurn(
            content=json.dumps(
                {
                    "case_id": cid,
                    "findings": [
                        {
                            "structure": "medial_tibial_cartilage",
                            "status": "OK",
                            "mean_thickness_mm": 2.9,  # invented
                            "evidence": ["t1"],
                        }
                    ],
                    "impression": "Medial tibial cartilage is 2.9 mm thick.",
                }
            )
        ),
    ]
    run = run_agent(
        ScriptedBackend(turns),
        reg,
        f"Knee {cid}.",
        system_prompt=KNEE_SYSTEM_PROMPT,
        report_model=KneeReport,
    )
    codes = {v.code for v in run.violations}
    assert {"UNGROUNDED_FIELD", "UNGROUNDED_NUMBER"} <= codes


def test_parse_report_respects_the_model():
    text = json.dumps({"case_id": "x", "findings": [], "impression": "ok"})
    assert isinstance(parse_report(text, KneeReport), KneeReport)
    rep = parse_report(text, KneeReport)
    assert check_report(rep, {}) == []


def test_knee_eval_with_oracle_is_exact(store):
    res = evaluate_knee_agent(KneeRuleBackend(), _reg(store), store, n=2, split="test")
    assert res["n"] == 2 and res["grounded_rate"] == 1.0
    for s in ("femoral_cartilage", "medial_tibial_cartilage", "lateral_tibial_cartilage"):
        assert res["thickness_mae_mm"][s] == pytest.approx(0.0, abs=0.006)  # 2-decimal rounding
        assert res["coverage"][s] == 1.0


@pytest.mark.torch
def test_our_3d_model_as_the_segmenter(store, tmp_path):
    pytest.importorskip("torch")
    from orthoagent.core.config import RunConfig
    from orthoagent.tools.predictors import ModelKneeSegmenter
    from orthoagent.train.trainer import Trainer

    cfg = RunConfig.model_validate(
        {
            "name": "t-knee-tool",
            "task": "segmentation3d",
            "data": {"name": "oaizib", "root": str(store.cache.root), "patch_size": [16, 32, 32],
                     "train_size": 4, "val_size": 1},
            "model": {"name": "unet3d", "base_channels": 4},
            "train": {"max_steps": 2, "batch_size": 2, "eval_every_steps": 2},
        }
    )  # fmt: skip
    run_dir = Trainer(cfg, output_root=tmp_path, echo=False).fit().run_dir
    seg = ModelKneeSegmenter(run_dir)
    reg = build_knee_registry(store, seg)
    cid = store.case_ids("test")[0]
    run = run_agent(
        KneeRuleBackend(),
        reg,
        f"Knee {cid}.",
        system_prompt=KNEE_SYSTEM_PROMPT,
        report_model=KneeReport,
    )
    # an untrained model may find no cartilage: the report must say so, never invent numbers
    assert run.grounded, run.violations
    out = reg.call("segment_knee", {"case_id": cid}).output
    assert out["source"].startswith("model:t-knee-tool")
