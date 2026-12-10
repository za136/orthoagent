"""T-025: the agent on real-layout FracAtlas cases, with oracles and with our trained models."""

from __future__ import annotations

import pytest

from orthoagent.agent.backends import RuleBackend
from orthoagent.agent.loop import run_agent
from orthoagent.data.fracatlas import prepare
from orthoagent.evals.agent_eval import evaluate_agent
from orthoagent.tools.xray_tools import (
    FracAtlasCaseStore,
    OracleFracturePredictor,
    UnavailableFragmentSegmenter,
    build_xray_registry,
)
from tests.test_fracatlas import make_fake_fracatlas


@pytest.fixture(scope="module")
def cache_root(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fa")
    prepare(make_fake_fracatlas(tmp), tmp / "cache", size=64)
    return tmp / "cache"


def test_case_store_ids_truth_and_box_mapping(cache_root):
    store = FracAtlasCaseStore(str(cache_root))
    ids = store.case_ids("test")
    assert ids and all(i.startswith("fracatlas-IMG") for i in ids)
    case = store.get("fracatlas-IMG0000000")
    assert case.image.shape == (64, 64) and case.truth.fracture_present
    # the cache box maps back onto the original COCO box (fake image 0 is 90x110)
    x0, y0, x1, y1 = case.to_original(list(case.truth.crack_box_xyxy))
    assert x0 == pytest.approx(90 * 0.3, abs=0.2) and y1 == pytest.approx(110 * 0.6, abs=0.2)
    with pytest.raises(KeyError):
        store.get("synth-test-0001")


def test_rule_agent_with_oracle_is_grounded_and_never_invents_angulation(cache_root):
    store = FracAtlasCaseStore(str(cache_root))
    reg = build_xray_registry(store, OracleFracturePredictor(), UnavailableFragmentSegmenter())
    run = run_agent(RuleBackend(), reg, "Assess case fracatlas-IMG0000000.")
    assert run.grounded, run.violations
    ang = [r for r in run.results.values() if r.tool == "measure_angulation"][0]
    assert ang.output["status"] == "UNAVAILABLE"
    assert run.report.findings[0].angulation_deg is None
    res = evaluate_agent(RuleBackend(), reg, store, split="test", n=None)
    assert res["grounded_rate"] == 1.0 and res["detection_accuracy"] == 1.0
    assert res["sensitivity"] == 1.0 and res["specificity"] == 1.0
    assert res["n"] == len(store.case_ids("test"))


def test_ensemble_fuses_by_mean_probability():
    from orthoagent.tools.predictors import EnsemblePredictor

    class Cls:
        name, threshold = "model:c@step1", 0.5

        def __init__(self, p):
            self.p = p

        def probability(self, case):
            return self.p

    class Det:
        name = "model:d@step1"

        def __init__(self, s):
            self.s = s

        def boxes(self, case, k=1):
            return [([1.0, 2.0, 3.0, 4.0], self.s)]

    out = EnsemblePredictor(Cls(0.9), Det(0.3)).predict(None)
    assert out["probability"] == pytest.approx(0.6) and out["fracture_present"]
    assert out["box_xyxy"] == [1.0, 2.0, 3.0, 4.0]
    out = EnsemblePredictor(Cls(0.9), Det(0.3), threshold=0.7).predict(None)
    assert not out["fracture_present"] and out["box_xyxy"] is None


@pytest.mark.torch
def test_our_models_as_tools(cache_root, tmp_path):
    pytest.importorskip("torch")
    from orthoagent.core.config import RunConfig
    from orthoagent.tools.predictors import (
        DetectorFracturePredictor,
        EnsemblePredictor,
        ModelFracturePredictor,
    )
    from orthoagent.train.trainer import Trainer

    def train(task, model):
        cfg = RunConfig.model_validate(
            {
                "name": f"t-tool-{task}",
                "task": task,
                "data": {"name": "fracatlas", "root": str(cache_root), "image_size": 64},
                "model": {"name": model},
                "train": {"max_steps": 2, "batch_size": 4, "eval_every_steps": 2},
            }
        )
        return Trainer(cfg, output_root=tmp_path, echo=False).fit().run_dir

    cls = ModelFracturePredictor(train("classification", "tiny_cnn"), threshold=0.0)
    det = DetectorFracturePredictor(train("detection", "centernet_resnet18"))
    store = FracAtlasCaseStore(str(cache_root))
    reg = build_xray_registry(store, EnsemblePredictor(cls, det), UnavailableFragmentSegmenter())
    run = run_agent(RuleBackend(), reg, "Assess case fracatlas-IMG0000001.")
    assert run.grounded, run.violations
    out = [r for r in run.results.values() if r.tool == "detect_fracture"][0].output
    assert out["fracture_present"] is True  # threshold 0 -> always positive
    assert out["source"].startswith("model:t-tool-classification") and "+model:" in out["source"]
    assert len(out["box_xyxy"]) == 4  # detector box, mapped to original pixels
    with pytest.raises(ValueError, match="not detection"):
        DetectorFracturePredictor(cls.name and tmp_path / cls.name.split(":")[1].split("@")[0])
