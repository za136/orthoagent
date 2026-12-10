"""Calibrated fracture probabilities (T-049, IDEAS A-x9): one temperature, fitted on val."""

from __future__ import annotations

import json

import numpy as np
import pytest

from orthoagent.evals.calibration import calibration_metrics, fit_temperature, temperature_scale


def _overconfident(n=6000, t=3.0, seed=0):
    """Labels drawn from true log-odds d; the 'model' reports t * d (overconfident if t > 1)."""
    rng = np.random.default_rng(seed)
    d = rng.normal(-1.5, 2.0, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-d))).astype(int)
    return 1 / (1 + np.exp(-t * d)), y


def test_fit_temperature_recovers_how_overconfident_a_model_is():
    p, y = _overconfident(t=3.0)
    assert fit_temperature(p, y) == pytest.approx(3.0, rel=0.1)
    p, y = _overconfident(t=1.0, seed=1)
    assert fit_temperature(p, y) == pytest.approx(1.0, rel=0.1)


def test_temperature_keeps_the_ranking_and_the_half_point():
    p = np.array([1e-9, 0.01, 0.3, 0.5, 0.9, 1 - 1e-9])
    q = temperature_scale(p, 3.0)
    assert np.all(np.diff(q) > 0) and q[3] == pytest.approx(0.5)
    assert q[0] > p[0] and q[-1] < p[-1]  # pulled toward 0.5
    assert temperature_scale(1.0, 3.0) < 1.0  # a float32-saturated score stays finite


def test_calibration_metrics_see_the_overconfidence_and_its_fix():
    p, y = _overconfident(t=3.0)
    raw = calibration_metrics(p, y)
    cal = calibration_metrics(temperature_scale(p, fit_temperature(p, y)), y)
    assert raw["ece"] > 0.05 and cal["ece"] < raw["ece"] / 2 and cal["nll"] < raw["nll"]
    assert {"ece", "nll", "brier", "mean_p", "rate", "n", "confident_negatives"} <= set(raw)


def test_cli_calibrate_classifier_fits_on_val_and_reports_test(tmp_path):
    from orthoagent.cli import main

    paths = {}
    for split, seed in (("val", 2), ("test", 3)):
        p, y = _overconfident(n=800, seed=seed)
        paths[split] = tmp_path / f"{split}.jsonl"
        paths[split].write_text("".join(
            json.dumps({"id": f"{split}{i}", "label": int(b), "score": float(a)}) + "\n"
            for i, (a, b) in enumerate(zip(p, y, strict=True))))  # fmt: skip
    out, summary = tmp_path / "cal.json", tmp_path / "s.json"
    argv = ["calibrate-classifier", "--val", str(paths["val"]), "--test", str(paths["test"]),
            "--run-id", "fa-cls-x", "--out", str(out), "--summary", str(summary)]  # fmt: skip
    assert main(argv) == 0
    cal = json.loads(out.read_text())
    assert cal["run_id"] == "fa-cls-x" and cal["method"] == "temperature" and cal["n"] == 800
    assert cal["temperature"] == pytest.approx(3.0, rel=0.25)
    s = json.loads(summary.read_text())
    assert s["test"]["calibrated"]["ece"] < s["test"]["raw"]["ece"]


@pytest.mark.torch
def test_model_predictor_reports_calibrated_and_raw_probability_same_decision(tmp_path):
    pytest.importorskip("torch")
    from orthoagent.core.config import RunConfig
    from orthoagent.tools.predictors import ModelFracturePredictor
    from orthoagent.tools.xray_tools import SyntheticCaseStore
    from orthoagent.train.trainer import Trainer

    cfg = RunConfig.model_validate(
        {"name": "t-cal", "task": "classification", "data": {"image_size": 64},
         "model": {"name": "tiny_cnn"},
         "train": {"max_steps": 3, "batch_size": 8, "eval_every_steps": 3}}
    )  # fmt: skip
    run = Trainer(cfg, output_root=tmp_path, echo=False).fit().run_dir
    case = SyntheticCaseStore(size=64, seed=0).get("synth-test-0001")
    plain = ModelFracturePredictor(run, threshold=0.3)
    cal = {"run_id": plain.run_id, "method": "temperature", "temperature": 2.5,
           "fitted_on": "val", "n": 10}  # fmt: skip
    calibrated = ModelFracturePredictor(run, threshold=0.3, calibration=cal)
    a, b = plain.predict(case), calibrated.predict(case)
    assert "raw_probability" not in a and b["raw_probability"] == a["probability"]
    assert b["fracture_present"] == a["fracture_present"]  # decided on the raw score
    assert b["probability"] == pytest.approx(temperature_scale(a["probability"], 2.5), abs=1e-6)
    assert b["calibration"]["temperature"] == 2.5 and b["calibration"]["fitted_on"] == "val"
    assert calibrated.probability(case) == a["probability"]  # the ensemble still fuses raw
    # the tool passes both through; an uncalibrated predictor's output is unchanged
    from orthoagent.tools.xray_tools import UnavailableFragmentSegmenter, build_xray_registry

    store = SyntheticCaseStore(size=64, seed=0)
    for pred, keys in ((plain, set()), (calibrated, {"raw_probability", "calibration"})):
        out = (
            build_xray_registry(store, pred, UnavailableFragmentSegmenter())
            .call("detect_fracture", {"case_id": "synth-test-0001"})
            .output
        )
        assert (
            set(out) == {"case_id", "fracture_present", "probability", "box_xyxy", "source"} | keys
        )
    with pytest.raises(ValueError, match="calibrates"):
        ModelFracturePredictor(run, calibration={**cal, "run_id": "other-run"})


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def test_multiclass_temperature_recovers_overconfidence_from_logits():
    from orthoagent.evals.calibration import fit_temperature_logits, multiclass_metrics

    rng = np.random.default_rng(4)
    z = rng.normal(0, 1.5, (4000, 5))  # true logits
    y = np.array([rng.choice(5, p=p) for p in _softmax(z)])
    t = fit_temperature_logits(3 * z, y)  # the model reports 3x the true logits
    assert t == pytest.approx(3.0, rel=0.1)
    raw, cal = multiclass_metrics(_softmax(3 * z), y), multiclass_metrics(_softmax(3 * z / t), y)
    assert cal["ece"] < raw["ece"] / 2 and cal["nll"] < raw["nll"]
    assert raw["accuracy"] == cal["accuracy"]  # the argmax does not move
    assert {"n", "nll", "ece", "brier", "mean_confidence", "accuracy"} <= set(raw)


def test_cli_calibrate_classifier_fits_kl_rows_on_their_logits(tmp_path):
    from orthoagent.cli import main

    rng = np.random.default_rng(5)
    paths = {}
    for split in ("val", "test"):
        z = rng.normal(0, 1.5, (600, 5))
        y = [int(rng.choice(5, p=p)) for p in _softmax(z)]
        paths[split] = tmp_path / f"{split}.jsonl"
        paths[split].write_text("".join(
            json.dumps({"id": f"{split}{i}", "label": y[i], "logits": (2.5 * z[i]).tolist(),
                        "probs": _softmax(2.5 * z[i : i + 1])[0].round(4).tolist()}) + "\n"
            for i in range(len(y))))  # fmt: skip
    out, summary = tmp_path / "kl.json", tmp_path / "s.json"
    argv = ["calibrate-classifier", "--val", str(paths["val"]), "--test", str(paths["test"]),
            "--run-id", "knee-kl-x", "--out", str(out), "--summary", str(summary)]  # fmt: skip
    assert main(argv) == 0
    assert json.loads(out.read_text())["temperature"] == pytest.approx(2.5, rel=0.2)
    s = json.loads(summary.read_text())
    assert s["test"]["calibrated"]["ece"] < s["test"]["raw"]["ece"]


# ---------------------------------------------------------------- D-016 ensemble (T-049)
def test_platt_recovers_slope_and_intercept():
    from orthoagent.evals.calibration import fit_platt, platt_scale

    rng = np.random.default_rng(6)
    z = rng.normal(-2, 2, 20000)
    y = rng.random(20000) < 1 / (1 + np.exp(-(0.6 * z + 1.0)))
    a, b = fit_platt(1 / (1 + np.exp(-z)), y)
    assert a == pytest.approx(0.6, abs=0.05) and b == pytest.approx(1.0, abs=0.1)
    assert platt_scale([0.5], a, b)[0] == pytest.approx(1 / (1 + np.exp(-b)))


def test_youden_matches_the_training_helper():
    pytest.importorskip("torch")
    from orthoagent.evals.calibration import youden_threshold
    from orthoagent.train.evaluate import youden_threshold as train_youden

    rng = np.random.default_rng(8)
    y = rng.random(500) < 0.2
    s = np.where(y, rng.beta(2, 3, 500), rng.beta(1, 20, 500))
    assert youden_threshold(s, y) == train_youden(s, y)


class _Member:
    def __init__(self, p, run_id, threshold=0.5):
        self.p, self.run_id, self.threshold, self.name = p, run_id, threshold, run_id

    def probability(self, case):
        return self.p

    def boxes(self, case, k=1):
        return [([1.0, 2.0, 3.0, 4.0], self.p)]


def test_ensemble_reports_platt_probability_and_decides_on_the_raw_fused_score():
    from orthoagent.evals.calibration import platt_scale
    from orthoagent.tools.predictors import EnsemblePredictor

    cal = {"run_id": "cls+det", "method": "platt", "a": 1.2, "b": 1.5, "threshold": 0.084,
           "fitted_on": "val", "n": 465}  # fmt: skip
    ens = EnsemblePredictor(_Member(0.02, "cls"), _Member(0.18, "det"), calibration=cal)
    assert ens.run_id == "cls+det"
    out = ens.predict(None)
    assert out["raw_probability"] == pytest.approx(0.10)
    assert out["probability"] == pytest.approx(platt_scale([0.10], 1.2, 1.5)[0])
    assert out["fracture_present"] is True  # 0.10 >= the file's operating point 0.084
    assert out["calibration"]["method"] == "platt" and out["calibration"]["threshold"] == 0.084
    # an explicit threshold wins over the file's
    strict = EnsemblePredictor(
        _Member(0.02, "cls"), _Member(0.18, "det"), threshold=0.5, calibration=cal
    )
    assert strict.predict(None)["fracture_present"] is False
    # without a calibration the output is D-016's, unchanged
    plain = EnsemblePredictor(_Member(0.02, "cls", threshold=0.084), _Member(0.18, "det"))
    assert plain.predict(None) == {
        "fracture_present": True,
        "probability": pytest.approx(0.10),
        "box_xyxy": [1.0, 2.0, 3.0, 4.0],
    }
    with pytest.raises(ValueError, match="calibrates"):
        EnsemblePredictor(_Member(0.02, "cls"), _Member(0.18, "x"), calibration=cal)


def test_cli_calibrate_ensemble_fits_platt_and_the_val_operating_point(tmp_path):
    from orthoagent.cli import main

    rng = np.random.default_rng(7)
    paths = {}
    for split in ("val", "test"):
        n = 800
        y = rng.random(n) < 0.2
        scores = {
            "cls": np.where(y, rng.beta(2, 3, n), rng.beta(1, 30, n)),
            "det": np.where(y, rng.beta(3, 3, n), rng.beta(1, 15, n)),
        }
        for name, s in scores.items():
            paths[name, split] = tmp_path / f"{name}-{split}.jsonl"
            paths[name, split].write_text("".join(
                json.dumps({"id": f"{split}{i}", "label": int(y[i]), "score": float(s[i])}) + "\n"
                for i in range(n)))  # fmt: skip
    out, summary = tmp_path / "ens.json", tmp_path / "s.json"
    argv = ["calibrate-ensemble", "--cls-val", str(paths["cls", "val"]),
            "--det-val", str(paths["det", "val"]), "--cls-test", str(paths["cls", "test"]),
            "--det-test", str(paths["det", "test"]), "--run-id", "c+d", "--out", str(out),
            "--summary", str(summary)]  # fmt: skip
    assert main(argv) == 0
    cal = json.loads(out.read_text())
    assert cal["method"] == "platt" and cal["run_id"] == "c+d" and 0 < cal["threshold"] < 0.5
    assert cal["fitted_on"] == "val" and cal["n"] == 800
    s = json.loads(summary.read_text())
    assert s["test"]["calibrated"]["ece"] < s["test"]["raw"]["ece"]
    assert {"sensitivity", "specificity"} <= set(s["test"]["operating_point"])
