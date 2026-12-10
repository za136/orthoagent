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
