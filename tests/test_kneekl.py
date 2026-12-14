"""T-044 knee X-ray KL grading: adapter on a fake zip, cache, dataset, ordinal metrics, training."""

import io
import zipfile

import numpy as np
import pytest

from orthoagent.data.kneekl import KneeKLCache, prepare
from orthoagent.train.metrics_ordinal import ordinal_metrics, quadratic_weighted_kappa


def make_fake_kneekl(root, per_class=3):
    """Mimics the Chen 2018 zip: <split>/<KL>/<patient><L|R>.png (auto_test: _<n>), 224 px."""
    from PIL import Image

    rng = np.random.default_rng(0)
    path = root / "knee-kl.zip"
    pid = 9000000
    with zipfile.ZipFile(path, "w") as z:
        for split in ("train", "val", "test", "auto_test"):
            for kl in range(5):
                for _ in range(per_class):
                    pid += 1
                    # brightness encodes the grade so a tiny model can learn something
                    arr = rng.integers(0, 40, (224, 224), dtype=np.uint8) + np.uint8(40 * kl)
                    buf = io.BytesIO()
                    Image.fromarray(arr, "L").save(buf, format="PNG")
                    name = f"{pid}_1" if split == "auto_test" else f"{pid}L"
                    z.writestr(f"{split}/{kl}/{name}.png", buf.getvalue())
    return path


@pytest.fixture(scope="module")
def cache_root(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("kl")
    counts = prepare(make_fake_kneekl(tmp), tmp / "cache")
    assert counts == {"train": 15, "val": 15, "test": 15, "auto_test": 15}
    return tmp / "cache"


def test_cache_roundtrip(cache_root):
    c = KneeKLCache(cache_root)
    assert c.size == 224 and len(c.indices("train")) == 15
    n = c.indices("test")[0]
    it = c.items[n]
    assert it["id"].startswith("kneexr-test-") and it["kl"] in range(5)
    assert c.image(n).shape == (224, 224) and c.image(n).dtype == np.uint8
    assert c.position(it["id"]) == n


def test_qwk_known_values():
    y = np.array([0, 1, 2, 3, 4])
    assert quadratic_weighted_kappa(y, y, 5) == pytest.approx(1.0)
    assert quadratic_weighted_kappa(y, y[::-1], 5) == pytest.approx(-1.0)
    # off-by-one everywhere is much better than random but < 1
    assert 0.5 < quadratic_weighted_kappa(y, np.clip(y + 1, 0, 4), 5) < 1.0


def test_ordinal_metrics():
    y = np.array([0, 0, 1, 2, 3, 4])
    probs = np.eye(5)[y] * 0.9 + 0.02
    m = ordinal_metrics(probs, y)
    assert m["val_acc"] == 1.0 and m["val_qwk"] == pytest.approx(1.0)
    assert m["val_mae_grade"] == 0.0 and m["val_auroc_kl2"] == 1.0


@pytest.mark.torch
def test_dataset_and_training(cache_root, tmp_path):
    pytest.importorskip("torch")
    from orthoagent.core.config import RunConfig
    from orthoagent.data.datasets import build_classification_datasets
    from orthoagent.train.trainer import Trainer

    cfg = RunConfig.model_validate(
        {
            "name": "t-kl",
            "task": "classification",
            "data": {"name": "kneekl", "root": str(cache_root), "image_size": 64, "augment": True},
            "model": {"name": "tiny_cnn", "num_classes": 5},
            "train": {"max_steps": 3, "batch_size": 5, "eval_every_steps": 3},
        }
    )
    tr, va = build_classification_datasets(cfg.data, cfg.seed)
    b = tr[0]
    assert b["image"].shape == (1, 64, 64) and int(b["label"]) in range(5)
    tr.set_epoch(1)
    assert not np.allclose(tr[0]["image"].numpy(), b["image"].numpy())  # augmentation varies
    res = Trainer(cfg, output_root=tmp_path, echo=False).fit()
    m = res.last_eval
    assert {"val_qwk", "val_acc", "val_auroc_kl2", "val_mae_grade"} <= set(m)


@pytest.mark.torch
def test_eval_kl_run(cache_root, tmp_path):
    pytest.importorskip("torch")
    from orthoagent.core.config import RunConfig
    from orthoagent.train.evaluate import predict_kl_split, summarize_kl
    from orthoagent.train.trainer import Trainer

    cfg = RunConfig.model_validate(
        {
            "name": "t-kl-ev",
            "task": "classification",
            "data": {"name": "kneekl", "root": str(cache_root), "image_size": 64},
            "model": {"name": "tiny_cnn", "num_classes": 5},
            "train": {"max_steps": 2, "batch_size": 5, "eval_every_steps": 2},
        }
    )
    run_dir = Trainer(cfg, output_root=tmp_path, echo=False).fit().run_dir
    info, rows = predict_kl_split(run_dir, "test")
    assert len(rows) == 15 and len(rows[0]["probs"]) == 5
    s = summarize_kl(rows)
    assert {"qwk", "acc", "auroc_kl2", "confusion_true_x_pred"} <= set(s)
    assert sum(map(sum, s["confusion_true_x_pred"])) == 15
    # the kl_grade tool runs the same model with the same preprocessing as the eval
    from orthoagent.tools.knee_tools import KneeXrayStore
    from orthoagent.tools.predictors import ModelKLGrader

    grader, store = ModelKLGrader(run_dir), KneeXrayStore(str(cache_root))
    for r in rows[:3]:
        got = grader.probabilities(store.get(r["id"]))
        assert got == pytest.approx(r["probs"], abs=1e-4)
        assert len(r["logits"]) == 5  # T-049: calibration is fitted on these
    # T-049: a calibrated grader reports softmax(logits / T), keeps the raw probabilities and
    # the grade; the tool passes both through
    from orthoagent.tools.knee_tools import build_kl_registry

    cal = {"run_id": grader.run_id, "method": "temperature", "temperature": 2.0, "n": 3,
           "fitted_on": "val"}  # fmt: skip
    calibrated = ModelKLGrader(run_dir, calibration=cal)
    r = rows[0]
    out = calibrated.predict(store.get(r["id"]))
    z = np.array(r["logits"]) / 2.0
    want = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    assert out["probabilities"] == pytest.approx(want.tolist(), abs=1e-3)
    assert out["raw_probabilities"] == pytest.approx(r["probs"], abs=1e-4)
    res = build_kl_registry(store, calibrated).call("kl_grade", {"case_id": r["id"]}).output
    assert res["grade"] == r["pred"] and res["calibration"]["temperature"] == 2.0
    assert res["raw_probabilities"] == pytest.approx(r["probs"], abs=1e-4)
    plain = build_kl_registry(store, grader).call("kl_grade", {"case_id": r["id"]}).output
    assert "raw_probabilities" not in plain and "calibration" not in plain
    with pytest.raises(ValueError, match="calibrates"):
        ModelKLGrader(run_dir, calibration={**cal, "run_id": "other"})
    _, auto = predict_kl_split(run_dir, "auto_test")
    assert len(auto) == 15


def test_kl_grade_tool_and_agent(cache_root):
    from orthoagent.agent.backends import KneeRuleBackend, RouterRuleBackend
    from orthoagent.agent.loop import COMBINED_SYSTEM_PROMPT, KNEE_SYSTEM_PROMPT, run_agent
    from orthoagent.agent.report import FractureReport, KneeReport
    from orthoagent.tools.knee_tools import KneeXrayStore, OracleKLGrader, build_kl_registry

    store = KneeXrayStore(str(cache_root))
    cid = store.case_ids("test")[0]
    reg = build_kl_registry(store, OracleKLGrader())
    out = reg.call("kl_grade", {"case_id": cid}).output
    assert out["grade"] == store.get(cid).kl and out["source"].startswith("oracle")
    assert len(out["probabilities"]) == 5 and out["grade_name"] in {
        "none", "doubtful", "minimal", "moderate", "severe"
    }  # fmt: skip
    for backend, prompt, model in (
        (KneeRuleBackend(), KNEE_SYSTEM_PROMPT, KneeReport),
        (RouterRuleBackend(), COMBINED_SYSTEM_PROMPT, (FractureReport, KneeReport)),
    ):
        run = run_agent(backend, reg, f"KL grade for {cid}?", system_prompt=prompt,
                        report_model=model)  # fmt: skip
        assert run.grounded, run.violations
        f = run.report.findings[0]
        assert f.structure == "knee_xray" and f.kl_grade == out["grade"]


def test_sft_v2_knee_xray_examples_and_recombine(cache_root):
    import json

    from orthoagent.agent.loop import COMBINED_SYSTEM_PROMPT
    from orthoagent.agent.report import FractureReport, KneeReport
    from orthoagent.evals.sft import knee_examples, recombine
    from orthoagent.tools.knee_tools import KneeXrayStore, OracleKLGrader, build_kl_registry

    store = KneeXrayStore(str(cache_root))
    ids = store.case_ids("train")[:5]
    ex, rejected = knee_examples(
        "kneekl", ids, lambda: build_kl_registry(store, OracleKLGrader()),
        system_prompt=COMBINED_SYSTEM_PROMPT, report_model=(FractureReport, KneeReport),
        unknown_every=5,
    )  # fmt: skip
    assert not rejected and len(ex) == 6
    scen = [e["meta"]["scenario"] for e in ex]
    assert scen.count("unknown_case") == 1
    known = next(e for e in ex if e["meta"]["scenario"] != "unknown_case")
    final = json.loads(known["messages"][-1]["content"])
    assert final["findings"][0]["kl_grade"] == store.get(known["meta"]["case_id"]).kl
    assert "mean_thickness_mm" not in final["findings"][0]  # None fields dropped: compact
    # an X-ray example re-posed under the combined prompt keeps its trajectory
    xr = {"messages": [{"role": "system", "content": "old"}, {"role": "user", "content": "u"}],
          "tools": [{"type": "function", "function": {"name": "detect_fracture"}}],
          "meta": {"scenario": "standard"}}  # fmt: skip
    r = recombine(xr, "NEW", known["tools"] + xr["tools"])
    assert r["messages"][0]["content"] == "NEW" and xr["messages"][0]["content"] == "old"
    names = [t["function"]["name"] for t in r["tools"]]
    assert names.count("detect_fracture") == 1 and "kl_grade" in names
