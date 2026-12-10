"""T-026: fragment-axis line segmentation on GRAZPEDWRI-DX (D-023): data, metric, resume."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from orthoagent.data.fracture_axes import CHANNELS, FragmentAxis, line_masks  # noqa: E402
from tests.test_grazpedwri import fake_axis_cache  # noqa: E402

pytestmark = pytest.mark.torch


def test_axis_dataset_splits_by_fold_and_draws_aligned_masks(tmp_path):
    from orthoagent.data.datasets import AxisDataset
    from orthoagent.data.fracatlas import FracAtlasCache

    cache = FracAtlasCache(fake_axis_cache(tmp_path))
    val = AxisDataset(cache, fold=2, mode="val", image_size=64, seed=0, augment=False)
    train = AxisDataset(cache, fold=2, mode="train", image_size=64, seed=0, augment=True)
    assert len(val) + len(train) == len(cache.items)
    assert {cache.items[n]["axis_fold"] for n in val.rows} == {2}
    assert 2 not in {cache.items[n]["axis_fold"] for n in train.rows}
    x = val[0]
    assert x["image"].shape == (1, 64, 64) and x["mask"].shape == (len(CHANNELS), 64, 64)
    # no augmentation, same size: the target is exactly the cached axes drawn as lines
    item = cache.items[val.rows[0]]
    frags = [FragmentAxis(a["bone"], a["location"], a["p0"], a["p1"]) for a in item["axes"]]
    expected = line_masks(frags, 64, radius=val.radius)
    assert np.array_equal(x["mask"].numpy() > 0.5, expected)
    # the label angle is a similarity invariant: the same with augmentation
    w, h = item["orig_wh"]
    radius_angle = float(x["angles"][0])
    assert radius_angle == pytest.approx(math.degrees(math.atan2(0.2 * w, 0.4 * h)), abs=0.01)
    y = train[0]
    assert y["mask"][0].sum() > 0 and y["mask"][1].sum() > 0  # still drawn after the warp


def test_angle_errors_are_zero_for_perfect_masks_and_count_coverage():
    from orthoagent.train.tasks_axis import angle_errors

    frags = [
        FragmentAxis("radius", "proximal", (20.0, 60.0), (20.0, 30.0)),
        FragmentAxis("radius", "distal", (20.0, 30.0), (35.0, 5.0)),
        FragmentAxis("ulna", "proximal", (45.0, 60.0), (45.0, 30.0)),
    ]
    prob = line_masks(frags, 64, radius=2.0).astype(np.float32)
    gt = np.array([math.degrees(math.atan2(15, 25)), np.nan])
    err = angle_errors(prob, gt)
    assert err["radius"] == pytest.approx(0.0, abs=1.0)
    assert math.isnan(err["ulna"])  # no ulna label: not scored
    # the ulna has a label but the model drew no distal fragment: a miss (None), not a number
    gt2 = np.array([gt[0], 10.0])
    err2 = angle_errors(prob, gt2)
    assert err2["ulna"] is None


def test_axis_dataset_can_leave_named_but_unlabelled_bones_unsupervised(tmp_path):
    """A-x15: GRAZ's AO code names an ulna fracture on most labelled wrists whose ulna has no
    axes, so "no line" there is not known. unlabelled="unknown" gives those channels weight 0;
    the default keeps them as negatives (and adds no key: old runs are unchanged)."""
    import json

    from orthoagent.data.datasets import AxisDataset
    from orthoagent.data.fracatlas import FracAtlasCache
    from orthoagent.data.grazpedwri import ao_bones

    root = fake_axis_cache(tmp_path)
    cache = FracAtlasCache(root)
    kw = dict(fold=2, mode="train", image_size=64, seed=0, augment=False)
    ds = AxisDataset(cache, unlabelled="unknown", **kw)
    seen = set()
    for i, n in enumerate(ds.rows):
        item = cache.items[n]
        labelled = {a["bone"] for a in item["axes"]}
        named = ao_bones(item["ao"])
        want = [0.0 if b not in labelled and b in named else 1.0 for b, _ in CHANNELS]
        assert ds[i]["weight"].tolist() == want
        seen.add(tuple(want))
    assert (1.0, 1.0, 0.0, 0.0) in seen and (1.0, 1.0, 1.0, 1.0) in seen  # both cases occur
    assert "weight" not in AxisDataset(cache, **kw)[0]
    index = json.loads((root / "index.json").read_text())  # a cache from before the AO field
    for it in index["items"]:
        it.pop("ao", None)
    (root / "index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="AO"):
        AxisDataset(FracAtlasCache(root), unlabelled="unknown", **kw)


def test_axis_loss_ignores_channels_of_weight_zero():
    from orthoagent.train.tasks_axis import AxisTask

    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, len(CHANNELS), 8, 8, generator=g)
    mask = (torch.rand(2, len(CHANNELS), 8, 8, generator=g) > 0.8).float()
    ones = torch.ones(2, len(CHANNELS))
    assert torch.allclose(AxisTask._loss(logits, mask, ones), AxisTask._loss(logits, mask))
    w = ones.clone()
    w[0, 2:] = 0  # image 0's ulna channels: unknown
    moved = logits.clone()
    moved[0, 2:] += 5.0
    assert torch.allclose(AxisTask._loss(moved, mask, w), AxisTask._loss(logits, mask, w))
    assert not torch.allclose(AxisTask._loss(moved, mask), AxisTask._loss(logits, mask))


@pytest.mark.parametrize("fold", [1])
def test_axis_task_trains_evaluates_and_resumes_exactly(tmp_path, fold):
    from orthoagent.core.checkpoint import CheckpointManager
    from orthoagent.core.config import RunConfig
    from orthoagent.train.trainer import Trainer

    root = fake_axis_cache(tmp_path)
    cfg = RunConfig.model_validate(
        {
            "name": "t-axis",
            "task": "axis",
            "data": {
                "name": "grazpedwri",
                "root": str(root),
                "image_size": 64,
                "augment": True,
                "fold": fold,
            },
            "model": {"name": "unet_resnet18"},
            "train": {
                "max_steps": 4,
                "batch_size": 4,
                "eval_every_steps": 4,
                "ckpt_every_steps": 2,
                "log_every_steps": 2,
            },
        }
    )
    a = Trainer(cfg, output_root=tmp_path / "a", echo=False).fit()
    Trainer(cfg, output_root=tmp_path / "b", stop_after_steps=2, echo=False).fit()
    b = Trainer(cfg, output_root=tmp_path / "b", echo=False).fit()
    assert b.resumed_from == 2 and b.finished
    for key in ("val_loss", "val_angle_mae", "val_coverage", "val_dice"):
        assert key in a.last_eval
    assert np.isfinite(a.last_eval["val_loss"])
    wa = CheckpointManager.load(CheckpointManager(a.run_dir / "checkpoints").latest())["model"]
    wb = CheckpointManager.load(CheckpointManager(b.run_dir / "checkpoints").latest())["model"]
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k
    # the trained run as the agent's per-bone segmenter, scored like the eval-axis command
    from orthoagent.evals.axis_eval import evaluate_axes
    from orthoagent.tools.predictors import ModelAxisSegmenter
    from orthoagent.tools.xray_tools import GrazCaseStore

    store = GrazCaseStore(str(root))
    seg = ModelAxisSegmenter(a.run_dir, rel=0.5)
    out = seg.bones(store.get(store.axis_case_ids(fold)[0]))
    assert set(out) == {"radius", "ulna"}
    assert {d["status"] for d in out.values()} <= {"OK", "NO_FRAGMENTS"}
    res = evaluate_axes(seg.bones, store, store.axis_case_ids(fold))
    assert (
        len(res["rows"]) == len(store.axis_case_ids(fold)) and 0 <= res["summary"]["coverage"] <= 1
    )
    # eval-axis over several runs (folds 1-4 in T-026): per run, plus the pooled images
    import json

    from orthoagent.cli import main

    summary = tmp_path / "pooled.json"
    argv = ["eval-axis", "--run", str(a.run_dir), str(b.run_dir), "--data-root", str(root),
            "--summary", str(summary)]  # fmt: skip
    assert main(argv) == 0
    out = json.loads(summary.read_text())
    n = len(store.axis_case_ids(fold))
    assert [r["fold"] for r in out["runs"]] == [fold, fold] and out["pooled"]["n_cases"] == 2 * n
    (pooled,) = out["pooled"]["variants"].values()
    assert "coverage_ulna" in pooled


def test_axis_task_needs_a_fold():
    from orthoagent.core.config import RunConfig
    from orthoagent.train.tasks import build_task

    cfg = RunConfig.model_validate(
        {"name": "t", "task": "axis", "data": {"name": "grazpedwri"},
         "model": {"name": "unet_resnet18"}}
    )  # fmt: skip
    with pytest.raises(ValueError, match="fold"):
        build_task(cfg).build_datasets()
