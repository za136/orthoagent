"""Detection (CenterNet) and segmentation: targets, decoding, metrics and a CPU train/resume."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from orthoagent.models.dense import CenterNet, SegNet, decode_centernet  # noqa: E402
from orthoagent.train.tasks_dense import (  # noqa: E402
    average_precision,
    box_iou,
    centernet_targets,
    dice,
    focal_loss,
)
from tests.test_fracatlas import make_fake_fracatlas  # noqa: E402

pytestmark = pytest.mark.torch


def test_targets_then_decode_recover_the_boxes():
    """Perfect network outputs (= the targets as logits) decode back to the input boxes."""
    boxes = np.array([[40.0, 52.0, 90.0, 70.0], [10.0, 10.0, 30.0, 44.0]], dtype=np.float32)
    t = centernet_targets(boxes, 128)
    assert t["hm"].shape == (1, 32, 32) and t["hm"].max() == 1.0 and t["reg_mask"].sum() == 2
    fs = 32
    wh = np.zeros((2, fs, fs), np.float32)
    off = np.zeros((2, fs, fs), np.float32)
    for k in range(2):
        iy, ix = divmod(int(t["ind"][k]), fs)
        wh[:, iy, ix], off[:, iy, ix] = t["wh"][k], t["off"][k]
    hm = np.clip(t["hm"], 1e-6, 1 - 1e-6)
    out = {
        "hm": torch.from_numpy(np.log(hm / (1 - hm)))[None],
        "wh": torch.from_numpy(wh)[None],
        "off": torch.from_numpy(off)[None],
    }
    det = decode_centernet(out, k=2)[0].numpy()
    assert det.shape == (2, 5)
    ious = box_iou(det[:, :4], boxes)
    assert ious.max(axis=1).min() > 0.999


def test_focal_loss_prefers_correct_heatmaps():
    gt = torch.zeros(1, 1, 8, 8)
    gt[0, 0, 3, 3] = 1.0
    good = torch.full_like(gt, -6.0)
    good[0, 0, 3, 3] = 6.0
    bad = torch.full_like(gt, -6.0)
    bad[0, 0, 6, 6] = 6.0
    assert focal_loss(good, gt) < 0.05 < focal_loss(bad, gt)


def test_average_precision_hand_cases():
    gts = [np.array([[0, 0, 10, 10]], float), np.array([[0, 0, 10, 10]], float)]
    perfect = [np.array([[0, 0, 10, 10, 0.9]]), np.array([[0, 0, 10, 10, 0.8]])]
    assert average_precision(perfect, gts) == pytest.approx(1.0)
    # one hit, one miss ranked above it: precision 0.5 at recall 0.5, then 0.5 -> AP 0.25+...
    mixed = [np.array([[0, 0, 10, 10, 0.5]]), np.array([[50, 50, 60, 60, 0.9]])]
    assert average_precision(mixed, gts) == pytest.approx(0.25)
    dup = [np.array([[0, 0, 10, 10, 0.9], [0, 0, 10, 10, 0.8]]), np.zeros((0, 5))]
    assert average_precision(dup, gts) == pytest.approx(0.5)  # the duplicate is a FP


def test_dice():
    a = np.zeros((4, 4), bool)
    a[:2] = True
    b = np.zeros((4, 4), bool)
    b[1:3] = True
    assert dice(a, b) == pytest.approx(0.5) and dice(a, a) == 1.0


def test_dense_models_shapes():
    x = torch.rand(2, 1, 64, 64)
    out = CenterNet("resnet18").eval()(x)
    assert out["hm"].shape == (2, 1, 16, 16) and out["wh"].shape == (2, 2, 16, 16)
    assert SegNet("resnet18").eval()(x).shape == (2, 1, 64, 64)


@pytest.mark.parametrize(
    "task,model", [("detection", "centernet_resnet18"), ("segmentation", "unet_resnet18")]
)
def test_dense_tasks_train_eval_and_resume_exactly(tmp_path, task, model):
    from orthoagent.core.checkpoint import CheckpointManager
    from orthoagent.core.config import RunConfig
    from orthoagent.data.fracatlas import prepare
    from orthoagent.train.trainer import Trainer

    prepare(make_fake_fracatlas(tmp_path), tmp_path / "cache", size=64)
    cfg = RunConfig.model_validate(
        {
            "name": f"t-{task}",
            "task": task,
            "data": {
                "name": "fracatlas",
                "root": str(tmp_path / "cache"),
                "image_size": 64,
                "augment": True,
            },
            "model": {"name": model},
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
    key = "val_ap50" if task == "detection" else "val_dice_fractured"
    assert key in a.last_eval and np.isfinite(a.last_eval["val_loss"])
    wa = CheckpointManager.load(CheckpointManager(a.run_dir / "checkpoints").latest())["model"]
    wb = CheckpointManager.load(CheckpointManager(b.run_dir / "checkpoints").latest())["model"]
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k


def test_eval_model_per_image_rows_and_summary(tmp_path):
    from orthoagent.core.config import RunConfig
    from orthoagent.data.fracatlas import prepare
    from orthoagent.train.evaluate import predict_split, summarize, youden_threshold
    from orthoagent.train.trainer import Trainer

    prepare(make_fake_fracatlas(tmp_path), tmp_path / "cache", size=64)
    for task, model in [("classification", "tiny_cnn"), ("detection", "centernet_resnet18")]:
        cfg = RunConfig.model_validate(
            {
                "name": f"t-ev-{task}",
                "task": task,
                "data": {"name": "fracatlas", "root": str(tmp_path / "cache"), "image_size": 64},
                "model": {"name": model},
                "train": {"max_steps": 2, "batch_size": 4, "eval_every_steps": 2},
            }
        )
        res = Trainer(cfg, output_root=tmp_path / "runs", echo=False).fit()
        info, rows = predict_split(res.run_dir, "test")
        assert info["step"] == 2 and len(rows) == info["n"] > 0
        assert {"id", "label", "score", "region", "views", "hardware"} <= set(rows[0])
        s = np.array([r["score"] for r in rows])
        y = np.array([r["label"] for r in rows])
        summary = summarize(rows, task, youden_threshold(s, y))
        assert 0.0 <= summary["sensitivity"] <= 1.0 and "by_region" in summary
        if task == "detection":
            assert "ap50_fractured_only" in summary


def test_youden_threshold_separates_perfect_scores():
    from orthoagent.train.evaluate import youden_threshold

    assert youden_threshold(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 0.8


def test_eval_model_uses_the_gpu_when_there_is_one(monkeypatch):
    """2026-12-10: eval-model scored SKELEX's ViT-L on one CPU core of a T4 VM (val and test,
    ~25 min) because predict_split defaults to the CPU. --device auto picks CUDA if present."""
    from orthoagent.cli import _eval_device, build_parser

    args = build_parser().parse_args(["eval-model", "--run", "runs/x"])
    assert args.device == "auto"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _eval_device("auto") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _eval_device("auto") == "cuda" and _eval_device("cpu") == "cpu"
