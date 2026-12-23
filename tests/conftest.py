from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def smoke_cfg():
    from orthoagent.core.config import load_config

    return load_config(ROOT / "configs/fracture/cls_smoke.yaml")


def tiny_cfg(**train_overrides):
    """A config small enough for many training runs per test session."""
    from orthoagent.core.config import RunConfig

    train = dict(
        max_steps=12,
        batch_size=8,
        grad_accum_steps=2,
        lr=0.003,
        warmup_steps=2,
        eval_every_steps=6,
        ckpt_every_steps=4,
        log_every_steps=2,
    )
    train.update(train_overrides)
    return RunConfig.model_validate(
        {
            "name": "t-tiny",
            "data": {"image_size": 32, "train_size": 48, "val_size": 16},
            "model": {"name": "tiny_cnn", "dropout": 0.2},
            "train": train,
        }
    )


@pytest.fixture(scope="session")
def tiny_runs(tmp_path_factory):
    """A classifier and a detector trained for two steps on a fake 64-px FracAtlas cache
    (T-060, T-062): real model code, tiny and fast."""
    pytest.importorskip("torch")
    from orthoagent.core.config import RunConfig
    from orthoagent.data.fracatlas import prepare
    from orthoagent.train.trainer import Trainer
    from tests.test_fracatlas import make_fake_fracatlas

    tmp = tmp_path_factory.mktemp("t060")
    prepare(make_fake_fracatlas(tmp), tmp / "cache", size=64)

    def train(task, model):
        cfg = RunConfig.model_validate(
            {
                "name": f"t060-{task}",
                "task": task,
                "data": {"name": "fracatlas", "root": str(tmp / "cache"), "image_size": 64},
                "model": {"name": model},
                "train": {"max_steps": 2, "batch_size": 4, "eval_every_steps": 2},
            }
        )
        return Trainer(cfg, output_root=tmp / "runs", echo=False).fit().run_dir

    return SimpleNamespace(
        cls=train("classification", "tiny_cnn"),
        det=train("detection", "centernet_resnet18"),
        cls_r18=train("classification", "resnet18"),  # T-067: the served classifier's shape
        cache=tmp / "cache",
    )


@pytest.fixture(scope="session")
def tiny_axis_run(tmp_path_factory):
    """An axis U-Net (T-026) trained for two steps on a fake 64-px GRAZ cache (T-067)."""
    pytest.importorskip("torch")
    from orthoagent.core.config import RunConfig
    from orthoagent.train.trainer import Trainer
    from tests.test_grazpedwri import fake_axis_cache

    tmp = tmp_path_factory.mktemp("t067-axis")
    root = fake_axis_cache(tmp)
    cfg = RunConfig.model_validate(
        {
            "name": "t067-axis",
            "task": "axis",
            "data": {"name": "grazpedwri", "root": str(root), "image_size": 64, "fold": 1},
            "model": {"name": "unet_resnet18"},
            "train": {"max_steps": 2, "batch_size": 4, "eval_every_steps": 2},
        }
    )
    run = Trainer(cfg, output_root=tmp / "runs", echo=False).fit().run_dir
    return SimpleNamespace(run=run, cache=root, fold=1)
