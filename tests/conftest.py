from __future__ import annotations

from pathlib import Path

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
