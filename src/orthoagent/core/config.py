"""Typed, validated run configuration loaded from YAML.

One YAML file fully describes an experiment. The config hash (everything except *where* outputs
go) names the run, so the same config always resumes the same run on any machine (laptop,
Kaggle, Colab). Code version is NOT part of the run id: a bug fix must be able to resume a run.
The git SHA of every training segment is recorded in the run's meta.json instead (D-006).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    # extra="forbid": a typo in YAML is an error, not a silently ignored key.
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Strict):
    name: Literal["synthetic", "fracatlas", "grazpedwri", "oaizib", "kneekl"] = "synthetic"
    root: str | None = None  # dataset folder for real datasets (unused by synthetic)
    image_size: int = Field(64, ge=16, le=2048)
    train_size: int = Field(256, ge=1)  # synthetic: images; oaizib: patches per epoch
    val_size: int = Field(64, ge=1)  # synthetic: images; oaizib: val volumes scored in training
    fracture_rate: float = Field(0.5, ge=0.0, le=1.0)  # synthetic only
    # Real datasets: "<hf-user>/<dataset-repo>/<subfolder>" to download the prepared cache into
    # `root` when it is missing (Colab/Kaggle). None = the cache must already exist.
    hub_dataset: str | None = None
    augment: bool = False  # random flips/affine/intensity on the train split (data/augment.py)
    eval_split: Literal["val", "test"] = "val"  # test only for final numbers (module A doc)
    patch_size: tuple[int, int, int] | None = None  # 3D patches (oaizib), voxels per axis
    fg_prob: float = Field(0.67, ge=0.0, le=1.0)  # oaizib: share of cartilage-centred patches
    # task axis (T-026): the held-out cross-validation fold of the D-023 labels (0-4)
    fold: int | None = Field(None, ge=0, le=4)
    # task axis (A-x15): a bone without axes is a negative, or unknown when GRAZ's AO code
    # names it fractured (its channels are left out of the loss)
    axis_unlabelled: Literal["negative", "unknown"] = "negative"


class ModelConfig(_Strict):
    name: Literal[
        "tiny_cnn",
        "resnet18",
        "resnet50",
        "convnext_tiny",
        "efficientnet_b0",
        "skelex",  # T-022 research-only baseline (D-024): ViT-L/16 MAE, needs --extra skelex
        "centernet_resnet18",  # detection (T-023): models/dense.py
        "centernet_resnet34",
        "unet_resnet18",  # segmentation (T-024): models/dense.py
        "unet_resnet34",
        "unet3d",  # knee MRI segmentation (T-041): models/unet3d.py
    ] = "tiny_cnn"
    pretrained: bool = False  # ImageNet weights (torchvision); needs internet on first use
    num_classes: int = Field(2, ge=2)
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    base_channels: int = Field(16, ge=4)  # unet3d width at full resolution
    checkpointing: bool = False  # unet3d gradient checkpointing (T-042)
    # T-022: start from another run's last checkpoint (run id, pulled from the Hub if needed, or
    # a .pt path). Layers with another shape (e.g. the head) keep their fresh init.
    init_from: str | None = None


class TrainConfig(_Strict):
    max_steps: int = Field(40, ge=1)  # optimizer steps, not micro-batches
    batch_size: int = Field(16, ge=1)  # per device, per micro-batch
    grad_accum_steps: int = Field(1, ge=1)  # effective batch = batch_size * accum * world_size
    lr: float = Field(1e-3, gt=0)
    weight_decay: float = Field(1e-4, ge=0)
    warmup_steps: int = Field(0, ge=0)
    max_grad_norm: float = Field(1.0, gt=0)  # gradient clipping (after AMP unscale)
    precision: Literal["fp32", "fp16", "bf16"] = "fp32"  # fp16: T4/P100; bf16: L4/A100
    eval_every_steps: int = Field(20, ge=1)
    ckpt_every_steps: int = Field(10, ge=1)
    ckpt_every_minutes: float = Field(10.0, gt=0)  # wall-clock safety net for preemption
    keep_last: int = Field(2, ge=1)
    num_workers: int = Field(0, ge=0)
    channels_last: bool = False  # NHWC memory layout: faster convs on tensor cores (T-013)
    compile: bool = False  # torch.compile the training forward/backward (T-013)
    deterministic: bool = True
    log_every_steps: int = Field(5, ge=1)


class HubConfig(_Strict):
    # Hugging Face model repo used as the shared checkpoint store between Kaggle, Colab and
    # laptops, e.g. "Zainul123/orthoagent-runs". None = local only.
    repo_id: str | None = None
    private: bool = True


class RunConfig(_Strict):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{0,63}$")
    task: Literal["classification", "detection", "segmentation", "segmentation3d", "axis"] = (
        "classification"
    )
    seed: int = 0
    output_root: str = "runs"
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    hub: HubConfig = Field(default_factory=HubConfig)


# Fields that say where outputs/inputs live, not what the experiment is.
_NOT_HASHED = {"output_root", "hub"}
_NOT_HASHED_NESTED = {"data": {"hub_dataset"}}
# Fields added after runs existed: hashed only when not at their default, so older configs keep
# their run id (D-012). Every new field with a default goes here.
_HASH_IF_SET = {
    "train": {"channels_last": False, "compile": False},
    "data": {
        "augment": False,
        "eval_split": "val",
        "patch_size": None,
        "fg_prob": 0.67,
        "fold": None,
        "axis_unlabelled": "negative",
    },
    "model": {"base_channels": 16, "checkpointing": False, "init_from": None},
}


def load_config(path: str | Path, **overrides: object) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    raw.update({k: v for k, v in overrides.items() if v is not None})
    return RunConfig.model_validate(raw)


def config_hash(cfg: RunConfig) -> str:
    payload = cfg.model_dump(mode="json", exclude=_NOT_HASHED)
    for section, keys in _NOT_HASHED_NESTED.items():
        for key in keys:
            payload[section].pop(key, None)
    for section, defaults in _HASH_IF_SET.items():
        for key, default in defaults.items():
            if payload[section].get(key) == default:
                del payload[section][key]
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()[:8]


def run_id(cfg: RunConfig) -> str:
    return f"{cfg.name}-{config_hash(cfg)}"


def git_sha(repo_dir: str | Path | None = None) -> str:
    """Short SHA of the code that is running, '+dirty' if uncommitted changes, 'nogit' if none.

    ORTHOAGENT_GIT_SHA overrides (for environments that copy code without .git).
    """
    if env := os.environ.get("ORTHOAGENT_GIT_SHA"):
        return env
    cwd = Path(repo_dir) if repo_dir else Path(__file__).resolve().parent
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "nogit"
    return f"{sha}+dirty" if dirty else sha
