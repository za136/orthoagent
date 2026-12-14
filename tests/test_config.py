import pytest
from pydantic import ValidationError

from orthoagent.core.config import RunConfig, config_hash, git_sha, load_config, run_id
from tests.conftest import ROOT


def test_all_shipped_configs_load():
    for path in (ROOT / "configs").rglob("*.yaml"):
        load_config(path)


def test_hash_ignores_output_location_but_not_experiment():
    base = RunConfig(name="x")
    moved = base.model_copy(update={"output_root": "/elsewhere"})
    changed = RunConfig.model_validate({"name": "x", "train": {"lr": 0.1}})
    assert config_hash(base) == config_hash(moved)
    assert config_hash(base) != config_hash(changed)
    assert run_id(base) == f"x-{config_hash(base)}"


def test_typo_in_config_is_an_error():
    with pytest.raises(ValidationError):
        RunConfig.model_validate({"name": "x", "train": {"lrr": 0.1}})


def test_git_sha_env_override(monkeypatch):
    monkeypatch.setenv("ORTHOAGENT_GIT_SHA", "abc1234")
    assert git_sha() == "abc1234"


def test_new_perf_fields_keep_existing_run_ids():
    """Adding a train field must not orphan runs that already exist (D-012): fields in
    _HASH_IF_SET only enter the hash when they differ from their default."""
    assert run_id(load_config(ROOT / "configs/fracture/cls_synth_gpu.yaml")) == (
        "cls-synth-gpu-0744136a"
    )
    assert run_id(load_config(ROOT / "configs/fracture/cls_smoke.yaml")) == "cls-smoke-12785fcc"
    # A-x15's data.axis_unlabelled came after the T-026 runs
    f1 = load_config(ROOT / "configs/fracture/graz_axis_unet_r18_f1.yaml")
    assert run_id(f1) == "graz-axis-unet-r18-f1-b90edfe1"
    base = RunConfig(name="x")
    for field in ("channels_last", "compile"):
        on = RunConfig.model_validate({"name": "x", "train": {field: True}})
        assert config_hash(on) != config_hash(base), field
