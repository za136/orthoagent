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
