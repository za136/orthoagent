"""Trainer, checkpoint and resume tests. These guard the cloud seam: if they pass on CPU, a
Kaggle/Colab disconnect costs at most the steps since the last checkpoint."""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from orthoagent.core.checkpoint import CheckpointManager
from orthoagent.core.config import config_hash
from orthoagent.core.metrics import read_metrics
from orthoagent.core.rng import capture_rng, restore_rng
from orthoagent.core.store import read_meta
from orthoagent.train.sampler import ResumableSampler
from orthoagent.train.tasks import binary_auroc
from orthoagent.train.trainer import Trainer
from tests.conftest import ROOT, tiny_cfg

pytestmark = pytest.mark.torch


def _weights(run_dir):
    state = CheckpointManager.load(CheckpointManager(run_dir / "checkpoints").latest())
    return state["model"], state["step"]


def test_resume_is_bit_exact(tmp_path):
    cfg = tiny_cfg()
    straight = Trainer(cfg, output_root=tmp_path / "a", echo=False).fit()
    first = Trainer(cfg, output_root=tmp_path / "b", stop_after_steps=5, echo=False).fit()
    assert first.stop_reason == "stop_after" and first.step == 5
    second = Trainer(cfg, output_root=tmp_path / "b", echo=False).fit()
    assert second.resumed_from == 5 and second.finished
    wa, sa = _weights(straight.run_dir)
    wb, sb = _weights(second.run_dir)
    assert sa == sb == cfg.train.max_steps
    for k in wa:
        assert torch.equal(wa[k], wb[k]), f"{k} differs after resume"
    meta = read_meta(second.run_dir)
    assert [s["start_step"] for s in meta["segments"]] == [0, 5]


def test_resume_never_refuses_existing_run(tmp_path):
    cfg = tiny_cfg()
    Trainer(cfg, output_root=tmp_path, stop_after_steps=4, echo=False).fit()
    with pytest.raises(RuntimeError, match="already has checkpoints"):
        Trainer(cfg, output_root=tmp_path, resume="never", echo=False).fit()


def test_checkpoint_pruning_and_pointer(tmp_path):
    m = CheckpointManager(tmp_path, keep_last=2)
    for step in (1, 2, 3):
        m.save({"step": step}, step)
    assert m.list_steps() == [2, 3]
    assert m.latest().name == "step_00000003.pt"
    (tmp_path / "latest.json").unlink()
    assert m.latest().name == "step_00000003.pt"  # fallback to highest step on disk


def test_preemption_signal_saves_and_stops(tmp_path):
    cfg = tiny_cfg(max_steps=1000, ckpt_every_steps=1000)
    tr = Trainer(cfg, output_root=tmp_path, echo=False)
    tr._preempted = True  # what SIGTERM's handler sets
    res = tr.fit()
    assert res.stop_reason == "preempted" and res.step == 1
    assert CheckpointManager(res.run_dir / "checkpoints").list_steps() == [1]


def test_metrics_written_and_loss_falls(tmp_path):
    cfg = tiny_cfg(max_steps=30, eval_every_steps=30)
    res = Trainer(cfg, output_root=tmp_path, echo=False).fit()
    rows = read_metrics(res.run_dir / "metrics.jsonl")
    losses = [r["loss"] for r in rows if "loss" in r]
    assert losses[-1] < losses[0]
    assert {"val_loss", "val_acc", "val_auroc"} <= set(res.last_eval)


def test_rng_roundtrip():
    s = capture_rng()
    a = (np.random.rand(), torch.rand(1).item())
    restore_rng(s)
    assert (np.random.rand(), torch.rand(1).item()) == a


class _OnDevice:
    """Stands in for an RNG tensor that torch.load(map_location="cuda") moved to the GPU:
    torch.set_rng_state rejects it until .cpu() brings it back."""

    def __init__(self, t: torch.Tensor):
        self._t = t

    def cpu(self) -> torch.Tensor:
        return self._t


def test_rng_restore_accepts_state_loaded_onto_gpu():
    # Regression (T-012, Colab T4): resume loads the checkpoint with map_location=cuda, the
    # torch RNG state arrives as a cuda tensor and set_rng_state raised
    # "RNG state must be a torch.ByteTensor".
    s = capture_rng()
    a = torch.rand(1).item()
    s["torch"] = _OnDevice(s["torch"])
    restore_rng(s)
    assert torch.rand(1).item() == a


def test_sampler_resume_and_ranks():
    full = list(ResumableSampler(10, seed=1))
    s = ResumableSampler(10, seed=1)
    s.set_epoch(0, start=4)
    assert list(s) == full[4:]
    r0, r1 = (
        ResumableSampler(10, seed=1, rank=0, world_size=2),
        ResumableSampler(10, seed=1, rank=1, world_size=2),
    )
    assert sorted(list(r0) + list(r1)) == list(range(10))
    s.set_epoch(1)
    assert list(s) != full  # new epoch, new order


def test_auroc():
    assert binary_auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == 0.75
    assert binary_auroc(np.array([0.5, 0.5]), np.array([0, 1])) == 0.5


def test_ddp_two_processes_on_cpu(tmp_path):
    """The exact code path Kaggle T4x2 uses (torchrun, 2 ranks), on CPU with the gloo backend."""
    cfg_path = tmp_path / "ddp.yaml"
    cfg_path.write_text(
        "name: t-ddp\ndata: {image_size: 32, train_size: 64, val_size: 16}\n"
        "model: {name: tiny_cnn}\n"
        "train: {max_steps: 6, batch_size: 8, ckpt_every_steps: 3, eval_every_steps: 6}\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=2",
        "--master_port=29531",
        "-m",
        "orthoagent.cli",
        "train",
        "--config",
        str(cfg_path),
        "--output-root",
        str(tmp_path / "runs"),
    ]
    out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-3000:]
    run_dir = next((tmp_path / "runs").iterdir())
    assert CheckpointManager(run_dir / "checkpoints").latest().name == "step_00000006.pt"
    assert read_meta(run_dir)["segments"][0]["world_size"] == 2


def test_trained_checkpoint_becomes_an_agent_tool(tmp_path):
    """T-025 path: a checkpoint we trained replaces the oracle behind detect_fracture."""
    from orthoagent.agent.backends import RuleBackend
    from orthoagent.agent.loop import run_agent
    from orthoagent.tools.predictors import ModelFracturePredictor
    from orthoagent.tools.xray_tools import (
        OracleFragmentSegmenter,
        SyntheticCaseStore,
        build_xray_registry,
    )

    res = Trainer(tiny_cfg(), output_root=tmp_path, echo=False).fit()
    predictor = ModelFracturePredictor(res.run_dir)
    assert predictor.name.startswith(f"model:{res.run_id}@step")
    store = SyntheticCaseStore(size=32)
    reg = build_xray_registry(store, predictor, OracleFragmentSegmenter())
    run = run_agent(RuleBackend(), reg, "Assess case synth-test-0000.")
    assert run.grounded, run.violations
    det = next(r for r in run.results.values() if r.tool == "detect_fracture")
    assert det.output["source"] == predictor.name and 0.0 <= det.output["probability"] <= 1.0


def test_channels_last_trains_and_resumes(tmp_path):
    cfg = tiny_cfg(channels_last=True)
    straight = Trainer(cfg, output_root=tmp_path / "a", echo=False).fit()
    Trainer(cfg, output_root=tmp_path / "b", stop_after_steps=5, echo=False).fit()
    second = Trainer(cfg, output_root=tmp_path / "b", echo=False).fit()
    wa, _ = _weights(straight.run_dir)
    wb, _ = _weights(second.run_dir)
    for k in wa:
        assert torch.allclose(wa[k], wb[k]), f"{k} differs after resume"


def test_compiled_model_checkpoints_plain_state_dict(tmp_path, monkeypatch):
    """torch.compile wraps the module; checkpoints must still load into an uncompiled model.
    aot_eager: same dynamo wrapping, no C++ codegen (the laptop has no Python.h for inductor)."""
    import functools

    monkeypatch.setattr(torch, "compile", functools.partial(torch.compile, backend="aot_eager"))
    cfg = tiny_cfg(compile=True, max_steps=4, eval_every_steps=4)
    res = Trainer(cfg, output_root=tmp_path, echo=False).fit()
    assert res.finished
    weights, _ = _weights(res.run_dir)
    assert not any("_orig_mod" in k or k.startswith("module.") for k in weights)
    from orthoagent.models.classifier import build_classifier

    build_classifier(cfg.model).load_state_dict(weights)


def test_bench_reports_throughput_per_variant(tmp_path):
    from orthoagent.train.bench import parse_grid, run_bench

    variants = parse_grid(["precision=fp32", "num_workers=0,1"])
    assert variants == [
        {"precision": "fp32", "num_workers": 0},
        {"precision": "fp32", "num_workers": 1},
    ]
    rows = run_bench(tiny_cfg(), variants, steps=3, warmup=1, out_jsonl=tmp_path / "b.jsonl")
    assert len(rows) == 2
    for r in rows:
        assert r["status"] == "ok"
        for k in ("e2e_img_s", "compute_img_s", "loader_img_s"):
            assert r[k] > 0, k
        assert r["device"] == "cpu" and r["precision_effective"] == "fp32"
    assert len((tmp_path / "b.jsonl").read_text().splitlines()) == 2


def test_bench_parse_grid_types_and_errors():
    from orthoagent.train.bench import parse_grid

    assert parse_grid(["channels_last=0,1"]) == [{"channels_last": False}, {"channels_last": True}]
    assert len(parse_grid(["precision=fp32,fp16", "compile=0,1"])) == 4
    assert parse_grid([]) == [{}]
    with pytest.raises(ValueError, match="unknown"):
        parse_grid(["lrr=1"])


def test_hub_push_is_one_commit_with_checkpoint_and_pointer(tmp_path):
    """Review F-02: the old push uploaded latest.json BEFORE the .pt, one Hub commit per file;
    a preemption in between left the remote pointer on a missing file. Now: one commit holds the
    checkpoint, latest.json, the small files and the deletion of pruned checkpoints, so the
    remote run moves from one consistent state to the next (and uses 1 commit, not 6+)."""
    pytest.importorskip("huggingface_hub")
    from orthoagent.core.store import HubStore

    run = tmp_path / "run-x"
    (run / "checkpoints").mkdir(parents=True)
    for rel in ("meta.json", "config.yaml", "metrics.jsonl", "checkpoints/latest.json"):
        (run / rel).write_text("{}")
    ckpt = run / "checkpoints" / "step_00000200.pt"
    ckpt.write_bytes(b"x")
    (run / "checkpoints" / "step_00000100.pt").write_bytes(b"x")  # kept locally (keep_last=2)

    class FakeApi:
        def __init__(self):
            self.commits = []

        def list_repo_files(self, repo_id):
            steps = ("step_00000000.pt", "step_00000100.pt")
            return [f"run-x/checkpoints/{s}" for s in steps] + ["run-x/meta.json"]

        def create_commit(self, repo_id, operations, commit_message):
            self.commits.append(operations)

        def upload_file(self, **kw):
            raise AssertionError("one file per commit is what this test forbids")

    store = HubStore.__new__(HubStore)
    store.repo_id, store.api = "r", FakeApi()
    store.push(run, ckpt)
    [ops] = store.api.commits
    adds = {o.path_in_repo for o in ops if type(o).__name__ == "CommitOperationAdd"}
    dels = {o.path_in_repo for o in ops if type(o).__name__ == "CommitOperationDelete"}
    assert {"run-x/checkpoints/step_00000200.pt", "run-x/checkpoints/latest.json"} <= adds
    assert dels == {"run-x/checkpoints/step_00000000.pt"}
    store.push(run, None)  # metrics-only push: still one commit, no deletions
    assert len(store.api.commits) == 2 and all(
        type(o).__name__ == "CommitOperationAdd" for o in store.api.commits[1]
    )


def test_resume_on_a_different_gpu_count_warns(tmp_path):
    """Review F-04: a 1-GPU Colab run resumed on 2-GPU Kaggle doubles the effective batch and
    reinterprets the data position; the run goes on (it is resumable) but must say so."""
    import json as _json

    cfg = tiny_cfg()
    res = Trainer(cfg, output_root=tmp_path, stop_after_steps=4, echo=False).fit()
    meta_p = tmp_path / res.run_id / "meta.json"
    meta = _json.loads(meta_p.read_text())
    meta["segments"][-1]["world_size"] = 2  # pretend the first segment ran on 2 GPUs
    meta_p.write_text(_json.dumps(meta))
    with pytest.warns(RuntimeWarning, match="world size 2 -> 1"):
        Trainer(cfg, output_root=tmp_path, stop_after_steps=6, echo=False).fit()


def test_init_from_copies_matching_weights_and_skips_the_rest():
    """T-022: a fine-tune starts from another run's weights; layers whose shape differs (a head
    with another class count) keep their fresh init and are reported, never silently mixed."""
    import torch.nn as nn

    from orthoagent.train.trainer import load_matching

    src = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 3))
    dst = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))
    head_before = dst[1].weight.clone()
    loaded, skipped = load_matching(dst, src.state_dict())
    assert torch.equal(dst[0].weight, src[0].weight) and torch.equal(dst[1].weight, head_before)
    assert loaded == ["0.bias", "0.weight"] and skipped == ["1.bias", "1.weight"]
    with pytest.raises(ValueError, match="no layer"):
        load_matching(nn.Linear(5, 5), src.state_dict())


def test_training_can_start_from_another_run(tmp_path):
    a = Trainer(tiny_cfg(), output_root=tmp_path, echo=False).fit()
    base = tiny_cfg()
    cfg = base.model_copy(
        update={"name": "ft", "model": base.model.model_copy(update={"init_from": a.run_id})}
    )
    assert config_hash(cfg) != config_hash(base)
    res = Trainer(cfg, output_root=tmp_path, stop_after_steps=2, echo=False).fit()
    seg = read_meta(res.run_dir)["segments"][0]
    assert seg["init_from"] == f"{a.run_id}@step {a.step}"
    # resuming the fine-tune uses its own checkpoint, not the init source again
    res2 = Trainer(cfg, output_root=tmp_path, echo=False).fit()
    assert "init_from" not in read_meta(res2.run_dir)["segments"][1]
