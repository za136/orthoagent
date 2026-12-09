"""Generic, preemption-proof trainer: one code path for laptop CPU, Kaggle T4x2 and Colab L4/A100.

What it does, in order (each line maps to a concept in docs/LEARNING.md):
1. Distributed setup from torchrun env vars (WORLD_SIZE/RANK/LOCAL_RANK); single process if absent.
2. Seed everything; build task datasets + model; wrap in DistributedDataParallel when world > 1.
3. AdamW + linear warmup + cosine decay; GradScaler for fp16 (bf16 needs none).
4. Resume: pull the run from the store if not local, load the latest checkpoint, verify the
   config hash, restore model/optimizer/scheduler/scaler/step, and restore RNG LAST.
5. Loop over optimizer steps. Each step = grad_accum_steps micro-batches; DDP gradient sync is
   skipped (no_sync) on all but the last micro-batch.
6. Log, evaluate, checkpoint every N steps AND every M minutes AND on SIGTERM (cloud shutdown).

Resume is bit-exact on CPU (tests/test_training.py): an interrupted run ends with the same
weights as an uninterrupted one. On GPU it is exact up to non-deterministic CUDA kernels.
"""

from __future__ import annotations

import math
import os
import platform
import signal
import threading
import time
import warnings
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import torch
import torch.distributed as dist
import yaml
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from orthoagent.core.checkpoint import CheckpointManager
from orthoagent.core.config import RunConfig, config_hash, git_sha, run_id
from orthoagent.core.fsutil import atomic_write_json, atomic_write_text
from orthoagent.core.metrics import MetricsLogger
from orthoagent.core.rng import capture_rng, restore_rng, seed_everything
from orthoagent.core.store import RunStore, make_store, read_meta
from orthoagent.train.sampler import ResumableSampler
from orthoagent.train.tasks import build_task

StopReason = Literal["max_steps", "stop_after", "preempted"]


@dataclass
class TrainResult:
    run_id: str
    run_dir: Path
    step: int
    stop_reason: StopReason
    resumed_from: int | None
    last_eval: dict[str, float] = field(default_factory=dict)

    @property
    def finished(self) -> bool:
        return self.stop_reason == "max_steps"


@dataclass(frozen=True)
class _Dist:
    rank: int = 0
    world: int = 1
    local_rank: int = 0
    owns_group: bool = False

    @property
    def enabled(self) -> bool:
        return self.world > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def _init_distributed() -> _Dist:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return _Dist()
    owns = False
    if not dist.is_initialized():
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        owns = True
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return _Dist(dist.get_rank(), world, local_rank, owns)


def build_train_model(
    raw: nn.Module, *, channels_last: bool, compile_model: bool, ddp_device_ids: list | None = None
) -> nn.Module:
    """Wrap a model (already on its device) for training: NHWC layout, DDP, torch.compile.

    The caller keeps `raw` for state_dict/load/eval: checkpoints never contain the
    `module.` (DDP) or `_orig_mod.` (compile) prefixes.
    """
    if channels_last:
        raw.to(memory_format=torch.channels_last)  # in place for modules
    model = raw
    if ddp_device_ids is not None:
        model = DDP(model, device_ids=ddp_device_ids or None)
    if compile_model:
        model = torch.compile(model)  # type: ignore[assignment]
    return model


def load_matching(model: nn.Module, state: dict[str, torch.Tensor]) -> tuple[list[str], list[str]]:
    """Copy every tensor of `state` whose key and shape match `model`; -> (loaded, skipped) keys
    of the model. Raises if nothing matches (a different architecture, not a fine-tune)."""
    own = model.state_dict()
    loaded = sorted(k for k, v in state.items() if k in own and own[k].shape == v.shape)
    if not loaded:
        raise ValueError("init_from: no layer of the source checkpoint matches this model")
    model.load_state_dict({k: state[k] for k in loaded}, strict=False)
    return loaded, sorted(set(own) - set(loaded))


def batch_to(
    batch: dict[str, torch.Tensor], device: torch.device, *, channels_last: bool
) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in batch.items():
        v = v.to(device, non_blocking=True)
        if channels_last and v.ndim == 4:
            v = v.contiguous(memory_format=torch.channels_last)
        out[k] = v
    return out


def _resolve_precision(requested: str, device: torch.device) -> str:
    if device.type != "cuda":
        return "fp32"  # CPU autocast is not worth it for these models
    if requested == "bf16" and torch.cuda.get_device_capability(device)[0] < 8:
        return "fp16"  # T4 (sm_75) / P100 (sm_60) have no native bf16
    return requested


class Trainer:
    def __init__(
        self,
        cfg: RunConfig,
        *,
        output_root: str | Path | None = None,
        resume: Literal["auto", "never"] = "auto",
        stop_after_steps: int | None = None,
        store: RunStore | None = None,
        echo: bool = True,
    ) -> None:
        self.cfg = cfg
        self.output_root = Path(output_root or cfg.output_root)
        self.resume = resume
        self.stop_after_steps = stop_after_steps
        self.store = store
        self.echo = echo
        self._preempted = False

    # ------------------------------------------------------------------ helpers
    def _autocast(self) -> AbstractContextManager:
        if self.precision == "fp32":
            return nullcontext()
        dtype = torch.float16 if self.precision == "fp16" else torch.bfloat16
        return torch.autocast(device_type=self.device.type, dtype=dtype)

    def _agree(self, flag: bool) -> bool:
        """All ranks take the same decision: true if any rank says true."""
        if not self.dist.enabled:
            return flag
        t = torch.tensor([int(flag)], device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return bool(t.item())

    def _barrier(self) -> None:
        if self.dist.enabled:
            dist.barrier()

    def _on_sigterm(self, signum: int, frame: object) -> None:
        self._preempted = True

    # ------------------------------------------------------------------ main
    def fit(self) -> TrainResult:
        cfg, t = self.cfg, self.cfg.train
        self.dist = _init_distributed()
        self.device = (
            torch.device("cuda", self.dist.local_rank)
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        seed_everything(cfg.seed, deterministic=t.deterministic)
        self.precision = _resolve_precision(t.precision, self.device)

        task = build_task(cfg)
        train_ds, val_ds = task.build_datasets()
        raw: nn.Module = task.build_model().to(self.device)
        self.raw = raw
        model = build_train_model(
            raw,
            channels_last=t.channels_last,
            compile_model=t.compile,
            ddp_device_ids=(
                ([self.dist.local_rank] if self.device.type == "cuda" else [])
                if self.dist.enabled
                else None
            ),
        )

        opt = torch.optim.AdamW(model.parameters(), lr=t.lr, weight_decay=t.weight_decay)

        def lr_factor(s: int) -> float:
            if s < t.warmup_steps:
                return (s + 1) / t.warmup_steps
            progress = (s - t.warmup_steps) / max(1, t.max_steps - t.warmup_steps)
            return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
        scaler = torch.amp.GradScaler(self.device.type, enabled=self.precision == "fp16")

        rid, chash = run_id(cfg), config_hash(cfg)
        run_dir = self.output_root / rid
        store = self.store or make_store(cfg.hub.repo_id, private=cfg.hub.private)
        ckpts = CheckpointManager(run_dir / "checkpoints", keep_last=t.keep_last)

        # ---- resume
        step, resumed_from, rng_state = 0, None, None
        if self.dist.is_main and self.resume == "auto" and ckpts.latest() is None:
            store.pull(run_dir)
        self._barrier()
        latest = ckpts.latest()
        if latest is not None and self.resume == "never":
            raise RuntimeError(f"{run_dir} already has checkpoints; use --resume auto or delete it")
        if latest is not None:
            state = CheckpointManager.load(latest, map_location=self.device)
            if state["config_hash"] != chash:
                raise RuntimeError(
                    f"checkpoint {latest} has config hash {state['config_hash']}, expected {chash}"
                )
            raw.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            sched.load_state_dict(state["scheduler"])
            if scaler.is_enabled() and state.get("scaler"):
                scaler.load_state_dict(state["scaler"])
            step = resumed_from = int(state["step"])
            rng_state = state["rng"]
        init_note = None
        if latest is None and cfg.model.init_from:
            src = self._init_source(cfg.model.init_from, store)
            init_state = CheckpointManager.load(src, map_location=self.device)
            loaded, skipped = load_matching(raw, init_state["model"])
            init_note = f"{init_state['run_id']}@step {init_state['step']}"
            if self.echo and self.dist.is_main:
                print(f"init_from {init_note}: {len(loaded)} tensors loaded, skipped {skipped}")

        if self.dist.is_main:
            self._write_run_files(run_dir, rid, chash, step, init_note)
        metrics = MetricsLogger(
            run_dir / "metrics.jsonl", enabled=self.dist.is_main, echo=self.echo
        )

        sampler = ResumableSampler(
            len(train_ds), seed=cfg.seed, rank=self.dist.rank, world_size=self.dist.world
        )
        micro_per_epoch = sampler.per_rank // t.batch_size
        if micro_per_epoch == 0:
            raise ValueError(f"batch_size {t.batch_size} > {sampler.per_rank} samples per rank")
        collate = getattr(task, "collate", None)  # tasks with variable-size targets
        val_loader = DataLoader(
            val_ds,
            batch_size=t.batch_size,
            shuffle=False,
            num_workers=t.num_workers,
            collate_fn=collate,
        )
        accum = t.grad_accum_steps
        micro = step * accum

        if rng_state is not None:
            restore_rng(rng_state)  # last: nothing after this may consume RNG before training

        prev_handler = None
        if threading.current_thread() is threading.main_thread():
            prev_handler = signal.signal(signal.SIGTERM, self._on_sigterm)

        stop_reason: StopReason = "max_steps"
        last_eval: dict[str, float] = {}
        last_ckpt_time = time.monotonic()
        run_loss = torch.zeros((), device=self.device)
        run_n = 0
        model.train()
        try:
            while step < t.max_steps:
                epoch, offset = divmod(micro, micro_per_epoch)
                sampler.set_epoch(epoch, start=offset * t.batch_size)
                if hasattr(train_ds, "set_epoch"):  # augmentation = f(seed, epoch, index)
                    train_ds.set_epoch(epoch)
                loader = DataLoader(
                    train_ds,
                    batch_size=t.batch_size,
                    sampler=sampler,
                    drop_last=True,
                    num_workers=t.num_workers,
                    collate_fn=collate,
                    pin_memory=self.device.type == "cuda",
                    # private generator: DataLoader must not consume the global RNG
                    generator=torch.Generator().manual_seed(cfg.seed),
                )
                stop = False
                for batch in loader:
                    batch = batch_to(batch, self.device, channels_last=t.channels_last)
                    boundary = (micro + 1) % accum == 0
                    sync_ctx = (
                        model.no_sync() if self.dist.enabled and not boundary else nullcontext()
                    )
                    with sync_ctx:
                        with self._autocast():
                            loss = task.loss(model, batch) / accum
                        scaler.scale(loss).backward()
                    run_loss += loss.detach() * accum  # no .item(): avoids a GPU sync per batch
                    run_n += 1
                    micro += 1
                    if not boundary:
                        continue

                    scaler.unscale_(opt)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t.max_grad_norm)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    step += 1

                    if step == 1 or step % t.log_every_steps == 0:
                        metrics.log(
                            step,
                            loss=(run_loss / run_n).item(),
                            lr=sched.get_last_lr()[0],
                            grad_norm=float(grad_norm),
                            epoch=epoch,
                        )
                        run_loss.zero_()
                        run_n = 0
                    if step % t.eval_every_steps == 0 or step == t.max_steps:
                        if self.dist.is_main:
                            last_eval = task.evaluate(
                                raw, val_loader, self.device, self._autocast()
                            )
                            metrics.log(step, **last_eval)
                        self._barrier()

                    preempt = self._agree(self._preempted)
                    stop_after = self.stop_after_steps is not None and step >= self.stop_after_steps
                    time_due = self._agree(
                        time.monotonic() - last_ckpt_time >= t.ckpt_every_minutes * 60
                    )
                    if (
                        step % t.ckpt_every_steps == 0
                        or step == t.max_steps
                        or preempt
                        or stop_after
                        or time_due
                    ):
                        self._save(
                            ckpts, store, run_dir, model, opt, sched, scaler, step, rid, chash
                        )
                        last_ckpt_time = time.monotonic()
                    if preempt or stop_after:
                        stop_reason = "preempted" if preempt else "stop_after"
                        stop = True
                    if stop or step >= t.max_steps:
                        break
                if stop:
                    break
        finally:
            if prev_handler is not None:
                signal.signal(signal.SIGTERM, prev_handler)
            if self.dist.owns_group:
                dist.destroy_process_group()

        return TrainResult(rid, run_dir, step, stop_reason, resumed_from, last_eval)

    def _save(
        self,
        ckpts: CheckpointManager,
        store: RunStore,
        run_dir: Path,
        model: nn.Module,
        opt: torch.optim.Optimizer,
        sched: object,
        scaler: torch.amp.GradScaler,
        step: int,
        rid: str,
        chash: str,
    ) -> None:
        if self.dist.is_main:
            state = {
                "model": self.raw.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),  # type: ignore[attr-defined]
                "scaler": scaler.state_dict() if scaler.is_enabled() else {},
                "step": step,
                "rng": capture_rng(),  # rank 0's RNG; data order does not depend on it
                "run_id": rid,
                "config_hash": chash,
                "config": self.cfg.model_dump(mode="json"),
            }
            path = ckpts.save(state, step)
            store.push(run_dir, path)
        self._barrier()

    def _init_source(self, init_from: str, store) -> Path:
        """A .pt path, or a run id: its latest checkpoint under output_root, pulled first if it
        is not there (rank 0 pulls, everyone waits, everyone loads)."""
        if init_from.endswith(".pt"):
            return Path(init_from)
        src_dir = self.output_root / init_from
        mgr = CheckpointManager(src_dir / "checkpoints")
        if self.dist.is_main and mgr.latest() is None:
            store.pull(src_dir)
        self._barrier()
        found = mgr.latest()
        if found is None:
            raise FileNotFoundError(f"init_from {init_from}: no checkpoint locally or in the store")
        return found

    def _write_run_files(
        self, run_dir: Path, rid: str, chash: str, start_step: int, init_note: str | None = None
    ) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            run_dir / "config.yaml",
            yaml.safe_dump(self.cfg.model_dump(mode="json"), sort_keys=False),
        )
        meta = read_meta(run_dir) or {"run_id": rid, "config_hash": chash, "segments": []}
        prev = meta["segments"][-1].get("world_size") if meta["segments"] else None
        if prev is not None and prev != self.dist.world:
            warnings.warn(
                f"resuming {rid} with world size {prev} -> {self.dist.world}: the effective batch "
                f"changes by x{self.dist.world / prev:g} and the data order is re-split; the "
                "result is not comparable to an uninterrupted run (meta.json records both)",
                RuntimeWarning,
                stacklevel=2,
            )
        gpu = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None
        meta["segments"].append(
            {
                "start_step": start_step,
                "git_sha": git_sha(),
                "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "host": platform.node(),
                "device": gpu or "cpu",
                "world_size": self.dist.world,
                "precision": self.precision,
                "channels_last": self.cfg.train.channels_last,
                "compile": self.cfg.train.compile,
                "torch": torch.__version__,
                **({"init_from": init_note} if init_note else {}),
            }
        )
        atomic_write_json(run_dir / "meta.json", meta)
