"""Throughput bench (T-013): images/s of one config under many execution settings, on one VM.

For each variant (a set of train-config overrides, e.g. precision=fp16 channels_last=true) it
measures three numbers, so a slow run can be blamed on the right part:
  loader_img_s   DataLoader alone (decode/render + collate + host->device copy)
  compute_img_s  optimizer steps on ONE fixed on-device batch: the GPU ceiling, no data loading
  e2e_img_s      optimizer steps fed by the real DataLoader: what training actually gets
If e2e is close to loader and far below compute, data loading is the bottleneck.

Each step here is one micro-batch (grad accumulation does not change images/s). Warmup steps
are excluded from timing; they absorb cudnn autotuning, torch.compile and worker start-up
(their total time is reported as warmup_s). Nothing is checkpointed; no run dir is created.
"""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from orthoagent.core.config import RunConfig
from orthoagent.core.rng import seed_everything
from orthoagent.train.tasks import build_task
from orthoagent.train.trainer import _resolve_precision, batch_to, build_train_model

_BOOL = {"1": True, "true": True, "yes": True, "0": False, "false": False, "no": False}
AXES: dict[str, Callable[[str], object]] = {
    "precision": str,
    "num_workers": int,
    "batch_size": int,
    "channels_last": lambda s: _BOOL[s.lower()],
    "compile": lambda s: _BOOL[s.lower()],
    # 3D (T-042): patch=64x128x128, base_channels=16, checkpointing=0/1
    "patch": lambda s: tuple(int(v) for v in s.lower().split("x")),
    "base_channels": int,
    "checkpointing": lambda s: _BOOL[s.lower()],
}
# which config section each axis overrides (default: train)
_SECTION = {"patch": ("data", "patch_size"), "base_channels": ("model", "base_channels"),
            "checkpointing": ("model", "checkpointing")}  # fmt: skip


def apply_variant(cfg: RunConfig, v: dict[str, object]) -> RunConfig:
    """cfg with the variant's overrides applied to the right sections."""
    upd: dict[str, dict] = {"train": {}, "data": {}, "model": {}}
    for k, val in v.items():
        sec, key = _SECTION.get(k, ("train", k))
        upd[sec][key] = val
    return RunConfig.model_validate(
        {
            **cfg.model_dump(),
            **{sec: {**getattr(cfg, sec).model_dump(), **u} for sec, u in upd.items()},
        }
    )


def parse_grid(specs: list[str]) -> list[dict[str, object]]:
    """["precision=fp32,fp16", "compile=0,1"] -> the cartesian product as override dicts."""
    axes: list[tuple[str, list[object]]] = []
    for spec in specs:
        key, _, values = spec.partition("=")
        if key not in AXES:
            raise ValueError(f"unknown bench axis {key!r}; choose from {sorted(AXES)}")
        axes.append((key, [AXES[key](v) for v in values.split(",") if v]))
    keys = [k for k, _ in axes]
    return [
        dict(zip(keys, combo, strict=True)) for combo in itertools.product(*[v for _, v in axes])
    ]


def _cycle(loader: DataLoader) -> Iterator[dict[str, torch.Tensor]]:
    while True:
        yield from loader


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _bench_one(cfg: RunConfig, steps: int, warmup: int, device: torch.device) -> dict:
    t = cfg.train
    seed_everything(cfg.seed, deterministic=False)
    precision = _resolve_precision(t.precision, device)
    task = build_task(cfg)
    train_ds, _ = task.build_datasets()
    raw = task.build_model().to(device)
    model = build_train_model(raw, channels_last=t.channels_last, compile_model=t.compile)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=precision == "fp16")
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)

    def loader() -> Iterator[dict[str, torch.Tensor]]:
        return _cycle(
            DataLoader(
                train_ds,
                batch_size=t.batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=t.num_workers,
                pin_memory=device.type == "cuda",
                persistent_workers=t.num_workers > 0,
            )
        )

    def get(it: Iterator) -> dict[str, torch.Tensor]:
        return batch_to(next(it), device, channels_last=t.channels_last)

    def step(batch: dict[str, torch.Tensor]) -> None:
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            loss = task.loss(model, batch)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    def timed(fn: Callable[[], None]) -> tuple[float, float]:
        t0 = time.perf_counter()
        for _ in range(warmup):
            fn()
        _sync(device)
        t1 = time.perf_counter()
        for _ in range(steps):
            fn()
        _sync(device)
        return t1 - t0, (steps * t.batch_size) / (time.perf_counter() - t1)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_it = loader()
    fixed = get(train_it)
    warm_c, compute = timed(lambda: step(fixed))
    warm_e, e2e = timed(lambda: step(get(train_it)))
    train_it.close()  # shuts its DataLoader workers down before the next ones start
    data_it = loader()
    _, loader_rate = timed(lambda: get(data_it))
    data_it.close()
    return {
        "status": "ok",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "precision_effective": precision,
        "e2e_img_s": round(e2e, 1),
        "compute_img_s": round(compute, 1),
        "loader_img_s": round(loader_rate, 1),
        "warmup_s": round(warm_c + warm_e, 1),
        "peak_mem_mb": (
            round(torch.cuda.max_memory_allocated(device) / 2**20)
            if device.type == "cuda"
            else None
        ),
    }


def run_bench(
    cfg: RunConfig,
    variants: list[dict[str, object]],
    *,
    steps: int = 50,
    warmup: int = 10,
    out_jsonl: str | Path | None = None,
    echo: Callable[[str], None] | None = None,
) -> list[dict]:
    """Bench every variant; a variant that crashes (OOM, compile error) is reported, not fatal."""
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    rows = []
    for v in variants:
        vcfg = apply_variant(cfg, v)
        tv = vcfg.train
        row: dict = {
            "config": cfg.name,
            "model": cfg.model.name,
            "image_size": cfg.data.image_size,
            "batch_size": tv.batch_size,
            "precision": tv.precision,
            "num_workers": tv.num_workers,
            "channels_last": tv.channels_last,
            "compile": tv.compile,
            "patch": vcfg.data.patch_size,
            "base_channels": vcfg.model.base_channels,
            "checkpointing": vcfg.model.checkpointing,
            "steps": steps,
        }
        try:
            row.update(_bench_one(vcfg, steps, warmup, device))
        except Exception as e:  # noqa: BLE001 - one bad variant must not lose the others
            row.update(status="error", error=f"{type(e).__name__}: {e}"[:400])
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()
        rows.append(row)
        if out_jsonl:
            with open(out_jsonl, "a") as f:
                f.write(json.dumps(row) + "\n")
        if echo:
            echo(json.dumps(row))
    return rows


def format_table(rows: list[dict]) -> str:
    cols = [
        "precision", "num_workers", "channels_last", "compile", "batch_size",
        "patch", "base_channels", "checkpointing",
        "e2e_img_s", "compute_img_s", "loader_img_s", "warmup_s", "peak_mem_mb", "status",
    ]  # fmt: skip
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)
