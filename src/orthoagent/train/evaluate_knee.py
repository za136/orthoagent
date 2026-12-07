"""Score a knee 3D segmentation run on a split (T-041/T-043): Dice AND the clinical number.

For every volume: sliding-window prediction, per-structure Dice, and cartilage thickness
(tools/cartilage.py) computed twice, from the manual labels and from our prediction. The
thickness error |mean_pred - mean_true| per plate is what an agent's report would get wrong.

    orthoagent eval-knee --run runs/<id> --split test --out per_case.jsonl --summary s.json
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from orthoagent.data.oaizib import CARTILAGE, LABELS, OAIZIBCache, ensure_cache
from orthoagent.train.evaluate import load_run
from orthoagent.train.tasks import build_task
from orthoagent.train.tasks_3d import N_CLASSES, dice_per_class


def eval_knee(
    run: str | Path,
    split: str,
    *,
    limit: int | None = None,
    device: str | None = None,
    data_root: str | None = None,
    thickness: Callable[[np.ndarray, tuple, str], dict] | None = None,
    structures: tuple[str, ...] = (),
) -> tuple[dict, list[dict]]:
    """thickness(labels, spacing, structure) -> {"mean_mm": ...}: injected by the caller
    (tools/cartilage.py) because train/ may not import tools/ (ARCHITECTURE.md layers)."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg, model, info = load_run(run, str(dev))
    task = build_task(cfg)
    cache = OAIZIBCache(ensure_cache(data_root or cfg.data.root, cfg.data.hub_dataset))
    autocast = torch.autocast("cuda", dtype=torch.float16) if dev.type == "cuda" else None
    rows = []
    for n in cache.indices(split)[:limit]:
        img = torch.from_numpy(np.asarray(cache.image(n), np.float32) / 255.0)[None]
        pred = task.predict_volume(model, img, dev, autocast)
        gt = np.asarray(cache.label(n))
        sp = cache.spacing(n)
        row = {"id": cache.items[n]["id"]}
        for c, d in dice_per_class(pred, gt, N_CLASSES).items():
            row[f"dice_{LABELS[c]}"] = d
        for s in structures if thickness else ():
            t_true = thickness(gt, sp, s)
            t_pred = thickness(pred, sp, s)
            row[f"thick_true_{s}"] = t_true.get("mean_mm")
            row[f"thick_pred_{s}"] = t_pred.get("mean_mm")
        rows.append(row)
    return {**info, "split": split, "n": len(rows)}, rows


def summarize_knee(rows: list[dict], structures: tuple[str, ...] = ()) -> dict:
    out: dict = {}
    for c in range(1, N_CLASSES):
        v = [r[f"dice_{LABELS[c]}"] for r in rows]
        out[f"dice_{LABELS[c]}"] = float(np.nanmean(v))
    out["dice_cartilage_mean"] = float(np.mean([out[f"dice_{LABELS[c]}"] for c in CARTILAGE]))
    for s in structures:
        pairs = [
            (r[f"thick_pred_{s}"], r[f"thick_true_{s}"])
            for r in rows
            if r[f"thick_pred_{s}"] is not None and r[f"thick_true_{s}"] is not None
        ]
        if pairs:
            p, t = np.array(pairs).T
            out[f"thickness_mae_mm_{s}"] = round(float(np.abs(p - t).mean()), 3)
            out[f"thickness_bias_mm_{s}"] = round(float((p - t).mean()), 3)
            out[f"thickness_true_mean_mm_{s}"] = round(float(t.mean()), 3)
            out[f"thickness_corr_{s}"] = (
                round(float(np.corrcoef(p, t)[0, 1]), 3) if len(pairs) > 2 else None
            )
        out[f"thickness_coverage_{s}"] = len(pairs) / len(rows) if rows else float("nan")
    return out


def write(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))
