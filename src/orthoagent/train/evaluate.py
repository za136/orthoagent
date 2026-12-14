"""Score a finished run on any split, per image, and break the metrics down (T-021..T-024).

    orthoagent eval-model --run runs/<run_id> --split test --out per_image.jsonl

Uses the run's LAST checkpoint (no best-on-val selection, so val stays an honest guide and test
is touched once). Per-image rows carry the case metadata (region, views, hardware), so error
analysis is a groupby on the JSONL. `summarize` turns rows into the headline numbers.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from orthoagent.core.checkpoint import CheckpointManager
from orthoagent.core.config import RunConfig
from orthoagent.data.datasets import FracAtlasDataset
from orthoagent.data.fracatlas import FracAtlasCache, ensure_cache
from orthoagent.models.dense import decode_centernet
from orthoagent.train.tasks import binary_auroc, build_task, sensitivity_at_specificity
from orthoagent.train.tasks_dense import average_precision, box_iou, dice


def load_run(run: str | Path, device: str = "cpu") -> tuple[RunConfig, torch.nn.Module, dict]:
    """(config, model in eval mode, checkpoint info) from a run dir or a .pt file."""
    p = Path(run)
    ckpt = CheckpointManager(p / "checkpoints").latest() if p.is_dir() else p
    if ckpt is None:
        raise FileNotFoundError(f"no checkpoint under {p}")
    state = CheckpointManager.load(ckpt, map_location=device)
    cfg = RunConfig.model_validate(state["config"])
    # weights come from the checkpoint: never download ImageNet weights just to overwrite them
    no_dl = cfg.model_copy(update={"model": cfg.model.model_copy(update={"pretrained": False})})
    model = build_task(no_dl).build_model()
    model.load_state_dict(state["model"])
    return cfg, model.to(device).eval(), {"run_id": state["run_id"], "step": state["step"]}


@torch.no_grad()
def predict_split(
    run: str | Path,
    split: str,
    *,
    data_root: str | None = None,
    device: str = "cpu",
    batch_size: int = 16,
) -> tuple[dict, list[dict]]:
    """-> (info, one row per image of `split`). Rows depend on the task (see below)."""
    cfg, model, info = load_run(run, device)
    if cfg.data.name != "fracatlas":
        raise ValueError("eval-model supports fracatlas runs")
    cache = FracAtlasCache(ensure_cache(data_root or cfg.data.root, cfg.data.hub_dataset))
    ds = FracAtlasDataset(
        cache,
        split,
        image_size=cfg.data.image_size,
        seed=cfg.seed,
        augment=False,
        with_mask=cfg.task == "segmentation",
        with_boxes=cfg.task == "detection",
    )
    task = build_task(cfg)
    loader = DataLoader(ds, batch_size=batch_size, collate_fn=getattr(task, "collate", None))
    rows: list[dict] = []
    for batch in loader:
        x = batch["image"].to(device)
        metas = [cache.items[ds.rows[len(rows) + i]] for i in range(len(x))]
        if cfg.task == "classification":
            probs = model(x).float().softmax(-1)[:, 1].cpu().numpy()
            extra = [{"score": float(p)} for p in probs]
        elif cfg.task == "detection":
            dets = decode_centernet(model(x), k=10)
            extra = []
            for i, d in enumerate(dets):
                d = d.cpu().numpy()
                gt = batch["gt_boxes"][i, : int(batch["n_boxes"][i])].numpy()
                extra.append(
                    {
                        "score": float(d[0, 4]) if len(d) else 0.0,
                        "pred": np.round(d, 2).tolist(),
                        "gt": np.round(gt, 2).tolist(),
                    }
                )
        else:
            prob = model(x).float().sigmoid()
            pred = (prob >= 0.5).cpu().numpy()[:, 0]
            gt = batch["mask"].numpy()[:, 0] > 0.5
            extra = [
                {
                    "score": float(prob[i].max()),
                    "dice": dice(pred[i], gt[i]) if gt[i].any() else None,
                    "pred_px": int(pred[i].sum()),
                }
                for i in range(len(x))
            ]
        for m, e in zip(metas, extra, strict=True):
            rows.append(
                {
                    "id": m["id"],
                    "label": int(m["fractured"]),
                    "region": m["region"],
                    "views": m["views"],
                    "hardware": m["hardware"],
                    **e,
                }
            )
    return {**info, "task": cfg.task, "split": split, "n": len(rows)}, rows


def _auroc(rows: Iterable[dict]) -> float:
    rows = list(rows)
    return binary_auroc(np.array([r["score"] for r in rows]), np.array([r["label"] for r in rows]))


def youden_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Threshold maximising sensitivity + specificity - 1 (pick it on VAL, apply to test)."""
    best, thr = -1.0, 0.5
    for t in np.unique(scores):
        pred = scores >= t
        j = pred[labels == 1].mean() + (~pred[labels == 0]).mean() - 1
        if j > best:
            best, thr = j, float(t)
    return thr


def summarize(rows: list[dict], task: str, threshold: float | None = None) -> dict:
    """Headline metrics + AUROC broken down by region, view and hardware."""
    s = np.array([r["score"] for r in rows])
    y = np.array([r["label"] for r in rows])
    out: dict = {"n": len(rows), "n_fractured": int(y.sum()), "auroc": binary_auroc(s, y)}
    out["sens_at_spec90"] = sensitivity_at_specificity(s, y, 0.9)
    if threshold is not None:
        pred = s >= threshold
        out.update(
            threshold=threshold,
            sensitivity=float(pred[y == 1].mean()),
            specificity=float((~pred[y == 0]).mean()),
            accuracy=float((pred == y).mean()),
        )
    groups = {
        "region": lambda r: r["region"],
        "view": lambda r: "+".join(r["views"]) or "none",
        "hardware": lambda r: "hardware" if r["hardware"] else "no_hardware",
    }
    for gname, key in groups.items():
        table = {}
        for g in sorted({key(r) for r in rows}):
            sub = [r for r in rows if key(r) == g]
            table[g] = {
                "n": len(sub),
                "n_fractured": sum(r["label"] for r in sub),
                "auroc": _auroc(sub),
            }
        out[f"by_{gname}"] = table
    if task == "detection":
        preds = [np.array(r["pred"]).reshape(-1, 5) for r in rows]
        gts = [np.array(r["gt"]).reshape(-1, 4) for r in rows]
        frac = [i for i, g in enumerate(gts) if len(g)]
        out["ap50"] = average_precision(preds, gts)
        out["ap50_fractured_only"] = average_precision(
            [preds[i] for i in frac], [gts[i] for i in frac]
        )
        out["ap25_fractured_only"] = average_precision(
            [preds[i] for i in frac], [gts[i] for i in frac], iou_thr=0.25
        )
        out["hit_at3"] = float(
            np.mean(
                [len(preds[i]) and box_iou(preds[i][:3, :4], gts[i]).max() >= 0.5 for i in frac]
            )
        )
    if task == "segmentation":
        d = [r["dice"] for r in rows if r["dice"] is not None]
        out["dice_fractured_mean"] = float(np.mean(d)) if d else float("nan")
        out["dice_fractured_median"] = float(np.median(d)) if d else float("nan")
    return out


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def predict_kl_split(
    run: str | Path, split: str, *, data_root: str | None = None, device: str = "cpu"
) -> tuple[dict, list[dict]]:
    """Knee KL-grade run (T-044): one row per X-ray with the 5 grade probabilities."""
    from orthoagent.data.datasets import KneeKLDataset
    from orthoagent.data.kneekl import KneeKLCache
    from orthoagent.data.kneekl import ensure_cache as ensure_kl

    cfg, model, info = load_run(run, device)
    cache = KneeKLCache(ensure_kl(data_root or cfg.data.root, cfg.data.hub_dataset))
    ds = KneeKLDataset(cache, split, image_size=cfg.data.image_size, seed=cfg.seed, augment=False)
    rows: list[dict] = []
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=64):
            logits = model(batch["image"].to(device)).float()
            probs = logits.softmax(-1).cpu().numpy()
            for p, z, y in zip(probs, logits.cpu().numpy(), batch["label"].numpy(), strict=True):
                it = cache.items[ds.rows[len(rows)]]
                rows.append(
                    {"id": it["id"], "label": int(y), "pred": int(p.argmax()),
                     "probs": np.round(p, 4).tolist(), "logits": np.round(z, 4).tolist()}
                )  # fmt: skip
    return {**info, "split": split, "task": "kl_grade"}, rows


def summarize_kl(rows: list[dict]) -> dict:
    from orthoagent.train.metrics_ordinal import confusion, ordinal_metrics

    probs = np.array([r["probs"] for r in rows])
    y = np.array([r["label"] for r in rows])
    m = {k.removeprefix("val_"): v for k, v in ordinal_metrics(probs, y).items()}
    per_grade = {
        int(g): {"n": int((y == g).sum()), "acc": float((probs[y == g].argmax(1) == g).mean())}
        for g in np.unique(y)
    }
    return {
        "n": len(rows),
        **m,
        "per_grade": per_grade,
        "confusion_true_x_pred": confusion(y, probs.argmax(1), probs.shape[1]),
    }
