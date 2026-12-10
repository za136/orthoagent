"""T-026: our fragment-axis errors against Keuth et al. 2026's, image by image (D-023).

The paper's repo (pinned checkout, e.g. data/raw/rbpe) ships its per-image errors on folds 1-4:
evaluation/l1_errors/wrist_<cleaning>_<extractor>.csv, one row, NaN where no bone got an angle.
Their order is the test loader's: fold 1..4, and within a fold the split CSV's order, keeping
images that have boxes. We rebuild that order with our own parser of the same pinned files,
attach their error to each image and pair it with ours (eval-axis --out rows).

Writes aggregates only (the GitHub repo is public; per-image values stay local, D-023):
  uv run python scripts/analysis/t026_vs_paper.py --rows runs/t026-folds1-4.jsonl \
      --repo data/raw/rbpe --out docs/experiments/T-026/vs-paper.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from orthoagent.data.fracture_axes import BONES, _unit, angle_between_deg, load_labels

PAPER_HW = (384, 224)  # their FractureAngleLineDataset: kornia Resize((384, 224)), aspect not kept
FOLDS = (1, 2, 3, 4)  # fold 0 was their HPO fold and is our dev fold


def paper_errors(repo: Path, variant: str) -> tuple[dict[str, float], dict[str, int]]:
    """(image stem -> the paper's per-image error, NaN = no bone measured; stem -> fold),
    folds 1-4 in their test loaders' order."""
    labels, folds = load_labels(repo)
    order = [s for k in FOLDS for s, f in folds.items() if f == k and s in labels]
    text = (repo / "evaluation" / "l1_errors" / f"{variant}.csv").read_text()
    errs = [float(x) for x in next(csv.reader(text.splitlines()))]
    if len(errs) != len(order):
        raise ValueError(f"{variant}: {len(errs)} errors for {len(order)} images in folds 1-4")
    return dict(zip(order, errs, strict=True)), {s: folds[s] for s in order}


def our_errors(paths: list[str]) -> dict[str, dict]:
    """image stem -> {fold, err (mean over measured labelled bones, NaN if none), per bone}."""
    out: dict[str, dict] = {}
    variants = set()
    for p in paths:
        for line in Path(p).read_text().splitlines():
            r = json.loads(line)
            variants.add(r["variant"])
            stem = r["case_id"].removeprefix("graz-")
            bones = {b: r[f"err_{b}"] for b in BONES if r.get(f"label_{b}") is not None}
            got = [e for e in bones.values() if e is not None]
            out[stem] = {
                "fold": r["fold"],
                "err": float(np.mean(got)) if got else math.nan,
                "bones": bones,
            }
    if len(variants) != 1:
        raise ValueError(f"rows mix post-processing variants: {sorted(variants)}")
    return out


def _summary(x: np.ndarray) -> dict:
    ok = x[~np.isnan(x)]
    return {
        "n_images": int(len(x)),
        "n_measured": int(len(ok)),
        "image_coverage": round(len(ok) / len(x), 4) if len(x) else None,
        "mean": round(float(ok.mean()), 3) if len(ok) else None,
        "median": round(float(np.median(ok)), 3) if len(ok) else None,
        "sd": round(float(ok.std()), 3) if len(ok) else None,
    }


def _bone_coverage(ours: dict[str, dict], stems: list[str]) -> dict:
    out = {}
    for b in BONES:
        lab = [ours[s]["bones"][b] for s in stems if b in ours[s]["bones"]]
        out[b] = [sum(e is not None for e in lab), len(lab)]
    return out


def _paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Images where both sides measured: means, medians, the mean difference with a paired
    bootstrap CI, the Wilcoxon signed-rank p, and Spearman rho (a check that the image order
    lines up: both methods find the same images hard)."""
    both = ~np.isnan(a) & ~np.isnan(b)
    x, y = a[both], b[both]
    d = x - y
    rng = np.random.default_rng(0)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    return {
        "n": int(both.sum()),
        "ours_mean": round(float(x.mean()), 3),
        "theirs_mean": round(float(y.mean()), 3),
        "ours_median": round(float(np.median(x)), 3),
        "theirs_median": round(float(np.median(y)), 3),
        "mean_diff_ours_minus_theirs": round(float(d.mean()), 3),
        "ci95_bootstrap": [round(float(q), 3) for q in np.percentile(boot, [2.5, 97.5])],
        "wilcoxon_p": round(float(stats.wilcoxon(d).pvalue), 4),
        "ours_lower_images": int((d < 0).sum()),
        "spearman_rho": round(float(stats.spearmanr(x, y).statistic), 3),
    }


def geometry_shift(repo: Path, cache_index: Path, stems: list[str]) -> dict:
    """How much the paper's anisotropic resize moves the labelled angles (degrees)."""
    labels, _ = load_labels(repo)
    wh = {it["id"]: it["orig_wh"] for it in json.loads(cache_index.read_text())["items"]}
    deltas = []
    for s in stems:
        by = {(f.bone, f.location): f for f in labels[s]}
        w, h = wh[s]
        sx, sy = PAPER_HW[1] / w, PAPER_HW[0] / h
        for b in BONES:
            p, d = by.get((b, "proximal")), by.get((b, "distal"))
            if p is None or d is None:
                continue
            true = angle_between_deg(_unit(p.p0, p.p1), _unit(d.p0, d.p1))
            u = _unit(p.p0, p.p1) * (sx, sy)
            v = _unit(d.p0, d.p1) * (sx, sy)
            deltas.append(abs(angle_between_deg(u, v) - true))
    a = np.array(deltas)
    return {
        "n_bones": int(len(a)),
        "mean_abs_shift": round(float(a.mean()), 3),
        "max_abs_shift": round(float(a.max()), 3),
        "share_over_0.5deg": round(float((a > 0.5).mean()), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", nargs="+", required=True, help="eval-axis --out JSONL file(s)")
    ap.add_argument("--repo", default="data/raw/rbpe", help="pinned checkout of the paper's repo")
    ap.add_argument("--variant", default="wrist_cv_pipeline_pca", help="their reported method")
    ap.add_argument("--cache", default="data/grazpedwri-448/index.json", help="for orig sizes")
    ap.add_argument("--out", default=None, help="aggregate JSON (safe to commit)")
    args = ap.parse_args()

    repo = Path(args.repo)
    (theirs, fold_of), ours = paper_errors(repo, args.variant), our_errors(args.rows)
    missing = sorted(set(ours) - set(theirs))
    if missing:
        raise ValueError(f"{len(missing)} of our images are not in the paper's folds 1-4")
    if any(o["fold"] != fold_of[s] for s, o in ours.items()):
        raise ValueError("our rows put an image in a different fold than the split CSV")
    folds = sorted({o["fold"] for o in ours.values()})
    stems = [s for s in theirs if s in ours]  # paper order, our folds only
    if len(stems) != sum(fold_of[s] in folds for s in theirs):
        raise ValueError("our rows do not cover every labelled image of their folds")

    a = np.array([ours[s]["err"] for s in stems])
    b = np.array([theirs[s] for s in stems])
    radius_only = np.array(["ulna" not in ours[s]["bones"] for s in stems])
    res = {
        "paper": "Keuth et al. 2026, arXiv 2606.04700; per-image errors from their repo",
        "paper_variant": args.variant,
        "folds": folds,
        "ours": {**_summary(a), "bone_coverage": _bone_coverage(ours, stems)},
        "theirs": _summary(b),
        "paired": _paired(a, b),
        # like for like: images whose only labelled bone is the radius, so neither side's
        # per-image error can mix in (or skip) an ulna
        "paired_radius_only_images": _paired(a[radius_only], b[radius_only]),
        "per_fold": {
            str(k): {
                "ours": _summary(np.array([ours[s]["err"] for s in stems if ours[s]["fold"] == k])),
                "theirs": _summary(np.array([theirs[s] for s in stems if ours[s]["fold"] == k])),
                "bone_coverage": _bone_coverage(ours, [s for s in stems if ours[s]["fold"] == k]),
            }
            for k in folds
        },
        "geometry": geometry_shift(repo, Path(args.cache), stems),
        "notes": [
            "Metric as in the paper: per image the mean |angle error| over labelled bones that "
            "got an angle; images with none are skipped (image_coverage).",
            "The paper's checkpoint is the best segmentation F1 on the held-out fold itself "
            "(best.ckpt monitored on F1/val, val = test fold); ours is the last step, unselected.",
            "The paper measures angles after resizing to 384x224 without keeping the aspect "
            "ratio; we letterbox, so ours are angles in the true geometry (see geometry).",
        ],
    }
    text = json.dumps(res, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
