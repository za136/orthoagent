"""T-036 (external review F-03): are there near-duplicate images across the FracAtlas split?

FracAtlas has no patient ids and our negatives were split at random (D-013), so the same
radiograph (or a re-exposure of it) could sit in train and test and inflate test numbers.
This audit: every cached image -> 32x32 block mean -> zero-mean unit vector; cosine similarity of
all pairs; report pairs above thresholds by split pair, save a contact sheet of the closest
cross-split pairs to eyeball, and re-score the stored T-021 test predictions without the test
images that have a near-duplicate in train/val.

    uv run python scripts/analysis/fracatlas_dups.py [--cache data/fracatlas-448] \
        [--out docs/experiments/T-036]
Exact duplicates (identical bytes) are counted separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from orthoagent.train.tasks import binary_auroc


def embed(images: np.ndarray, grid: int = 32, chunk: int = 256) -> np.ndarray:
    n, s, _ = images.shape
    b = s // grid
    out = np.empty((n, grid * grid), np.float32)
    for i in range(0, n, chunk):
        x = images[i : i + chunk, : b * grid, : b * grid].astype(np.float32)
        x = x.reshape(len(x), grid, b, grid, b).mean((2, 4)).reshape(len(x), -1)
        x -= x.mean(1, keepdims=True)
        out[i : i + chunk] = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/fracatlas-448")
    ap.add_argument("--out", default="docs/experiments/T-036")
    ap.add_argument("--thresholds", default="0.95,0.97,0.99")
    a = ap.parse_args()
    cache, out = Path(a.cache), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = json.loads((cache / "index.json").read_text())["items"]
    images = np.load(cache / "images.npy", mmap_mode="r")
    ids = [it["id"] for it in items]
    split = np.array([it["split"] for it in items])
    label = np.array([int(it["fractured"]) for it in items])

    digests = Counter(hashlib.sha1(np.ascontiguousarray(im).tobytes()).hexdigest() for im in images)
    exact = sum(c - 1 for c in digests.values() if c > 1)

    e = embed(images)
    sim = e @ e.T
    np.fill_diagonal(sim, -1)
    iu = np.triu_indices(len(e), 1)
    flat = sim[iu]
    report: dict = {"n_images": len(e), "exact_duplicate_images": exact, "thresholds": {}}
    for t in map(float, a.thresholds.split(",")):
        sel = flat >= t
        pairs = Counter(
            "-".join(sorted((split[i], split[j]))) for i, j in zip(iu[0][sel], iu[1][sel])
        )
        best = sim.copy()
        np.fill_diagonal(best, -1)
        other = (split[:, None] != split[None, :]) & (split[None, :] != "test")
        leak_test = [
            i for i in np.where(split == "test")[0] if (best[i] * other[i] >= t).any()
        ]
        report["thresholds"][str(t)] = {
            "pairs_by_split": dict(pairs),
            "test_images_with_trainval_neighbour": len(leak_test),
            "of_which_fractured": int(label[leak_test].sum()) if leak_test else 0,
            "_leak_ids": [ids[i] for i in leak_test],
        }

    # closest cross-split pairs (test vs train/val), for eyeballing
    cross = (split[:, None] == "test") & np.isin(split, ["train", "val"])[None, :]
    cs = np.where(cross, sim, -1)
    top = np.dstack(np.unravel_index(np.argsort(cs, axis=None)[::-1][:12], cs.shape))[0]
    rows = []
    for i, j in top:
        rows.append(np.hstack([images[i][::2, ::2], images[j][::2, ::2]]))
        report.setdefault("closest_test_trainval", []).append(
            {"test": ids[i], "other": ids[j], "other_split": split[j], "cos": float(cs[i, j]),
             "labels": [int(label[i]), int(label[j])]}  # fmt: skip
        )
    from PIL import Image

    sheet = np.vstack([np.hstack(rows[k : k + 3]) for k in range(0, len(rows), 3)])
    Image.fromarray(sheet).save(out / "closest_pairs.png")

    # re-score stored test predictions without the leaked test images
    for name in ("r18", "convnext"):
        p = Path(f"docs/experiments/T-021/{name}-test.jsonl")
        if not p.exists():
            continue
        preds = [json.loads(line) for line in p.read_text().splitlines()]
        s, y = np.array([r["score"] for r in preds]), np.array([r["label"] for r in preds])
        res = {"all": {"n": len(y), "auroc": binary_auroc(s, y)}}
        for t, r in report["thresholds"].items():
            keep = np.array([q["id"] not in set(r["_leak_ids"]) for q in preds])
            res[f"without_leak@{t}"] = {"n": int(keep.sum()), "auroc": binary_auroc(s[keep], y[keep])}
        report.setdefault("t021_test_auroc", {})[name] = res
    for r in report["thresholds"].values():
        r["leak_ids"] = r.pop("_leak_ids")
    (out / "near_duplicates.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "closest_test_trainval"}, indent=1)[:4000])


if __name__ == "__main__":
    main()
