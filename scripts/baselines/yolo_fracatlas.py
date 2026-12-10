"""Off-the-shelf baseline for T-023 (D-008): Ultralytics YOLO on OUR FracAtlas split and cache.

Exports the 448 px letterboxed cache (data/fracatlas.py) to YOLO format, trains a pretrained
YOLO detector, and scores AP@0.5 on val and test, both on all images and on fractured images
only (the latter is how the FracAtlas paper reports). Same images, boxes and split as our
CenterNet, so the numbers compare directly.

    python scripts/baselines/yolo_fracatlas.py --cache data/fracatlas-448 --out /content/yolo \
        --model yolo11s.pt --epochs 80
Writes <out>/results.json. Needs `pip install ultralytics` (not a project dependency).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def export(cache_root: str, out: Path) -> dict[str, Path]:
    from PIL import Image

    from orthoagent.data.fracatlas import FracAtlasCache

    c = FracAtlasCache(cache_root)
    s = c.size
    lists: dict[str, list[str]] = {}
    for n, it in enumerate(c.items):
        split = it["split"]
        img_p = out / "images" / split / f"{it['id']}.png"
        lab_p = out / "labels" / split / f"{it['id']}.txt"
        img_p.parent.mkdir(parents=True, exist_ok=True)
        lab_p.parent.mkdir(parents=True, exist_ok=True)
        if not img_p.exists():
            Image.fromarray(c.image(n)).save(img_p)
        lines = []
        for x0, y0, x1, y1 in it["boxes_xyxy"]:
            cx, cy, w, h = (x0 + x1) / 2 / s, (y0 + y1) / 2 / s, (x1 - x0) / s, (y1 - y0) / s
            lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        lab_p.write_text("\n".join(lines) + ("\n" if lines else ""))
        lists.setdefault(split, []).append(str(img_p))
        if it["fractured"]:
            lists.setdefault(f"{split}_fractured", []).append(str(img_p))
    files = {}
    for name, paths in lists.items():
        f = out / f"{name}.txt"
        f.write_text("\n".join(paths) + "\n")
        files[name] = f
    return files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/fracatlas-448")
    ap.add_argument("--out", default="/content/yolo")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    from ultralytics import YOLO

    out = Path(args.out)
    files = export(args.cache, out)

    def data_yaml(val_key: str) -> Path:
        y = out / f"data_{val_key}.yaml"
        y.write_text(
            f"path: {out}\ntrain: {files['train']}\nval: {files[val_key]}\nnames:\n  0: fracture\n"
        )
        return y

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml("val")),
        imgsz=448,
        epochs=args.epochs,
        batch=args.batch,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        project=str(out / "runs"),
        name="train",
        exist_ok=True,
        seed=0,
        workers=2,
        verbose=False,
    )
    results = {"model": args.model, "epochs": args.epochs, "imgsz": 448}
    for key in ("val", "val_fractured", "test", "test_fractured"):
        m = model.val(data=str(data_yaml(key)), imgsz=448, split="val", verbose=False)
        results[f"{key}_ap50"] = float(m.box.map50)
        results[f"{key}_ap50_95"] = float(m.box.map)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print("YOLO_RESULTS", json.dumps(results))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
