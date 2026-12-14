"""GRAZPEDWRI-DX (T-022): paediatric wrist radiographs for pretraining the fracture models.

Source: figshare 14825193 (Nagy et al., Scientific Data 2022, doi:10.1038/s41597-022-01328-z),
dataset licence CC BY 4.0 (stated in the paper). Layout verified 2026-12-09:

    dataset.csv              one row per image: filestem, patient_id, age, laterality,
                             projection (1 AP, 2 lateral, 3 oblique), fracture_visible ("1" or
                             empty), metal, pixel_spacing, ...
    folder_structure.zip     yolov5/labels/<filestem>.txt (class 3 = fracture, meta.yaml),
                             supervisely/, pascalvoc/ annotations
    images_part{1..4}.zip    the PNGs (~16 GB)

20,327 images of 6,091 patients aged 0.2-19 (median 11): open growth plates, unlike adult
FracAtlas, so pretraining on it is an ablation (T-022 measures gain or loss), never assumed
useful. 67% of images show a fracture (FracAtlas: 18%). Patient ids exist, so the split is by
patient (docs/modules/A_fracture_xray.md). Only train/val: the test set that matters is
FracAtlas test.

Cache (`prepare`, verified on the real files 2026-12-10): the PNGs are 16-bit ("I;16") and use
the full 0-65535 range, so 8 bits = the top byte (the images' own window, no re-windowing). Same
contract as the FracAtlas cache (FracAtlasCache reads it): images.npy uint8 [N, S, S]
letterboxed, masks.npy (empty: GRAZ has boxes, no polygons), index.json. Region is "hand" in
FracAtlas's taxonomy (wrist + distal forearm). Per item also: patient, age, laterality,
projection, pixel_spacing_mm and mm_per_px (the same spacing in cache pixels), all YOLO objects
by class name, and for the D-023 images the fragment axes (cache pixels) + their CV fold.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from orthoagent.data.fracatlas import letterbox_params
from orthoagent.data.fracture_axes import FragmentAxis

# yolov5/meta.yaml of the dataset, in class-index order (verified 2026-12-10)
YOLO_CLASSES = (
    "boneanomaly", "bonelesion", "foreignbody", "fracture", "metal",
    "periostealreaction", "pronatorsign", "softtissue", "text",
)  # fmt: skip
VIEWS = {1: ["frontal"], 2: ["lateral"], 3: ["oblique"]}


def read_index(csv_path: str | Path) -> list[dict]:
    """dataset.csv -> one dict per image (id = filestem), in file order."""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        return [
            {
                "id": r["filestem"],
                "patient": int(r["patient_id"]),
                "fractured": r["fracture_visible"].strip() == "1",
                "age": float(r["age"]),
                "laterality": r["laterality"],
                "projection": int(r["projection"]) if r["projection"] else None,
                "metal": r["metal"].strip() == "1",
                "pixel_spacing_mm": float(r["pixel_spacing"]) if r["pixel_spacing"] else None,
                "ao": (r.get("ao_classification") or "").strip() or None,
            }
            for r in csv.DictReader(f)
        ]


# AO paediatric (PCCF) codes: bone 2 = forearm, segment 1-3, then r(adius) or u(lna); no letter
# means both bones, e.g. "23r-M/3.1; 23u-E/7" or "23-M/3.1". Other bones (7x = hand) never match.
_AO_FOREARM = re.compile(r"(?<![0-9])2[123]([ru]?)-")


def ao_bones(code: str | None) -> set[str]:
    """The forearm bones a GRAZPEDWRI-DX AO code names as fractured (A-x15)."""
    out: set[str] = set()
    for m in _AO_FOREARM.finditer(code or ""):
        out |= {"r": {"radius"}, "u": {"ulna"}}.get(m.group(1), {"radius", "ulna"})
    return out


def add_ao_codes(cache_dir: str | Path, csv_path: str | Path) -> int:
    """Patch the AO code into an existing cache's index.json (the field came after the T-026
    cache was built; rebuilding means decoding ~16 GB of PNGs). Returns the items patched."""
    from orthoagent.core.fsutil import atomic_write_text

    path = Path(cache_dir) / "index.json"
    index = json.loads(path.read_text())
    ao = {it["id"]: it["ao"] for it in read_index(csv_path)}
    missing = [it["id"] for it in index["items"] if it["id"] not in ao]
    if missing:
        raise ValueError(f"{len(missing)} cache items not in {csv_path}, e.g. {missing[:3]}")
    for it in index["items"]:
        it["ao"] = ao[it["id"]]
    atomic_write_text(path, json.dumps(index))
    return len(index["items"])


def patient_split(items: list[dict], *, val_frac: float = 0.15, seed: int = 0) -> dict[str, str]:
    """image id -> "train" | "val"; every image of a patient lands in the same split. Seeded:
    the sorted patient ids are permuted and the first round(val_frac * n_patients) are val."""
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")
    patients = sorted({it["patient"] for it in items})
    order = np.random.default_rng(seed).permutation(len(patients))
    val = {patients[i] for i in order[: round(val_frac * len(patients))]}
    return {it["id"]: "val" if it["patient"] in val else "train" for it in items}


def to_uint8(arr: np.ndarray) -> np.ndarray:
    """16-bit -> 8-bit by the top byte (the PNGs use the full 16-bit range); 8-bit unchanged."""
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        return (arr >> 8).astype(np.uint8)
    raise ValueError(f"unexpected pixel type {arr.dtype}")


def read_yolo_labels(folder_structure_zip: str | Path) -> dict[str, list[tuple]]:
    """image stem -> [(class, cx, cy, w, h)] (normalised to the original image size)."""
    out: dict[str, list] = {}
    with zipfile.ZipFile(folder_structure_zip) as z:
        for name in z.namelist():
            if not (name.startswith("yolov5/labels/") and name.endswith(".txt")):
                continue
            rows = []
            for line in z.read(name).decode().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    rows.append((int(parts[0]), *(float(v) for v in parts[1:])))
            out[Path(name).stem] = rows
    return out


_ZIPS: dict[str, zipfile.ZipFile] = {}  # per process: open image archives (workers reopen)


def _load_resized(task: tuple[str, str, int]) -> tuple[np.ndarray, tuple[int, int]]:
    """(zip path, member, size) -> (letterboxed uint8 [size, size], original (w, h))."""
    from PIL import Image

    zpath, member, size = task
    z = _ZIPS.get(zpath)
    if z is None:
        z = _ZIPS[zpath] = zipfile.ZipFile(zpath)
    arr = to_uint8(np.asarray(Image.open(io.BytesIO(z.read(member)))))
    h, w = arr.shape
    _, nw, nh, px, py = letterbox_params(w, h, size)
    small = Image.fromarray(arr).resize((nw, nh), Image.Resampling.BILINEAR, reducing_gap=3.0)
    canvas = np.zeros((size, size), dtype=np.uint8)
    canvas[py : py + nh, px : px + nw] = np.asarray(small)
    return canvas, (w, h)


def prepare(
    src: str | Path,
    out: str | Path,
    *,
    size: int = 448,
    val_frac: float = 0.15,
    seed: int = 0,
    split: dict[str, str] | None = None,
    axes: dict[str, list[FragmentAxis]] | None = None,
    folds: dict[str, int] | None = None,
    limit: int | None = None,
    workers: int = 0,
) -> dict:
    """Decode, letterbox and cache GRAZPEDWRI-DX under `out`. Returns a summary dict.

    split: image id -> "train" | "val" (default: patient_split(val_frac, seed)).
    axes/folds: the D-023 fragment axes (original pixels) and CV folds, stored per item.
    workers > 0 decodes PNGs in that many processes (order is kept)."""
    src, out = Path(src), Path(out)
    items = read_index(src / "dataset.csv")[:limit]
    if split is None:
        split = patient_split(items, val_frac=val_frac, seed=seed)
    labels = read_yolo_labels(src / "folder_structure.zip")
    where: dict[str, str] = {}
    for zpath in sorted(src.glob("images_part*.zip")):
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():
                if name.endswith(".png"):
                    where[Path(name).stem] = str(zpath)
    missing = [it["id"] for it in items if it["id"] not in where]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing from the zips, e.g. {missing[:3]}")
    axes, folds = axes or {}, folds or {}

    out.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(
        out / "images.npy.tmp", mode="w+", dtype=np.uint8, shape=(len(items), size, size)
    )
    tasks = [(where[it["id"]], f"{it['id']}.png", size) for it in items]
    if workers > 0:
        import multiprocessing as mp

        pool = mp.get_context("spawn").Pool(workers)
        decoded = pool.imap(_load_resized, tasks, chunksize=16)
    else:
        pool, decoded = None, map(_load_resized, tasks)
    records = []
    try:
        for n, (it, (canvas, (w, h))) in enumerate(zip(items, decoded, strict=True)):
            images[n] = canvas
            scale, _, _, px, py = letterbox_params(w, h, size)
            objects = []
            for cls, cx, cy, bw, bh in labels.get(it["id"], []):
                x0, y0 = (cx - bw / 2) * w * scale + px, (cy - bh / 2) * h * scale + py
                x1, y1 = (cx + bw / 2) * w * scale + px, (cy + bh / 2) * h * scale + py
                xyxy = [round(v, 2) for v in (x0, y0, x1, y1)]
                objects.append({"cls": YOLO_CLASSES[cls], "xyxy": xyxy})
            spacing = it["pixel_spacing_mm"]
            rec = {
                "id": it["id"],
                "split": split[it["id"]],
                "fractured": it["fractured"],
                "region": "hand",
                "views": VIEWS.get(it["projection"], []),
                "hardware": it["metal"],
                "multiscan": False,
                "orig_wh": [w, h],
                "scale": scale,
                "pad_xy": [px, py],
                "boxes_xyxy": [o["xyxy"] for o in objects if o["cls"] == "fracture"],
                "polygons": [],
                "mask_index": None,
                "objects": objects,
                "patient": it["patient"],
                "age": it["age"],
                "laterality": it["laterality"],
                "projection": it["projection"],
                "pixel_spacing_mm": spacing,
                "mm_per_px": spacing / scale if spacing else None,
                "ao": it["ao"],
            }
            if it["id"] in axes:
                rec["axes"] = [
                    {"bone": a.bone, "location": a.location, "p0": list(a.p0), "p1": list(a.p1)}
                    for a in (f.scaled(scale, (px, py)) for f in axes[it["id"]])
                ]
                rec["axis_fold"] = folds.get(it["id"])
            records.append(rec)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    images.flush()
    del images
    (out / "images.npy.tmp").replace(out / "images.npy")
    np.save(out / "masks.npy", np.zeros((0, size, -(-size // 8)), dtype=np.uint8))
    index = {"dataset": "grazpedwri", "version": 1, "size": size, "items": records}
    (out / "index.json").write_text(json.dumps(index))
    per_split = {s: sum(r["split"] == s for r in records) for s in ("train", "val")}
    return {
        "n": len(records),
        "size": size,
        "per_split": per_split,
        "fractured_per_split": {
            s: sum(r["split"] == s and r["fractured"] for r in records) for s in per_split
        },
        "fractured_without_box": sum(r["fractured"] and not r["boxes_xyxy"] for r in records),
        "box_without_fractured": sum(not r["fractured"] and bool(r["boxes_xyxy"]) for r in records),
        "with_axes": sum("axes" in r for r in records),
        "axes_not_found": sorted(set(axes) - {r["id"] for r in records}),
    }
