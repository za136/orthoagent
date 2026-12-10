"""FracAtlas: 4,083 musculoskeletal radiographs, 719 with fractures (T-020).

Source: Abedeen et al., Scientific Data 2023; figshare 10.6084/m9.figshare.22363012 (CC BY 4.0).
Real layout (verified 2026-12-07 from FracAtlas.zip, not from memory):

    FracAtlas/
      dataset.csv           image_id,hand,leg,hip,shoulder,mixed,hardware,multiscan,fractured,
                            fracture_count,frontal,lateral,oblique   (one row per image, 0/1 flags)
      images/Fractured/IMG*.jpg, images/Non_fractured/IMG*.jpg     8-bit grayscale ("L") JPEGs
      Annotations/COCO JSON/COCO_fracture_masks.json   one polygon + bbox [x,y,w,h] per fracture
      Utilities/Fracture Split/{train,valid,test}.csv  official split of the FRACTURED images only

Image sizes vary (mostly 373x454 or 454x373, some 2304x2880). We decode once and store a
letterboxed uint8 cache (IDEAS P-10: the 2-vCPU Colab VMs cannot decode JPEGs fast enough):

    <out>/images.npy   uint8 [N, S, S], letterboxed: scaled to fit S, centred, zero padded
    <out>/masks.npy    uint8 [M, S, S//8] = np.packbits of the union of fracture polygons, for the
                       M fractured images (item["mask_index"] says which row)
    <out>/index.json   per image: id, split, fractured, region, views, hardware, multiscan,
                       original size, scale, pad, boxes_xyxy and polygons (in cache pixels)

Split (D-013): the official split for fractured images (so detection numbers compare with the
paper) + a seeded split of non-fractured images, stratified by region, in the same proportions.
FracAtlas has no patient ids, so images of one patient can land in different splits.

Pure numpy here (Pillow only inside `prepare`), so the agent and tools can import it.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REGIONS = ("hand", "leg", "hip", "shoulder", "mixed")
VIEWS = ("frontal", "lateral", "oblique")
SPLITS = ("train", "val", "test")
_OFFICIAL = {"train": "train.csv", "val": "valid.csv", "test": "test.csv"}


@dataclass(frozen=True)
class SourceRecord:
    image_id: str  # "IMG0000019" (no extension)
    file: str  # path relative to images/, e.g. "Fractured/IMG0000019.jpg"
    fractured: bool
    region: str  # one of REGIONS; "mixed" when several body regions are in view
    views: tuple[str, ...]
    hardware: bool
    multiscan: bool


def read_source(src: str | Path) -> list[SourceRecord]:
    """Rows of dataset.csv as records, in file order."""
    src = Path(src)
    out = []
    with open(src / "dataset.csv", newline="") as f:
        for r in csv.DictReader(f):
            fractured = r["fractured"] == "1"
            regions = [k for k in REGIONS[:4] if r[k] == "1"]
            region = "mixed" if r["mixed"] == "1" or len(regions) != 1 else regions[0]
            stem = r["image_id"].rsplit(".", 1)[0]
            folder = "Fractured" if fractured else "Non_fractured"
            out.append(
                SourceRecord(
                    image_id=stem,
                    file=f"{folder}/{r['image_id']}",
                    fractured=fractured,
                    region=region,
                    views=tuple(v for v in VIEWS if r[v] == "1"),
                    hardware=r["hardware"] == "1",
                    multiscan=r["multiscan"] == "1",
                )
            )
    return out


def read_official_split(src: str | Path) -> dict[str, list[str]]:
    """The dataset authors' split of fractured images: split -> image ids (no extension)."""
    folder = Path(src) / "Utilities" / "Fracture Split"
    out = {}
    for split, name in _OFFICIAL.items():
        with open(folder / name, newline="") as f:
            out[split] = [r["image_id"].rsplit(".", 1)[0] for r in csv.DictReader(f)]
    return out


def make_split(
    records: list[SourceRecord], official: dict[str, list[str]], *, seed: int = 0
) -> dict[str, list[str]]:
    """Official split for fractured images; seeded, region-stratified split for the rest.

    Non-fractured images get the same train/val/test proportions as the official split.
    Pure function of (records, official, seed): the committed file can always be re-derived.
    """
    n_off = {s: len(official[s]) for s in SPLITS}
    total = sum(n_off.values())
    frac = {s: n_off[s] / total for s in SPLITS}
    split: dict[str, list[str]] = {s: sorted(official[s]) for s in SPLITS}
    assigned = {i for ids in official.values() for i in ids}
    rng = np.random.default_rng(seed)
    for region in REGIONS:
        ids = sorted(
            r.image_id
            for r in records
            if r.region == region and not r.fractured and r.image_id not in assigned
        )
        ids = [ids[i] for i in rng.permutation(len(ids))]
        n_val = round(len(ids) * frac["val"])
        n_test = round(len(ids) * frac["test"])
        split["val"] += ids[:n_val]
        split["test"] += ids[n_val : n_val + n_test]
        split["train"] += ids[n_val + n_test :]
    # A fractured image missing from the official split (should not happen) goes to train.
    for r in records:
        if r.fractured and r.image_id not in assigned:
            split["train"].append(r.image_id)
    return {s: sorted(split[s]) for s in SPLITS}


def letterbox_params(w: int, h: int, size: int) -> tuple[float, int, int, int, int]:
    """-> (scale, new_w, new_h, pad_x, pad_y) to fit (w, h) into size x size, centred."""
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    return scale, nw, nh, (size - nw) // 2, (size - nh) // 2


def blank_truncated_tail(arr: np.ndarray, fill: int = 128) -> np.ndarray:
    """Zero the bottom rows that Pillow filled with flat gray for a truncated JPEG.

    All 59 truncated FracAtlas JPEGs are non-fractured, so a gray band would be a label
    shortcut a classifier can learn. Black matches the letterbox padding instead.
    """
    out = arr.copy()
    for y in range(arr.shape[0] - 1, -1, -1):
        if (arr[y] == fill).mean() < 0.5:
            break
        out[y] = 0
    return out


def _coco_by_image(src: Path) -> dict[str, list[dict]]:
    coco = json.loads((src / "Annotations" / "COCO JSON" / "COCO_fracture_masks.json").read_text())
    names = {im["id"]: im["file_name"].rsplit(".", 1)[0] for im in coco["images"]}
    out: dict[str, list[dict]] = {}
    for a in coco["annotations"]:
        out.setdefault(names[a["image_id"]], []).append(a)
    return out


def prepare(
    src: str | Path,
    out: str | Path,
    *,
    size: int = 448,
    split: dict[str, list[str]] | None = None,
    limit: int | None = None,
) -> dict:
    """Decode, letterbox and cache FracAtlas under `out`. Returns a summary dict.

    split: image id lists per split (default: make_split). limit: first N images (tests).
    """
    from PIL import Image, ImageDraw, ImageFile  # only preprocessing needs Pillow

    src, out = Path(src), Path(out)
    records = read_source(src)[:limit]
    if split is None:
        split = make_split(records, read_official_split(src))
    where = {i: s for s, ids in split.items() for i in ids}
    anns = _coco_by_image(src)

    out.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(
        out / "images.npy.tmp", mode="w+", dtype=np.uint8, shape=(len(records), size, size)
    )
    masks: list[np.ndarray] = []
    items = []
    for n, r in enumerate(records):
        truncated = False
        try:
            im = Image.open(src / "images" / r.file).convert("L")
        except OSError:  # a few real JPEGs end early by some bytes: decode what is there, flag it
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            try:
                im = Image.open(src / "images" / r.file).convert("L")
            finally:
                ImageFile.LOAD_TRUNCATED_IMAGES = False
            truncated = True
        if truncated:
            im = Image.fromarray(blank_truncated_tail(np.asarray(im)))
        w, h = im.size
        scale, nw, nh, px, py = letterbox_params(w, h, size)
        canvas = np.zeros((size, size), dtype=np.uint8)
        canvas[py : py + nh, px : px + nw] = np.asarray(
            im.resize((nw, nh), Image.Resampling.BILINEAR, reducing_gap=3.0)
        )
        images[n] = canvas

        boxes, polys = [], []
        for a in anns.get(r.image_id, []):
            x, y, bw, bh = a["bbox"]
            boxes.append(
                [round(x * scale + px, 2), round(y * scale + py, 2)]
                + [round((x + bw) * scale + px, 2), round((y + bh) * scale + py, 2)]
            )
            for poly in a["segmentation"]:
                pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2) * scale + (px, py)
                polys.append([round(float(v), 2) for v in pts.ravel()])
        mask_index = None
        if r.fractured and polys:
            m = Image.new("L", (size, size), 0)
            draw = ImageDraw.Draw(m)
            for p in polys:
                if len(p) >= 6:
                    draw.polygon(p, fill=1)
            mask_index = len(masks)
            masks.append(np.packbits(np.asarray(m, dtype=bool), axis=1))
        items.append(
            {
                "id": r.image_id,
                "file": r.file,
                "split": where.get(r.image_id, "train"),
                "fractured": r.fractured,
                "region": r.region,
                "views": list(r.views),
                "hardware": r.hardware,
                "multiscan": r.multiscan,
                "orig_wh": [w, h],
                "scale": scale,
                "pad_xy": [px, py],
                "boxes_xyxy": boxes,
                "polygons": polys,
                "mask_index": mask_index,
                "truncated_jpeg": truncated,
            }
        )
    images.flush()
    del images
    (out / "images.npy.tmp").replace(out / "images.npy")
    packed = np.stack(masks) if masks else np.zeros((0, size, math.ceil(size / 8)), dtype=np.uint8)
    np.save(out / "masks.npy", packed)
    index = {"dataset": "fracatlas", "version": 1, "size": size, "items": items}
    (out / "index.json").write_text(json.dumps(index))
    counts = {s: sum(it["split"] == s for it in items) for s in SPLITS}
    pos = {s: sum(it["split"] == s and it["fractured"] for it in items) for s in SPLITS}
    return {
        "n": len(items),
        "size": size,
        "per_split": counts,
        "fractured_per_split": pos,
        "truncated_jpegs": [it["id"] for it in items if it["truncated_jpeg"]],
    }


class FracAtlasCache:
    """Read access to a prepared cache. Images are memory-mapped (no full load into RAM)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        index = json.loads((self.root / "index.json").read_text())
        self.size: int = index["size"]
        self.items: list[dict] = index["items"]
        self.images = np.load(self.root / "images.npy", mmap_mode="r")
        self.masks = np.load(self.root / "masks.npy", mmap_mode="r")
        self._by_id = {it["id"]: n for n, it in enumerate(self.items)}

    def indices(self, split: str) -> list[int]:
        return [n for n, it in enumerate(self.items) if it["split"] == split]

    def position(self, image_id: str) -> int:
        return self._by_id[image_id]

    def image(self, n: int) -> np.ndarray:
        """uint8 (S, S)."""
        return np.asarray(self.images[n])

    def mask(self, n: int) -> np.ndarray:
        """bool (S, S): union of fracture polygons; all False for images without one."""
        k = self.items[n]["mask_index"]
        if k is None:
            return np.zeros((self.size, self.size), dtype=bool)
        return np.unpackbits(np.asarray(self.masks[k]), axis=1, count=self.size).astype(bool)


def ensure_cache(root: str | Path, hub_dataset: str | None = None) -> Path:
    """Return root if the cache exists; else download it from an HF dataset repo.

    hub_dataset: "<user>/<repo>/<subfolder>", e.g. "Zainul123/orthoagent-data/fracatlas-448".
    """
    root = Path(root)
    if (root / "index.json").exists():
        return root
    if not hub_dataset:
        raise FileNotFoundError(
            f"no FracAtlas cache at {root}; run `orthoagent prep-fracatlas` or set data.hub_dataset"
        )
    from huggingface_hub import snapshot_download

    user, repo, sub = hub_dataset.split("/", 2)
    tmp = root.parent / f".{root.name}.download"
    snapshot_download(
        f"{user}/{repo}", repo_type="dataset", allow_patterns=[f"{sub}/*"], local_dir=tmp
    )
    (tmp / sub).replace(root)
    return root
