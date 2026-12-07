"""OAIZIB-CM: 507 knee MRIs (3D DESS) with femur, tibia and cartilage labels (T-040).

Source: HF dataset `YongchengYAO/OAIZIB-CM` (CC BY-NC 4.0; cite CartiMorph, Yao et al. 2024 and
OAI-ZIB, Ambellan et al. 2019). Real layout (verified 2026-12-07 from the HF repo, not memory):

    imagesTr.zip -> imagesTr/oaizib_XXX_0000.nii.gz   404 training images, int16
    labelsTr.zip -> labelsTr/oaizib_XXX.nii.gz        uint8: 0 bg, 1 femur, 2 femoral cart.,
                                                      3 tibia, 4 medial tib. cart., 5 lateral
    imagesTs.zip, labelsTs.zip                        103 test cases, same format
    info.zip -> info/kneeSideInfo.csv                 "oaizib_XXX.nii.gz,right" (all 507 right)

Every volume is (160, 384, 384), RAS orientation, spacing (0.7, 0.3646, 0.3646) mm: axis 0 is
left-right (sagittal slices), axes 1-2 are anterior and superior.

Cache (built by `prepare`, works from the zips directly, resumable per case):
    <out>/images/<id>.npy   uint8: int16 intensities clipped at the volume's 99.5th percentile
                            and scaled to 0..255 (per-volume normalisation)
    <out>/labels/<id>.npy   uint8 labels as above
    <out>/index.json        id, split, shape, spacing, clip value

Split (D-014): the dataset's own train/test split; val = a seeded 10% of the train cases.
"""

from __future__ import annotations

import gzip
import json
import zipfile
from pathlib import Path

import numpy as np

LABELS = {
    0: "background",
    1: "femur",
    2: "femoral_cartilage",
    3: "tibia",
    4: "medial_tibial_cartilage",
    5: "lateral_tibial_cartilage",
}
CARTILAGE = (2, 4, 5)


def case_ids_from_zip(zpath: str | Path, folder: str) -> list[str]:
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.startswith(folder + "/") and n.endswith(".nii.gz")]
    return sorted(Path(n).name.split(".")[0].removesuffix("_0000") for n in names)


def make_split(train_ids: list[str], test_ids: list[str], *, val_frac: float = 0.1, seed: int = 0):
    rng = np.random.default_rng(seed)
    ids = sorted(train_ids)
    perm = [ids[i] for i in rng.permutation(len(ids))]
    n_val = round(len(ids) * val_frac)
    return {"train": sorted(perm[n_val:]), "val": sorted(perm[:n_val]), "test": sorted(test_ids)}


def _read_nifti(z: zipfile.ZipFile, member: str):
    import nibabel as nib  # optional dependency: extra "knee"

    raw = z.read(member)
    img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
    return np.asarray(img.dataobj), tuple(float(s) for s in img.header.get_zooms()[:3])


def normalise(vol: np.ndarray, pct: float = 99.5) -> tuple[np.ndarray, float]:
    clip = float(np.percentile(vol, pct))
    clip = clip if clip > 0 else 1.0
    return (np.clip(vol, 0, clip) / clip * 255.0 + 0.5).astype(np.uint8), clip


def prepare(
    src: str | Path,
    out: str | Path,
    *,
    split: dict[str, list[str]] | None = None,
    limit: int | None = None,
    progress=None,
) -> dict:
    """Build the uint8 cache from the four zips in `src`. Skips cases already cached."""
    src, out = Path(src), Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    tr = case_ids_from_zip(src / "labelsTr.zip", "labelsTr")
    ts = case_ids_from_zip(src / "labelsTs.zip", "labelsTs")
    split = split or make_split(tr, ts)
    where = {i: s for s, ids in split.items() for i in ids}
    items = []
    for kind, ids in (("Tr", tr), ("Ts", ts)):
        ids = ids[:limit] if limit else ids
        with (
            zipfile.ZipFile(src / f"images{kind}.zip") as zi,
            zipfile.ZipFile(src / f"labels{kind}.zip") as zl,
        ):
            for cid in ids:
                ip, lp = out / "images" / f"{cid}.npy", out / "labels" / f"{cid}.npy"
                meta_p = out / "images" / f"{cid}.json"
                if not (ip.exists() and lp.exists() and meta_p.exists()):
                    vol, spacing = _read_nifti(zi, f"images{kind}/{cid}_0000.nii.gz")
                    lab, lspacing = _read_nifti(zl, f"labels{kind}/{cid}.nii.gz")
                    if vol.shape != lab.shape:
                        raise ValueError(f"{cid}: image {vol.shape} != label {lab.shape}")
                    img, clip = normalise(vol)
                    np.save(ip.with_suffix(".tmp.npy"), img)
                    np.save(lp.with_suffix(".tmp.npy"), lab.astype(np.uint8))
                    ip.with_suffix(".tmp.npy").replace(ip)
                    lp.with_suffix(".tmp.npy").replace(lp)
                    meta_p.write_text(json.dumps({"spacing": spacing, "clip": clip}))
                meta = json.loads(meta_p.read_text())
                items.append(
                    {
                        "id": cid,
                        "split": where[cid],
                        "shape": list(np.load(ip, mmap_mode="r").shape),
                        "spacing": meta["spacing"],
                        "clip": meta["clip"],
                    }
                )
                if progress:
                    progress(f"{cid} {where[cid]}")
    (out / "index.json").write_text(
        json.dumps({"dataset": "oaizib-cm", "version": 1, "labels": LABELS, "items": items})
    )
    return {s: sum(it["split"] == s for it in items) for s in ("train", "val", "test")}


class OAIZIBCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.items: list[dict] = json.loads((self.root / "index.json").read_text())["items"]
        self._by_id = {it["id"]: n for n, it in enumerate(self.items)}

    def indices(self, split: str) -> list[int]:
        return [n for n, it in enumerate(self.items) if it["split"] == split]

    def position(self, case_id: str) -> int:
        return self._by_id[case_id]

    def image(self, n: int, mmap: bool = True) -> np.ndarray:
        return np.load(
            self.root / "images" / f"{self.items[n]['id']}.npy", mmap_mode="r" if mmap else None
        )

    def label(self, n: int, mmap: bool = True) -> np.ndarray:
        return np.load(
            self.root / "labels" / f"{self.items[n]['id']}.npy", mmap_mode="r" if mmap else None
        )

    def spacing(self, n: int) -> tuple[float, float, float]:
        return tuple(self.items[n]["spacing"])


def ensure_cache(
    root: str | Path, hub_source: str | None = None, split: dict | None = None, progress=None
) -> Path:
    """Return root if the cache exists. Otherwise, from the Hugging Face Hub:
    "<user>/<repo>/<subfolder>"  download OUR prepared cache (Zainul123/orthoagent-data/oaizib-u8)
    "<user>/<repo>"              download the source zips (YongchengYAO/OAIZIB-CM) and build it."""
    root = Path(root)
    if (root / "index.json").exists():
        return root
    if not hub_source:
        raise FileNotFoundError(f"no OAIZIB cache at {root}; set data.hub_dataset or prepare it")
    from huggingface_hub import snapshot_download

    parts = hub_source.split("/", 2)
    if len(parts) == 3:
        tmp = root.parent / f".{root.name}.download"
        snapshot_download(
            f"{parts[0]}/{parts[1]}",
            repo_type="dataset",
            allow_patterns=[f"{parts[2]}/*", f"{parts[2]}/**"],
            local_dir=tmp,
            max_workers=16,
        )
        root.parent.mkdir(parents=True, exist_ok=True)
        (tmp / parts[2]).replace(root)
        return root
    raw = root.parent / f"{root.name}-src"
    snapshot_download(hub_source, repo_type="dataset", allow_patterns=["*.zip"], local_dir=raw)
    prepare(raw, root, split=split, progress=progress)
    return root


def foreground_index(label: np.ndarray, classes=CARTILAGE, max_points: int = 20000, seed: int = 0):
    """Up to max_points voxel coordinates of the given classes (for cartilage-biased patches)."""
    pts = np.argwhere(np.isin(label, classes))
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(seed).choice(len(pts), max_points, replace=False)]
    return pts
