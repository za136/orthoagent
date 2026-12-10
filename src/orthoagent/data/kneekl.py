"""Knee X-ray Kellgren-Lawrence (KL) grades 0-4 (T-044).

Source: Chen, Pingjun (2018), "Knee Osteoarthritis Severity Grading Dataset", Mendeley Data V1,
doi:10.17632/56rmx5bjcr.1, CC BY 4.0, built from the Osteoarthritis Initiative (OAI). Mirrored on
Kaggle as `shashwatwork/knee-osteoarthritis-dataset-with-severity` (same CC BY 4.0). Real layout
of the zip (verified 2026-12-08):

    {train,val,test}/{0..4}/<OAI patient id><L|R>.png    224x224 grayscale knee crops
    auto_test/{0..4}/<OAI patient id>_<1|2>.png
    train 5778 / val 826 / test 1656 / auto_test 1526 images (2889 / 413 / 828 / 811 patients)

train/val/test share no patient (both knees of a patient sit in the same split; checked
2026-12-08 on the 7-digit OAI id with the side suffix stripped), so the split is patient-level
and we keep it (D-018). `auto_test` is NOT independent: all its 811 patients are test patients;
it holds the test knees as cropped by the authors' automatic detector. Use it only as "same knees,
automatic crops", never as a second test set.

Cache (`prepare`, straight from the zip): images.npy uint8 [N, 224, 224] + index.json with
per-item id ("kneexr-<split>-<stem>"), split, kl, file.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test", "auto_test")
GRADES = {
    0: "none",
    1: "doubtful",
    2: "minimal",
    3: "moderate",
    4: "severe",
}


def prepare(src_zip: str | Path, out: str | Path, size: int = 224) -> dict[str, int]:
    from PIL import Image

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src_zip) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".png") and n.split("/")[0] in SPLITS)
        images = np.lib.format.open_memmap(
            out / "images.npy.tmp", mode="w+", dtype=np.uint8, shape=(len(names), size, size)
        )
        items = []
        for i, name in enumerate(names):
            split, kl, fname = name.split("/")[-3:]
            im = Image.open(io.BytesIO(z.read(name))).convert("L")
            if im.size != (size, size):
                im = im.resize((size, size), Image.BILINEAR)
            images[i] = np.asarray(im, np.uint8)
            stem = fname.rsplit(".", 1)[0]
            items.append(
                {"id": f"kneexr-{split}-{stem}", "split": split, "kl": int(kl), "file": name}
            )
        images.flush()
        del images
    (out / "images.npy.tmp").replace(out / "images.npy")
    (out / "index.json").write_text(
        json.dumps({"dataset": "knee-kl-chen2018", "version": 1, "size": size, "items": items})
    )
    return {s: sum(it["split"] == s for it in items) for s in SPLITS}


class KneeKLCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        idx = json.loads((self.root / "index.json").read_text())
        self.items: list[dict] = idx["items"]
        self.size: int = idx["size"]
        self._images = np.load(self.root / "images.npy", mmap_mode="r")
        self._by_id = {it["id"]: n for n, it in enumerate(self.items)}

    def indices(self, split: str) -> list[int]:
        return [n for n, it in enumerate(self.items) if it["split"] == split]

    def position(self, case_id: str) -> int:
        return self._by_id[case_id]

    def image(self, n: int) -> np.ndarray:
        return self._images[n]


def ensure_cache(root: str | Path, hub_dataset: str | None = None) -> Path:
    """root if the cache exists, else download "<user>/<repo>/<subfolder>" from the HF Hub."""
    root = Path(root)
    if (root / "index.json").exists():
        return root
    if not hub_dataset:
        raise FileNotFoundError(f"no knee KL cache at {root}; run `orthoagent prep-kneekl`")
    from huggingface_hub import snapshot_download

    user, repo, sub = hub_dataset.split("/", 2)
    tmp = root.parent / f".{root.name}.download"
    snapshot_download(
        f"{user}/{repo}", repo_type="dataset", allow_patterns=[f"{sub}/*"], local_dir=tmp
    )
    root.parent.mkdir(parents=True, exist_ok=True)
    (tmp / sub).replace(root)
    return root
