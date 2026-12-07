"""torch Dataset wrappers. Every dataset returns dicts with the same keys per task.

Classification batch contract: {"image": float32 [1, H, W] in [0, 1], "label": int64 scalar},
optionally "region": int64 (index into the dataset's region names, for per-region metrics).
Segmentation adds "mask": float32 [1, H, W] in {0, 1}. Detection targets: see data/centernet.py.
A new dataset (FracAtlas, GRAZPEDWRI-DX, ...) only has to honour this contract; the trainer
and models never change. See docs/ARCHITECTURE.md "Adding a dataset".

Datasets with random augmentation expose set_epoch(e); the trainer calls it before building each
epoch's DataLoader, so augmentation is a pure function of (seed, epoch, index).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from orthoagent.core.config import DataConfig
from orthoagent.data.augment import (
    AugParams,
    forward_matrix,
    intensity,
    sample_params,
    transform_boxes,
    warp,
)
from orthoagent.data.fracatlas import REGIONS, FracAtlasCache, ensure_cache
from orthoagent.data.synthetic import render_sample


class SyntheticFractureDataset(Dataset):
    def __init__(self, n: int, *, size: int, split: str, seed: int, fracture_rate: float):
        self.n, self.size, self.split, self.seed, self.rate = n, size, split, seed, fracture_rate

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        s = render_sample(
            i, size=self.size, split=self.split, seed=self.seed, fracture_rate=self.rate
        )
        return {
            "image": torch.from_numpy(s.image)[None],
            "label": torch.tensor(int(s.fracture_present), dtype=torch.long),
        }


class FracAtlasDataset(Dataset):
    """One split of a prepared FracAtlas cache (data/fracatlas.py), resized to image_size.

    with_mask: also return "mask" (fracture-region segmentation, T-024).
    with_boxes: also return "boxes" as a float32 [K, 4] numpy array (detection; the task's
    collate/target code turns it into fixed-size tensors).
    """

    def __init__(
        self,
        cache: FracAtlasCache,
        split: str,
        *,
        image_size: int,
        seed: int,
        augment: bool,
        with_mask: bool = False,
        with_boxes: bool = False,
    ) -> None:
        self.cache, self.split, self.size = cache, split, image_size
        self.seed, self.augment = seed, augment
        self.with_mask, self.with_boxes = with_mask, with_boxes
        self.rows = cache.indices(split)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def labels(self) -> np.ndarray:
        return np.array([int(self.cache.items[n]["fractured"]) for n in self.rows])

    def params(self, i: int) -> AugParams | None:
        if not self.augment:
            return None
        return sample_params(np.random.default_rng([self.seed, self.epoch, i]))

    def __getitem__(self, i: int) -> dict:
        n = self.rows[i]
        item = self.cache.items[n]
        s = self.cache.size
        img = torch.from_numpy(self.cache.image(n).astype(np.float32) / 255.0)[None]
        p = self.params(i)
        m = forward_matrix(p or AugParams(), s, self.size)
        identity = p is None and s == self.size
        out: dict = {
            "label": torch.tensor(int(item["fractured"]), dtype=torch.long),
            "region": torch.tensor(REGIONS.index(item["region"]), dtype=torch.long),
        }
        if identity:
            out["image"] = img
        else:
            # intensity first (on the unpadded pixels), then ONE warp: zeros padding keeps the
            # border black. Half the CPU cost of warping a validity mask too (T-021: the 2-vCPU
            # Colab VM fed the T4 at ~14% utilisation).
            if p is not None:
                img = intensity(img, p, (img > 0).float())
            out["image"] = warp(img, m, self.size)
        if self.with_mask:
            mask = torch.from_numpy(self.cache.mask(n).astype(np.float32))[None]
            out["mask"] = mask if identity else warp(mask, m, self.size, mode="nearest")
        if self.with_boxes:
            boxes = np.asarray(item["boxes_xyxy"], dtype=np.float32).reshape(-1, 4)
            out["boxes"] = boxes if identity else transform_boxes(boxes, m, self.size)
        return out


def _fracatlas(data: DataConfig, seed: int, **kw) -> tuple[Dataset, Dataset]:
    if not data.root:
        raise ValueError("data.root is required for fracatlas (where the prepared cache lives)")
    cache = FracAtlasCache(ensure_cache(data.root, data.hub_dataset))
    common = dict(image_size=data.image_size, seed=seed, **kw)
    return (
        FracAtlasDataset(cache, "train", augment=data.augment, **common),
        FracAtlasDataset(cache, data.eval_split, augment=False, **common),
    )


def build_classification_datasets(data: DataConfig, seed: int) -> tuple[Dataset, Dataset]:
    if data.name == "synthetic":
        common = dict(size=data.image_size, seed=seed, fracture_rate=data.fracture_rate)
        return (
            SyntheticFractureDataset(data.train_size, split="train", **common),
            SyntheticFractureDataset(data.val_size, split="val", **common),
        )
    if data.name == "fracatlas":
        return _fracatlas(data, seed)
    raise ValueError(f"unknown dataset {data.name!r}")


def build_segmentation_datasets(data: DataConfig, seed: int) -> tuple[Dataset, Dataset]:
    if data.name == "fracatlas":
        return _fracatlas(data, seed, with_mask=True)
    raise ValueError(f"segmentation needs a dataset with masks, not {data.name!r}")


def build_detection_datasets(data: DataConfig, seed: int) -> tuple[Dataset, Dataset]:
    if data.name == "fracatlas":
        return _fracatlas(data, seed, with_boxes=True)
    raise ValueError(f"detection needs a dataset with boxes, not {data.name!r}")
