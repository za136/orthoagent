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
from orthoagent.data.fracture_axes import BONES, CHANNELS, FragmentAxis, bone_angles, line_masks
from orthoagent.data.grazpedwri import ao_bones
from orthoagent.data.kneekl import KneeKLCache
from orthoagent.data.kneekl import ensure_cache as ensure_kneekl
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


class KneeKLDataset(Dataset):
    """One split of the knee KL cache (data/kneekl.py): image + KL grade label 0-4 (T-044).
    Same seeded augmentation as FracAtlas; a horizontal flip is valid (left and right knees)."""

    def __init__(
        self, cache: KneeKLCache, split: str, *, image_size: int, seed: int, augment: bool
    ) -> None:
        self.cache, self.split, self.size = cache, split, image_size
        self.seed, self.augment = seed, augment
        self.rows = cache.indices(split)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def labels(self) -> np.ndarray:
        return np.array([self.cache.items[n]["kl"] for n in self.rows])

    def __getitem__(self, i: int) -> dict:
        n = self.rows[i]
        s = self.cache.size
        img = torch.from_numpy(self.cache.image(n).astype(np.float32) / 255.0)[None]
        p = (
            sample_params(np.random.default_rng([self.seed, self.epoch, i]))
            if self.augment
            else None
        )
        if p is not None or s != self.size:
            if p is not None:
                img = intensity(img, p, torch.ones_like(img))
            img = warp(img, forward_matrix(p or AugParams(), s, self.size), self.size)
        return {"image": img, "label": torch.tensor(self.cache.items[n]["kl"], dtype=torch.long)}


class AxisDataset(Dataset):
    """T-026 (D-023): GRAZPEDWRI-DX images with fragment axes; the target is one line mask per
    fracture_axes.CHANNELS entry, drawn AFTER the augmentation warp (from the warped axis end
    points, so lines stay radius px wide). mode "val" = the images of `fold`, "train" = the rest.
    "angles" = label angulation per bone (BONES order; NaN = no label), from the cached axes:
    an acute angle between lines is unchanged by rotation, scaling and flips.
    unlabelled (A-x15): a bone without axes is a negative ("negative", the T-026 runs), or, when
    GRAZ's AO code names it fractured, unknown: "weight" [len(CHANNELS)] is then 0 on its
    channels (the loss ignores them) and 1 elsewhere."""

    def __init__(
        self,
        cache: FracAtlasCache,
        fold: int,
        mode: str,
        *,
        image_size: int,
        seed: int,
        augment: bool,
        radius: float | None = None,
        unlabelled: str = "negative",
    ) -> None:
        if mode not in ("train", "val"):
            raise ValueError(f"mode must be train|val, got {mode!r}")
        if unlabelled not in ("negative", "unknown"):
            raise ValueError(f"unlabelled must be negative|unknown, got {unlabelled!r}")
        self.unlabelled = unlabelled
        self.cache, self.size, self.seed, self.augment = cache, image_size, seed, augment
        # 2.5 px half-width at 448 (lines ~5 px wide, like the paper's dilated 1-px lines)
        self.radius = radius if radius is not None else 2.5 * image_size / 448
        self.rows = [
            n
            for n, it in enumerate(cache.items)
            if it.get("axes") and it.get("axis_fold") is not None
            and (it["axis_fold"] == fold) == (mode == "val")
        ]  # fmt: skip
        if unlabelled == "unknown" and any("ao" not in cache.items[n] for n in self.rows):
            raise ValueError(
                "unlabelled='unknown' needs the AO code per item; this cache has none "
                "(patch it: data.grazpedwri.add_ao_codes)"
            )
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        n = self.rows[i]
        item = self.cache.items[n]
        s = self.cache.size
        img = torch.from_numpy(self.cache.image(n).astype(np.float32) / 255.0)[None]
        p = (
            sample_params(np.random.default_rng([self.seed, self.epoch, i]))
            if self.augment
            else None
        )
        m = forward_matrix(p or AugParams(), s, self.size)
        if p is not None or s != self.size:
            if p is not None:
                img = intensity(img, p, (img > 0).float())
            img = warp(img, m, self.size)
        frags = [
            FragmentAxis(a["bone"], a["location"], tuple(a["p0"]), tuple(a["p1"]))
            for a in item["axes"]
        ]

        def move(pt: tuple[float, float]) -> tuple[float, float]:
            x, y = m[:2, :2] @ np.asarray(pt, np.float64) + m[:2, 2]
            return (float(x), float(y))

        moved = [FragmentAxis(f.bone, f.location, move(f.p0), move(f.p1)) for f in frags]
        angles = bone_angles(frags)
        out = {
            "image": img,
            "mask": torch.from_numpy(line_masks(moved, self.size, self.radius).astype(np.float32)),
            "angles": torch.tensor([angles.get(b, float("nan")) for b in BONES]),
        }
        if self.unlabelled == "unknown":
            labelled, named = {f.bone for f in frags}, ao_bones(item["ao"])
            unknown = named - labelled
            out["weight"] = torch.tensor([0.0 if b in unknown else 1.0 for b, _ in CHANNELS])
        return out


def build_axis_datasets(data: DataConfig, seed: int) -> tuple[Dataset, Dataset]:
    if data.fold is None:
        raise ValueError("task axis needs data.fold (the held-out D-023 fold, 0-4)")
    if not data.root:
        raise ValueError("data.root is required (the GRAZPEDWRI-DX cache with axes)")
    cache = FracAtlasCache(ensure_cache(data.root, data.hub_dataset))
    common = dict(image_size=data.image_size, seed=seed, unlabelled=data.axis_unlabelled)
    return (
        AxisDataset(cache, data.fold, "train", augment=data.augment, **common),
        AxisDataset(cache, data.fold, "val", augment=False, **common),
    )


def _kneekl(data: DataConfig, seed: int) -> tuple[Dataset, Dataset]:
    if not data.root:
        raise ValueError("data.root is required for kneekl (where the prepared cache lives)")
    cache = KneeKLCache(ensure_kneekl(data.root, data.hub_dataset))
    common = dict(image_size=data.image_size, seed=seed)
    return (
        KneeKLDataset(cache, "train", augment=data.augment, **common),
        KneeKLDataset(cache, data.eval_split, augment=False, **common),
    )


def _fracatlas(data: DataConfig, seed: int, **kw) -> tuple[Dataset, Dataset]:
    """FracAtlas or GRAZPEDWRI-DX: both are letterbox caches with the same contract."""
    if not data.root:
        raise ValueError(f"data.root is required for {data.name} (where the prepared cache lives)")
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
    if data.name in ("fracatlas", "grazpedwri"):
        return _fracatlas(data, seed)
    if data.name == "kneekl":
        return _kneekl(data, seed)
    raise ValueError(f"unknown dataset {data.name!r}")


def build_segmentation_datasets(data: DataConfig, seed: int) -> tuple[Dataset, Dataset]:
    if data.name == "fracatlas":
        return _fracatlas(data, seed, with_mask=True)
    raise ValueError(f"segmentation needs a dataset with masks, not {data.name!r}")


def build_detection_datasets(data: DataConfig, seed: int) -> tuple[Dataset, Dataset]:
    if data.name in ("fracatlas", "grazpedwri"):
        return _fracatlas(data, seed, with_boxes=True)
    raise ValueError(f"detection needs a dataset with boxes, not {data.name!r}")


class OAIZIBPatchDataset(Dataset):
    """Random 3D patches from the OAIZIB uint8 cache (T-040/T-041).

    Item i of epoch e is a pure function of (seed, e, i): a random training case, a patch centre
    that is a cartilage voxel with probability fg_prob (cartilage is ~1-2% of voxels; uniform
    patches would mostly teach "background"), else uniform. Augmentation: left-right flip
    (a mirrored right knee is a valid left knee; medial stays medial), intensity scale/shift/gamma.
    -> {"image": float32 [1, D, H, W] in [0, 1], "label": int64 [D, H, W]}
    """

    def __init__(
        self, cache, split: str, *, patch, n: int, seed: int, fg_prob: float, augment: bool
    ):
        self.cache, self.rows = cache, cache.indices(split)
        self.patch, self.n, self.seed = tuple(patch), n, seed
        self.fg_prob, self.augment = fg_prob, augment
        self.epoch = 0
        self._fg: dict[int, np.ndarray] = {}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n

    def _fg_points(self, row: int) -> np.ndarray:
        if row not in self._fg:
            from orthoagent.data.oaizib import foreground_index

            self._fg[row] = foreground_index(np.asarray(self.cache.label(row)), seed=row).astype(
                np.int16
            )
        return self._fg[row]

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng([self.seed, self.epoch, i])
        row = self.rows[int(rng.integers(len(self.rows)))]
        img, lab = self.cache.image(row), self.cache.label(row)
        shape = img.shape
        fg = self._fg_points(row) if rng.random() < self.fg_prob else None
        if fg is not None and len(fg):
            c = fg[int(rng.integers(len(fg)))].astype(int)
        else:
            c = np.array([int(rng.integers(s)) for s in shape])
        starts = [
            int(np.clip(ci - p // 2 + rng.integers(-p // 4, p // 4 + 1), 0, max(0, s - p)))
            for ci, p, s in zip(c, self.patch, shape, strict=True)
        ]
        sl = tuple(slice(s, s + p) for s, p in zip(starts, self.patch, strict=True))
        x = np.asarray(img[sl], dtype=np.float32) / 255.0
        y = np.asarray(lab[sl], dtype=np.int64)
        pad = [(0, p - s) for p, s in zip(self.patch, x.shape, strict=True)]
        if any(b for _, b in pad):
            x, y = np.pad(x, pad), np.pad(y, pad)
        if self.augment:
            if rng.random() < 0.5:
                x, y = x[::-1], y[::-1]
            x = np.clip(x * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05), 0, 1)
            x = x ** float(np.exp(rng.uniform(-0.15, 0.15)))
        return {
            "image": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None],
            "label": torch.from_numpy(np.ascontiguousarray(y)),
        }


class OAIZIBVolumeDataset(Dataset):
    """Whole volumes of one split (first `limit` cases), for sliding-window evaluation."""

    def __init__(self, cache, split: str, limit: int | None = None) -> None:
        self.cache, self.rows = cache, cache.indices(split)[:limit]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        n = self.rows[i]
        return {
            "image": torch.from_numpy(np.asarray(self.cache.image(n), np.float32) / 255.0)[None],
            "label": torch.from_numpy(np.array(self.cache.label(n))),  # copy: memmaps are read-only
            "row": n,
        }


def build_seg3d_datasets(data: DataConfig, seed: int) -> tuple[Dataset, Dataset]:
    from orthoagent.data.oaizib import OAIZIBCache
    from orthoagent.data.oaizib import ensure_cache as ensure_oaizib

    if data.name != "oaizib":
        raise ValueError(f"segmentation3d needs the oaizib dataset, not {data.name!r}")
    if not data.root or not data.patch_size:
        raise ValueError("oaizib needs data.root and data.patch_size")
    cache = OAIZIBCache(ensure_oaizib(data.root, data.hub_dataset))
    train = OAIZIBPatchDataset(
        cache,
        "train",
        patch=data.patch_size,
        n=data.train_size,
        seed=seed,
        fg_prob=data.fg_prob,
        augment=data.augment,
    )
    return train, OAIZIBVolumeDataset(cache, data.eval_split, limit=data.val_size)
