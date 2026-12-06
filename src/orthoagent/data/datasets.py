"""torch Dataset wrappers. Every dataset returns dicts with the same keys per task.

Classification batch contract: {"image": float32 [1, H, W] in [0, 1], "label": int64 scalar}.
A new dataset (FracAtlas, GRAZPEDWRI-DX, ...) only has to honour this contract; the trainer
and models never change. See docs/ARCHITECTURE.md "Adding a dataset".
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from orthoagent.core.config import DataConfig
from orthoagent.data.synthetic import render_sample


class SyntheticFractureDataset(Dataset):
    def __init__(self, n: int, *, size: int, split: str, seed: int, fracture_rate: float):
        self.n, self.size, self.split, self.seed, self.rate = n, size, split, seed, fracture_rate

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        s = render_sample(i, size=self.size, split=self.split, seed=self.seed,
                          fracture_rate=self.rate)
        return {
            "image": torch.from_numpy(s.image)[None],
            "label": torch.tensor(int(s.fracture_present), dtype=torch.long),
        }


def build_classification_datasets(data: DataConfig, seed: int) -> tuple[Dataset, Dataset]:
    if data.name == "synthetic":
        common = dict(size=data.image_size, seed=seed, fracture_rate=data.fracture_rate)
        return (
            SyntheticFractureDataset(data.train_size, split="train", **common),
            SyntheticFractureDataset(data.val_size, split="val", **common),
        )
    raise ValueError(f"unknown dataset {data.name!r}")
