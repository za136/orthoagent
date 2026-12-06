"""A sampler that can start in the middle of an epoch, so resume replays no batch twice.

Order for epoch e is a pure function of (seed, e): permutation from a private torch.Generator
(never the global RNG, which would make dropout depend on how often we resumed). Under DDP each
rank takes every world_size-th index of the same permutation, padded to equal length.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch.utils.data import Sampler


class ResumableSampler(Sampler[int]):
    def __init__(
        self, n: int, *, seed: int, shuffle: bool = True, rank: int = 0, world_size: int = 1
    ) -> None:
        if n < world_size:
            raise ValueError(f"dataset of {n} items cannot be split over {world_size} ranks")
        self.n, self.seed, self.shuffle = n, seed, shuffle
        self.rank, self.world_size = rank, world_size
        self.epoch = 0
        self.start = 0  # index (within this rank's share) to start from

    @property
    def per_rank(self) -> int:
        return -(-self.n // self.world_size)  # ceil

    def set_epoch(self, epoch: int, start: int = 0) -> None:
        self.epoch, self.start = epoch, start

    def __iter__(self) -> Iterator[int]:
        if self.shuffle:
            g = torch.Generator().manual_seed(self.seed * 100_003 + self.epoch)
            order = torch.randperm(self.n, generator=g).tolist()
        else:
            order = list(range(self.n))
        total = self.per_rank * self.world_size
        order += order[: total - len(order)]  # pad so every rank gets the same count
        mine = order[self.rank : total : self.world_size]
        return iter(mine[self.start :])

    def __len__(self) -> int:
        return self.per_rank - self.start
