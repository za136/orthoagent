"""Seeding and RNG state capture, so a resumed run continues the exact same random stream.

Every source of randomness the trainer touches is listed here. If you add one (e.g. an
augmentation library with its own RNG), add it to capture_rng/restore_rng too, or resume will
no longer be bit-exact (tests/test_training.py will catch it on CPU).
"""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int, *, deterministic: bool) -> None:
    # Must be set before the first CUDA call for cuBLAS determinism.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds all CUDA devices
    if deterministic:
        # warn_only: some CUDA kernels have no deterministic version; warn rather than crash.
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True  # faster convs when input shapes are fixed


def capture_rng() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # RNG states must be CPU ByteTensors, but the trainer loads checkpoints with
    # map_location=<its device>, which moves them to the GPU (seen on Colab T4, T-012).
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = [s.cpu() for s in state["cuda"]]
        # A run may resume on a machine with a different GPU count (T4x2 -> L4x1).
        n = min(len(cuda_states), torch.cuda.device_count())
        for i in range(n):
            torch.cuda.set_rng_state(cuda_states[i], device=i)
