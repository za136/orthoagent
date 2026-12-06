"""Checkpoint files: atomic save, a 'latest.json' pointer, pruning, and loading.

Layout inside a run directory:

    checkpoints/step_00000120.pt   full training state at optimizer step 120
    checkpoints/latest.json        {"file": "step_00000120.pt", "step": 120}

The pointer is written after the checkpoint, both atomically, so latest.json never points at a
missing or partial file. What goes inside a checkpoint is decided by the trainer (see
train/trainer.py: model, optimizer, scheduler, grad scaler, step, RNG states, run identity).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch

from orthoagent.core.fsutil import atomic_write, atomic_write_json

_STEP_FILE = re.compile(r"^step_(\d{8})\.pt$")


class CheckpointManager:
    def __init__(self, ckpt_dir: str | Path, *, keep_last: int = 2) -> None:
        self.dir = Path(ckpt_dir)
        self.keep_last = keep_last

    def path_for(self, step: int) -> Path:
        return self.dir / f"step_{step:08d}.pt"

    def save(self, state: dict[str, Any], step: int) -> Path:
        path = self.path_for(step)
        atomic_write(path, lambda tmp: torch.save(state, tmp))
        atomic_write_json(self.dir / "latest.json", {"file": path.name, "step": step})
        self._prune()
        return path

    def latest(self) -> Path | None:
        pointer = self.dir / "latest.json"
        if pointer.exists():
            candidate = self.dir / json.loads(pointer.read_text())["file"]
            if candidate.exists():
                return candidate
        # Pointer missing (e.g. partial download): fall back to the highest step on disk.
        steps = self.list_steps()
        return self.path_for(steps[-1]) if steps else None

    def list_steps(self) -> list[int]:
        if not self.dir.exists():
            return []
        return sorted(
            int(m.group(1)) for p in self.dir.iterdir() if (m := _STEP_FILE.match(p.name))
        )

    def _prune(self) -> None:
        for step in self.list_steps()[: -self.keep_last]:
            self.path_for(step).unlink(missing_ok=True)

    @staticmethod
    def load(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
        # weights_only=False: our own files contain RNG states (numpy arrays, tuples), which
        # the safe loader rejects. Never load checkpoints from untrusted sources this way.
        return torch.load(path, map_location=map_location, weights_only=False)
