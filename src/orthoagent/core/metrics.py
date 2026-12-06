"""Append-only JSONL metrics: one line per logged step, flushed immediately.

Plain JSONL survives disconnects (each line is complete on its own), diffs well, and loads
into pandas with pd.read_json(path, lines=True). Only rank 0 writes under DDP.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


class MetricsLogger:
    def __init__(self, path: str | Path, *, enabled: bool = True, echo: bool = True) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self.echo = echo
        if enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, step: int, **values: float | int | str | None) -> None:
        if not self.enabled:
            return
        row = {"step": step, "time": round(time.time(), 3), **values}
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
        if self.echo:
            shown = " ".join(
                f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in values.items()
            )
            print(f"[step {step}] {shown}", flush=True)


def read_metrics(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
