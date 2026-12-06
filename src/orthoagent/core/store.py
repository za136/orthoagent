"""Run stores: where a run directory is mirrored so another machine can resume it.

    LocalStore  no mirroring (laptop runs, tests)
    HubStore    a Hugging Face model repo; Kaggle, Colab and laptops all pull/push the same run

Only the files needed to resume are pushed: the latest checkpoint, latest.json, meta.json,
config.yaml and metrics.jsonl. Older checkpoints are deleted remotely so the repo stays small.
Token: HF_TOKEN environment variable (Kaggle/Colab secrets put it there; see docs/RUNBOOK_CLOUD.md).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

_SMALL_FILES = ("meta.json", "config.yaml", "metrics.jsonl", "checkpoints/latest.json")


class RunStore(Protocol):
    def pull(self, run_dir: Path) -> bool:
        """Download the run into run_dir if it exists remotely. True if something was fetched."""
        ...

    def push(self, run_dir: Path, checkpoint: Path | None) -> None:
        """Upload resume-critical files. checkpoint: the file just written, if any."""
        ...


class LocalStore:
    def pull(self, run_dir: Path) -> bool:
        return False

    def push(self, run_dir: Path, checkpoint: Path | None) -> None:
        return None


class HubStore:
    """Mirror runs into <repo_id>/<run_id>/... on the Hugging Face Hub."""

    def __init__(self, repo_id: str, *, private: bool = True) -> None:
        from huggingface_hub import HfApi  # optional dependency: uv sync --extra hub

        self.repo_id = repo_id
        self.api = HfApi()
        self.api.create_repo(repo_id, private=private, exist_ok=True, repo_type="model")

    def pull(self, run_dir: Path) -> bool:
        from huggingface_hub import snapshot_download

        prefix = run_dir.name
        files = [f for f in self.api.list_repo_files(self.repo_id) if f.startswith(prefix + "/")]
        if not files:
            return False
        snapshot_download(
            self.repo_id,
            allow_patterns=[f"{prefix}/*", f"{prefix}/**"],
            local_dir=run_dir.parent,
        )
        return True

    def push(self, run_dir: Path, checkpoint: Path | None) -> None:
        prefix = run_dir.name
        for rel in _SMALL_FILES:
            local = run_dir / rel
            if local.exists():
                self.api.upload_file(
                    path_or_fileobj=str(local),
                    path_in_repo=f"{prefix}/{rel}",
                    repo_id=self.repo_id,
                )
        if checkpoint is None:
            return
        self.api.upload_file(
            path_or_fileobj=str(checkpoint),
            path_in_repo=f"{prefix}/checkpoints/{checkpoint.name}",
            repo_id=self.repo_id,
        )
        # Delete remote checkpoints that the local pruning already removed.
        keep = {p.name for p in (run_dir / "checkpoints").glob("step_*.pt")}
        for f in self.api.list_repo_files(self.repo_id):
            name = f.rsplit("/", 1)[-1]
            if f.startswith(f"{prefix}/checkpoints/step_") and name not in keep:
                self.api.delete_file(f, repo_id=self.repo_id)


def make_store(repo_id: str | None, *, private: bool = True) -> RunStore:
    return HubStore(repo_id, private=private) if repo_id else LocalStore()


def read_meta(run_dir: Path) -> dict:
    p = run_dir / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}
