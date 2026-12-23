"""This repo is public (P-15): nothing licensed, personal or secret may be tracked.

The owner's laptop already refuses such a commit with a local git hook (D-041), but hooks are not
versioned. This test repeats the check wherever verify runs: other machines and, since T-082,
every pull request.
"""

import fnmatch
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOKEN = re.compile(
    r"\bhf_[A-Za-z0-9]{30,}|\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_\w{40,}"
    r"|\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{32,}|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"
    r'|"key"\s*:\s*"[0-9a-f]{32}"'  # kaggle.json
)


@pytest.fixture(scope="module")
def tracked() -> list[str]:
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    return [p for p in out.stdout.decode().split("\0") if p]


def test_no_tracked_file_is_on_the_never_commit_list(tracked):
    tomllib = pytest.importorskip("tomllib")
    manifest = tomllib.loads((ROOT / ".rsi" / "project.toml").read_text())
    never = manifest["protect"]["never_commit"]
    never += [p[3:] for p in never if p.startswith("**/")]  # "**/x" also means a top-level x
    bad = [f for f in tracked if any(fnmatch.fnmatchcase(f, p) for p in never)]
    assert not bad, bad


def test_no_tracked_file_holds_a_token(tracked):
    bad = []
    for name in tracked:
        path = ROOT / name
        if path.is_file():  # a deleted but still tracked file has nothing to read
            text = path.read_bytes().decode(errors="ignore")
            bad += [f"{name}:{text[: m.start()].count(chr(10)) + 1}" for m in TOKEN.finditer(text)]
    assert not bad, f"looks like a token (value not shown): {bad}"


def test_files_made_from_other_peoples_data_are_in_notice(tracked):
    """The Apache licence covers our code (D-048). Numbers and image ids that come from a dataset
    keep that dataset's terms, so NOTICE must name each of these files."""
    lines = [ln.split() for ln in (ROOT / "NOTICE").read_text().splitlines()]
    named = [w[0] for w in lines if w and w[0].startswith("configs/")]
    data = [f for f in tracked if f.startswith(("configs/calibration/", "configs/splits/"))]
    assert data and not [f for f in data if not any(fnmatch.fnmatchcase(f, n) for n in named)]
    assert not [n for n in named if not fnmatch.filter(data, n)], "NOTICE names a missing file"
