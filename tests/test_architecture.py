"""Layering rules (docs/ARCHITECTURE.md "Import rules"), enforced by reading imports.

Each package may import only from the packages listed for it. This keeps tools/agent/evals
usable without torch, and stops training code leaking into the agent.
"""

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "orthoagent"

ALLOWED = {
    "core": set(),
    "data": {"core"},
    "models": {"core"},
    "train": {"core", "data", "models"},
    "tools": {"core", "data", "models"},
    "agent": {"core", "tools"},
    "evals": {"core", "data", "tools", "agent"},
}
# Packages that must import without torch installed (module level).
TORCH_FREE = {
    "data/synthetic.py",
    "data/fracatlas.py",
    "data/oaizib.py",
    "data/kneekl.py",
    "data/grazpedwri.py",
    "data/fracture_axes.py",
    "data/letterbox.py",
    "data/image_file.py",
    "data/head_file.py",
    "tools/cartilage.py",
    "tools/clinical.py",
    "tools/face.py",
    "tools/face_tools.py",
    "tools/geometry.py",
    "tools/registry.py",
    "tools/xray_tools.py",
    "tools/knee_tools.py",
    "tools/predictors.py",
    "tools/heads.py",
    "tools/receipts.py",
    "agent",
    "evals",
    "core/config.py",
    "core/fsutil.py",
    "core/metrics.py",
    "core/store.py",
}


def _imports(path: Path) -> list[tuple[str, bool]]:
    """(module, is_top_level) for every import in a file."""
    tree = ast.parse(path.read_text())
    top = {id(n) for n in tree.body}
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            out.append((node.module, id(node) in top))
        elif isinstance(node, ast.Import):
            out.extend((a.name, id(node) in top) for a in node.names)
    return out


def test_layering():
    bad = []
    for pkg, allowed in ALLOWED.items():
        for f in (PKG / pkg).rglob("*.py"):
            for mod, _ in _imports(f):
                parts = mod.split(".")
                if parts[0] == "orthoagent" and len(parts) > 1:
                    dep = parts[1]
                    if dep != pkg and dep not in allowed:
                        bad.append(f"{f.relative_to(PKG)} imports orthoagent.{dep}")
    assert not bad, bad


def test_torch_free_modules():
    bad = []
    for entry in TORCH_FREE:
        files = [PKG / entry] if entry.endswith(".py") else list((PKG / entry).rglob("*.py"))
        for f in files:
            for mod, top in _imports(f):
                if top and mod.split(".")[0] in {"torch", "torchvision"}:
                    bad.append(f"{f.relative_to(PKG)} imports {mod} at module level")
    assert not bad, bad


def test_the_cli_offers_exactly_the_predictor_runtimes():
    from orthoagent.cli import _RUNTIMES
    from orthoagent.tools.predictors import RUNTIMES

    assert _RUNTIMES == RUNTIMES
