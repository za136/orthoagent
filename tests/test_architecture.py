"""Layering rules (docs/ARCHITECTURE.md "Import rules"), enforced by reading imports.

Each package may import only from the packages listed for it. This keeps tools/agent/evals
usable without torch, and stops training code leaking into the agent.
"""

import ast
import re
import sys
from pathlib import Path

import pytest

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


# Third-party import name -> the pyproject.toml distribution that provides it.
PROVIDED_BY = {
    "numpy": "numpy",
    "yaml": "pyyaml",
    "pydantic": "pydantic",
    "torch": "torch",
    "torchvision": "torchvision",
    "PIL": "pillow",
    "scipy": "scipy",
    "nibabel": "nibabel",
    "huggingface_hub": "huggingface_hub",
    "transformers": "transformers",
    "mcp": "mcp",
    "mcp_types": "mcp",
    "anyio": "mcp",
    "pydicom": "pydicom",  # T-060 (#16): DICOM input for `analyze`
    "onnx": "onnx",  # T-067: export-onnx
    "onnxruntime": "onnxruntime",  # T-067: the torch-free runtime
}
# Imports that may live only in an optional extra: their code imports them lazily and their
# tests skip without them. Everything else must come with the documented install.
OPTIONAL = {
    "nibabel": "knee",
    "huggingface_hub": "hub",
    "transformers": "skelex",
    "mcp": "mcp",
    "mcp_types": "mcp",
    "anyio": "mcp",
    "pydicom": "dicom",
    "onnx": "onnx",
    "onnxruntime": "onnx",
}
DOCUMENTED_INSTALL = ("torch",)  # AGENTS.md: uv sync --extra torch


def _dist(requirement: str) -> str:
    return re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0].lower().replace("-", "_")


def test_the_documented_install_brings_every_import_that_is_not_optional():
    """A fresh clone + `uv sync --extra torch` must pass verify (T-010). scipy, used by
    data/fracture_axes.py on the Module A path, sat only in the knee extra: 11 tests failed."""
    tomllib = pytest.importorskip("tomllib")
    project = tomllib.loads((PKG.parents[1] / "pyproject.toml").read_text())["project"]
    extras = {k: {_dist(r) for r in v} for k, v in project["optional-dependencies"].items()}
    installed = {_dist(r) for r in project["dependencies"]}
    installed |= {d for e in DOCUMENTED_INSTALL for d in extras[e]}
    undeclared, missing = [], []
    for f in PKG.rglob("*.py"):
        for mod, _ in _imports(f):
            top = mod.split(".")[0]
            if top in sys.stdlib_module_names or top in {"orthoagent", "__future__"}:
                continue
            where, dist = f.relative_to(PKG), PROVIDED_BY.get(top)
            if dist is None:
                undeclared.append(f"{where}: {top}")
            elif top in OPTIONAL and dist not in extras.get(OPTIONAL[top], set()):
                missing.append(f"{where}: {top} is not in the {OPTIONAL[top]!r} extra")
            elif top not in OPTIONAL and dist not in installed:
                missing.append(f"{where}: {top} ({dist}) is not in core or {DOCUMENTED_INSTALL}")
    assert not undeclared, f"declare these in pyproject.toml and PROVIDED_BY: {undeclared}"
    assert not missing, missing
