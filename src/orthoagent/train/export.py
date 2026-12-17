"""T-067: a trained run -> ONNX files that run without PyTorch: on the browser page (T-069) and
on machines without the ML stack (D-044).

    <run>/checkpoints ─► build_task(cfg).build_model() + weights ─► torch.onnx.export
      (dynamo, opset 18, one self-contained file, input "image" [1, 1, S, S] in [0, 1])
        ├─► model.onnx         float32: the network as trained, held to PyTorch here
        ├─► model.fp16w.onnx   weights stored as float16 (half the bytes)
        ├─► model.int8w.onnx   weights stored as int8, one scale per output channel (a quarter)
        └─► manifest.json      run, config, input, outputs; per file bytes, sha256, max |Δ|

Weight-only variants change how weights are stored, not how the network computes: a Cast or a
DequantizeLinear turns each one back into float32 when the model loads, so the arithmetic stays
float32 and only the download shrinks. The layers that produce the outputs (the heads) stay
float32 in every variant (D-040: no blind int8 on heatmap or line heads); `kept_float` lists
them, and a model whose heads cannot be found is not quantised at all. Whether a variant may be
served is decided on real cases: `orthoagent onnx-check`.
"""

from __future__ import annotations

import contextlib
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

from orthoagent.core.checkpoint import CheckpointManager
from orthoagent.core.config import RunConfig
from orthoagent.core.fsutil import atomic_write, atomic_write_json
from orthoagent.train.tasks import build_task

OPSET = 18
VARIANTS = ("fp32", "fp16w", "int8w")
FILES = {"fp32": "model.onnx", "fp16w": "model.fp16w.onnx", "int8w": "model.int8w.onnx"}
OUTPUTS = {"classification": ("logits",), "detection": ("hm", "wh", "off"), "axis": ("logits",)}
HEADS = {  # parameter-name prefixes of the layers that make the outputs: float32 in every file
    "classification": ("head.", "backbone.fc.", "backbone.classifier."),
    "detection": ("hm.", "wh.", "off."),
    "axis": ("head.",),
}
MIN_ELEMENTS = 1024  # smaller tensors (biases) stay float32: they weigh nothing


def load_run(run_dir: str | Path) -> tuple[RunConfig, dict, torch.nn.Module]:
    """(config, checkpoint state, the network in eval mode) of a run's latest checkpoint."""
    p = Path(run_dir)
    ckpt = CheckpointManager(p / "checkpoints").latest()
    if ckpt is None:
        raise FileNotFoundError(f"no checkpoint under {p}")
    state = CheckpointManager.load(ckpt, map_location="cpu")
    cfg = RunConfig.model_validate(state["config"])
    if cfg.task not in OUTPUTS:
        raise ValueError(f"{p}: export-onnx serves {', '.join(OUTPUTS)} runs, not {cfg.task}")
    arch = cfg.model_copy(update={"model": cfg.model.model_copy(update={"pretrained": False})})
    model = build_task(arch).build_model()
    model.load_state_dict(state["model"])
    return cfg, state, model.eval()


def to_onnx(model: torch.nn.Module, size: int, outputs: tuple[str, ...], opset: int = OPSET):
    """The network as an ONNX ModelProto: input "image" [1, 1, size, size], named outputs."""
    x = torch.rand(1, 1, size, size, generator=torch.Generator().manual_seed(0))
    with contextlib.redirect_stdout(sys.stderr):  # keep stdout for the CLI's JSON
        program = torch.onnx.export(
            model, (x,), None, input_names=["image"], output_names=list(outputs),
            opset_version=opset, dynamo=True, external_data=False, verbose=False,
        )  # fmt: skip
    return program.model_proto


def _numel(t) -> int:
    return int(np.prod(t.dims)) if len(t.dims) else 1


def _rebuild(proto, initializers: list, nodes_first: list):
    """A copy of proto with these initializers and these nodes placed before the others."""
    import onnx

    out = onnx.ModelProto()
    out.CopyFrom(proto)
    del out.graph.initializer[:]
    out.graph.initializer.extend(initializers)
    nodes = [*nodes_first, *proto.graph.node]
    del out.graph.node[:]
    out.graph.node.extend(nodes)
    return out


def weights_fp16(proto, keep):
    """Every large float32 weight not kept -> stored as float16, Cast back to float32 on load."""
    import onnx
    from onnx import helper, numpy_helper

    inits, casts = [], []
    for t in proto.graph.initializer:
        a = numpy_helper.to_array(t) if t.data_type == onnx.TensorProto.FLOAT else None
        if a is None or a.size < MIN_ELEMENTS or keep(t.name) or np.abs(a).max() > 65504:
            inits.append(t)
            continue
        h = numpy_helper.from_array(a.astype(np.float16), f"{t.name}.fp16")
        inits.append(h)
        casts.append(helper.make_node("Cast", [h.name], [t.name], to=onnx.TensorProto.FLOAT))
    return _rebuild(proto, inits, casts)


def weights_int8(proto, keep):
    """Every large Conv/Gemm weight not kept -> int8 with one float32 scale per output channel
    (symmetric, zero point 0), DequantizeLinear back to float32 on load."""
    import onnx
    from onnx import helper, numpy_helper

    axis_of = {}  # weight name -> its output-channel axis
    for n in proto.graph.node:
        if n.op_type == "Conv" and len(n.input) > 1:
            axis_of[n.input[1]] = 0
        elif n.op_type == "Gemm" and len(n.input) > 1:
            trans_b = next((a.i for a in n.attribute if a.name == "transB"), 0)
            axis_of[n.input[1]] = 0 if trans_b else 1
    inits, deq = [], []
    for t in proto.graph.initializer:
        ax = axis_of.get(t.name)
        if (ax is None or t.data_type != onnx.TensorProto.FLOAT or _numel(t) < MIN_ELEMENTS
                or keep(t.name)):  # fmt: skip
            inits.append(t)
            continue
        a = numpy_helper.to_array(t)
        other = tuple(i for i in range(a.ndim) if i != ax)
        scale = (np.abs(a).max(axis=other) / 127).astype(np.float32)
        scale[scale == 0] = 1.0  # an all-zero channel: any scale gives 0
        shape = [1] * a.ndim
        shape[ax] = -1
        q = np.clip(np.round(a / scale.reshape(shape)), -127, 127).astype(np.int8)
        names = (f"{t.name}.int8", f"{t.name}.scale", f"{t.name}.zero")
        values = (q, scale, np.zeros(scale.shape, np.int8))
        inits += [numpy_helper.from_array(v, n) for v, n in zip(values, names, strict=True)]
        deq.append(helper.make_node("DequantizeLinear", list(names), [t.name], axis=ax))
    return _rebuild(proto, inits, deq)


def max_abs_vs_torch(model, data: bytes, size: int, outputs: tuple[str, ...]) -> float:
    """Largest |ONNX - PyTorch| over every output, on a random, a black and a ramp image."""
    import onnxruntime as ort

    session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    g = torch.Generator().manual_seed(1)
    images = (
        torch.rand(1, 1, size, size, generator=g),
        torch.zeros(1, 1, size, size),
        torch.linspace(0, 1, size * size).view(1, 1, size, size),
    )
    worst = 0.0
    for x in images:
        with torch.no_grad():
            ref = model(x)
        ref = ref if isinstance(ref, dict) else {"logits": ref}
        got = dict(zip(outputs, session.run(None, {"image": x.numpy()}), strict=True))
        worst = max(worst, *(float(np.abs(ref[k].float().numpy() - got[k]).max()) for k in outputs))
    return worst


def export_run(
    run_dir: str | Path,
    out_dir: str | Path | None = None,
    variants: tuple[str, ...] = VARIANTS,
    opset: int = OPSET,
) -> dict:
    """Write the run's ONNX files and manifest.json (default <run>/onnx); return the manifest."""
    import onnx

    unknown = set(variants) - set(VARIANTS)
    if unknown or not variants:
        raise ValueError(f"variants must be some of {', '.join(VARIANTS)}, not {sorted(unknown)}")
    cfg, state, model = load_run(run_dir)
    out = Path(out_dir) if out_dir is not None else Path(run_dir) / "onnx"
    size, names = cfg.data.image_size, OUTPUTS[cfg.task]
    proto = to_onnx(model, size, names, opset)
    heads = sorted(t.name for t in proto.graph.initializer if t.name.startswith(HEADS[cfg.task]))
    if not heads and set(variants) - {"fp32"}:
        raise ValueError(f"{run_dir}: no head layer found ({HEADS[cfg.task]}): no blind quantising")
    keep = set(heads).__contains__
    build = {"fp32": lambda: proto, "fp16w": lambda: weights_fp16(proto, keep),
             "int8w": lambda: weights_int8(proto, keep)}  # fmt: skip
    files = {}
    for v in variants:
        data = build[v]().SerializeToString()
        atomic_write(out / FILES[v], lambda tmp, data=data: Path(tmp).write_bytes(data))
        files[v] = {
            "file": FILES[v],
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "max_abs_vs_torch": max_abs_vs_torch(model, data, size, names),
        }
        if v != "fp32":
            files[v]["kept_float"] = heads
    for v in set(VARIANTS) - set(variants):  # a file the manifest does not describe is not left
        (out / FILES[v]).unlink(missing_ok=True)
    shapes = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim]
              for o in proto.graph.output}  # fmt: skip
    manifest = {
        "run_id": state["run_id"],
        "step": int(state["step"]),
        "task": cfg.task,
        "config": cfg.model_dump(mode="json"),
        "input": {
            "name": "image",
            "shape": [1, 1, size, size],
            "dtype": "float32",
            "pixels": "grey levels in [0, 1], letterboxed to the model's size (data/letterbox.py)",
        },
        "outputs": shapes,
        "opset": opset,
        "exporter": f"torch {torch.__version__} (dynamo), onnx {onnx.__version__}",
        "variants": files,
    }
    atomic_write_json(out / "manifest.json", manifest)
    return manifest
