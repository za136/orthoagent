"""Predictors backed by models WE trained: drop-in replacements for the oracles in xray_tools.

    ModelFracturePredictor     classifier run -> softmax probability (no box)       T-021
    DetectorFracturePredictor  CenterNet run  -> top peak score + its box           T-023
    ModelKneeSegmenter         3D U-Net run -> label volume for the knee tools        T-045
    ModelKLGrader              KL classifier run -> grade probabilities (kl_grade)   T-044
    ModelAxisSegmenter         axis U-Net run -> per-bone fragment axes + angulation  T-026
    EnsemblePredictor          mean of classifier probability and detector peak score (D-016),
                               box from the detector when the fused score says "fracture" T-025

Each loads a run directory (or a checkpoint file) produced by the trainer. Each model
letterboxes the case image to its own input size (D-040, T-060: data.letterbox, the caches'
recipe; a cache case already has that size) and maps its geometry back, so boxes and axes come
out in the case image's pixels. The tool maps those to original pixels (Case.to_original).
torch is imported lazily so the agent can run with oracles on a machine without the ML stack.
Thresholds are operating points chosen on VAL (`orthoagent eval-model` prints the Youden one).

Runtimes (T-067, D-044): the fracture classifier, the detector and the axis model run either
on PyTorch (the checkpoint) or on ONNX Runtime (the files `orthoagent export-onnx` wrote; no
torch needed). The runtime only runs the network:

    case ─► letterbox ─► network: PyTorch | ONNX Runtime ─► raw heads ─► tools/heads.py ─► answer
                                                             heads(case)    predict(case, heads)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from orthoagent.data.letterbox import Letterbox
from orthoagent.tools.heads import centernet_peaks, sigmoid, softmax
from orthoagent.tools.xray_tools import Case

RUNTIMES = ("torch", "onnx", "onnx-fp16w", "onnx-int8w")  # onnx = the float32 file


def _load(run_or_ckpt: str | Path, device: str):
    import torch

    from orthoagent.core.checkpoint import CheckpointManager
    from orthoagent.core.config import RunConfig

    p = Path(run_or_ckpt)
    ckpt = CheckpointManager(p / "checkpoints").latest() if p.is_dir() else p
    if ckpt is None:
        raise FileNotFoundError(f"no checkpoint under {p}")
    state = CheckpointManager.load(ckpt, map_location=device)
    cfg = RunConfig.model_validate(state["config"])
    return torch, cfg, state, f"model:{state['run_id']}@step{state['step']}"


def _model_input(case: Case, size: int) -> tuple[np.ndarray, Letterbox]:
    """The case image as a size x size training image looked, and the map back to the case."""
    lb = Letterbox.fit(case.image.shape, (size, size))
    return lb.apply(case.image), lb


def _open(run_or_ckpt: str | Path, runtime: str, device: str, task: str, build):
    """(cfg, run_id, name, net, model) of a run in one runtime. net(image) -> {head: float32
    array}: the network alone, on one (S, S) image in [0, 1]. torch: the latest checkpoint and
    `build(cfg)`, the architecture (model is the torch module). onnx*: <run>/onnx/ as written by
    `orthoagent export-onnx` (model is None; torch is never imported)."""
    if runtime not in RUNTIMES:
        raise ValueError(f"runtime must be one of {', '.join(RUNTIMES)}, not {runtime!r}")
    if runtime == "torch":
        torch, cfg, state, name = _load(run_or_ckpt, device)
        if cfg.task != task:
            raise ValueError(f"{run_or_ckpt} is a {cfg.task} run, not {task}")
        model = build(cfg).to(device).eval()
        model.load_state_dict(state["model"])

        def net(image: np.ndarray) -> dict[str, np.ndarray]:
            with torch.no_grad():
                out = model(torch.from_numpy(image)[None, None].to(device))
            out = out if isinstance(out, dict) else {"logits": out}
            return {k: v.float().cpu().numpy() for k, v in out.items()}

        return cfg, state["run_id"], name, net, model
    if device != "cpu":
        raise ValueError(f"the ONNX runtimes run on the CPU here, not {device}")
    cfg, manifest, net = _onnx(run_or_ckpt, runtime)
    if cfg.task != task:
        raise ValueError(f"{run_or_ckpt} is a {cfg.task} run, not {task}")
    name = f"model:{manifest['run_id']}@step{manifest['step']}/{runtime}"
    return cfg, manifest["run_id"], name, net, None


def _onnx(path: str | Path, runtime: str):
    """(config, manifest, net) from an export directory (<run>/onnx or the directory itself).
    A file whose sha256 differs from its manifest is refused: it is not the model described."""
    import onnxruntime as ort

    from orthoagent.core.config import RunConfig

    p = Path(path)
    d = p if (p / "manifest.json").is_file() else p / "onnx"
    if not (d / "manifest.json").is_file():
        raise FileNotFoundError(f"no ONNX export under {p}: run `orthoagent export-onnx --run {p}`")
    manifest = json.loads((d / "manifest.json").read_text())
    variant = runtime.removeprefix("onnx").removeprefix("-") or "fp32"
    if variant not in manifest["variants"]:
        have = ", ".join(sorted(manifest["variants"]))
        raise FileNotFoundError(f"{d} has no {variant} file (it has {have}): see export-onnx")
    f = manifest["variants"][variant]
    data = (d / f["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != f["sha256"]:
        raise ValueError(f"{d / f['file']}: its sha256 differs from manifest.json; export it again")
    so = ort.SessionOptions()
    so.log_severity_level = 3  # errors only
    session = ort.InferenceSession(data, so, providers=["CPUExecutionProvider"])
    names = [o.name for o in session.get_outputs()]
    feed = session.get_inputs()[0].name

    def net(image: np.ndarray) -> dict[str, np.ndarray]:
        x = np.ascontiguousarray(image, np.float32)[None, None]
        return dict(zip(names, session.run(None, {feed: x}), strict=True))

    return RunConfig.model_validate(manifest["config"]), manifest, net


def _classifier(cfg):
    from orthoagent.models.classifier import build_classifier

    return build_classifier(cfg.model.model_copy(update={"pretrained": False}))  # weights: ckpt


def _centernet(cfg):
    from orthoagent.models.dense import CenterNet

    return CenterNet(cfg.model.name.removeprefix("centernet_"))


def _segnet(cfg):
    from orthoagent.data.fracture_axes import CHANNELS
    from orthoagent.models.dense import SegNet

    return SegNet(cfg.model.name.removeprefix("unet_"), False, classes=len(CHANNELS))


class _Calibrated:
    """T-049: a temperature fitted on val for exactly this run (configs/calibration/)."""

    run_id: str
    _calibration: dict | None = None
    _applies_to = "probability"

    @property
    def calibration(self) -> dict | None:
        return self._calibration

    @calibration.setter
    def calibration(self, cal: dict | None) -> None:
        if cal is not None and (cal.get("run_id") != self.run_id or "temperature" not in cal):
            raise ValueError(f"calibration calibrates {cal.get('run_id')}, not {self.run_id}")
        self._calibration = cal

    def _calibration_block(self) -> dict:
        cal = self._calibration or {}
        return {
            "method": "temperature",
            "temperature": float(cal["temperature"]),
            "fitted_on": cal.get("fitted_on"),
            "n": cal.get("n"),
            "applies_to": self._applies_to,
        }


class ModelFracturePredictor(_Calibrated):
    """Our classifier run as detect_fracture's predictor. With a T-049 calibration (a
    temperature fitted on val, configs/calibration/<run_id>.json) the reported probability is
    calibrated and the raw one is kept next to it. The decision and `probability()` (what the
    D-016 ensemble fuses) stay on the raw score, so thresholds keep their meaning."""

    def __init__(
        self,
        run_or_ckpt: str | Path,
        *,
        threshold: float = 0.5,
        device: str = "cpu",
        calibration: dict | None = None,
        runtime: str = "torch",
    ) -> None:
        self.cfg, self.run_id, self.name, self._net, self.model = _open(
            run_or_ckpt, runtime, device, "classification", _classifier
        )
        self.threshold, self.device, self.runtime = threshold, device, runtime
        self.calibration = calibration

    def heads(self, case: Case) -> dict[str, np.ndarray]:
        """The network's raw output for this case: {"logits": [1, classes]}."""
        return self._net(_model_input(case, self.cfg.data.image_size)[0])

    def probability(self, case: Case, heads: dict | None = None) -> float:
        """The raw softmax probability, as trained."""
        return float(softmax((heads if heads is not None else self.heads(case))["logits"][0])[1])

    def predict(self, case: Case, heads: dict | None = None) -> dict:
        logits = (heads if heads is not None else self.heads(case))["logits"][0]
        prob = float(softmax(logits)[1])
        out = {"fracture_present": prob >= self.threshold, "probability": prob, "box_xyxy": None}
        if self._calibration is not None:
            t = float(self._calibration["temperature"])
            out["probability"] = float(softmax(logits / t)[1])
            out["raw_probability"] = prob
            out["calibration"] = self._calibration_block()
        return out


class DetectorFracturePredictor:
    def __init__(
        self,
        run_or_ckpt: str | Path,
        *,
        threshold: float = 0.3,
        device: str = "cpu",
        runtime: str = "torch",
    ) -> None:
        self.cfg, self.run_id, self.name, self._net, self.model = _open(
            run_or_ckpt, runtime, device, "detection", _centernet
        )
        self.threshold, self.device, self.runtime = threshold, device, runtime

    def heads(self, case: Case) -> dict[str, np.ndarray]:
        """The network's raw outputs for this case: {"hm": [1, 1, s, s] heatmap logits, "wh",
        "off": [1, 2, s, s]}, s = input size / stride."""
        return self._net(_model_input(case, self.cfg.data.image_size)[0])

    def boxes(
        self, case: Case, k: int = 5, heads: dict | None = None
    ) -> list[tuple[list[float], float]]:
        """Top-k (box_xyxy in the case image's pixels, score), best first."""
        size = self.cfg.data.image_size
        h = heads if heads is not None else self.heads(case)
        stride = size // h["hm"].shape[-1]
        det = centernet_peaks(h["hm"][0], h["wh"][0], h["off"][0], k=k, stride=stride)
        lb = Letterbox.fit(case.image.shape, (size, size))
        return [(lb.box_to_original([float(v) for v in d[:4]]), float(d[4])) for d in det]

    def predict(self, case: Case, heads: dict | None = None) -> dict:
        box, score = self.boxes(case, k=1, heads=heads)[0]
        present = score >= self.threshold
        return {
            "fracture_present": present,
            "probability": score,
            "box_xyxy": box if present else None,
        }


class EnsemblePredictor:
    """Fused score = mean(classifier probability, detector peak score); the detector says where.

    D-016: on FracAtlas val the mean beats both members (AUROC 0.910 vs 0.881 / 0.892), with no
    tuned weights. The fused score is not a probability (its operating point is 0.084). With a
    T-049 calibration (configs/calibration/<cls run>+<det run>.json, fitted on val) the reported
    probability is Platt-scaled, `raw_probability` keeps the fused score, and the decision stays
    on the fused score at the file's val operating point. `threshold` overrides that point;
    without either, the classifier's threshold applies.
    """

    def __init__(
        self,
        classifier,
        detector,
        *,
        threshold: float | None = None,
        calibration: dict | None = None,
    ):
        self.classifier, self.detector = classifier, detector
        self.name = f"{classifier.name}+{detector.name}"
        self.run_id = "+".join(getattr(m, "run_id", m.name) for m in (classifier, detector))
        self._threshold, self.calibration = threshold, calibration

    @property
    def calibration(self) -> dict | None:
        return self._calibration

    @calibration.setter
    def calibration(self, cal: dict | None) -> None:
        if cal is not None and (
            cal.get("run_id") != self.run_id or cal.get("method") != "platt"
            or not {"a", "b"} <= set(cal)
        ):  # fmt: skip
            raise ValueError(f"calibration calibrates {cal.get('run_id')}, not {self.run_id}")
        self._calibration = cal

    @property
    def threshold(self) -> float:
        if self._threshold is not None:
            return self._threshold
        if self._calibration is not None and "threshold" in self._calibration:
            return float(self._calibration["threshold"])
        return self.classifier.threshold

    def heads(self, case: Case) -> dict[str, np.ndarray]:
        """Both networks' raw outputs, named cls.* and det.*."""
        out = {f"cls.{k}": v for k, v in self.classifier.heads(case).items()}
        return out | {f"det.{k}": v for k, v in self.detector.heads(case).items()}

    def predict(self, case: Case, heads: dict | None = None) -> dict:
        if heads is None:
            p_cls = self.classifier.probability(case)
            box, p_det = self.detector.boxes(case, k=1)[0]
        else:
            part = {m: {k.removeprefix(f"{m}."): v for k, v in heads.items() if k.startswith(m)}
                    for m in ("cls", "det")}  # fmt: skip
            p_cls = self.classifier.probability(case, heads=part["cls"])
            box, p_det = self.detector.boxes(case, k=1, heads=part["det"])[0]
        prob = (p_cls + p_det) / 2
        present = prob >= self.threshold
        out = {
            "fracture_present": present,
            "probability": prob,
            "box_xyxy": box if present else None,
        }
        if self._calibration is not None:
            cal = self._calibration
            q = min(max(prob, 1e-12), 1 - 1e-12)  # the clip of evals.calibration._logit
            z = math.log(q / (1 - q))
            out["probability"] = 1 / (1 + math.exp(-(float(cal["a"]) * z + float(cal["b"]))))
            out["raw_probability"] = prob
            out["calibration"] = {
                "method": "platt",
                "a": float(cal["a"]),
                "b": float(cal["b"]),
                "threshold": self.threshold,
                "fitted_on": cal.get("fitted_on"),
                "n": cal.get("n"),
                "applies_to": "probability",
            }
        return out


class ModelKneeSegmenter:
    """Our 3D U-Net run (T-041) as the knee tools' segmenter: sliding-window labels per volume.

    Same input normalisation as training (uint8 cache / 255). On CPU a whole knee takes minutes;
    use device="cuda" for evals.
    """

    def __init__(
        self,
        run_or_ckpt: str | Path,
        *,
        device: str = "cpu",
        overlap: float = 0.5,
        calibration: dict | None = None,
    ):
        from orthoagent.models.unet3d import UNet3D

        torch, self.cfg, state, self.name = _load(run_or_ckpt, device)
        if self.cfg.task != "segmentation3d":
            raise ValueError(f"{run_or_ckpt} is a {self.cfg.task} run, not segmentation3d")
        self.run_id = state["run_id"]
        # T-048: val-fitted thickness bias of THIS run (evals.knee_eval.fit_thickness_offsets)
        if calibration is not None and calibration.get("run_id") != self.run_id:
            raise ValueError(f"calibration is for {calibration.get('run_id')}, not {self.run_id}")
        self.calibration = calibration
        m = self.cfg.model
        self.n_classes = 6
        self.model = UNet3D(n_classes=self.n_classes, base=m.base_channels).to(device).eval()
        self.model.load_state_dict(state["model"])
        self.device, self.overlap, self._torch = device, overlap, torch

    def segment(self, case) -> np.ndarray:
        from orthoagent.models.unet3d import sliding_window

        torch = self._torch
        x = torch.from_numpy(np.asarray(case.image, np.float32) / 255.0)[None].to(self.device)
        ac = torch.autocast("cuda", dtype=torch.float16) if self.device.startswith("cuda") else None
        with torch.no_grad():
            probs = sliding_window(
                self.model,
                x,
                tuple(self.cfg.data.patch_size),
                n_classes=self.n_classes,
                overlap=self.overlap,
                autocast=ac,
            )
        return probs.argmax(0).to(torch.uint8).cpu().numpy()


class ModelKLGrader(_Calibrated):
    """Our KL-grade classifier run (T-044) behind the kl_grade tool: softmax over grades 0-4.
    `probabilities()` is the raw softmax; `predict()` is what the tool reports, calibrated when
    a T-049 calibration is set (the grade, the argmax, never moves)."""

    _applies_to = "probabilities"

    def __init__(
        self, run_or_ckpt: str | Path, *, device: str = "cpu", calibration: dict | None = None
    ) -> None:
        from orthoagent.models.classifier import build_classifier

        torch, self.cfg, state, self.name = _load(run_or_ckpt, device)
        if self.cfg.task != "classification" or self.cfg.model.num_classes != 5:
            raise ValueError(f"{run_or_ckpt} is not a 5-grade classification run")
        arch = self.cfg.model.model_copy(update={"pretrained": False})
        self.model = build_classifier(arch).to(device).eval()
        self.model.load_state_dict(state["model"])
        self.device, self._torch = device, torch
        self.run_id = state["run_id"]
        self.calibration = calibration

    def _logits(self, case):
        torch = self._torch
        img = np.asarray(case.image, np.float32) / 255.0
        x = torch.from_numpy(img)[None, None].to(self.device)
        size = self.cfg.data.image_size
        if x.shape[-1] != size:
            x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear")
        with torch.no_grad():
            return self.model(x).float()[0]

    def probabilities(self, case) -> list[float]:
        return self._logits(case).softmax(-1).cpu().tolist()

    def predict(self, case) -> dict:
        z = self._logits(case)
        raw = z.softmax(-1).cpu().tolist()
        if self._calibration is None:
            return {"probabilities": raw}
        t = float(self._calibration["temperature"])
        return {
            "probabilities": (z / t).softmax(-1).cpu().tolist(),
            "raw_probabilities": raw,
            "calibration": self._calibration_block(),
        }


class ModelAxisSegmenter:
    """T-026: an axis run (SegNet, one sigmoid channel per fracture_axes.CHANNELS) as the
    per-bone segmenter of measure_angulation. Post-processing = fracture_axes.predicted_bones:
    threshold, MorphCC, PCA; rel = fallback for a faint fragment (chosen on fold 0, D-026)."""

    def __init__(
        self,
        run_or_ckpt: str | Path,
        *,
        threshold: float = 0.5,
        rel: float | None = None,
        device: str = "cpu",
        runtime: str = "torch",
    ) -> None:
        self.cfg, self.run_id, self.name, self._net, self.model = _open(
            run_or_ckpt, runtime, device, "axis", _segnet
        )
        self.threshold, self.rel, self.device, self.runtime = threshold, rel, device, runtime

    def heads(self, case: Case) -> dict[str, np.ndarray]:
        """The network's raw output for this case: {"logits": [1, len(CHANNELS), S, S]}."""
        return self._net(_model_input(case, self.cfg.data.image_size)[0])

    def probabilities(self, case: Case, heads: dict | None = None) -> np.ndarray:
        """[len(CHANNELS), S, S] sigmoid probabilities in the model's input pixels (the case
        image's own pixels when it is a cache case, already S x S)."""
        return sigmoid((heads if heads is not None else self.heads(case))["logits"])[0]

    def bones(self, case: Case, heads: dict | None = None) -> dict[str, dict]:
        """Per bone, axes in the case image's pixels. Post-processing runs at the model's size
        (its thresholds and line widths were chosen there); a letterbox keeps angles."""
        from orthoagent.data.fracture_axes import predicted_bones

        size = self.cfg.data.image_size
        prob = self.probabilities(case, heads)
        lb = Letterbox.fit(case.image.shape, (size, size))
        out = predicted_bones(prob, self.threshold, self.rel)
        for d in out.values():
            for key in ("proximal_axis", "distal_axis"):
                if d.get(key) is not None and not lb.identity:
                    p0, p1 = lb.to_original(np.asarray(d[key], np.float64))
                    d[key] = (tuple(p0), tuple(p1))
        return out
