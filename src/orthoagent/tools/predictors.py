"""Predictors backed by models WE trained: drop-in replacements for the oracles in xray_tools.

    ModelFracturePredictor     classifier run -> softmax probability (no box)       T-021
    DetectorFracturePredictor  CenterNet run  -> top peak score + its box           T-023
    EnsemblePredictor          mean of classifier probability and detector peak score (D-016),
                               box from the detector when the fused score says "fracture" T-025

Each loads a run directory (or a checkpoint file) produced by the trainer. Boxes come out in
the model's input pixels (the cache for FracAtlas); the tool maps them to original pixels.
torch is imported lazily so the agent can run with oracles on a machine without the ML stack.
Thresholds are operating points chosen on VAL (`orthoagent eval-model` prints the Youden one).
"""

from __future__ import annotations

from pathlib import Path

from orthoagent.tools.xray_tools import Case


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


def _check_size(case: Case, want: int) -> None:
    h, w = case.image.shape
    if (h, w) != (want, want):
        raise ValueError(f"image is {h}x{w}; model trained on {want}x{want}")


class ModelFracturePredictor:
    def __init__(
        self, run_or_ckpt: str | Path, *, threshold: float = 0.5, device: str = "cpu"
    ) -> None:
        from orthoagent.models.classifier import build_classifier

        torch, self.cfg, state, self.name = _load(run_or_ckpt, device)
        if self.cfg.task != "classification":
            raise ValueError(f"{run_or_ckpt} is a {self.cfg.task} run, not classification")
        arch = self.cfg.model.model_copy(update={"pretrained": False})  # weights from ckpt
        self.model = build_classifier(arch).to(device).eval()
        self.model.load_state_dict(state["model"])
        self.threshold, self.device, self._torch = threshold, device, torch

    def probability(self, case: Case) -> float:
        _check_size(case, self.cfg.data.image_size)
        torch = self._torch
        with torch.no_grad():
            x = torch.from_numpy(case.image)[None, None].to(self.device)
            return float(self.model(x).softmax(-1)[0, 1])

    def predict(self, case: Case) -> dict:
        prob = self.probability(case)
        return {"fracture_present": prob >= self.threshold, "probability": prob, "box_xyxy": None}


class DetectorFracturePredictor:
    def __init__(
        self, run_or_ckpt: str | Path, *, threshold: float = 0.3, device: str = "cpu"
    ) -> None:
        from orthoagent.models.dense import CenterNet

        torch, self.cfg, state, self.name = _load(run_or_ckpt, device)
        if self.cfg.task != "detection":
            raise ValueError(f"{run_or_ckpt} is a {self.cfg.task} run, not detection")
        backbone = self.cfg.model.name.removeprefix("centernet_")
        self.model = CenterNet(backbone).to(device).eval()
        self.model.load_state_dict(state["model"])
        self.threshold, self.device, self._torch = threshold, device, torch

    def boxes(self, case: Case, k: int = 5) -> list[tuple[list[float], float]]:
        """Top-k (box_xyxy in model px, score), best first."""
        from orthoagent.models.dense import decode_centernet

        _check_size(case, self.cfg.data.image_size)
        torch = self._torch
        with torch.no_grad():
            x = torch.from_numpy(case.image)[None, None].to(self.device)
            det = decode_centernet(self.model(x), k=k)[0].cpu().numpy()
        return [([float(v) for v in d[:4]], float(d[4])) for d in det]

    def predict(self, case: Case) -> dict:
        box, score = self.boxes(case, k=1)[0]
        present = score >= self.threshold
        return {
            "fracture_present": present,
            "probability": score,
            "box_xyxy": box if present else None,
        }


class EnsemblePredictor:
    """Fused score = mean(classifier probability, detector peak score); the detector says where.

    D-016: on FracAtlas val the mean beats both members (AUROC 0.910 vs 0.881 / 0.892), with no
    tuned weights. `threshold` applies to the fused score; it defaults to the classifier's.
    """

    def __init__(self, classifier, detector, *, threshold: float | None = None):
        self.classifier, self.detector = classifier, detector
        self.threshold = classifier.threshold if threshold is None else threshold
        self.name = f"{classifier.name}+{detector.name}"

    def predict(self, case: Case) -> dict:
        p_cls = self.classifier.probability(case)
        box, p_det = self.detector.boxes(case, k=1)[0]
        prob = (p_cls + p_det) / 2
        present = prob >= self.threshold
        return {
            "fracture_present": present,
            "probability": prob,
            "box_xyxy": box if present else None,
        }
