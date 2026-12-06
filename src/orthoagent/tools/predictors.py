"""Predictors backed by models WE trained: drop-in replacements for the oracles in xray_tools.

ModelFracturePredictor loads a run directory (or a checkpoint file) produced by the trainer and
answers detect_fracture with the classifier's softmax probability. torch is imported lazily so
the agent can run with oracles on a machine without the ML stack.
"""

from __future__ import annotations

from pathlib import Path

from orthoagent.tools.xray_tools import Case


class ModelFracturePredictor:
    def __init__(
        self, run_or_ckpt: str | Path, *, threshold: float = 0.5, device: str = "cpu"
    ) -> None:
        import torch

        from orthoagent.core.checkpoint import CheckpointManager
        from orthoagent.core.config import RunConfig
        from orthoagent.models.classifier import build_classifier

        p = Path(run_or_ckpt)
        ckpt = CheckpointManager(p / "checkpoints").latest() if p.is_dir() else p
        if ckpt is None:
            raise FileNotFoundError(f"no checkpoint under {p}")
        state = CheckpointManager.load(ckpt, map_location=device)
        self.cfg = RunConfig.model_validate(state["config"])
        self.model = build_classifier(self.cfg.model).to(device).eval()
        self.model.load_state_dict(state["model"])
        self.threshold, self.device, self._torch = threshold, device, torch
        self.name = f"model:{state['run_id']}@step{state['step']}"

    def predict(self, case: Case) -> dict:
        torch = self._torch
        h, w = case.image.shape
        want = self.cfg.data.image_size
        if (h, w) != (want, want):
            raise ValueError(f"image is {h}x{w}; model trained on {want}x{want}")
        with torch.no_grad():
            x = torch.from_numpy(case.image)[None, None].to(self.device)
            prob = float(self.model(x).softmax(-1)[0, 1])
        return {"fracture_present": prob >= self.threshold, "probability": prob, "box_xyxy": None}
