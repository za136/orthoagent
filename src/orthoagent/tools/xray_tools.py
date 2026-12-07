"""Module A tools: fracture X-ray cases, predictors and the agent-facing tool set.

The agent sees only case ids and tool outputs, never pixels. Behind each tool sits a swappable
component:

    CaseStore          where images (and ground truth, if any) come from
    FracturePredictor  oracle (ground truth) now -> own trained classifier/detector later
    FragmentSegmenter  oracle now -> own trained fragment segmentation model later

Starting with oracles is deliberate (D-004 "agent first, own models later"): the agent loop,
grounding gate and evals are built and tested first, then each oracle is replaced by a model
we trained, and the eval shows exactly what the model costs in accuracy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from pydantic import BaseModel, Field

from orthoagent.data.synthetic import SynthSample, render_sample
from orthoagent.tools.geometry import angulation_from_masks
from orthoagent.tools.registry import Tool, ToolRegistry


@dataclass(frozen=True)
class RealTruth:
    """Ground truth of a labelled real radiograph (FracAtlas). No fragment masks or angulation:
    public datasets do not have them (module A doc, open problem A-1)."""

    fracture_present: bool
    boxes_xyxy: tuple[tuple[float, float, float, float], ...]  # cache pixels
    region: str
    angulation_deg: float | None = None

    @property
    def crack_box_xyxy(self) -> tuple[float, float, float, float] | None:
        return self.boxes_xyxy[0] if self.boxes_xyxy else None


@dataclass(frozen=True)
class Case:
    case_id: str
    image: np.ndarray  # float32 (H, W) in [0, 1]
    truth: SynthSample | RealTruth | None = None  # ground truth when known
    # letterbox geometry for cached real images: original px = (cache px - pad) / scale
    scale: float = 1.0
    pad_xy: tuple[int, int] = (0, 0)

    def to_original(self, box: list[float]) -> list[float]:
        (px, py), k = self.pad_xy, self.scale
        x0, y0, x1, y1 = box
        return [(x0 - px) / k, (y0 - py) / k, (x1 - px) / k, (y1 - py) / k]


class CaseStore(Protocol):
    def get(self, case_id: str) -> Case: ...

    def case_ids(self, split: str, n: int | None = None) -> list[str]: ...


class SyntheticCaseStore:
    """Case ids look like 'synth-val-0003' -> render_sample(3, split='val')."""

    _ID = re.compile(r"^synth-(train|val|test)-(\d+)$")

    def __init__(self, *, size: int = 64, seed: int = 0, fracture_rate: float = 0.5) -> None:
        self.size, self.seed, self.rate = size, seed, fracture_rate

    def get(self, case_id: str) -> Case:
        m = self._ID.match(case_id)
        if not m:
            raise KeyError(f"unknown case id {case_id!r}; expected like 'synth-val-0003'")
        s = render_sample(
            int(m.group(2)),
            size=self.size,
            split=m.group(1),
            seed=self.seed,
            fracture_rate=self.rate,
        )
        return Case(case_id, s.image, s)

    @staticmethod
    def case_id(split: str, index: int) -> str:
        return f"synth-{split}-{index:04d}"

    def case_ids(self, split: str, n: int | None = None) -> list[str]:
        return [self.case_id(split, i) for i in range(n if n is not None else 1000)]


class FracAtlasCaseStore:
    """Case ids look like 'fracatlas-IMG0000019' -> the prepared FracAtlas cache (T-020/T-025).

    Images are the letterboxed cache pixels the models were trained on; boxes that tools return
    are mapped back to ORIGINAL image pixels via Case.to_original."""

    PREFIX = "fracatlas-"

    def __init__(self, root: str) -> None:
        from orthoagent.data.fracatlas import FracAtlasCache

        self.cache = FracAtlasCache(root)

    def get(self, case_id: str) -> Case:
        if not case_id.startswith(self.PREFIX):
            raise KeyError(f"unknown case id {case_id!r}; expected like 'fracatlas-IMG0000019'")
        try:
            n = self.cache.position(case_id[len(self.PREFIX) :])
        except KeyError:
            raise KeyError(f"unknown case id {case_id!r}") from None
        it = self.cache.items[n]
        truth = RealTruth(
            fracture_present=bool(it["fractured"]),
            boxes_xyxy=tuple(tuple(b) for b in it["boxes_xyxy"]),
            region=it["region"],
        )
        image = self.cache.image(n).astype(np.float32) / 255.0
        return Case(case_id, image, truth, scale=it["scale"], pad_xy=tuple(it["pad_xy"]))

    def case_ids(self, split: str, n: int | None = None) -> list[str]:
        ids = [self.PREFIX + self.cache.items[i]["id"] for i in self.cache.indices(split)]
        return ids[:n] if n is not None else ids


class FracturePredictor(Protocol):
    name: str

    def predict(self, case: Case) -> dict:
        """-> {"fracture_present": bool, "probability": float, "box_xyxy": list | None}"""
        ...


class FragmentSegmenter(Protocol):
    name: str

    def segment(self, case: Case) -> tuple[np.ndarray, np.ndarray] | None:
        """-> (proximal_mask, distal_mask), or None if no separate fragments are found."""
        ...


class OracleFracturePredictor:
    name = "oracle"

    def predict(self, case: Case) -> dict:
        if case.truth is None:
            raise ValueError("oracle needs ground truth")
        t = case.truth
        box = [round(v, 1) for v in t.crack_box_xyxy] if t.crack_box_xyxy else None
        return {
            "fracture_present": t.fracture_present,
            "probability": 1.0 if t.fracture_present else 0.0,
            "box_xyxy": box,
        }


class OracleFragmentSegmenter:
    name = "oracle"

    def segment(self, case: Case) -> tuple[np.ndarray, np.ndarray] | None:
        if not isinstance(case.truth, SynthSample):
            raise ValueError("oracle fragments need synthetic ground truth")
        t = case.truth
        if t.distal_mask is None or t.distal_mask.sum() < 3:
            return None
        return t.proximal_mask, t.distal_mask


class UnavailableFragmentSegmenter:
    """For real radiographs: no fragment model exists yet (A-1), so angulation is UNAVAILABLE,
    never a plausible-looking guess (AGENTS.md rule 5)."""

    name = "none"
    available = False
    reason = "no fragment segmentation model for real radiographs yet (open problem A-1)"

    def segment(self, case: Case) -> tuple[np.ndarray, np.ndarray] | None:
        raise NotImplementedError(self.reason)


class CaseParams(BaseModel):
    case_id: str = Field(
        description="Case identifier, e.g. 'synth-val-0003' or 'fracatlas-IMG0000019'."
    )


def _seg_out(seg: tuple) -> list[list[float]]:
    return [[round(seg[0][0], 1), round(seg[0][1], 1)], [round(seg[1][0], 1), round(seg[1][1], 1)]]


def build_xray_registry(
    store: CaseStore,
    predictor: FracturePredictor,
    segmenter: FragmentSegmenter,
) -> ToolRegistry:
    reg = ToolRegistry()

    def detect_fracture(p: CaseParams) -> dict:
        case = store.get(p.case_id)
        out = predictor.predict(case)
        box = out.get("box_xyxy")
        if box is not None:  # report boxes in original image pixels
            box = [round(v, 1) for v in case.to_original(box)]
        return {
            "case_id": p.case_id,
            "fracture_present": bool(out["fracture_present"]),
            "probability": round(float(out["probability"]), 4),
            "box_xyxy": box,
            "source": predictor.name,
        }

    def measure_angulation(p: CaseParams) -> dict:
        if not getattr(segmenter, "available", True):
            return {
                "case_id": p.case_id,
                "status": "UNAVAILABLE",
                "reason": getattr(segmenter, "reason", "no fragment segmenter"),
                "source": segmenter.name,
            }
        masks = segmenter.segment(store.get(p.case_id))
        if masks is None:
            return {"case_id": p.case_id, "status": "NO_FRAGMENTS", "source": segmenter.name}
        g = angulation_from_masks(*masks)
        return {
            "case_id": p.case_id,
            "status": "OK",
            "angulation_deg": round(g["angulation_deg"], 2),
            "proximal_axis": _seg_out(g["proximal_axis"]),
            "distal_axis": _seg_out(g["distal_axis"]),
            "source": segmenter.name,
        }

    reg.register(
        Tool(
            "detect_fracture",
            "Detect whether the radiograph shows a fracture. Returns fracture_present, "
            "a probability in [0, 1] and, when available, the fracture bounding box in pixels.",
            CaseParams,
            detect_fracture,
        )
    )
    reg.register(
        Tool(
            "measure_angulation",
            "Measure angulation (degrees) between the two main fracture fragments from their "
            "segmentation. status NO_FRAGMENTS means no separate fragments were found; "
            "UNAVAILABLE means angulation cannot be measured for this image type.",
            CaseParams,
            measure_angulation,
        )
    )
    return reg
