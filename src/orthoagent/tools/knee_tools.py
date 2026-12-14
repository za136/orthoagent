"""Module B tools (T-045): knee MRI segmentation + cartilage thickness, as agent tools.

    segment_knee(case_id)                    structure volumes (mL) from the segmentation
    cartilage_thickness(case_id, structure)  regional thickness stats (tools/cartilage.py)
    kl_grade(case_id)                        knee X-ray Kellgren-Lawrence grade 0-4 (T-044),
                                             build_kl_registry, merged in by the caller

Both work on one segmentation per case, made once and cached: the model is the expensive part.
The segmenter is injected: OracleKneeSegmenter (manual labels; for testing the agent and as an
upper bound) or ModelKneeSegmenter (our 3D U-Net, tools/predictors.py). Cases are OAIZIB-CM
volumes from the cache (data/oaizib.py); ids are the dataset's own, e.g. 'oaizib_001'.
torch-free at module level.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, Field

from orthoagent.data.oaizib import LABELS, OAIZIBCache
from orthoagent.tools.cartilage import cartilage_thickness
from orthoagent.tools.registry import Tool, ToolRegistry

Structure = Literal["femoral_cartilage", "medial_tibial_cartilage", "lateral_tibial_cartilage"]


@dataclass
class KneeCase:
    case_id: str
    image: np.ndarray  # uint8 (D, H, W), memory-mapped
    spacing: tuple[float, float, float]  # mm per voxel along each axis
    labels: np.ndarray | None  # manual labels (ground truth); None if unavailable


class KneeCaseStore:
    def __init__(self, root: str) -> None:
        self.cache = OAIZIBCache(root)

    def get(self, case_id: str) -> KneeCase:
        try:
            n = self.cache.position(case_id)
        except KeyError:
            raise KeyError(f"unknown case id {case_id!r}") from None
        return KneeCase(case_id, self.cache.image(n), self.cache.spacing(n), self.cache.label(n))

    def case_ids(self, split: str, n: int | None = None) -> list[str]:
        ids = [self.cache.items[i]["id"] for i in self.cache.indices(split)]
        return ids[:n] if n is not None else ids


class KneeSegmenter(Protocol):
    name: str

    def segment(self, case: KneeCase) -> np.ndarray: ...


class OracleKneeSegmenter:
    """The manual labels. Agent tests and the eval's upper bound, never a real prediction."""

    name = "oracle:manual-labels"

    def segment(self, case: KneeCase) -> np.ndarray:
        if case.labels is None:
            raise ValueError(f"no manual labels for {case.case_id}")
        return np.asarray(case.labels)


class KneeCaseParams(BaseModel):
    case_id: str = Field(
        description="Knee case id: an MRI ('oaizib_001') or a knee X-ray ('kneexr-test-9003175_1')."
    )


class ThicknessParams(KneeCaseParams):
    structure: Structure = Field(description="Which cartilage plate to measure.")


def build_knee_registry(
    store: KneeCaseStore, segmenter: KneeSegmenter, *, cache_size: int = 4
) -> ToolRegistry:
    reg = ToolRegistry()
    segs: OrderedDict[str, np.ndarray] = OrderedDict()

    def seg_of(case_id: str) -> tuple[KneeCase, np.ndarray]:
        case = store.get(case_id)
        if case_id not in segs:
            segs[case_id] = segmenter.segment(case)
            while len(segs) > cache_size:
                segs.popitem(last=False)
        return case, segs[case_id]

    def segment_knee(p: KneeCaseParams) -> dict:
        case, lab = seg_of(p.case_id)
        voxel_ml = float(np.prod(case.spacing)) / 1000.0
        counts = np.bincount(lab.ravel(), minlength=len(LABELS))
        return {
            "case_id": p.case_id,
            "status": "OK",
            "volumes_ml": {
                LABELS[c]: round(float(counts[c]) * voxel_ml, 2) for c in range(1, len(LABELS))
            },
            "source": segmenter.name,
        }

    def thickness(p: ThicknessParams) -> dict:
        case, lab = seg_of(p.case_id)
        out = cartilage_thickness(lab, case.spacing, p.structure)
        # T-048: a model segmenter may carry a val-fitted additive bias of its mean thickness
        cal = getattr(segmenter, "calibration", None) or {}
        off = (cal.get("mean_offset_mm") or {}).get(p.structure)
        if off is not None and out.get("status") == "OK" and out.get("mean_mm") is not None:
            out = {
                **out,
                "mean_mm": round(out["mean_mm"] - off, 2),
                "raw_mean_mm": out["mean_mm"],
                "calibration": {
                    "mean_offset_mm": off,
                    "fitted_on": cal.get("fitted_on"),
                    "n": cal.get("n"),
                    "applies_to": "mean_mm",
                },
            }
        return {"case_id": p.case_id, **out, "source": segmenter.name}

    reg.register(
        Tool(
            "segment_knee",
            "Segment the knee MRI into femur, tibia and the three cartilage plates. Returns the "
            "volume of each structure in mL.",
            KneeCaseParams,
            segment_knee,
        )
    )
    reg.register(
        Tool(
            "cartilage_thickness",
            "Cartilage thickness of one plate in mm, from the segmentation: mean_mm, median_mm, "
            "p5_mm (thinnest 5%), max_mm, pct_below_thin (% of points under thin_threshold_mm). "
            "femoral_cartilage also gives medial/lateral regions. status other than OK means the "
            "plate could not be measured. With a calibrated segmentation model, mean_mm is "
            "bias-corrected (raw_mean_mm keeps the model's value; the other statistics are raw).",
            ThicknessParams,
            thickness,
        )
    )
    return reg


# --- knee X-ray: Kellgren-Lawrence grade (T-044) -------------------------------------------


@dataclass
class KneeXray:
    case_id: str
    image: np.ndarray  # uint8 (224, 224)
    kl: int | None  # reference grade (ground truth), None if unknown


class KneeXrayStore:
    """Knee radiographs from the KL cache (data/kneekl.py); ids like 'kneexr-test-9003175_1'."""

    def __init__(self, root: str) -> None:
        from orthoagent.data.kneekl import KneeKLCache

        self.cache = KneeKLCache(root)

    def get(self, case_id: str) -> KneeXray:
        try:
            n = self.cache.position(case_id)
        except KeyError:
            raise KeyError(f"unknown case id {case_id!r}") from None
        return KneeXray(case_id, self.cache.image(n), self.cache.items[n]["kl"])

    def case_ids(self, split: str, n: int | None = None) -> list[str]:
        ids = [self.cache.items[i]["id"] for i in self.cache.indices(split)]
        return ids[:n] if n is not None else ids


class KLGrader(Protocol):
    name: str

    def probabilities(self, case: KneeXray) -> list[float]: ...


class OracleKLGrader:
    """The reference grade as a one-hot 'prediction'. For tests and upper bounds only."""

    name = "oracle:reference-grade"

    def probabilities(self, case: KneeXray) -> list[float]:
        if case.kl is None:
            raise ValueError(f"no reference grade for {case.case_id}")
        return [1.0 if g == case.kl else 0.0 for g in range(5)]


def build_kl_registry(store: KneeXrayStore, grader: KLGrader) -> ToolRegistry:
    from orthoagent.data.kneekl import GRADES

    reg = ToolRegistry()

    def kl_grade(p: KneeCaseParams) -> dict:
        case = store.get(p.case_id)
        predict = getattr(grader, "predict", None)  # T-049: a calibrated model reports both
        out = predict(case) if predict else {"probabilities": grader.probabilities(case)}
        probs = [round(float(v), 4) for v in out["probabilities"]]
        g = int(np.argmax(probs))
        res = {
            "case_id": p.case_id,
            "status": "OK",
            "grade": g,
            "grade_name": GRADES[g],
            "probability": probs[g],
            "probabilities": probs,
            "source": grader.name,
        }
        if "raw_probabilities" in out:
            res["raw_probabilities"] = [round(float(v), 4) for v in out["raw_probabilities"]]
            res["calibration"] = out["calibration"]
        return res

    reg.register(
        Tool(
            "kl_grade",
            "Kellgren-Lawrence osteoarthritis grade (0 none, 1 doubtful, 2 minimal, 3 moderate, "
            "4 severe) of a knee X-ray, with the probability of each grade.",
            KneeCaseParams,
            kl_grade,
        )
    )
    return reg
