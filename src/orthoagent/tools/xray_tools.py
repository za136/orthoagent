"""Module A tools: fracture X-ray cases, predictors and the agent-facing tool set.

The agent sees only case ids and tool outputs, never pixels. Behind each tool sits a swappable
component:

    CaseStore          where images (and ground truth, if any) come from: synthetic, the dataset
                       caches, or any file the user names (FileCaseStore, T-060)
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

from orthoagent.data.fracture_axes import (
    BONES,
    FragmentAxis,
    bone_angles,
    line_masks,
    predicted_bones,
)
from orthoagent.data.image_file import OK, ImageRead, read_image
from orthoagent.data.synthetic import SynthSample, render_sample
from orthoagent.tools.geometry import angulation_from_masks
from orthoagent.tools.registry import Tool, ToolRegistry


@dataclass(frozen=True)
class RealTruth:
    """Ground truth of a labelled real radiograph (FracAtlas, GRAZPEDWRI-DX). Fragment axes and
    their angulation exist only for the GRAZ wrists labelled in D-023 (T-026): axes in cache
    pixels, bone_angles = label angulation per bone (fracture_axes.bone_angles)."""

    fracture_present: bool
    boxes_xyxy: tuple[tuple[float, float, float, float], ...]  # cache pixels
    region: str
    angulation_deg: float | None = None
    axes: tuple[FragmentAxis, ...] = ()
    bone_angles: dict[str, float] | None = None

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
    EXAMPLE = "fracatlas-IMG0000019"

    def __init__(self, root: str) -> None:
        from orthoagent.data.fracatlas import FracAtlasCache

        self.cache = FracAtlasCache(root)

    def get(self, case_id: str) -> Case:
        if not case_id.startswith(self.PREFIX):
            raise KeyError(f"unknown case id {case_id!r}; expected like {self.EXAMPLE!r}")
        try:
            n = self.cache.position(case_id[len(self.PREFIX) :])
        except KeyError:
            raise KeyError(f"unknown case id {case_id!r}; expected like {self.EXAMPLE!r}") from None
        it = self.cache.items[n]
        axes = tuple(
            FragmentAxis(a["bone"], a["location"], tuple(a["p0"]), tuple(a["p1"]))
            for a in it.get("axes") or []
        )
        angles = bone_angles(list(axes)) if axes else None
        truth = RealTruth(
            fracture_present=bool(it["fractured"]),
            boxes_xyxy=tuple(tuple(b) for b in it["boxes_xyxy"]),
            region=it["region"],
            # the headline angle, as measure_angulation picks it: first labelled bone
            angulation_deg=next((angles[b] for b in BONES if b in angles), None)
            if angles
            else None,
            axes=axes,
            bone_angles=angles,
        )
        image = self.cache.image(n).astype(np.float32) / 255.0
        return Case(case_id, image, truth, scale=it["scale"], pad_xy=tuple(it["pad_xy"]))

    def case_ids(self, split: str, n: int | None = None) -> list[str]:
        ids = [self.PREFIX + self.cache.items[i]["id"] for i in self.cache.indices(split)]
        return ids[:n] if n is not None else ids


class GrazCaseStore(FracAtlasCaseStore):
    """Case ids 'graz-<file stem>' -> the GRAZPEDWRI-DX cache (T-022, same contract). Wrists with
    D-023 fragment axes carry them in truth (T-026)."""

    PREFIX = "graz-"
    EXAMPLE = "graz-0003_0662359226_01_WRI-R1_M011"

    def axis_case_ids(self, fold: int | None = None) -> list[str]:
        """Cases with fragment-axis labels in the authors' split (optionally one fold)."""
        return [
            self.PREFIX + it["id"]
            for it in self.cache.items
            if it.get("axes") and it.get("axis_fold") is not None
            and (fold is None or it["axis_fold"] == fold)
        ]  # fmt: skip


class FileCaseStore:
    """Case ids 'file-<12 hex>' -> image files the user named (T-060), read by read_image.

    The id is the start of the sha256 of the file's bytes, never its name: a file name can hold
    a patient's name, and the id reaches the language model and the report. The same bytes
    give the same id. Cases hold the ORIGINAL pixels (scale 1, no pad), so tools report boxes
    and axes in the file's own pixels; each model letterboxes for itself (D-040). No ground
    truth: oracles refuse these cases."""

    PREFIX = "file-"
    EXAMPLE = "file-0123456789ab"

    def __init__(self) -> None:
        self._reads: dict[str, ImageRead] = {}

    def add(self, path: str) -> tuple[str | None, ImageRead]:
        """-> (case id, the read), or (None, the read) when its status is not OK."""
        read = read_image(path)
        if read.status != OK:
            return None, read
        case_id = self.PREFIX + read.sha256[:12]
        self._reads[case_id] = read
        return case_id, read

    def get(self, case_id: str) -> Case:
        read = self._reads.get(case_id)
        if read is None:
            raise KeyError(f"unknown case id {case_id!r}; expected like {self.EXAMPLE!r}")
        return Case(case_id, read.image)

    def info(self, case_id: str) -> dict:
        return self._reads[case_id].info()

    def case_ids(self, split: str, n: int | None = None) -> list[str]:
        ids = list(self._reads)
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


class OracleAxisSegmenter:
    """Per-bone angulation from the D-023 LABEL axes, drawn as lines and measured by the same
    post-processing as our model (fracture_axes.predicted_bones): isolates the agent's part on
    GRAZ wrists, like the knee's manual-label segmenter. A case without labels is an error."""

    name = "oracle-axes"

    def bones(self, case: Case) -> dict[str, dict]:
        t = case.truth
        if not isinstance(t, RealTruth) or not t.axes:
            raise ValueError(f"{case.case_id}: no fragment-axis labels for the oracle")
        size = case.image.shape[0]
        prob = line_masks(list(t.axes), size, radius=max(2.0, 2.5 * size / 448))
        return predicted_bones(prob.astype(np.float32))


class CaseParams(BaseModel):
    case_id: str = Field(
        description="Case identifier, e.g. 'synth-val-0003' or 'fracatlas-IMG0000019'."
    )


def _seg_out(seg: tuple) -> list[list[float]]:
    return [[round(seg[0][0], 1), round(seg[0][1], 1)], [round(seg[1][0], 1), round(seg[1][1], 1)]]


def fracture_output(case: Case, out: dict) -> dict:
    """A fracture predictor's answer as detect_fracture reports it: the box mapped back to the
    original image's pixels; box to 0.1 px, probabilities to 4 decimals (Python's round:
    exact ties go to even, which the T-068 fixtures hold a port to)."""
    box = out.get("box_xyxy")
    res = {
        "fracture_present": bool(out["fracture_present"]),
        "probability": round(float(out["probability"]), 4),
        "box_xyxy": None if box is None else [round(v, 1) for v in case.to_original(box)],
    }
    if "raw_probability" in out:  # T-049: a calibrated model keeps its raw score visible
        res["raw_probability"] = round(float(out["raw_probability"]), 4)
        res["calibration"] = out["calibration"]
    return res


def bone_output(case: Case, d: dict) -> dict:
    """One bone of a per-bone segmenter as measure_angulation reports it: axes mapped back to
    the original image's pixels, to 0.1 px; the angle to 2 decimals."""
    if d["status"] != "OK":
        return {"status": d["status"]}

    def seg(s) -> list[list[float]]:
        x0, y0, x1, y1 = case.to_original([*s[0], *s[1]])
        return _seg_out(((float(x0), float(y0)), (float(x1), float(y1))))

    return {
        "status": "OK",
        "angulation_deg": round(float(d["angulation_deg"]), 2),
        "proximal_axis": seg(d["proximal_axis"]),
        "distal_axis": seg(d["distal_axis"]),
    }


def build_xray_registry(
    store: CaseStore,
    predictor: FracturePredictor,
    segmenter: FragmentSegmenter,
) -> ToolRegistry:
    reg = ToolRegistry()

    def detect_fracture(p: CaseParams) -> dict:
        case = store.get(p.case_id)
        f = fracture_output(case, predictor.predict(case))
        head = ("fracture_present", "probability", "box_xyxy")
        res = {"case_id": p.case_id, **{k: f[k] for k in head}, "source": predictor.name}
        return res | {k: v for k, v in f.items() if k not in head}

    def measure_angulation(p: CaseParams) -> dict:
        if not getattr(segmenter, "available", True):
            return {
                "case_id": p.case_id,
                "status": "UNAVAILABLE",
                "reason": getattr(segmenter, "reason", "no fragment segmenter"),
                "source": segmenter.name,
            }
        if hasattr(segmenter, "bones"):  # forearm: radius and ulna separately (T-026)
            case = store.get(p.case_id)
            bones = {b: bone_output(case, d) for b, d in segmenter.bones(case).items()}
            ok = [b for b, d in bones.items() if d["status"] == "OK"]
            out = {"case_id": p.case_id, "status": "OK" if ok else "NO_FRAGMENTS"}
            if ok:  # the headline angle: the first measured bone (radius before ulna)
                out.update(angulation_deg=bones[ok[0]]["angulation_deg"], bone=ok[0])
            return {**out, "bones": bones, "source": segmenter.name}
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
            "segmentation. On forearm/wrist radiographs it measures each bone (bones: radius, "
            "ulna) and angulation_deg is the first measured one (bone). status NO_FRAGMENTS "
            "means no separate fragments were found; UNAVAILABLE means angulation cannot be "
            "measured for this image type.",
            CaseParams,
            measure_angulation,
        )
    )
    return reg
