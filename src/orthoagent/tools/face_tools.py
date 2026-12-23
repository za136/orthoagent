"""Module F tools (T-080): what a photo of a face may say about the jaw, and what it may not.

    photo ─► scripts/face/photo_to_head.py ─► head file ─► measure_face_profile ─► numbers
                Google's GNM (a guess)          data/        tools/face.py (geometry)

A 3D head predicted from a photo has a value for everything, also for what the photo does not
show. So the model was tested on 256 people whose heads were scanned in 3D (T-080), and the
reference table (configs/calibration/face-*.json) keeps, per view and measurement:

    explained     the share of the real differences between people that the model reproduces;
                  below `min_explained` (half) the number is NOT_RELIABLE_FROM_PHOTO
    error         its mean absolute error against the scan
    percentiles   the model's own output for those 256 people. The model flattens faces (a side
                  photo shows 57% of a real difference), so a head is compared with other heads
                  from the same model, never with a textbook norm

`jaw_pattern` is a pattern of the soft-tissue profile, not a diagnosis: CHIN_FORWARD and
CHIN_BACK are the outer tenths of the reference group. WITHIN_USUAL_RANGE rules nothing out: on
1,000 orthodontic patients, about 15% of those with a class III jaw would fall in the outer tenth.
Teeth are hidden behind closed lips, so `bite` is always NOT_VISIBLE: an underbite is a finding
about teeth, and no number here sees them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from orthoagent.data.head_file import OK, HeadRead, read_head
from orthoagent.tools.face import GNM_HEAD, measure_profile, profile
from orthoagent.tools.registry import Tool, ToolRegistry

TAIL_PERCENT = 10  # the outer tenth of the reference group on either side


class FaceCaseStore:
    """One case = one person: a side photo's head, a front photo's head, or both."""

    def __init__(self) -> None:
        self._cases: dict[str, tuple[HeadRead, ...]] = {}

    def add(self, *paths: str | Path) -> tuple[str | None, str | None]:
        """(case id, None), or (None, what is wrong). The id is a hash of the files' content, so
        it says nothing about their names and does not depend on their order."""
        heads, digests = [], []
        for p in map(Path, paths):
            head = read_head(p)
            if head.status != OK:
                return None, f"{p.name}: {head.detail}"
            heads.append(head)
            digests.append(hashlib.sha256(p.read_bytes()).hexdigest())
        case_id = "face-" + hashlib.sha256("".join(sorted(digests)).encode()).hexdigest()[:12]
        self._cases[case_id] = tuple(heads)
        return case_id, None

    def get(self, case_id: str) -> tuple[HeadRead, ...]:
        if case_id not in self._cases:
            raise KeyError(f"unknown case {case_id!r}")
        return self._cases[case_id]


def load_reference(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def _refuse(status: str, reason: str) -> dict:
    return {"status": status, "reason": reason, "jaw_pattern": "UNKNOWN"}


def _part(name: str, middle: str) -> str:
    """('convexity_deg', 'error') -> 'convexity_error_deg': the gate needs the unit at the end."""
    stem, unit = name.rsplit("_", 1)
    return f"{stem}_percentile" if middle == "percentile" else f"{stem}_{middle}_{unit}"


def face_profile(heads: Sequence[HeadRead], ref: dict) -> dict:
    """The tool's answer for the heads of one person (see the module docstring)."""
    views: dict[str, tuple[HeadRead, dict, dict]] = {}
    for h in heads:
        if h.source != ref["source"]:
            return _refuse(
                "UNKNOWN_MODEL", f"no reference values for {h.source!r}, only for {ref['source']!r}"
            )
        turn = abs(h.yaw_deg)
        view = next(
            (n for n, v in ref["views"].items() if v["yaw_deg"][0] <= turn <= v["yaw_deg"][1]), None
        )
        if view is None:
            return _refuse(
                "UNSUPPORTED_VIEW",
                f"the head is turned {h.yaw_deg:.0f} deg from the camera; tested views: "
                + ", ".join(
                    f"{n} ({v['yaw_deg'][0]} to {v['yaw_deg'][1]})" for n, v in ref["views"].items()
                ),
            )
        if view in views:
            return _refuse("DUPLICATE_VIEW", f"two {view} photos; give at most one of each view")
        p = profile(h.vertices_mm, GNM_HEAD, h.pairs)
        if p["status"] != "OK":
            return _refuse(p["status"], p["reason"])
        gap = p["mouth_gap_mm"]
        if gap > ref["max_mouth_gap_mm"]:
            return _refuse(
                "MOUTH_OPEN", f"the lips are {gap:.0f} mm apart, which moves the chin; close them"
            )
        views[view] = (h, p, measure_profile(p))

    names = sorted({n for v in ref["views"].values() for n in v["measurements"]})
    numbers: dict = {}
    not_measured: dict[str, str] = {}
    pattern = "UNKNOWN"
    for name in names:
        good = {
            view: v["measurements"][name]
            for view, v in ref["views"].items()
            if v["measurements"].get(name, {}).get("explained", 0.0) >= ref["min_explained"]
        }
        have = [view for view in good if view in views]
        if not have:
            not_measured[name] = (
                f"NEEDS_{next(iter(good)).upper()}_PHOTO" if good else "NOT_RELIABLE_FROM_PHOTO"
            )
            continue
        view = max(have, key=lambda v: good[v]["explained"])
        value, m = views[view][2][name], good[view]
        ladder = m["percentiles"]
        rank = float(np.interp(value, ladder, np.linspace(0, 100, len(ladder))))
        digits = 3 if name.endswith("_ratio") else 1
        numbers[name] = round(value, digits)
        numbers[_part(name, "error")] = round(m["error"], digits)
        numbers[_part(name, "percentile")] = int(np.clip(round(rank), 1, 99))
        if name == "convexity_deg":
            pattern = (
                "CHIN_FORWARD"
                if rank <= TAIL_PERCENT
                else "CHIN_BACK"
                if rank >= 100 - TAIL_PERCENT
                else "WITHIN_USUAL_RANGE"
            )
    not_measured["bite"] = "NOT_VISIBLE"
    return {
        "status": "OK",
        "views": sorted(views),
        **numbers,
        "jaw_pattern": pattern,
        "not_measured": not_measured,
        "photos": {
            view: {"sha256": h.photo_sha256, "size_wh": list(h.photo_wh)}
            for view, (h, _, _) in sorted(views.items())
        },
        "geometry": {view: _lines(h, p) for view, (h, p, _) in sorted(views.items())},
        "source": ref["source"],
    }


def _lines(h: HeadRead, p: dict) -> dict:
    """The two lines behind the numbers, in the photo's pixels (receipts, T-062)."""

    def px(*names: str) -> list[list[float]]:
        return [[round(float(c), 1) for c in h.vertices_px[p["vertices"][n]]] for n in names]

    return {
        "profile_px": px("nasion", "nose_base", "chin"),
        "e_line_px": px("nose_tip", "chin"),
    }


class FaceCaseParams(BaseModel):
    case_id: str = Field(description="The case, e.g. 'face-0123456789ab'.")


def build_face_registry(store: FaceCaseStore, reference: dict) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        Tool(
            name="measure_face_profile",
            description=(
                "Measure the soft-tissue profile of a face from a 3D head predicted from photos: "
                "chin angle, lips against the nose-chin line, each with its error and its "
                "percentile in a reference group, and the jaw pattern (CHIN_FORWARD, CHIN_BACK, "
                "WITHIN_USUAL_RANGE). WITHIN_USUAL_RANGE does not rule out a jaw problem. Teeth "
                "and bone are not visible. Not a diagnosis."
            ),
            params=FaceCaseParams,
            fn=lambda p: {"case_id": p.case_id, **face_profile(store.get(p.case_id), reference)},
        )
    )
    return reg
