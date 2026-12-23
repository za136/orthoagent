"""Module F tools (T-080): what a photo of a face may say about the jaw, and what it may not.

    photo ─► scripts/face/photo_to_head.py ─► head file ─► measure_face_profile ─► numbers
                Google's GNM                    data/        tools/face.py (geometry)

    side photo    measured on the points marked on the photo; the 3D head gives the mm
    front photo   measured on the 3D head: a guess, seen from the front a face has no depth

A model has a value for everything, also for what the photo does not show. So it was tested on
256 people whose heads were scanned in 3D (T-080), and the reference table
(configs/calibration/face-*.json) keeps, per view and measurement:

    explained     the share of the real differences between people that the photo reproduces;
                  below `min_explained` (half) the number is NOT_RELIABLE_FROM_PHOTO
    error         its mean absolute error against the scan
    percentiles   the same reading of those people's photos. Photos flatten faces (a side photo
                  shows 82% of a real difference in chin angle), so a photo is compared with
                  other photos read the same way, never with a textbook norm

`jaw_pattern` is a pattern of the soft-tissue profile, not a diagnosis: CHIN_FORWARD and
CHIN_BACK are the outer tenths of the reference group. WITHIN_USUAL_RANGE rules nothing out: on
1,000 orthodontic patients, about 1 in 5 of those with a class III jaw would be CHIN_FORWARD.
Teeth are hidden behind closed lips, so `bite` is always NOT_VISIBLE: an underbite is a finding
about teeth, and no number here sees them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from orthoagent.data.head_file import OK, HeadRead, read_head
from orthoagent.tools.face import (
    GNM_HEAD,
    GNM_LANDMARKS,
    measure_profile,
    photo_profile,
    profile,
)
from orthoagent.tools.registry import Tool, ToolRegistry

TAIL_PERCENT = 10  # the outer tenth of the reference group on either side
_NEEDED = ("nasion", "nose_tip", "nose_base", "upper_lip", "lower_lip", "chin")
_WORDS = {"nasion": "nose bridge", "nose_tip": "nose tip", "nose_base": "base of the nose"}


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


@dataclass(frozen=True)
class Reading:
    """What one photo says, with the signs that a point was guessed and not seen."""

    profile: dict  # tools/face.py; the other fields are empty unless its status is OK
    where: dict[int, np.ndarray] = field(default_factory=dict)  # vertex -> its place, in pixels
    mouth_gap_mm: float = 0.0
    cut_off: tuple[str, ...] = ()  # measured points that lie outside the photo
    chin_sigma_ratio: float | None = None  # how unsure the marked chin is, over the face height


def read_view(h: HeadRead, read_from: str) -> Reading:
    """read_from = "head": the profile of the 3D head. "photo": the points marked on the photo,
    with the 3D head for the scale. scripts/face/eval_ava.py scores exactly this function."""
    p = profile(h.vertices_mm, GNM_HEAD, h.pairs)
    if p["status"] != "OK":
        return Reading(p)
    gap, where, unsure = p["mouth_gap_mm"], dict(enumerate(h.vertices_px)), None
    if read_from == "photo":
        height = measure_profile(p)["face_height_mm"]
        p = photo_profile(h.landmark_ids, h.landmarks_px, GNM_LANDMARKS, height)
        if p["status"] != "OK":
            return Reading(p)
        ids = h.landmark_ids.tolist()
        where = dict(zip(ids, h.landmarks_px, strict=True))
        top, chin = p["vertices"]["nasion"], p["vertices"]["chin"]
        sigma = h.landmark_sigmas_px[ids.index(chin)]
        unsure = float(sigma / np.linalg.norm(where[top] - where[chin]))
    return Reading(p, where, gap, _cut_off(p, where, h.photo_wh), unsure)


def face_profile(heads: Sequence[HeadRead], ref: dict) -> dict:
    """The tool's answer for the heads of one person (see the module docstring)."""
    views: dict[str, tuple[HeadRead, Reading, dict]] = {}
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
        r = read_view(h, ref["views"][view]["read_from"])
        if r.profile["status"] != "OK":
            return _refuse(r.profile["status"], r.profile["reason"])
        if r.mouth_gap_mm > ref["max_mouth_gap_mm"]:
            gap = f"the lips are {r.mouth_gap_mm:.0f} mm apart"
            return _refuse("MOUTH_OPEN", f"{gap}, which moves the chin; close them")
        if r.cut_off:
            return _refuse("FACE_CUT_OFF", f"the photo cuts off the {', '.join(r.cut_off)}")
        if r.chin_sigma_ratio is not None and r.chin_sigma_ratio > ref["max_chin_sigma_ratio"]:
            return _refuse("CHIN_HIDDEN", "the outline of the chin is not visible (a beard?)")
        views[view] = (h, r, measure_profile(r.profile))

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
        if value is None:  # a chin that runs straight into the neck makes no angle with it
            not_measured[name] = "NOT_FOUND"
            continue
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
            for view, (h, *_) in sorted(views.items())
        },
        "geometry": {view: _lines(r) for view, (_, r, _) in sorted(views.items())},
        "source": ref["source"],
    }


def _cut_off(p: dict, where: dict[int, np.ndarray], wh: tuple[int, int]) -> tuple[str, ...]:
    """The measured points that lie outside the photo: there the models only guess."""
    out = []
    for name in _NEEDED:
        x, y = where[p["vertices"][name]]
        if not (0 <= x <= wh[0] - 1 and 0 <= y <= wh[1] - 1):
            out.append(_WORDS.get(name, name.replace("_", " ")))
    return tuple(out)


def _lines(r: Reading) -> dict:
    """The two lines behind the numbers, in the photo's pixels (receipts, T-062)."""

    def px(*names: str) -> list[list[float]]:
        return [[round(float(c), 1) for c in r.where[r.profile["vertices"][n]]] for n in names]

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
                "Measure the soft-tissue profile of a face from photos: chin angle, lips against "
                "the nose-chin line, the angles at nose and neck, each with its error and its "
                "percentile in a reference group, and the jaw pattern (CHIN_FORWARD, CHIN_BACK, "
                "WITHIN_USUAL_RANGE). WITHIN_USUAL_RANGE does not rule out a jaw problem. Teeth "
                "and bone are not visible. Not a diagnosis."
            ),
            params=FaceCaseParams,
            fn=lambda p: {"case_id": p.case_id, **face_profile(store.get(p.case_id), reference)},
        )
    )
    return reg
