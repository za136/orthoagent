"""Pure, deterministic 2D bone geometry. No ML, no I/O: same input, same answer, always.

These functions are what turn model outputs (masks, landmarks) into the clinical numbers an
agent is allowed to state. The LLM never computes a number; it calls these (docs/ARCHITECTURE.md
"Agents propose, tools compute, the grounding gate checks").

Conventions: pixel coordinates (x = column + 0.5, y = row + 0.5). A Segment is (p0, p1).
A fitted axis starts at its upper end (the left end when exactly horizontal), whatever sign the
eigen-solver gives its direction (T-068).
"""

from __future__ import annotations

import math

import numpy as np

Point = tuple[float, float]
Segment = tuple[Point, Point]


def _direction(seg: Segment) -> np.ndarray:
    v = np.subtract(seg[1], seg[0]).astype(np.float64)
    n = float(np.hypot(v[0], v[1]))
    if n == 0.0:
        raise ValueError(f"degenerate segment {seg}")
    return v / n


def line_angle_deg(a: Segment, b: Segment) -> float:
    """Acute angle between two lines, in degrees, in [0, 90].

    Lines, not vectors: a bone axis has no inherent direction, so 170 deg between vectors is
    10 deg of angulation. Limitation: angulation > 90 deg cannot be told apart (never seen in
    practice for long-bone shaft fractures).
    """
    c = abs(float(_direction(a) @ _direction(b)))
    return math.degrees(math.acos(min(1.0, c)))


def fit_axis(mask: np.ndarray) -> Segment:
    """Principal axis of a binary region (PCA), spanning its extent along that axis."""
    ys, xs = np.nonzero(mask)
    if xs.size < 3:
        raise ValueError(f"mask has {xs.size} pixels; need at least 3 to fit an axis")
    pts = np.stack([xs + 0.5, ys + 0.5], axis=1).astype(np.float64)
    mean = pts.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov((pts - mean).T))
    v = evecs[:, int(np.argmax(evals))]
    if v[1] < 0 or (v[1] == 0 and v[0] < 0):  # point down (else right): p0 = the upper end
        v = -v
    proj = (pts - mean) @ v
    p0, p1 = mean + v * proj.min(), mean + v * proj.max()
    return ((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])))


def angulation_from_masks(proximal: np.ndarray, distal: np.ndarray) -> dict:
    """Angulation between two fragments, from their segmentation masks."""
    pa, da = fit_axis(proximal), fit_axis(distal)
    return {"angulation_deg": line_angle_deg(pa, da), "proximal_axis": pa, "distal_axis": da}


def displacement(a: Point, b: Point, mm_per_px: float | None) -> dict:
    """Distance between two points. Without a pixel spacing there is NO mm value (never guess).

    X-ray magnification makes pixel spacing unreliable without a calibration marker; the
    status field tells the agent which number it may state.
    """
    px = float(math.dist(a, b))
    if mm_per_px is None or mm_per_px <= 0:
        return {"distance_px": px, "distance_mm": None, "status": "UNCALIBRATED"}
    return {"distance_px": px, "distance_mm": px * mm_per_px, "status": "OK"}
