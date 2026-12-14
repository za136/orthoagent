"""Pure, deterministic spine geometry (module S, IDEAS S-1, T-050). No ML, no I/O.

Cobb angles from vertebra-corner landmarks on a frontal (AP/PA) spine radiograph.

Input: an (N, 4, 2) array, one row per vertebra, top (cranial) vertebra first. The corners of
each vertebra are [top-left, top-right, bottom-left, bottom-right] in image pixels (x right,
y down), the 4-corners-per-vertebra layout of the AASCE 2019 data (68 points = 17 vertebrae).

Definition (ours, AASCE-style; T-051 checks it against the dataset's own angles):
- Endplate angle = the direction of the top (TL -> TR) or bottom (BL -> BR) edge.
- **Main curve:** the largest angle between the superior endplate of a vertebra i and the
  inferior endplate of a vertebra j below it (i < j). i and j are its end vertebrae.
- **Proximal curve:** above i, the largest angle between a superior endplate and i's superior
  endplate. **Distal curve:** below j, the same against j's inferior endplate.
- With the 17 AASCE vertebrae (T1-L5), proximal / main / distal play the role of the AASCE
  PT / MT / TL angles. We do not name the curve by region: which region it lies in depends on
  where the end vertebrae fall.

Never guess (rule 5): bad input returns a status and None angles, never a plausible number. A
curve with nothing beyond its end vertebra is None, not 0.
Angles are invariant to rotation, translation and uniform scale, but NOT to a non-uniform
resize: callers must letterbox (keep the aspect ratio), as T-026 does.
"""

from __future__ import annotations

import numpy as np


def _empty(status: str, n: int) -> dict:
    return {
        "status": status,
        "n_vertebrae": n,
        "main_deg": None,
        "main_end_vertebrae": None,
        "proximal_deg": None,
        "proximal_end_vertebrae": None,
        "distal_deg": None,
        "distal_end_vertebrae": None,
    }


def _edge_angles(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Angle (deg) of each edge a -> b; None if an edge is degenerate or points right-to-left."""
    d = b - a
    if np.any(np.hypot(d[:, 0], d[:, 1]) == 0.0) or np.any(d[:, 0] <= 0.0):
        return None
    return np.degrees(np.arctan2(d[:, 1], d[:, 0]))


def cobb_angles(landmarks: np.ndarray) -> dict:
    """Main, proximal and distal Cobb angles (deg) with their end vertebrae (0 = top).

    Status: OK | TOO_FEW_VERTEBRAE (fewer than 2) | INVALID_LANDMARKS (non-finite, a
    zero-length endplate, or left and right swapped) | NOT_ORDERED (vertebrae not top to bottom).
    """
    pts = np.asarray(landmarks, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[1:] != (4, 2):
        raise ValueError(f"landmarks must be (N, 4, 2), got {pts.shape}")
    n = int(pts.shape[0])
    if n < 2:
        return _empty("TOO_FEW_VERTEBRAE", n)
    if not np.all(np.isfinite(pts)):
        return _empty("INVALID_LANDMARKS", n)
    up = _edge_angles(pts[:, 0], pts[:, 1])
    lo = _edge_angles(pts[:, 2], pts[:, 3])
    if up is None or lo is None:
        return _empty("INVALID_LANDMARKS", n)
    centre_y = pts[:, :, 1].mean(axis=1)
    if np.any(np.diff(centre_y) <= 0.0):
        return _empty("NOT_ORDERED", n)

    # main curve: every pair i < j; ties go to the first pair found (top-most)
    diff = np.abs(up[:, None] - lo[None, :])
    diff[np.tril_indices(n)] = -1.0
    i, j = (int(k) for k in np.unravel_index(int(np.argmax(diff)), diff.shape))
    out = _empty("OK", n)
    out["main_deg"] = float(diff[i, j])
    out["main_end_vertebrae"] = [i, j]
    if i > 0:
        above = np.abs(up[:i] - up[i])
        k = int(np.argmax(above))
        out["proximal_deg"] = float(above[k])
        out["proximal_end_vertebrae"] = [k, i]
    if j < n - 1:
        below = np.abs(lo[j + 1 :] - lo[j])
        k = int(np.argmax(below))
        out["distal_deg"] = float(below[k])
        out["distal_end_vertebrae"] = [j, j + 1 + k]
    return out
