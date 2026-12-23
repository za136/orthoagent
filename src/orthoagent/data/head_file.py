"""One 3D head predicted from one photo (module F, T-080): the file between the face model and us.

    photo ─► scripts/face/photo_to_head.py (Google's GNM, in its own environment)
                 └─► <name>.npz ─► read_head ─► tools/face_tools.py

The face model needs TensorFlow and JAX, so it stays out of our dependencies: it writes this
file, and the tools read it with numpy alone. The file is a person's face in 3D. It belongs in
data/ (never in git, never in the Drive mirror), like the photo it came from.

    vertices_mm   (V, 3) the head in mm, at rest: x = the person's left, y = up, z = forward
    vertices_px   (V, 2) the same vertices on the photo, in its pixels: what the overlay draws
    pairs         (K, 2) left and right partner vertices of the upper face
    landmark_ids  (L,) the vertices that a second model marked straight on the photo ...
    landmarks_px  (L, 2) ... and where, in the photo's pixels: seen, not guessed from a 3D shape
    landmark_sigmas_px  (L,) how unsure that model is of each, in pixels (a beard hides the chin)
    yaw_deg       how far the head is turned from the camera: 0 = front view, +-90 = side view
    source        model name and version; the reference values hold for one source only
    photo_sha256, photo_wh   which photo, and its size in pixels

Pure numpy. A file that is not a valid head gets UNREADABLE and a reason, never vertices.
"""

from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OK = "OK"
UNREADABLE = "UNREADABLE"
_MARKS = ("landmark_ids", "landmarks_px", "landmark_sigmas_px")
_ARRAYS = ("vertices_mm", "vertices_px", "pairs", *_MARKS)
_KEYS = (*_ARRAYS, "yaw_deg", "source", "photo_sha256", "photo_wh")


@dataclass(frozen=True)
class HeadRead:
    status: str
    vertices_mm: np.ndarray | None = None
    vertices_px: np.ndarray | None = None
    pairs: np.ndarray | None = None
    landmark_ids: np.ndarray | None = None
    landmarks_px: np.ndarray | None = None
    landmark_sigmas_px: np.ndarray | None = None
    yaw_deg: float | None = None
    source: str | None = None
    photo_sha256: str | None = None
    photo_wh: tuple[int, int] | None = None
    detail: str | None = None  # why, when the status is not OK


def save_head(
    path: str | Path,
    *,
    vertices_mm: np.ndarray,
    vertices_px: np.ndarray,
    pairs: np.ndarray,
    landmark_ids: np.ndarray,
    landmarks_px: np.ndarray,
    landmark_sigmas_px: np.ndarray,
    yaw_deg: float,
    source: str,
    photo_sha256: str,
    photo_wh: tuple[int, int],
) -> None:
    np.savez_compressed(
        path,
        vertices_mm=np.asarray(vertices_mm, dtype=np.float32),
        vertices_px=np.asarray(vertices_px, dtype=np.float32),
        pairs=np.asarray(pairs, dtype=np.int32),
        landmark_ids=np.asarray(landmark_ids, dtype=np.int32),
        landmarks_px=np.asarray(landmarks_px, dtype=np.float32),
        landmark_sigmas_px=np.asarray(landmark_sigmas_px, dtype=np.float32),
        yaw_deg=np.float64(yaw_deg),
        source=np.str_(source),
        photo_sha256=np.str_(photo_sha256),
        photo_wh=np.asarray(photo_wh, dtype=np.int32),
    )


def read_head(path: str | Path) -> HeadRead:
    """Never raises for a bad file: every failure is UNREADABLE with a detail."""
    try:
        with np.load(path, allow_pickle=False) as z:  # no pickles: a head file is data, not code
            missing = [k for k in _KEYS if k not in z.files]
            if missing:
                return HeadRead(UNREADABLE, detail=f"not a head file: no {', '.join(missing)}")
            d = {k: z[k] for k in _KEYS}
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as e:
        return HeadRead(UNREADABLE, detail=f"cannot read the file: {e}")
    v, px, pairs, ids, marks, sigmas = (d[k] for k in _ARRAYS)
    yaw = float(d["yaw_deg"])
    if v.ndim != 2 or v.shape[1] != 3:
        return HeadRead(UNREADABLE, detail=f"vertices_mm is {v.shape}, not (V, 3)")
    if px.shape != (len(v), 2):
        return HeadRead(UNREADABLE, detail=f"vertices_px is {px.shape}, not ({len(v)}, 2)")
    if pairs.ndim != 2 or pairs.shape[1:] != (2,) or not len(pairs):
        return HeadRead(UNREADABLE, detail=f"pairs is {pairs.shape}, not (K, 2)")
    if pairs.min() < 0 or pairs.max() >= len(v):
        return HeadRead(UNREADABLE, detail="pairs names a vertex the head does not have")
    if ids.ndim != 1 or len(set(ids.tolist())) != len(ids):
        return HeadRead(UNREADABLE, detail="landmark_ids is not a list of different vertices")
    if marks.shape != (len(ids), 2):
        return HeadRead(UNREADABLE, detail=f"landmarks_px is {marks.shape}, not ({len(ids)}, 2)")
    if sigmas.shape != ids.shape:
        return HeadRead(UNREADABLE, detail=f"landmark_sigmas_px is {sigmas.shape}, not {ids.shape}")
    if not math.isfinite(yaw):
        return HeadRead(UNREADABLE, detail="yaw_deg is not a number")
    wh = tuple(int(n) for n in d["photo_wh"])
    text = str(d["source"]), str(d["photo_sha256"])
    return HeadRead(OK, v, px, pairs, ids, marks, sigmas, yaw, *text, wh)
