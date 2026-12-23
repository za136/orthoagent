"""Pure, deterministic face-profile geometry (module F, T-080). No ML, no I/O.

    3D head (a mesh whose midline vertices are known)       points marked on a side photo
        ─► midplane, from left/right pairs of the               ─► turned upright, scaled to mm
           UPPER face only                                         by the height of the face
                      └──────────────┬──────────────────────────────────┘
        the profile line, as (forward, up) in mm
        ─► the soft-tissue points a surgeon marks on a side view ─► angles and distances

The points, with the rule that finds each one:

    G     glabella, forehead between the brows: a fixed vertex
    N'    nasion, bridge of the nose: a fixed vertex
    Pn    nose tip: farthest in front of the line N' -> Sn
    Sn    base of the nose: farthest behind the line Pn -> upper lip
    Ls Li upper and lower lip: farthest in front of the line Sn -> Pog'
    Pog'  chin: where a line from N' touches the chin
    Me' C lowest point of the chin, and the deepest point between chin and neck

Every rule uses lines between the points themselves, never "the most forward point", so a head
that is turned or tilted gives the same numbers. The midplane ignores the jaw on purpose: a
jaw that sits off to one side then shows up in `chin_offset_mm` instead of bending the plane.

Never guess (rule 5): a head that cannot be measured returns INVALID_HEAD and no numbers.
How far the numbers can be trusted depends on where the points came from. A head predicted from a
photo is a guess about the parts the photo does not show; points marked on a side photo follow
the outline that is really there, and came out far better (docs/experiments/T-080.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FACE_HEIGHT_MM = (60.0, 160.0)  # N' to Pog'; 256 scanned adults: 78 to 128 mm
# A throat less far behind the line from chin to neck is rounding, not a fold. Head files keep
# float32 (noise about 1e-5 mm); the flattest of 2,508 neck angles from 256 people is 179.3 deg.
MIN_FOLD_MM = 1e-3
_DRAWN = ("glabella", "nasion", "nose_tip", "nose_base", "upper_lip", "lower_lip", "chin")


@dataclass(frozen=True)
class Topology:
    """Which vertices of a head mesh run down the middle of the face, top to bottom."""

    name: str
    n_vertices: int
    upper: tuple[int, ...]  # forehead -> inner edge of the upper lip
    lower: tuple[int, ...]  # inner edge of the lower lip -> neck
    glabella: int
    nasion: int
    nose_tip: int  # a vertex near it; the rule finds the real one
    nose_base: int  # likewise
    upper_lip: tuple[int, int]  # first and last vertex of the stretch to search
    lower_lip: tuple[int, int]
    chin: tuple[int, int]
    throat: tuple[int, int]
    neck: int


# Google GNM Head v3/v4 (github.com/google/GNM, Apache 2.0): 17,821 vertices.
GNM_HEAD = Topology(
    name="gnm-head",
    n_vertices=17821,
    upper=(
        *(12337, 12336, 12330, 12317, 12316, 12318, 12319, 12320, 12321, 12325, 12324, 12323),
        *(12331, 12326, 12328, 12322, 12327, 12329, 12315, 12313, 12306, 12314, 12305, 12311),
        *(12309, 12310, 12304, 12307, 12308, 12312, 12296, 12287, 12288, 12290, 12289, 12300),
        *(12301, 12295, 12286, 12303, 12292, 12299, 12302, 12294, 12291, 12298, 12297, 12293),
        *(12283, 12274, 12273, 12279, 12276, 12272, 12285, 12282),
    ),
    lower=(
        *(12280, 12271, 12284, 12270, 12269, 12263, 12268, 12266, 12262, 12267, 12261, 12260),
        *(12259, 12258, 12257, 12256, 12346, 12345, 12342, 12340, 12343, 12341, 12374, 12370),
        *(12373, 12372, 12371, 12369, 12368, 12367, 12366, 12365),
    ),
    glabella=12337,
    nasion=12318,
    nose_tip=12296,
    nose_base=12298,
    upper_lip=(12273, 12285),
    lower_lip=(12280, 12270),
    chin=(12262, 12256),
    throat=(12346, 12369),
    neck=12366,
)

# The midline vertices among the 729 points of Google's landmark model (GLR, same project).
GNM_LANDMARKS = Topology(
    name="gnm-landmarks",
    n_vertices=17821,
    upper=(
        *(12330, 12319, 12323, 12315, 12311, 12307, 12296, 12288, 12289, 12303, 12298, 12274),
        *(12276, 12282),
    ),
    lower=(12280, 12270, 12268, 12261, 12258, 12346, 12340, 12341, 12373, 12368),
    glabella=12330,
    nasion=12319,
    nose_tip=12296,
    nose_base=12298,
    upper_lip=(12276, 12276),
    lower_lip=(12280, 12270),
    chin=(12261, 12258),
    throat=(12346, 12373),
    neck=12368,
)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _in_front(v: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Distance of `v` in front of the line a -> b (b below a); negative = behind it."""
    d, w = _unit(b - a), v - a
    return float(w[1] * d[0] - w[0] * d[1])


def _bend(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
    """How far the line p -> q -> r bends backwards at q, in degrees."""
    a, b = q - p, r - q
    return float(np.degrees(np.arctan2(a[1] * b[0] - a[0] * b[1], a @ b)))


def _angle(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float | None:
    """The angle at q between the directions to p and to r, in degrees. None if q is p or r."""
    a, b = p - q, r - q
    if not (a.any() and b.any()):
        return None
    return float(np.degrees(np.arctan2(abs(a[0] * b[1] - a[1] * b[0]), a @ b)))


def _invalid(reason: str) -> dict:
    return {
        "status": "INVALID_HEAD",
        "reason": reason,
        "points": None,
        "vertices": None,
        "chin_offset_mm": None,
        "mouth_gap_mm": None,
    }


def _axes(v: np.ndarray, topo: Topology, pairs: np.ndarray):
    """(a point in the midplane, the person's left, up, forward), from the upper face; None if
    the points do not span a face."""
    left, right = v[pairs[:, 0]], v[pairs[:, 1]]
    across = (left - right).sum(axis=0)
    down = v[topo.nose_base] - v[topo.nasion]
    if np.linalg.norm(across) == 0.0 or np.linalg.norm(np.cross(across, down)) == 0.0:
        return None
    side = _unit(across)
    up = _unit((down @ side) * side - down)
    forward = np.cross(up, side)
    forward *= np.sign((v[topo.nose_tip] - v[topo.nasion]) @ forward)
    return ((left + right) / 2).mean(axis=0), side, up, forward


def view_yaw(vertices_cam: np.ndarray, topo: Topology, pairs: np.ndarray) -> float:
    """How far the head is turned from the camera, in degrees, for a head in camera coordinates
    (the camera at the origin): 0 = it looks at the camera, +90 = the camera sees its left side,
    -90 = its right side. NaN if there is no face to read it from."""
    v = np.asarray(vertices_cam, dtype=np.float64)
    axes = _axes(v, topo, pairs)
    if axes is None:
        return float("nan")
    _, side, _, forward = axes
    to_camera = -v[topo.nose_base]
    return float(np.degrees(np.arctan2(to_camera @ side, to_camera @ forward)))


def profile(vertices_mm: np.ndarray, topo: Topology, pairs: np.ndarray) -> dict:
    """The profile points of one head.

    vertices_mm: (V, 3) in mm, in any position. pairs: (K, 2) vertex ids, the person's left and
    right partner points on the upper face. Returns {status, reason, points: name -> (forward,
    up), vertices: name -> vertex id, chin_offset_mm (positive = towards the person's left),
    mouth_gap_mm (between the inner lip edges, in the midplane: a jaw off to one side is not an
    open mouth)}.
    """
    v = np.asarray(vertices_mm, dtype=np.float64)
    if v.shape != (topo.n_vertices, 3):
        return _invalid(f"expected {topo.n_vertices} vertices x 3, got {v.shape}")
    if not np.isfinite(v).all():
        return _invalid("some coordinates are not finite")
    axes = _axes(v, topo, pairs)
    if axes is None:
        return _invalid("no midplane: the left and right points of the upper face coincide")
    middle, side, up, forward = axes
    flat = {i: np.array([(v[i] - middle) @ forward, (v[i] - middle) @ up])
            for i in (*topo.upper, *topo.lower)}  # fmt: skip
    p = _find_points(flat, topo)
    if p["status"] == "OK":
        p["chin_offset_mm"] = float((v[p["vertices"]["chin"]] - middle) @ side)
    return p


def photo_profile(ids: np.ndarray, px: np.ndarray, topo: Topology, face_height_mm: float) -> dict:
    """The profile points marked on a side photo: vertex ids and their (x, y) in pixels.

    The person may look left or right, and the photo may be tilted. A photo has no scale, so the
    caller says how high the face is (N' to Pog', from the 3D head); angles do not depend on it.
    Returns what `profile` returns, without chin_offset_mm: a side view does not show it.
    """
    at = {int(i): np.asarray(xy, dtype=np.float64) for i, xy in zip(ids, px, strict=True)}
    missing = [i for i in (*topo.upper, *topo.lower) if i not in at]
    if missing:
        return _invalid(f"no point on the photo for vertices {missing}")
    if not np.isfinite(np.asarray(px)).all():
        return _invalid("some points on the photo are not finite")
    n, base, tip = at[topo.nasion], at[topo.nose_base], at[topo.nose_tip]
    if not (n - base).any():
        return _invalid("the points on the photo coincide")
    up = _unit(n - base)
    forward = np.array([up[1], -up[0]])
    forward *= np.sign((tip - n) @ forward)
    flat = {i: np.array([at[i] @ forward, at[i] @ up]) for i in (*topo.upper, *topo.lower)}
    return _find_points(flat, topo, face_height_mm)


def _find_points(flat: dict, topo: Topology, height_mm: float | None = None) -> dict:
    """The rules of the module docstring, on the outline: vertex id -> (forward, up), in mm, or
    in any unit if `height_mm` says how high the face is."""

    def stretch(chain: tuple[int, ...], first: int, last: int) -> tuple[int, ...]:
        return chain[chain.index(first) : chain.index(last) + 1]

    n = flat[topo.nasion]
    nose = stretch(topo.upper, topo.nasion, topo.nose_base)
    tip = max(nose, key=lambda i: _in_front(flat[i], n, flat[topo.nose_base]))
    lip = max(stretch(topo.upper, *topo.upper_lip), key=lambda i: flat[i][0])
    under_nose = stretch(topo.upper, tip, topo.upper_lip[0])
    base = min(under_nose, key=lambda i: _in_front(flat[i], flat[tip], flat[lip]))

    def lean(i: int) -> float:  # how far forward N' -> i leans
        return float(np.arctan2(flat[i][0] - n[0], n[1] - flat[i][1]))

    chin = max(stretch(topo.lower, *topo.chin), key=lean)

    def past_the_mouth(i: int) -> float:
        return _in_front(flat[i], flat[base], flat[chin])

    upper = max(stretch(topo.upper, *topo.upper_lip), key=past_the_mouth)
    lower = max(stretch(topo.lower, *topo.lower_lip), key=past_the_mouth)
    height = float(np.linalg.norm(n - flat[chin]))
    if height_mm is not None and height > 0.0:
        flat = {i: q * (height_mm / height) for i, q in flat.items()}
        n, height = flat[topo.nasion], height_mm
    if not FACE_HEIGHT_MM[0] <= height <= FACE_HEIGHT_MM[1]:
        return _invalid(f"nose bridge to chin is {height:.3g}; is the head in millimetres?")
    along = _unit(flat[chin] - n)
    menton = max(
        stretch(topo.lower, chin, topo.throat[0]), key=lambda i: float((flat[i] - n) @ along)
    )
    throat = min(
        stretch(topo.lower, *topo.throat),
        key=lambda i: _in_front(flat[i], flat[menton], flat[topo.neck]),
    )
    ids = dict(
        zip(_DRAWN, (topo.glabella, topo.nasion, tip, base, upper, lower, chin), strict=True)
    )
    points = {name: flat[i] for name, i in ids.items()}
    points |= {"menton": flat[menton], "throat": flat[throat], "neck": flat[topo.neck]}
    return {
        "status": "OK",
        "reason": None,
        "points": points,
        "vertices": ids,
        "chin_offset_mm": None,
        "mouth_gap_mm": float(np.linalg.norm(flat[topo.upper[-1]] - flat[topo.lower[0]])),
    }


def measure_profile(p: dict) -> dict[str, float | None]:
    """Angles (deg) and distances (mm) of a profile that is OK. Unrounded.

    convexity_deg           bend at Sn of N' -> Sn -> Pog' ("chin angle"): 0 = straight, larger =
                            the chin sits further back, negative = it sits in front
    convexity_glabella_deg  the same from the forehead (G -> Sn -> Pog')
    upper/lower_lip_to_e_line_mm  lip in front of (+) or behind (-) the line Pn -> Pog'
    lip_step_ratio          lower lip minus upper lip, square to N' -> Sn, over the face height
    nasolabial_deg          angle between nose and upper lip
    neck_deg                angle between chin and neck; None if there is no fold between them
    face_height_mm          N' to Pog'
    chin_offset_mm          chin beside the midplane of the upper face, + = person's left
    """
    q = p["points"]
    n, tip, base, chin = q["nasion"], q["nose_tip"], q["nose_base"], q["chin"]
    height = float(np.linalg.norm(n - chin))
    step = _in_front(q["lower_lip"], n, base) - _in_front(q["upper_lip"], n, base)
    fold = -_in_front(q["throat"], q["menton"], q["neck"])
    return {
        "convexity_deg": _bend(n, base, chin),
        "convexity_glabella_deg": _bend(q["glabella"], base, chin),
        "upper_lip_to_e_line_mm": _in_front(q["upper_lip"], tip, chin),
        "lower_lip_to_e_line_mm": _in_front(q["lower_lip"], tip, chin),
        "lip_step_ratio": step / height,
        "nasolabial_deg": _angle(tip, base, q["upper_lip"]),
        "neck_deg": _angle(q["menton"], q["throat"], q["neck"]) if fold > MIN_FOLD_MM else None,
        "face_height_mm": height,
        "chin_offset_mm": p["chin_offset_mm"],
    }
