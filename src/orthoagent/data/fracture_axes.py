"""Fragment-axis labels for real wrist radiographs (D-023, T-026).

Source: Keuth et al. 2026, "A New Angle on Bones: Robust Pose Estimation in X-Ray and
Ultrasound" (arXiv 2606.04700). Code and labels: github.com/multimodallearning/
RobustBonePoseEstimation, pinned at PINNED_COMMIT. One radiologist and three paediatric surgeons
drew oriented boxes on the proximal and distal fragments of the radius and ulna in 231
GRAZPEDWRI-DX radiographs (167 of them have at least one such box; the rest have only a
"metaphyseal square", which we skip). The labels' licence is not stated: private research use,
never redistributed (D-023). We parse the files where they are and never copy them into the repo.

Layout verified 2026-12-10 at the pinned commit:

    dataset/data/cvat_annotations/annotations{1..4}.xml   CVAT 1.1: <image name width height>
        <box label="proximales|distales Knochenfragment" xtl ytl xbr ybr [rotation]>
            <attribute name="Knochen">Radius|Ulna</attribute>
    dataset/cv_split_fracture_angle.csv    PatID (= image stem), ValSplitIndex (fold 0-4,
                                           patient-grouped; fold 0 was the authors' HPO fold)

Axis of a fragment = midpoint of the box's top edge -> midpoint of its bottom edge, exactly as in
the authors' parser (rotation: degrees clockwise about the box centre, CVAT's convention).
Angulation of a bone = acute angle between its proximal and distal axes.

Also here, because training (train/) and the agent tool (tools/) both need it and neither may
import the other: line-mask targets and mask -> axis post-processing (clean, then PCA).
Pure numpy + scipy; no torch.
"""

from __future__ import annotations

import csv
import math
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PINNED_REPO = "https://github.com/multimodallearning/RobustBonePoseEstimation"
PINNED_COMMIT = "30c7df25c60c2d54499455cd9bb47ac442b34024"
XML_DIR = "dataset/data/cvat_annotations"
FOLDS_CSV = "dataset/cv_split_fracture_angle.csv"

# Output channels of the axis model, in this order.
CHANNELS: tuple[tuple[str, str], ...] = (
    ("radius", "proximal"),
    ("radius", "distal"),
    ("ulna", "proximal"),
    ("ulna", "distal"),
)
BONES = ("radius", "ulna")
_LOCATION = {"proximales": "proximal", "distales": "distal"}
_BONE = {"radius": "radius", "ulna": "ulna"}

Point = tuple[float, float]


@dataclass(frozen=True)
class FragmentAxis:
    bone: str  # "radius" | "ulna"
    location: str  # "proximal" | "distal"
    p0: Point  # midpoint of the top edge, image pixels (x right, y down)
    p1: Point  # midpoint of the bottom edge

    def scaled(self, scale: float, pad_xy: tuple[float, float]) -> FragmentAxis:
        """The same axis in a letterboxed copy of the image (x * scale + pad)."""

        def f(p: Point) -> Point:
            return (p[0] * scale + pad_xy[0], p[1] * scale + pad_xy[1])

        return FragmentAxis(self.bone, self.location, f(self.p0), f(self.p1))


def box_corners(xtl: float, ytl: float, xbr: float, ybr: float, rotation_deg: float) -> list[Point]:
    """Corners (tl, tr, br, bl) of a CVAT box rotated clockwise about its centre."""
    cx, cy = (xtl + xbr) / 2, (ytl + ybr) / 2
    w, h = xbr - xtl, ybr - ytl
    a = math.radians(rotation_deg)
    rel = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    return [
        (cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a))
        for x, y in rel
    ]


def parse_cvat(xml_paths: list[Path] | list[str]) -> dict[str, list[FragmentAxis]]:
    """image stem -> its fragment axes. Images without a proximal/distal box are left out.

    A box without the bone attribute is skipped: the authors' parser would put it in the
    radius channel by negative indexing. None exists at the pinned commit."""
    out: dict[str, list[FragmentAxis]] = {}
    for path in sorted(Path(p) for p in xml_paths):
        for image in ET.parse(path).getroot().iter("image"):
            frags = []
            for box in image.findall("box"):
                loc = _LOCATION.get(box.get("label", "").split(" ")[0].lower())
                attr = box.find("attribute")
                bone = _BONE.get((attr.text or "").strip().lower()) if attr is not None else None
                if loc is None or bone is None:
                    continue
                tl, tr, br, bl = box_corners(
                    *(float(box.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")),
                    float(box.get("rotation", 0.0)),
                )
                p0 = ((tl[0] + tr[0]) / 2, (tl[1] + tr[1]) / 2)
                p1 = ((br[0] + bl[0]) / 2, (br[1] + bl[1]) / 2)
                frags.append(FragmentAxis(bone, loc, p0, p1))
            if frags:
                stem = image.get("name", "").rsplit(".", 1)[0]
                if stem in out:
                    raise ValueError(f"{stem} has boxes in more than one XML file")
                out[stem] = frags
    return out


def read_folds(csv_path: str | Path) -> dict[str, int]:
    """image stem -> cross-validation fold (patient-grouped, 0-4)."""
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        return {r["PatID"]: int(r["ValSplitIndex"]) for r in csv.DictReader(f)}


def fetch_pinned(dest: str | Path) -> Path:
    """Clone the labels' repo at PINNED_COMMIT into dest (once) and return dest."""
    dest = Path(dest)
    if not (dest / ".git").exists():
        subprocess.run(["git", "clone", "-q", PINNED_REPO, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", PINNED_COMMIT], check=True)
    return dest


def load_labels(repo: str | Path) -> tuple[dict[str, list[FragmentAxis]], dict[str, int]]:
    """(axes per image, fold per image) from a checkout of the pinned repo."""
    repo = Path(repo)
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if head != PINNED_COMMIT:
        raise ValueError(f"{repo} is at {head[:7]}, expected the pinned {PINNED_COMMIT[:7]}")
    return parse_cvat(sorted((repo / XML_DIR).glob("*.xml"))), read_folds(repo / FOLDS_CSV)


# ----------------------------------------------------------------------- geometry
def _unit(p0: Point, p1: Point) -> np.ndarray:
    v = np.subtract(p1, p0).astype(np.float64)
    n = float(np.hypot(*v))
    if n == 0.0:
        raise ValueError(f"degenerate axis {p0} -> {p1}")
    return v / n


def angle_between_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Acute angle between two lines given by direction vectors, degrees in [0, 90]."""
    c = abs(float(u @ v)) / (float(np.linalg.norm(u)) * float(np.linalg.norm(v)))
    return math.degrees(math.acos(min(1.0, c)))


def bone_angles(frags: list[FragmentAxis]) -> dict[str, float]:
    """bone -> angulation (deg) for every bone with both a proximal and a distal axis."""
    by = {(f.bone, f.location): f for f in frags}
    out = {}
    for bone in BONES:
        p, d = by.get((bone, "proximal")), by.get((bone, "distal"))
        if p is not None and d is not None:
            out[bone] = angle_between_deg(_unit(p.p0, p.p1), _unit(d.p0, d.p1))
    return out


def line_masks(frags: list[FragmentAxis], size: int, radius: float = 2.5) -> np.ndarray:
    """bool [len(CHANNELS), size, size]: each axis drawn as a segment of the given half-width.

    Pixel (r, c) is on the segment when the distance from its centre (c + 0.5, r + 0.5) to the
    segment is <= radius. Channels without a fragment stay empty (= "no fragment here")."""
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64) + 0.5
    out = np.zeros((len(CHANNELS), size, size), dtype=bool)
    for f in frags:
        k = CHANNELS.index((f.bone, f.location))
        a, b = np.asarray(f.p0, np.float64), np.asarray(f.p1, np.float64)
        ab = b - a
        t = ((xs - a[0]) * ab[0] + (ys - a[1]) * ab[1]) / max(float(ab @ ab), 1e-12)
        t = np.clip(t, 0.0, 1.0)
        d2 = (xs - a[0] - t * ab[0]) ** 2 + (ys - a[1] - t * ab[1]) ** 2
        out[k] |= d2 <= radius * radius
    return out


def clean_mask(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Morphological opening + closing (square of side 2*radius+1), then keep only the largest
    8-connected component: the authors' best false-positive reduction for wrists
    ("cv_pipeline" = MorphCC, radius 1)."""
    from scipy import ndimage

    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return m.copy()
    st = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
    m = ndimage.binary_closing(ndimage.binary_opening(m, structure=st), structure=st)
    lab, n = ndimage.label(m, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())[1:]
    return lab == int(np.argmax(sizes)) + 1


def _pixel_centres(mask: np.ndarray) -> np.ndarray:
    """(x, y) centres (c + 0.5, r + 0.5) of a mask's pixels: the convention of line_masks and
    tools.geometry.fit_axis (a test holds them together; data/ may not import tools/)."""
    ys, xs = np.nonzero(mask)
    return np.stack([xs + 0.5, ys + 0.5], axis=1).astype(np.float64)


def principal_direction(mask: np.ndarray, min_pixels: int = 3) -> np.ndarray | None:
    """Unit direction (x, y) of the first principal axis of a binary mask, or None when the
    mask has fewer than min_pixels pixels. Same PCA, on pixel centres, and the same sign rule as
    tools.geometry.fit_axis (tested): it points down the image (right when exactly horizontal),
    whatever sign the eigen-solver returns (T-068)."""
    pts = _pixel_centres(mask)
    if len(pts) < min_pixels:
        return None
    evals, evecs = np.linalg.eigh(np.cov((pts - pts.mean(axis=0)).T))
    v = evecs[:, int(np.argmax(evals))]
    return -v if v[1] < 0 or (v[1] == 0 and v[0] < 0) else v


def mask_axis(mask: np.ndarray, min_pixels: int = 3) -> tuple[np.ndarray, np.ndarray] | None:
    """The segment through the mask's centroid along its principal direction, spanning the
    mask: (p0, p1) as (x, y) pixels, p0 the upper end (the left one when exactly horizontal),
    or None when the mask is too small."""
    d = principal_direction(mask, min_pixels)
    if d is None:
        return None
    pts = _pixel_centres(mask)
    c = pts.mean(axis=0)
    t = (pts - c) @ d
    return c + t.min() * d, c + t.max() * d


def fragment_mask(
    prob: np.ndarray,
    threshold: float = 0.5,
    rel: float | None = None,
    min_peak: float = 0.1,
    min_pixels: int = 3,
) -> np.ndarray | None:
    """One fragment channel (probabilities) -> its cleaned binary mask, or None (a miss).
    rel: when the mask at `threshold` is a miss, retry at rel * the channel's peak, provided
    the peak reaches min_peak (a faint but present line; pure noise stays a miss)."""
    m = clean_mask(prob >= threshold)
    if m.sum() >= min_pixels:
        return m
    peak = float(prob.max())
    if rel is None or peak < min_peak:
        return None
    m = clean_mask(prob >= rel * peak)
    return m if m.sum() >= min_pixels else None


def predicted_bones(
    prob: np.ndarray, threshold: float = 0.5, rel: float | None = None, min_peak: float = 0.1
) -> dict[str, dict]:
    """prob [len(CHANNELS), H, W] -> per bone {"status": "OK", "angulation_deg", "proximal_axis",
    "distal_axis"} (axes as ((x, y), (x, y)) in prob's pixels) or {"status": "NO_FRAGMENTS"}.
    The paper's pipeline is threshold 0.5, MorphCC, PCA (rel=None)."""
    out: dict[str, dict] = {}
    for bone in BONES:
        masks = [
            fragment_mask(prob[CHANNELS.index((bone, loc))], threshold, rel, min_peak)
            for loc in ("proximal", "distal")
        ]
        if any(m is None for m in masks):
            out[bone] = {"status": "NO_FRAGMENTS"}
            continue
        u, v = (principal_direction(m) for m in masks)
        out[bone] = {
            "status": "OK",
            "angulation_deg": angle_between_deg(u, v),
            "proximal_axis": mask_axis(masks[0]),
            "distal_axis": mask_axis(masks[1]),
        }
    return out


def predicted_angles(
    prob: np.ndarray, threshold: float = 0.5, rel: float | None = None
) -> dict[str, float | None]:
    """bone -> angulation (deg), or None when a fragment of that bone has no usable mask."""
    return {b: d.get("angulation_deg") for b, d in predicted_bones(prob, threshold, rel).items()}


def angle_errors(
    prob: np.ndarray, gt_angles: np.ndarray, threshold: float = 0.5, rel: float | None = None
) -> dict[str, float | None]:
    """bone -> |predicted - label| (deg); NaN = no label (not scored); None = labelled but the
    model gave no angle (a miss). gt_angles in BONES order."""
    pred = predicted_angles(prob, threshold, rel)
    out: dict[str, float | None] = {}
    for b, bone in enumerate(BONES):
        if np.isnan(gt_angles[b]):
            out[bone] = float("nan")
        elif pred[bone] is None:
            out[bone] = None
        else:
            out[bone] = abs(pred[bone] - float(gt_angles[b]))
    return out


def summarize_errors(per_image: list[dict[str, float | None]]) -> dict[str, float]:
    """The paper's aggregate: per image the mean over its scored bones, then mean / median / SD
    over images. coverage = scored / labelled bones (their mean silently skips misses)."""
    img_err, scored, labelled = [], 0, 0
    by_bone: dict[str, list[float]] = {b: [] for b in BONES}
    labelled_bone = dict.fromkeys(BONES, 0)
    for e in per_image:
        vals = []
        for bone, v in e.items():
            if v is None:
                labelled += 1
                labelled_bone[bone] += 1
            elif not np.isnan(v):
                labelled += 1
                labelled_bone[bone] += 1
                scored += 1
                vals.append(v)
                by_bone[bone].append(v)
        if vals:
            img_err.append(float(np.mean(vals)))
    nan = float("nan")
    out = {
        "angle_mae": float(np.mean(img_err)) if img_err else nan,
        "angle_median": float(np.median(img_err)) if img_err else nan,
        "angle_sd": float(np.std(img_err)) if img_err else nan,
        "coverage": scored / labelled if labelled else nan,
        "n_images": float(len(img_err)),
    }
    for bone, vals in by_bone.items():
        n = labelled_bone[bone]
        out[f"angle_mae_{bone}"] = float(np.mean(vals)) if vals else nan
        out[f"coverage_{bone}"] = len(vals) / n if n else nan
        out[f"n_labelled_{bone}"] = float(n)
    return out
