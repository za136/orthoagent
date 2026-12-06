"""Deterministic synthetic 'X-ray': one long bone on soft tissue, sometimes fractured.

Why it exists: every path (training, checkpoint/resume, tools, agent, evals) can run on a CPU
laptop with zero downloads, against EXACT ground truth: fracture yes/no, crack box, fragment
masks, fragment axes and angulation. Real datasets (FracAtlas, GRAZPEDWRI-DX) plug in behind
the same sample fields later (docs/modules/A_fracture_xray.md).

Geometry (pixel coordinates, x = column + 0.5, y = row + 0.5):
- the bone is a flat-ended bar (cortex brighter than the medullary canal)
- a fracture splits it at a random point; the distal fragment is rotated by the angulation
  angle about the break point and separated by a small gap along its own axis

Pure numpy (no torch), so tools and tests can import it without the ML stack. Sample i of a
split is a pure function of (seed, split, i): the dataset needs no storage and is identical on
every machine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SPLITS = {"train": 0, "val": 1, "test": 2}

Point = tuple[float, float]
Segment = tuple[Point, Point]

CORTEX_INTENSITY = 0.85
CANAL_INTENSITY = 0.55
CORTEX_FRACTION = 0.35  # outer 35% of the half-width is cortex


@dataclass(frozen=True)
class SynthSample:
    image: np.ndarray  # float32 (H, W) in [0, 1]
    fracture_present: bool
    angulation_deg: float  # true angle between fragment axes; 0.0 when intact
    crack_box_xyxy: tuple[float, float, float, float] | None
    proximal_axis: Segment  # axis of the proximal (or only) fragment
    distal_axis: Segment | None
    proximal_mask: np.ndarray  # bool (H, W)
    distal_mask: np.ndarray | None


def _bar_distance(xx: np.ndarray, yy: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Perpendicular distance to segment p0->p1; +inf beyond its ends (flat-ended bar)."""
    v = p1 - p0
    t = ((xx - p0[0]) * v[0] + (yy - p0[1]) * v[1]) / float(v @ v)
    dist = np.abs((xx - p0[0]) * v[1] - (yy - p0[1]) * v[0]) / math.sqrt(float(v @ v))
    return np.where((t >= 0.0) & (t <= 1.0), dist, np.inf)


def _bone(dist: np.ndarray, half_width: float) -> tuple[np.ndarray, np.ndarray]:
    inside = dist <= half_width
    cortex = inside & (dist >= (1.0 - CORTEX_FRACTION) * half_width)
    intensity = np.where(cortex, CORTEX_INTENSITY, np.where(inside, CANAL_INTENSITY, 0.0))
    return intensity, inside


def _seg(p0: np.ndarray, p1: np.ndarray) -> Segment:
    return ((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])))


def render_sample(
    index: int,
    *,
    size: int = 64,
    split: str = "train",
    seed: int = 0,
    fracture_rate: float = 0.5,
) -> SynthSample:
    if index < 0:
        raise ValueError(f"index must be >= 0, got {index}")
    rng = np.random.default_rng([seed, SPLITS[split], index])
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) + 0.5

    # Soft tissue: base level plus one smooth blob.
    bx, by = rng.uniform(0.3, 0.7, 2) * size
    sigma = rng.uniform(0.25, 0.45) * size
    tissue = 0.12 + 0.12 * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2 * sigma**2))

    theta = rng.uniform(0.0, math.pi)
    d = np.array([math.cos(theta), math.sin(theta)])
    length = rng.uniform(0.70, 0.85) * size
    half_w = rng.uniform(0.05, 0.08) * size
    center = np.array([size / 2, size / 2]) + rng.uniform(-0.05, 0.05, 2) * size
    start = center - d * length / 2
    end = center + d * length / 2
    fractured = bool(rng.random() < fracture_rate)

    if not fractured:
        bone, mask = _bone(_bar_distance(xx, yy, start, end), half_w)
        sample_fields: dict = dict(
            fracture_present=False,
            angulation_deg=0.0,
            crack_box_xyxy=None,
            proximal_axis=_seg(start, end),
            distal_axis=None,
            proximal_mask=mask,
            distal_mask=None,
        )
    else:
        u = rng.uniform(0.35, 0.65)
        brk = start + d * length * u
        gap = rng.uniform(0.04, 0.08) * size
        ang = float(rng.uniform(5.0, 35.0)) * (1.0 if rng.random() < 0.5 else -1.0)
        a = math.radians(ang)
        d2 = np.array(
            [d[0] * math.cos(a) - d[1] * math.sin(a), d[0] * math.sin(a) + d[1] * math.cos(a)]
        )
        prox_end = brk - d * gap / 2
        dist_start = brk + d2 * gap / 2
        dist_end = dist_start + d2 * length * (1.0 - u)
        bone_p, mask_p = _bone(_bar_distance(xx, yy, start, prox_end), half_w)
        bone_d, mask_d = _bone(_bar_distance(xx, yy, dist_start, dist_end), half_w)
        bone = np.maximum(bone_p, bone_d)
        r = 1.5 * half_w + gap
        box = (
            max(0.0, brk[0] - r),
            max(0.0, brk[1] - r),
            min(float(size), brk[0] + r),
            min(float(size), brk[1] + r),
        )
        sample_fields = dict(
            fracture_present=True,
            angulation_deg=abs(ang),
            crack_box_xyxy=tuple(float(v) for v in box),
            proximal_axis=_seg(start, prox_end),
            distal_axis=_seg(dist_start, dist_end),
            proximal_mask=mask_p,
            distal_mask=mask_d & ~mask_p,
        )

    noise = rng.normal(0.0, 0.03, (size, size))
    image = np.clip(tissue + bone + noise, 0.0, 1.0).astype(np.float32)
    return SynthSample(image=image, **sample_fields)


def write_png_grid(samples: list[SynthSample], path: str, cols: int = 4) -> None:
    """Save samples side by side as an 8-bit grayscale PNG (stdlib only) for eyeballing."""
    import struct
    import zlib

    h, w = samples[0].image.shape
    rows = math.ceil(len(samples) / cols)
    grid = np.zeros((rows * (h + 2), cols * (w + 2)), dtype=np.uint8)
    for i, s in enumerate(samples):
        r, c = divmod(i, cols)
        grid[r * (h + 2) : r * (h + 2) + h, c * (w + 2) : c * (w + 2) + w] = (s.image * 255).astype(
            np.uint8
        )
    raw = b"".join(b"\x00" + grid[y].tobytes() for y in range(grid.shape[0]))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", grid.shape[1], grid.shape[0], 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    with open(path, "wb") as f:
        f.write(png)
