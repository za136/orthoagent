"""Geometric + intensity augmentation for 2D X-rays, applied jointly to image, mask and boxes.

Randomness is a pure function of (seed, epoch, index) via numpy's default_rng, never the global
RNG. So augmentation is identical with 0 or N DataLoader workers and after a resume, which keeps
`test_resume_is_bit_exact` meaningful for real datasets (AGENTS.md rule 7).

Coordinates: pixel x = column + 0.5 (as everywhere in the repo). The affine is built as a forward
map (input pixel -> output pixel) for boxes, and inverted for torch's affine_grid, which maps
output -> input in normalised [-1, 1] coordinates (align_corners=False).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class AugParams:
    hflip: bool = False
    rot_deg: float = 0.0
    scale: float = 1.0
    shift: tuple[float, float] = (0.0, 0.0)  # fraction of the output size
    brightness: float = 0.0
    contrast: float = 1.0
    gamma: float = 1.0


def sample_params(rng: np.random.Generator, *, hflip: bool = True) -> AugParams:
    """Mild, anatomy-preserving ranges: no vertical flips, small rotations (module A doc)."""
    return AugParams(
        hflip=bool(hflip and rng.random() < 0.5),
        rot_deg=float(rng.uniform(-10, 10)),
        scale=float(rng.uniform(0.9, 1.15)),
        shift=(float(rng.uniform(-0.05, 0.05)), float(rng.uniform(-0.05, 0.05))),
        brightness=float(rng.uniform(-0.08, 0.08)),
        contrast=float(rng.uniform(0.85, 1.2)),
        gamma=float(math.exp(rng.uniform(-0.2, 0.2))),
    )


def forward_matrix(p: AugParams, in_size: int, out_size: int) -> np.ndarray:
    """3x3 map from input pixel coords to output pixel coords (rotation about the centre)."""
    c_in, c_out = in_size / 2.0, out_size / 2.0
    k = out_size / in_size * p.scale
    a = math.radians(p.rot_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) * k
    flip = np.diag([-1.0, 1.0]) if p.hflip else np.eye(2)
    lin = rot @ flip
    t = np.array([c_out + p.shift[0] * out_size, c_out + p.shift[1] * out_size])
    m = np.eye(3)
    m[:2, :2] = lin
    m[:2, 2] = t - lin @ np.array([c_in, c_in])
    return m


def _theta(m: np.ndarray, in_size: int, out_size: int) -> torch.Tensor:
    """affine_grid theta (output-normalised -> input-normalised) for the forward pixel map m."""

    def norm(size: int) -> np.ndarray:  # pixel -> [-1, 1]
        return np.array([[2.0 / size, 0, -1.0], [0, 2.0 / size, -1.0], [0, 0, 1.0]])

    inv = norm(in_size) @ np.linalg.inv(m) @ np.linalg.inv(norm(out_size))
    return torch.tensor(inv[:2], dtype=torch.float32)


def warp(
    image: torch.Tensor, m: np.ndarray, out_size: int, *, mode: str = "bilinear"
) -> torch.Tensor:
    """image [C, S, S] -> [C, out, out] under forward pixel map m; outside = 0."""
    theta = _theta(m, image.shape[-1], out_size)[None]
    grid = F.affine_grid(theta, [1, image.shape[0], out_size, out_size], align_corners=False)
    return F.grid_sample(image[None], grid, mode=mode, padding_mode="zeros", align_corners=False)[0]


def transform_boxes(boxes: np.ndarray, m: np.ndarray, out_size: int) -> np.ndarray:
    """Boxes [K, 4] xyxy -> axis-aligned boxes around the mapped corners, clipped; tiny ones
    (< 2 px wide or tall after clipping) are dropped."""
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    x0, y0, x1, y1 = boxes.T
    corners = np.stack(
        [np.stack([x0, y0]), np.stack([x1, y0]), np.stack([x0, y1]), np.stack([x1, y1])]
    )  # [4, 2, K]
    pts = np.einsum("ij,cjk->cik", m[:2, :2], corners) + m[:2, 2][None, :, None]
    out = np.stack([pts[:, 0].min(0), pts[:, 1].min(0), pts[:, 0].max(0), pts[:, 1].max(0)], 1)
    out = np.clip(out, 0, out_size)
    keep = (out[:, 2] - out[:, 0] >= 2) & (out[:, 3] - out[:, 1] >= 2)
    return out[keep].astype(np.float32)


def intensity(image: torch.Tensor, p: AugParams, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Gamma, contrast about the mean, brightness; clamp to [0, 1]. Padding (valid=0) stays 0."""
    x = image.clamp(0, 1) ** p.gamma
    mean = x.mean()
    x = ((x - mean) * p.contrast + mean + p.brightness).clamp(0, 1)
    return x if valid is None else x * valid
