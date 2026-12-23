"""The letterbox: fit an image into a model's input canvas without distorting it (T-060, D-040).

    original (h, w) ──s = min(H / h, W / w)──► (round(h·s), round(w·s)) ──centre, pad 0──► (H, W)
    target point  = original point · s + pad          original point = (target point − pad) / s

It is the recipe of the dataset caches (fracatlas.letterbox_params, the FracAtlas and GRAZ
`prepare`): uint8, Pillow bilinear with reducing_gap=3, centred on a zero canvas. So an image
file letterboxed here reaches a model as its cache row would have, and each model can
letterbox for itself (a square 448 detector, a tall 1024 x 512 spine model). Points are (x, y)
in continuous pixel coordinates; the two mappings are exact inverses of each other.

Pure numpy; Pillow is imported only to resample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Letterbox:
    src_hw: tuple[int, int]
    dst_hw: tuple[int, int]
    scale: float
    new_hw: tuple[int, int]  # the scaled image inside the canvas
    pad_xy: tuple[int, int]  # its top-left corner in the canvas

    @classmethod
    def fit(cls, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> Letterbox:
        (h, w), (big_h, big_w) = (tuple(int(v) for v in src_hw), tuple(int(v) for v in dst_hw))
        scale = min(big_h / h, big_w / w)
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        return cls((h, w), (big_h, big_w), scale, (nh, nw), ((big_w - nw) // 2, (big_h - nh) // 2))

    @property
    def identity(self) -> bool:
        return self.src_hw == self.dst_hw

    def apply(self, image: np.ndarray) -> np.ndarray:
        """float32 (h, w) in [0, 1] -> float32 (H, W), resampled at 8-bit levels like the caches.
        An image already at the target size is returned as it is."""
        if image.shape != self.src_hw:
            raise ValueError(f"image is {image.shape}, this letterbox fits {self.src_hw}")
        if self.identity:
            return image
        from PIL import Image

        u8 = np.round(np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
        (nh, nw), (px, py) = self.new_hw, self.pad_xy
        small = Image.fromarray(u8).resize((nw, nh), Image.Resampling.BILINEAR, reducing_gap=3.0)
        canvas = np.zeros(self.dst_hw, np.uint8)
        canvas[py : py + nh, px : px + nw] = np.asarray(small)
        return canvas.astype(np.float32) / 255.0

    def to_target(self, points: np.ndarray) -> np.ndarray:
        """(N, 2) (x, y) original pixels -> canvas pixels."""
        return np.asarray(points, np.float64) * self.scale + self.pad_xy

    def to_original(self, points: np.ndarray) -> np.ndarray:
        """(N, 2) (x, y) canvas pixels -> original pixels."""
        return (np.asarray(points, np.float64) - self.pad_xy) / self.scale

    def box_to_target(self, box: list[float]) -> list[float]:
        return [float(v) for v in self.to_target(np.reshape(box, (2, 2))).ravel()]

    def box_to_original(self, box: list[float]) -> list[float]:
        """[x0, y0, x1, y1] canvas pixels -> original pixels."""
        if self.identity:
            return [float(v) for v in box]
        return [float(v) for v in self.to_original(np.reshape(box, (2, 2))).ravel()]
