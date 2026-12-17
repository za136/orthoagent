"""Raw network outputs -> numbers, in numpy (T-067): everything a model does after its network.

    PyTorch ──────┐
                  ├─► raw heads ─► softmax · sigmoid · centernet_peaks ─► probabilities, boxes
    ONNX Runtime ─┘                (this file; the browser port mirrors it, T-068)

Both runtimes only run the network, so their tool outputs agree whenever their heads agree.
`centernet_peaks` is the training decoder (`models.dense.decode_centernet`) for one image, held
to it by tests/test_heads.py. Ties go to the first pixel in reading order (row by row).
"""

from __future__ import annotations

import numpy as np


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    """Probabilities over `axis`, in float64, for logits of any size."""
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """1 / (1 + e^-z) in z's float type, without overflow for any z."""
    z = np.asarray(z)
    if not np.issubdtype(z.dtype, np.floating):
        z = z.astype(np.float64)
    e = np.exp(-np.abs(z))  # in (0, 1]
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e)).astype(z.dtype, copy=False)


def centernet_peaks(
    hm: np.ndarray, wh: np.ndarray, off: np.ndarray, k: int = 10, stride: int = 4
) -> np.ndarray:
    """One image's CenterNet heads -> [min(k, h*w), 5] float32 rows (x0, y0, x1, y1, score) in
    the model's input pixels, best first.

    hm: [1, h, w] heatmap logits; wh: [2, h, w] box width/height; off: [2, h, w] sub-cell offset.
    A peak is a cell equal to the maximum of its 3 x 3 neighbourhood; every other cell scores 0.
    The box is centred at (cell + offset) * stride, its size clamped at 0."""
    s = sigmoid(np.asarray(hm, np.float32)[0])
    h, w = s.shape
    padded = np.pad(s, 1, constant_values=-np.inf)
    nbhd = np.max([padded[dy : dy + h, dx : dx + w] for dy in range(3) for dx in range(3)], axis=0)
    score = np.where(nbhd == s, s, np.float32(0)).ravel()
    idx = np.argsort(-score, kind="stable")[: min(k, h * w)]
    ys, xs = (idx // w).astype(np.float32), (idx % w).astype(np.float32)
    wh2 = np.asarray(wh, np.float32).reshape(2, -1)
    off2 = np.asarray(off, np.float32).reshape(2, -1)
    bw, bh = np.maximum(wh2[0, idx], 0), np.maximum(wh2[1, idx], 0)
    cx, cy = (xs + off2[0, idx]) * stride, (ys + off2[1, idx]) * stride
    rows = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, score[idx]]
    return np.stack(rows, 1).astype(np.float32)
