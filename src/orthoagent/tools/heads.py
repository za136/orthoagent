"""Raw network outputs -> numbers, in numpy (T-067): everything a model does after its network.

    PyTorch ──────┐
                  ├─► raw heads ─► softmax · sigmoid · centernet_peaks ─► probabilities, boxes
    ONNX Runtime ─┘                detector_boxes · fuse_fracture       (the served decision)
                                   axis_bones                           (axes and angles)

Both runtimes only run the network, so their tool outputs agree whenever their heads agree.
`centernet_peaks` is the training decoder (`models.dense.decode_centernet`) for one image, held
to it by tests/test_heads.py. Ties go to the first pixel in reading order (row by row).
The browser port (T-069) mirrors this file; the golden fixtures (T-068, tests/golden/) hold it
to these functions case by case.
"""

from __future__ import annotations

import math

import numpy as np

from orthoagent.data.fracture_axes import predicted_bones
from orthoagent.data.letterbox import Letterbox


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


def detector_boxes(
    heads: dict[str, np.ndarray], size: int, image_hw: tuple[int, int], k: int = 5
) -> list[tuple[list[float], float]]:
    """A CenterNet model's heads for one image (hm [1, 1, s, s], wh and off [1, 2, s, s]) ->
    the top-k (box_xyxy, score), best first, the box in the image's own pixels. The image
    reached the size x size model through Letterbox.fit(image_hw, (size, size))."""
    stride = size // heads["hm"].shape[-1]
    det = centernet_peaks(heads["hm"][0], heads["wh"][0], heads["off"][0], k=k, stride=stride)
    lb = Letterbox.fit(image_hw, (size, size))
    return [(lb.box_to_original([float(v) for v in d[:4]]), float(d[4])) for d in det]


def fuse_fracture(
    p_cls: float,
    box: list[float],
    p_det: float,
    threshold: float,
    calibration: dict | None = None,
) -> dict:
    """The served detect_fracture decision (D-016, T-049): fused score = mean(classifier
    probability, detector peak score), compared with the operating point `threshold`. The box
    is kept only for a fracture. A Platt calibration ({"a", "b", ...}) changes the reported
    probability only: `raw_probability` keeps the fused score that made the decision."""
    prob = (p_cls + p_det) / 2
    present = prob >= threshold
    out = {"fracture_present": present, "probability": prob, "box_xyxy": box if present else None}
    if calibration is not None:
        a, b = float(calibration["a"]), float(calibration["b"])
        q = min(max(prob, 1e-12), 1 - 1e-12)  # the clip of evals.calibration._logit
        out["probability"] = 1 / (1 + math.exp(-(a * math.log(q / (1 - q)) + b)))
        out["raw_probability"] = prob
        out["calibration"] = {
            "method": "platt",
            "a": a,
            "b": b,
            "threshold": threshold,
            "fitted_on": calibration.get("fitted_on"),
            "n": calibration.get("n"),
            "applies_to": "probability",
        }
    return out


def axis_bones(
    prob: np.ndarray, image_hw: tuple[int, int], threshold: float = 0.5, rel: float | None = None
) -> dict[str, dict]:
    """An axis model's probabilities ([len(CHANNELS), S, S], the sigmoid of its logits) for an
    image that reached it through Letterbox.fit(image_hw, (S, S)) -> per bone, as
    fracture_axes.predicted_bones, with the axes in the image's own pixels. The post-processing
    runs at the model's size (its thresholds and line widths were chosen there); a letterbox
    keeps angles."""
    lb = Letterbox.fit(image_hw, prob.shape[-2:])
    out = predicted_bones(prob, threshold, rel)
    for d in out.values():
        for key in ("proximal_axis", "distal_axis"):
            if d.get(key) is not None and not lb.identity:
                p0, p1 = lb.to_original(np.asarray(d[key], np.float64))
                d[key] = (tuple(p0), tuple(p1))
    return out
