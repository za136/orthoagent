"""Golden fixtures (T-068, D-045): Python writes "input -> expected output" cases that a second
implementation, the browser's TypeScript (T-069), must reproduce. Python stays the truth.

    orthoagent golden            write tests/golden/<family>.json from the code
    orthoagent golden --check    exit 1 when a checked-in file no longer matches the code

    family     python functions                                      the traps a port must keep
    rounding   round                                                 exact ties go to even
    letterbox  Letterbox.fit, .to_target, .to_original, .apply       round() half to even;
                                                                     Pillow's resampler
    heads      softmax, sigmoid, centernet_peaks                     3 x 3 peaks; ties in
                                                                     reading order; float32
    fracture   detector_boxes, fuse_fracture, fracture_output        the decision on the fused
                                                                     raw score; tool rounding
    axes       clean_mask, fragment_mask, axis_bones, bone_output    float32 thresholds; the
                                                                     closing erodes the edge
    geometry   line_angle_deg, fit_axis, angulation_from_masks,      axis endpoint order
               displacement
    cobb       cobb_angles                                           statuses; ties to the
                                                                     top-most pair

Inputs are synthetic and seeded: no dataset row may enter git (D-023), and `build` reads no
file. A case passes when `matches(expected, actual, tol)` is empty: the same structure;
strings, booleans and null exactly; numbers within the case's absolute `tol`. Encoding: masks are
row strings ('#' on, '.' off); non-finite floats are the strings "NaN", "Infinity" and
"-Infinity"; float32 inputs hold only values exact in float32, so both languages start from the
same numbers. An error is {"error": "ValueError"}. Each family's `notes` state its semantics.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from orthoagent.core.fsutil import atomic_write_text
from orthoagent.data.fracture_axes import (
    CHANNELS,
    FragmentAxis,
    clean_mask,
    fragment_mask,
    line_masks,
)
from orthoagent.data.letterbox import Letterbox
from orthoagent.tools.geometry import angulation_from_masks, displacement, fit_axis, line_angle_deg
from orthoagent.tools.heads import (
    axis_bones,
    centernet_peaks,
    detector_boxes,
    fuse_fracture,
    sigmoid,
    softmax,
)
from orthoagent.tools.spine import cobb_angles
from orthoagent.tools.xray_tools import Case, bone_output, fracture_output

DEFAULT_DIR = "tests/golden"
VERSION = 1

# ---------------------------------------------------------------- encoding and comparison


def enc(x):
    """Python and numpy values -> JSON values (module docstring: the encoding)."""
    if isinstance(x, dict):
        return {str(k): enc(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return enc(x.tolist())
    if isinstance(x, list | tuple):
        return [enc(v) for v in x]
    if isinstance(x, bool | np.bool_):
        return bool(x)
    if isinstance(x, int | np.integer):
        return int(x)
    if isinstance(x, float | np.floating):
        f = float(x)
        if math.isnan(f):
            return "NaN"
        return f if math.isfinite(f) else ("Infinity" if f > 0 else "-Infinity")
    if x is None or isinstance(x, str):
        return x
    raise TypeError(f"cannot encode {type(x).__name__}")


def mask_rows(m) -> list[str]:
    return ["".join("#" if v else "." for v in row) for row in np.asarray(m, bool)]


def rows_mask(rows: list[str]) -> np.ndarray:
    return np.array([[c == "#" for c in r] for r in rows], bool)


def f32(a) -> np.ndarray:
    """A float32 array of values that are exact in float32 (else ValueError)."""
    a64 = np.asarray(a, np.float64)
    a32 = a64.astype(np.float32)
    if not np.array_equal(a32.astype(np.float64), a64, equal_nan=True):
        raise ValueError("a float32 input must hold values exact in float32")
    return a32


def _num(x) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool)


def matches(expected, actual, tol: float = 0.0, path: str = "$") -> list[str]:
    """The differences between two JSON values, [] when they match: objects with the same keys,
    lists of the same length, numbers within tol (absolute), everything else exactly."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [f"{path}: expected an object, got {actual!r}"]
        if set(expected) != set(actual):
            return [f"{path}: keys {sorted(expected)} != {sorted(actual)}"]
        return [d for k in expected for d in matches(expected[k], actual[k], tol, f"{path}.{k}")]
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return [f"{path}: expected a list of {len(expected)}, got {actual!r}"[:300]]
        pairs = enumerate(zip(expected, actual, strict=True))
        return [d for i, (e, a) in pairs for d in matches(e, a, tol, f"{path}[{i}]")]
    if _num(expected) and _num(actual):
        ok = abs(expected - actual) <= tol
        return [] if ok else [f"{path}: expected {expected!r}, got {actual!r} (tol {tol})"]
    if type(expected) is type(actual) and expected == actual:
        return []
    return [f"{path}: expected {expected!r}, got {actual!r}"]


def _case(name: str, function: str, args: dict, expected, tol: float = 0.0) -> dict:
    return {"name": name, "function": function, "args": enc(args), "expected": enc(expected),
            "tol": tol}  # fmt: skip


def _outcome(fn: Callable, *a, **k):
    try:
        return fn(*a, **k)
    except ValueError:
        return {"error": "ValueError"}


def _family(name: str, python: list[str], notes: list[str], cases: list[dict]) -> dict:
    return {"family": name, "version": VERSION, "python": python, "notes": notes, "cases": cases}


def _far_from_tie(x: float, ndigits: int, margin: float = 0.01) -> bool:
    """x is at least `margin` of a rounding step away from a tie at ndigits decimals, so a port
    within its tolerance rounds it the same way."""
    t = x * 10**ndigits
    return abs(t - math.floor(t) - 0.5) >= margin


# ---------------------------------------------------------------- families


def _rounding() -> dict:
    vals = [
        (0.5, None), (1.5, None), (2.5, None), (-0.5, None), (-2.5, None), (3.5, None),
        (268.8, None), (4.48, None),
        (12.25, 1), (12.35, 1), (0.05, 1), (0.25, 1), (0.75, 1), (-0.25, 1), (2.675, 1),
        (1e-9, 1), (-1e-9, 1), (123.45, 1), (99.95, 1), (448.0, 1),
        (0.125, 2), (0.375, 2), (-0.125, 2), (2.675, 2), (1.005, 2), (6.525, 2), (6.535, 2),
        (89.995, 2),
        (0.00005, 4), (0.00015, 4), (0.03125, 4), (0.84125, 4), (0.99995, 4), (1 - 1e-12, 4),
        (0.5, 4),
    ]  # fmt: skip
    cases = [
        _case(
            f"round({x!r}{'' if n is None else f', {n}'})",
            "round",
            {"x": x, "ndigits": n},
            round(x) if n is None else round(x, n),
        )  # fmt: skip
        for x, n in vals
    ]
    assert round(12.25, 1) == 12.2 and round(2.5) == 2  # ties to even: JS toFixed gives 12.3, 3
    notes = [
        "ndigits null: round to an integer, an exact half to the even one (2.5 -> 2, 3.5 -> 4).",
        "ndigits n: Python's round(x, n) on the double's exact value; an exact tie (only when "
        "representable, e.g. 12.25 or 0.125) goes to the even digit: 12.25 -> 12.2. JavaScript's "
        "Math.round and toFixed round ties up (12.3): a port needs its own round.",
        "Near ties are not ties: 2.675 is 2.67499999... -> 2.67; 0.05 is 0.0500000...03 -> 0.1.",
        "The tools round with it: probabilities to 4 decimals, angles to 2, pixels to 1; "
        "Letterbox.fit rounds the scaled size with ndigits null.",
    ]
    return _family("rounding", ["builtins.round"], notes, cases)


def _letterbox() -> dict:
    fits = [((448, 448), (448, 448)), ((1000, 800), (448, 448)), ((800, 1000), (448, 448)),
            ((1, 2), (5, 5)), ((2, 1), (5, 5)), ((3, 1), (5, 5)), ((10, 1000), (448, 448)),
            ((2000, 700), (1024, 512)), ((7, 5), (3, 3)), ((513, 1027), (448, 448))]  # fmt: skip
    cases = []
    for src, dst in fits:
        lb = Letterbox.fit(src, dst)
        (h, w), (big_h, big_w), (px, py) = src, dst, lb.pad_xy
        pts = [[0.0, 0.0], [float(w), float(h)], [w / 3, h / 2]]
        canvas = [[float(px), float(py)], [big_w / 2, big_h / 2]]
        box = [px + 1.5, py + 2.25, px + 10.0, py + 7.75]
        expected = {"scale": lb.scale, "new_hw": lb.new_hw, "pad_xy": lb.pad_xy,
                    "identity": lb.identity, "to_target": lb.to_target(pts),
                    "to_original": lb.to_original(canvas),
                    "box_to_original": lb.box_to_original(box)}  # fmt: skip
        args = {"src_hw": src, "dst_hw": dst, "points": pts, "canvas_points": canvas,
                "canvas_box": box}  # fmt: skip
        cases.append(_case(f"fit {h}x{w} into {big_h}x{big_w}", "Letterbox", args, expected, 1e-9))
    assert Letterbox.fit((1, 2), (5, 5)).new_hw == (2, 5)  # round(2.5) = 2, not 3

    rng = np.random.default_rng(68)
    ramp = np.add.outer(np.arange(100) * 2, np.arange(60)) % 256
    images = {
        "apply: random 37x53 into 16x16": (rng.integers(0, 256, (37, 53)), (16, 16)),
        "apply: ramp 100x60 into 12x12 (Pillow reduces first)": (ramp, (12, 12)),
        "apply: 5x7 up into 16x16": (rng.integers(0, 256, (5, 7)), (16, 16)),
        "apply: 9x9 already the size": (rng.integers(0, 256, (9, 9)), (9, 9)),
        "apply: 1x40 into 8x8 (one row)": (rng.integers(0, 256, (1, 40)), (8, 8)),
    }
    for name, (img, dst) in images.items():
        u8 = np.asarray(img).astype(np.uint8)
        out = Letterbox.fit(u8.shape, dst).apply(u8.astype(np.float32) / 255)
        out8 = np.round(out * 255).astype(np.uint8)
        assert np.array_equal(out8.astype(np.float32) / 255, out)
        cases.append(_case(name, "Letterbox.apply", {"image_u8": u8, "dst_hw": dst},
                           {"canvas_u8": out8}))  # fmt: skip
    notes = [
        "Shapes are (h, w); points and boxes are (x, y) in continuous pixels.",
        "fit: scale = min(H / h, W / w); new_hw = (max(1, round(h * scale)), max(1, round(w * "
        "scale))) with round = Python's (2.5 -> 2, see rounding.json); pad_xy = ((W - nw) // 2, "
        "(H - nh) // 2); identity = (src_hw == dst_hw).",
        "to_target = point * scale + pad; to_original = (point - pad) / scale; box_to_original "
        "maps both corners, and returns the box as it is for an identity letterbox.",
        "apply: uint8 in, uint8 canvas out: Pillow Image.resize((nw, nh), BILINEAR, "
        "reducing_gap=3.0), pasted at pad_xy on a zero canvas; an identity letterbox returns "
        "the image. A port must reproduce Pillow's fixed-point resampler, or T-069 records the "
        "difference it accepts in a decision.",
    ]
    python = ["orthoagent.data.letterbox.Letterbox"]
    return _family("letterbox", python, notes, cases)


def _peaks_case(name: str, hm, wh, off, k: int, stride: int) -> dict:
    hm, wh, off = f32(hm), f32(wh), f32(off)
    rows = centernet_peaks(hm, wh, off, k=k, stride=stride)
    args = {"hm": hm, "wh": wh, "off": off, "k": k, "stride": stride}
    return _case(name, "centernet_peaks", args, rows, 1e-4)


def _heads() -> dict:
    cases = [_case(f"softmax {z}", "softmax", {"z": f32(z)}, softmax(f32(z)), 1e-12)
             for z in ([0.0, 0.0], [2.5, -1.0], [100.0, -100.0], [-0.5, 0.25],
                       [10.0, 10.0, -3.0])]  # fmt: skip
    z = f32([-100, -20, -1.5, -0.0625, 0, 0.0625, 0.5, 3, 20, 100])
    cases.append(_case("sigmoid, float32", "sigmoid", {"z": z}, sigmoid(z), 2e-7))

    hm, wh, off = np.full((1, 6, 6), -4.0), np.full((2, 6, 6), 3.0), np.zeros((2, 6, 6))
    hm[0, 2, 3], wh[:, 2, 3], off[:, 2, 3] = 2.0, (5.0, 2.5), (0.25, 0.75)
    cases.append(_peaks_case("one peak; the flat background ties in reading order",
                             hm, wh, off, 4, 4))  # fmt: skip
    hm2 = np.full((1, 6, 6), -4.0)
    hm2[0, 1, 1] = hm2[0, 4, 4] = 1.5
    cases.append(_peaks_case("two equal peaks: the first in reading order leads",
                             hm2, wh, off, 2, 4))  # fmt: skip
    hm3 = np.full((1, 6, 6), -4.0)
    hm3[0, 3, 2] = hm3[0, 3, 3] = 1.0
    cases.append(_peaks_case("a plateau: both cells are peaks", hm3, wh, off, 3, 4))
    wh4 = wh.copy()
    wh4[:, 2, 3] = (-2.0, 4.0)
    cases.append(_peaks_case("a negative width is clamped to 0", hm, wh4, off, 1, 4))
    cases.append(_peaks_case("k beyond the map: every cell", hm[:, :4, :4], wh[:, :4, :4],
                             off[:, :4, :4], 50, 8))  # fmt: skip
    rng = np.random.default_rng(681)
    cases.append(_peaks_case("seeded random heads", rng.integers(-64, 65, (1, 6, 6)) / 16,
                             rng.integers(0, 129, (2, 6, 6)) / 16,
                             rng.integers(0, 16, (2, 6, 6)) / 16, 5, 4))  # fmt: skip
    notes = [
        "softmax: float64, z - max(z) first. sigmoid: float32 throughout, e = exp(-|z|), then "
        "1 / (1 + e) for z >= 0 and e / (1 + e) below (no overflow).",
        "centernet_peaks(hm [1, h, w] logits, wh [2, h, w], off [2, h, w], k, stride) -> "
        "[min(k, h * w)] rows [x0, y0, x1, y1, score]: score = sigmoid(hm) (float32); a cell is "
        "a peak when its score equals the max of its 3 x 3 neighbourhood (outside the map = "
        "-infinity), every other cell scores 0; rows sorted by score, highest first, ties to "
        "the first cell in reading order (row by row); centre = ((col + off_x) * stride, "
        "(row + off_y) * stride); width, height = max(wh, 0); all arithmetic in float32.",
    ]
    python = ["orthoagent.tools.heads.softmax", "orthoagent.tools.heads.sigmoid",
              "orthoagent.tools.heads.centernet_peaks"]  # fmt: skip
    return _family("heads", python, notes, cases)


CALIBRATION = {"method": "platt", "a": 1.25, "b": -0.5, "threshold": 0.084,
               "fitted_on": "synthetic", "n": 100, "run_id": "cls+det"}  # fmt: skip


def _det_heads(cell: tuple[int, int], logit: float, wh, off, rng) -> dict:
    hm = rng.integers(-80, -32, (1, 1, 8, 8)) / 16  # background logits in [-5, -2)
    hm[0, 0, cell[0], cell[1]] = logit
    w = rng.integers(16, 64, (1, 2, 8, 8)) / 16
    o = rng.integers(0, 16, (1, 2, 8, 8)) / 16
    w[0, :, cell[0], cell[1]], o[0, :, cell[0], cell[1]] = wh, off
    return {"hm": f32(hm), "wh": f32(w), "off": f32(o)}


def _fracture() -> dict:
    rng = np.random.default_rng(682)
    cases = []
    for name, hw, k in (("letterboxed 20x50 image", (20, 50), 3),
                        ("an image already 32x32", (32, 32), 1),
                        ("tall 90x30 image", (90, 30), 2)):  # fmt: skip
        heads = _det_heads((3, 5), 1.5, (9.0, 6.5), (0.25, 0.5), rng)
        out = detector_boxes(heads, 32, hw, k)
        args = {**heads, "size": 32, "image_hw": hw, "k": k}
        cases.append(_case(f"detector_boxes: {name}", "detector_boxes", args, out, 1e-4))

    box = [10.0, 12.5, 30.0, 40.25]
    for name, a, cal in (
        ("a fracture, uncalibrated", (0.1, box, 0.3, 0.084), None),
        ("no fracture: the box is dropped", (0.05, box, 0.1, 0.084), None),
        ("exactly on the threshold counts as a fracture", (0.25, box, 0.75, 0.5), None),
        ("calibrated: Platt changes the reported probability only", (0.1, box, 0.3, 0.084),
         CALIBRATION),
        ("calibrated, fused 0: the logit is clipped at 1e-12", (0.0, box, 0.0, 0.084),
         CALIBRATION),
        ("calibrated, fused 1: clipped at 1 - 1e-12", (1.0, box, 1.0, 0.084), CALIBRATION),
    ):  # fmt: skip
        args = {"p_cls": a[0], "box": a[1], "p_det": a[2], "threshold": a[3], "calibration": cal}
        cases.append(_case(f"fuse_fracture: {name}", "fuse_fracture", args,
                           fuse_fracture(*a, calibration=cal), 1e-12))  # fmt: skip

    cal_block = fuse_fracture(0.1, box, 0.3, 0.084, CALIBRATION)["calibration"]
    for name, scale, pad, out in (
        ("a cache image: ties round to even (10.25 -> 10.2)", 1.0, (0, 0),
         {"fracture_present": True, "probability": 0.123456, "box_xyxy": [10.25, 20.75, 30.05,
          40.0]}),
        ("a file image: the box maps back, then rounds", 0.5, (0, 12),
         {"fracture_present": True, "probability": 0.81234567, "box_xyxy": [10.0, 20.0, 31.0,
          44.5], "raw_probability": 0.30125, "calibration": cal_block}),
        ("no fracture: no box", 0.5, (0, 12),
         {"fracture_present": False, "probability": 0.04, "box_xyxy": None}),
    ):  # fmt: skip
        case = Case("golden", np.zeros((1, 1), np.float32), scale=scale, pad_xy=pad)
        args = {"case": {"scale": scale, "pad_xy": pad}, "out": out}
        cases.append(_case(f"fracture_output: {name}", "fracture_output", args,
                           fracture_output(case, out)))  # fmt: skip

    # file -> Letterbox into the cache canvas (the case image, case.scale and pad_xy) -> the
    # model letterboxes the case image again (identity when the canvas is its size)
    for name, cls_logits, peak, file_hw, cache, threshold in (
        ("a fracture in a 20x50 file, cache = model size", (-1.0, 0.5), 1.5, (20, 50), 32,
         0.084),
        ("a fracture, the cache 40x40 and the model 32x32", (0.5, 0.0), 0.5, (100, 60), 40,
         0.084),
        ("no fracture", (2.0, -3.0), -3.0, (32, 32), 32, 0.084),
    ):  # fmt: skip
        heads = _det_heads((4, 3), peak, (7.5, 5.0), (0.5, 0.25), rng)
        logits = f32([cls_logits])
        to_cache = Letterbox.fit(file_hw, (cache, cache))
        case = Case("golden", np.zeros((cache, cache), np.float32), scale=to_cache.scale,
                    pad_xy=to_cache.pad_xy)  # fmt: skip
        p_cls = float(softmax(logits[0])[1])
        boxes = detector_boxes(heads, 32, (cache, cache), 1)
        pred = fuse_fracture(p_cls, *boxes[0], threshold, CALIBRATION)
        tool = fracture_output(case, pred)
        assert all(_far_from_tie(v, 4) for v in (pred["probability"], pred["raw_probability"]))
        if pred["box_xyxy"] is not None:
            assert all(_far_from_tie(v, 1) for v in case.to_original(pred["box_xyxy"]))
        args = {"cls_logits": logits, **heads, "size": 32, "file_hw": file_hw,
                "image_hw": (cache, cache), "threshold": threshold, "calibration": CALIBRATION,
                "case": {"scale": case.scale, "pad_xy": case.pad_xy}}  # fmt: skip
        expected = {"p_cls": p_cls, "boxes": boxes, "predict": pred, "tool": tool}
        cases.append(_case(f"pipeline: {name}", "pipeline", args, expected, 1e-4))
    notes = [
        "detector_boxes(heads, size, image_hw, k): centernet_peaks with stride = size // the "
        "heatmap's width, each box mapped by Letterbox.fit(image_hw, (size, size))"
        ".box_to_original -> [[box_xyxy, score], ...].",
        "fuse_fracture(p_cls, box, p_det, threshold, calibration): fused = (p_cls + p_det) / 2; "
        "fracture_present = fused >= threshold (the decision is on the fused score, also when "
        "calibrated); the box only for a fracture. With a Platt calibration: q = clip(fused, "
        "1e-12, 1 - 1e-12); probability = 1 / (1 + exp(-(a * ln(q / (1 - q)) + b))); "
        "raw_probability = fused; the calibration block lists method, a, b, threshold, "
        "fitted_on, n, applies_to.",
        "fracture_output(case, out): the detect_fracture fields. The box goes through the "
        "case's mapping (x - pad_x) / scale, (y - pad_y) / scale, then round(v, 1); "
        "probabilities round(v, 4) (Python's round, rounding.json).",
        "pipeline: the served chain for one image: p_cls = softmax(cls_logits[0])[1]; (box, "
        "p_det) = detector_boxes(heads, size, image_hw, 1)[0]; predict = fuse_fracture(p_cls, "
        "box, p_det, threshold, calibration); tool = fracture_output(case, predict). Its "
        "rounded values sit at least 1% of a rounding step from a tie (asserted), so float32 "
        "noise within tol cannot flip them.",
    ]
    python = ["orthoagent.tools.heads.detector_boxes", "orthoagent.tools.heads.fuse_fracture",
              "orthoagent.tools.xray_tools.fracture_output"]  # fmt: skip
    return _family("fracture", python, notes, cases)


def _block(shape: tuple[int, int], *rects: tuple[int, int, int, int]) -> np.ndarray:
    m = np.zeros(shape, bool)
    for r0, r1, c0, c1 in rects:  # rows r0..r1-1, columns c0..c1-1
        m[r0:r1, c0:c1] = True
    return m


def _axis_prob(frags: list[FragmentAxis], size: int, value: float, rng, noise: bool) -> np.ndarray:
    prob = line_masks(frags, size, 1.5) * value
    if noise:
        prob = np.maximum(prob, rng.integers(0, 17, prob.shape) / 64)  # background <= 0.25
    return f32(prob)


def _axes() -> dict:
    cases = []
    clean = {
        "empty": _block((6, 6)),
        "a speck goes, the bar stays": _block((12, 12), (2, 11, 4, 7), (1, 2, 10, 11)),
        "a one-pixel hole is closed": _block((11, 11), (1, 10, 1, 10)) ^ _block((11, 11),
                                                                                (5, 6, 5, 6)),
        "a hole 2 px from the edge: the opening runs first and bites a corner": _block(
            (10, 10), (2, 8, 2, 8)) ^ _block((10, 10), (4, 5, 5, 6)),
        "the closing removes pixels on the image edge": _block((10, 12), (0, 4, 2, 10)),
        "two equal blobs: the first in reading order stays": _block((7, 12), (2, 5, 7, 10),
                                                                    (3, 6, 1, 4)),
        "the larger blob wins over an earlier one": _block((10, 12), (1, 4, 1, 4),
                                                           (4, 8, 6, 10)),
        "corner-touching blocks are one component (8-connected)": _block((9, 9), (1, 4, 1, 4),
                                                                         (4, 7, 4, 7)),
        "a line 2 px wide vanishes in the opening": _block((10, 10), (1, 9, 4, 6)),
    }  # fmt: skip
    for name, m in clean.items():
        cases.append(_case(f"clean_mask: {name}", "clean_mask", {"mask": mask_rows(m)},
                           mask_rows(clean_mask(m))))  # fmt: skip
    edge = clean_mask(clean["the closing removes pixels on the image edge"])
    assert not edge[0].any() and edge[1:4, 2:10].all()  # each case shows what its name says
    assert clean_mask(clean["a one-pixel hole is closed"]).sum() == 81
    bite = clean_mask(clean["a hole 2 px from the edge: the opening runs first and bites a corner"])
    assert not bite[2:5, 5:8].any() and bite[5:8, 2:8].all()

    band = _block((16, 16), (2, 14, 6, 9))
    for name, prob, kw in (
        ("above the threshold", band * 0.75, {}),
        ("faint: found again at rel * peak", band * 0.3125, {"rel": 0.5}),
        ("faint and no rel: a miss", band * 0.3125, {}),
        ("below min_peak: noise stays a miss", band * 0.0625, {"rel": 0.5}),
    ):  # fmt: skip
        p = f32(prob)
        out = fragment_mask(p, **kw)
        args = {"prob": p, "threshold": 0.5, "rel": kw.get("rel"), "min_peak": 0.1}
        cases.append(_case(f"fragment_mask: {name}", "fragment_mask", args,
                           None if out is None else mask_rows(out)))  # fmt: skip
    # numpy >= 2 compares a float32 array with a Python float in float32 (NEP 50): the pixels
    # equal to float32(rel * peak), which rounds down here, count; a float64 compare drops them
    peak = np.float32(0.7)
    edge_value = np.float32(0.3 * float(peak))
    assert float(edge_value) < 0.3 * float(peak)
    p = np.zeros((16, 16), np.float32)
    p[2:14, 4:7], p[2:14, 7:10] = peak, edge_value
    out = fragment_mask(p, threshold=0.75, rel=0.3)
    assert out is not None and out[2:14, 7:10].all()  # float32 semantics keep the second band
    args = {"prob": p, "threshold": 0.75, "rel": 0.3, "min_peak": 0.1}
    cases.append(_case("fragment_mask: the threshold is compared in float32", "fragment_mask",
                       args, mask_rows(out)))  # fmt: skip

    rng = np.random.default_rng(683)
    radius = [FragmentAxis("radius", "proximal", (8.0, 22.0), (9.0, 12.0)),
              FragmentAxis("radius", "distal", (9.0, 12.0), (14.0, 3.0))]  # fmt: skip
    ulna = [FragmentAxis("ulna", "proximal", (17.0, 22.0), (17.5, 13.0)),
            FragmentAxis("ulna", "distal", (17.5, 13.0), (19.0, 4.0))]  # fmt: skip
    straight = [FragmentAxis("radius", "proximal", (8.5, 22.0), (8.5, 13.0)),
                FragmentAxis("radius", "distal", (8.5, 12.0), (8.5, 3.0))]  # fmt: skip
    faint = _axis_prob(radius[1:], 24, 0.375, rng, False)
    for name, prob, hw, rel in (
        ("both bones, no letterbox", _axis_prob(radius + ulna, 24, 0.875, rng, True), (24, 24),
         None),
        ("a 12x48 image, letterboxed", _axis_prob(radius + ulna, 24, 0.875, rng, False),
         (12, 48), None),
        ("no ulna fragments", _axis_prob(radius, 24, 0.875, rng, True), (24, 24), None),
        ("a faint distal radius found at rel * peak",
         np.maximum(_axis_prob(radius[:1], 24, 0.875, rng, False), faint), (24, 24), 0.5),
        ("parallel fragments: 0 degrees", _axis_prob(straight, 24, 0.875, rng, False), (24, 24),
         None),
    ):  # fmt: skip
        out = axis_bones(prob, hw, 0.5, rel)
        if rel is not None:  # the fallback is what finds it
            assert axis_bones(prob, hw, 0.5, None)["radius"] == {"status": "NO_FRAGMENTS"}
        args = {"prob": prob, "image_hw": hw, "threshold": 0.5, "rel": rel}
        cases.append(_case(f"axis_bones: {name}", "axis_bones", args, out, 1e-6))
    assert len(CHANNELS) == 4

    bone = {"status": "OK", "angulation_deg": 6.525,
            "proximal_axis": ((10.25, 20.0), (11.0, 40.75)),
            "distal_axis": ((11.0, 40.75), (14.5, 60.25))}  # fmt: skip
    for name, scale, pad, d in (("the axes map back, then round", 0.8, (0, 10), bone),
                                ("a bone without fragments", 1.0, (0, 0),
                                 {"status": "NO_FRAGMENTS"})):  # fmt: skip
        case = Case("golden", np.zeros((1, 1), np.float32), scale=scale, pad_xy=pad)
        args = {"case": {"scale": scale, "pad_xy": pad}, "bone": d}
        cases.append(_case(f"bone_output: {name}", "bone_output", args, bone_output(case, d)))
    notes = [
        "Channels are "
        + ", ".join(f"{i}: {b} {loc}" for i, (b, loc) in enumerate(CHANNELS))
        + "; bones in the order radius, ulna.",
        "clean_mask(mask): binary opening, then closing, with a 3 x 3 square (scipy.ndimage); "
        "erosion counts pixels outside the image as off, so the closing removes pixels on the "
        "image edge. Then only the largest 8-connected component stays (equal sizes: the one "
        "whose first pixel comes first in reading order). An empty result stays empty.",
        "fragment_mask(prob, threshold, rel, min_peak): m = clean_mask(prob >= threshold); "
        "kept if it has >= 3 pixels. Else, when rel is set and peak = max(prob) >= min_peak: "
        "m = clean_mask(prob >= rel * peak), kept if >= 3 pixels; else null (a miss). Every "
        "comparison is in float32: the threshold is rounded to float32 first (numpy >= 2), "
        "which the float32 case pins.",
        "axis_bones(prob, image_hw, threshold, rel): per bone, both fragments need a mask, else "
        "{status: NO_FRAGMENTS}. Direction = the principal eigenvector of the sample covariance "
        "(n - 1) of the pixel centres (x = col + 0.5, y = row + 0.5), turned to point down the "
        "image (right when exactly horizontal). Axis = centroid + min and max projections, so "
        "p0 is the upper end. angulation_deg = degrees(acos(min(1, |u . v|))). Axes then map "
        "by Letterbox.fit(image_hw, prob size).to_original.",
        "bone_output(case, bone): the measure_angulation fields: axes through the case's "
        "mapping, then round(v, 1); the angle round(v, 2).",
    ]
    python = ["orthoagent.data.fracture_axes.clean_mask",
              "orthoagent.data.fracture_axes.fragment_mask", "orthoagent.tools.heads.axis_bones",
              "orthoagent.tools.xray_tools.bone_output"]  # fmt: skip
    return _family("axes", python, notes, cases)


def _geometry() -> dict:
    cases = []
    for name, a, b in (
        ("perpendicular", ((0.0, 0.0), (1.0, 0.0)), ((0.0, 0.0), (0.0, 1.0))),
        ("parallel", ((0.0, 0.0), (1.0, 0.0)), ((5.0, 5.0), (9.0, 5.0))),
        ("atan(1/2), about 26.57 degrees", ((0.0, 0.0), (1.0, 0.0)), ((0.0, 0.0), (2.0, 1.0))),
        ("lines, not vectors: 135 between vectors is 45", ((0.0, 0.0), (1.0, 0.0)),
         ((0.0, 0.0), (-1.0, 1.0))),
        ("a zero-length segment is an error", ((1.0, 1.0), (1.0, 1.0)), ((0.0, 0.0), (1.0, 0.0))),
    ):  # fmt: skip
        cases.append(_case(f"line_angle_deg: {name}", "line_angle_deg", {"a": a, "b": b},
                           _outcome(line_angle_deg, a, b), 1e-9))  # fmt: skip
    slanted = line_masks([FragmentAxis("radius", "proximal", (4.0, 18.0), (16.0, 3.0))], 20,
                         1.5)[0]  # fmt: skip
    for name, m in (("a slanted bar: p0 is the upper end", slanted),
                    ("a vertical bar", _block((12, 12), (2, 10, 5, 8))),
                    ("a horizontal bar: p0 is the left end", _block((12, 12), (5, 8, 1, 11))),
                    ("two pixels are too few", _block((4, 4), (1, 2, 1, 3)))):  # fmt: skip
        cases.append(_case(f"fit_axis: {name}", "fit_axis", {"mask": mask_rows(m)},
                           _outcome(fit_axis, m), 1e-9))  # fmt: skip
    prox, dist = _block((20, 12), (10, 19, 4, 7)), slanted[:, 4:16]
    cases.append(_case("angulation_from_masks", "angulation_from_masks",
                       {"proximal": mask_rows(prox), "distal": mask_rows(dist)},
                       angulation_from_masks(prox, dist), 1e-9))  # fmt: skip
    for mm in (None, 0.1, 0.0, -0.2):
        args = {"a": (0.0, 0.0), "b": (3.0, 4.0), "mm_per_px": mm}
        cases.append(_case(f"displacement, mm_per_px {mm}", "displacement", args,
                           displacement((0.0, 0.0), (3.0, 4.0), mm), 1e-12))  # fmt: skip
    notes = [
        "Points are (x, y); pixel centres are (col + 0.5, row + 0.5). A segment is (p0, p1).",
        "line_angle_deg(a, b): the acute angle between two lines, degrees(acos(min(1, |da . "
        "db|))) with unit directions; degrees(x) = x * (180 / pi) as one multiplication.",
        "fit_axis(mask): PCA as in axes.json (the same direction rule: p0 is the upper end, "
        "the left one when exactly horizontal); fewer than 3 pixels is an error.",
        "displacement(a, b, mm_per_px): distance_px = |b - a|; without a positive spacing, "
        "distance_mm is null and the status UNCALIBRATED (never guess).",
    ]
    python = ["orthoagent.tools.geometry.line_angle_deg", "orthoagent.tools.geometry.fit_axis",
              "orthoagent.tools.geometry.angulation_from_masks",
              "orthoagent.tools.geometry.displacement"]  # fmt: skip
    return _family("geometry", python, notes, cases)


def _vertebra(cx: float, cy: float, tilt: float, w: float = 40.0, h: float = 20.0) -> list:
    t = math.radians(tilt)
    c, s = math.cos(t), math.sin(t)
    corners = [(-w / 2, -h / 2), (w / 2, -h / 2), (-w / 2, h / 2), (w / 2, h / 2)]
    # TL, TR, BL, BR, rounded so the inputs do not depend on the platform's cos and sin
    return [(round(cx + x * c - y * s, 6), round(cy + x * s + y * c, 6)) for x, y in corners]


def _spine(tilts: list[float], dx: float = 0.0) -> np.ndarray:
    return np.array([_vertebra(100 + dx * math.sin(i / 3), 30.0 * i, t)
                     for i, t in enumerate(tilts)])  # fmt: skip


def _cobb() -> dict:
    s17 = [round(18 * math.sin(2 * math.pi * i / 16), 3) for i in range(17)]
    tie = np.array([[(0, 0), (10, 0), (0, 5), (10, 5)], [(0, 10), (10, 20), (0, 15), (10, 25)],
                    [(0, 30), (10, 30), (0, 35), (10, 35)]], float)  # fmt: skip
    nan = _spine([0, 5, 10])
    nan[1, 2, 0] = np.nan
    zero_edge = _spine([0, 5, 10])
    zero_edge[2, 1] = zero_edge[2, 0]
    swapped = _spine([0, 5, 10])
    swapped[1, [0, 1]] = swapped[1, [1, 0]]
    unordered = _spine([0, 5, 10])[[0, 2, 1]]
    cases = []
    for name, lm in (
        ("straight: 0 degrees", _spine([0, 0, 0, 0, 0])),
        ("a C curve", _spine([0, 4, 9, 14, 9, 2, -4, -9, -3], dx=10)),
        ("an S curve over 17 vertebrae", _spine(s17, dx=25)),
        ("two vertebrae", _spine([5, -5])),
        ("a tie goes to the top-most pair", tie),
        ("one vertebra", _spine([3])),
        ("no vertebrae", np.zeros((0, 4, 2))),
        ("a missing landmark (NaN)", nan),
        ("a zero-length endplate", zero_edge),
        ("left and right swapped", swapped),
        ("vertebrae not top to bottom", unordered),
        ("not (N, 4, 2) is an error", np.zeros((3, 3, 2))),
    ):  # fmt: skip
        cases.append(_case(f"cobb_angles: {name}", "cobb_angles", {"landmarks": lm},
                           _outcome(cobb_angles, lm), 1e-9))  # fmt: skip
    assert cases[4]["expected"]["main_end_vertebrae"] == [0, 1]  # the tie: (0, 1) before (1, 2)
    notes = [
        "landmarks (N, 4, 2): per vertebra, top first, corners [top-left, top-right, "
        "bottom-left, bottom-right] as (x, y), x right, y down.",
        "Endplate angles: degrees(atan2(dy, dx)) of TL -> TR (upper) and BL -> BR (lower), "
        "degrees(x) = x * (180 / pi) as one multiplication (numpy.degrees).",
        "Status order: TOO_FEW_VERTEBRAE (N < 2), INVALID_LANDMARKS (a non-finite value, a "
        "zero-length endplate, or dx <= 0), NOT_ORDERED (vertebra centres' mean y not strictly "
        "increasing), else OK. Not OK: every angle and end-vertebra field is null.",
        "Main: the largest |upper_i - lower_j| over i < j; ties go to the first pair in "
        "row-major (i, j) order. Proximal: above i, the largest |upper_k - upper_i| (first k "
        "on ties), ends [k, i]. Distal: below j, the largest |lower_k - lower_j|, ends [j, k]. "
        "A curve with nothing beyond its end vertebra is null.",
    ]
    return _family("cobb", ["orthoagent.tools.spine.cobb_angles"], notes, cases)


FAMILIES: dict[str, Callable[[], dict]] = {
    "rounding": _rounding,
    "letterbox": _letterbox,
    "heads": _heads,
    "fracture": _fracture,
    "axes": _axes,
    "geometry": _geometry,
    "cobb": _cobb,
}


# ---------------------------------------------------------------- files


def build() -> dict[str, dict]:
    """Every family, computed now by the code (reads no file)."""
    return {name: fn() for name, fn in FAMILIES.items()}


def dumps(fam: dict) -> str:
    """One family as JSON text: the header indented, then one case per line (diffs stay
    readable)."""
    head = json.dumps({k: v for k, v in fam.items() if k != "cases"}, indent=1, allow_nan=False)
    cases = ",\n".join(json.dumps(c, allow_nan=False) for c in fam["cases"])
    return f'{head[:-2]},\n "cases": [\n{cases}\n ]\n}}\n'


def write(out_dir: str | Path = DEFAULT_DIR) -> dict[str, int]:
    """Write every family to out_dir/<family>.json; -> {family: number of cases}."""
    out = Path(out_dir)
    written = {}
    for name, fam in build().items():
        atomic_write_text(out / f"{name}.json", dumps(fam))
        written[name] = len(fam["cases"])
    return written


def _strict(text: str):
    def bad(token: str):
        raise ValueError(f"{token} is not JSON: write non-finite numbers as strings")

    return json.loads(text, parse_constant=bad)


def check(out_dir: str | Path = DEFAULT_DIR) -> list[str]:
    """What differs between the files in out_dir and the code, [] when they are current. Each
    case's expected output is held to its own tol; everything else must be equal."""
    out, problems = Path(out_dir), []
    for name, fam in build().items():
        path = out / f"{name}.json"
        if not path.exists():
            problems.append(f"{name}: {path} is missing (run `orthoagent golden`)")
            continue
        try:
            disk = _strict(path.read_text())
        except ValueError as e:
            problems.append(f"{name}: {path} does not parse: {e}")
            continue
        for key in ("family", "version", "python", "notes"):
            if disk.get(key) != fam[key]:
                problems.append(f"{name}: '{key}' differs from the code")
        names = [c["name"] for c in fam["cases"]]
        if [c.get("name") for c in disk.get("cases", [])] != names:
            problems.append(f"{name}: the cases differ from the code's: {names}")
            continue
        for now, was in zip(fam["cases"], disk["cases"], strict=True):
            where = f"{name} / {now['name']}"
            diffs = matches(was["args"], now["args"])
            diffs += matches(was["expected"], now["expected"], now["tol"])
            if was.get("tol") != now["tol"] or was.get("function") != now["function"]:
                diffs.append("function or tol differs")
            problems += [f"{where}: {d}" for d in diffs[:3]]
    return problems
