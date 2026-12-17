"""T-067: what every runtime does after the network (tools/heads.py), held to the training code.

PyTorch or ONNX Runtime ─► raw heads (logits, heatmaps) ─► heads.py ─► probabilities, boxes
                                                            └─ mirrored in the browser (T-068)
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from orthoagent.tools.heads import centernet_peaks, sigmoid, softmax


def test_sigmoid_and_softmax_stay_finite_and_quiet_at_extremes():
    z = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0], np.float32)
    with np.errstate(over="raise", divide="raise", invalid="raise"):  # numpy's warnings
        s = sigmoid(z)
        p = softmax(np.array([[1000.0, -1000.0], [0.0, 0.0]]))
    assert s.dtype == np.float32 and s[0] == 0.0 and s[2] == 0.5 and s[-1] == 1.0
    np.testing.assert_allclose(p, [[1.0, 0.0], [0.5, 0.5]])


def test_they_match_torch():
    torch = pytest.importorskip("torch")
    z = np.random.default_rng(0).normal(0, 8, (3, 5, 7)).astype(np.float32)
    t = torch.from_numpy(z)
    np.testing.assert_allclose(sigmoid(z), t.sigmoid().numpy(), rtol=0, atol=1e-6)
    np.testing.assert_allclose(softmax(z), t.softmax(-1).numpy(), rtol=0, atol=1e-6)


def _heads(h=16, w=20, seed=0):
    rng = np.random.default_rng(seed)
    hm = rng.normal(0, 2, (1, h, w)).astype(np.float32)
    wh = rng.uniform(-5, 30, (2, h, w)).astype(np.float32)  # negative sizes clamp to 0
    off = rng.uniform(0, 1, (2, h, w)).astype(np.float32)
    return hm, wh, off


@pytest.mark.parametrize("k", [1, 5, 20])
def test_peaks_match_the_training_decoder(k):
    torch = pytest.importorskip("torch")
    from orthoagent.models.dense import decode_centernet

    hm, wh, off = _heads()
    out = {n: torch.from_numpy(a)[None] for n, a in (("hm", hm), ("wh", wh), ("off", off))}
    ref = decode_centernet(out, k=k)[0].numpy()
    np.testing.assert_allclose(centernet_peaks(hm, wh, off, k=k), ref, rtol=0, atol=1e-4)


def test_a_peak_becomes_a_box_in_input_pixels():
    hm = np.full((1, 8, 8), -10.0, np.float32)
    hm[0, 2, 3], hm[0, 6, 1] = 3.0, 1.0
    wh, off = np.zeros((2, 8, 8), np.float32), np.zeros((2, 8, 8), np.float32)
    wh[:, 2, 3], off[:, 2, 3] = (8.0, 4.0), (0.25, 0.5)
    got = centernet_peaks(hm, wh, off, k=2, stride=4)
    # centre ((3 + 0.25) * 4, (2 + 0.5) * 4) = (13, 10); 8 x 4 around it
    np.testing.assert_allclose(got[0], [9.0, 8.0, 17.0, 12.0, sigmoid(np.float32(3.0))], atol=1e-6)
    np.testing.assert_allclose(got[1, :4], [4.0, 24.0, 4.0, 24.0])  # no size: a point at (4, 24)
    assert got.dtype == np.float32 and got.shape == (2, 5)


def test_ties_go_to_the_first_pixel_in_reading_order():
    """Equal peaks: every runtime and the browser port must pick the same one (T-068)."""
    hm = np.full((1, 6, 6), -5.0, np.float32)
    hm[0, 4, 1] = hm[0, 1, 4] = 2.0
    zeros = np.zeros((2, 6, 6), np.float32)
    got = centernet_peaks(hm, zeros, zeros, k=2, stride=1)
    assert got[0, :2].tolist() == [4.0, 1.0] and got[1, :2].tolist() == [1.0, 4.0]


def test_k_larger_than_the_map_returns_every_cell():
    hm, wh, off = _heads(3, 4)
    assert centernet_peaks(hm, wh, off, k=50).shape == (12, 5)


def test_detector_boxes_map_the_peaks_back_through_the_letterbox():
    """T-068: the detector's post-processing as one pure function (the TS port's spec): a
    16 x 64 image letterboxed into a 32 x 32 canvas (scale 0.5, pad 12 px on top), stride 4."""
    from orthoagent.tools.heads import detector_boxes

    hm = np.full((1, 1, 8, 8), -9.0, np.float32)
    hm[0, 0, 4, 2] = 3.0
    wh, off = np.zeros((1, 2, 8, 8), np.float32), np.zeros((1, 2, 8, 8), np.float32)
    wh[0, :, 4, 2], off[0, :, 4, 2] = (8.0, 4.0), (0.5, 0.25)
    (box, score), *_ = detector_boxes({"hm": hm, "wh": wh, "off": off}, 32, (16, 64), k=3)
    cx, cy = (2 + 0.5) * 4, (4 + 0.25) * 4  # canvas pixels
    canvas = [cx - 4, cy - 2, cx + 4, cy + 2]
    assert box == pytest.approx([canvas[0] / 0.5, (canvas[1] - 12) / 0.5,
                                 canvas[2] / 0.5, (canvas[3] - 12) / 0.5])  # fmt: skip
    assert score == pytest.approx(1 / (1 + np.exp(-3.0)), rel=1e-6)


def test_fuse_fracture_decides_on_the_fused_score_and_calibrates_the_reported_one():
    """The served decision (D-016, T-049): the mean of the two scores against the operating
    point; Platt scaling changes only the reported probability, the raw score stays visible."""
    from orthoagent.tools.heads import fuse_fracture

    box = [1.0, 2.0, 3.0, 4.0]
    out = fuse_fracture(0.1, box, 0.3, threshold=0.084)
    assert out == {"fracture_present": True, "probability": pytest.approx(0.2), "box_xyxy": box}
    assert fuse_fracture(0.05, box, 0.1, threshold=0.084)["box_xyxy"] is None
    cal = {"a": 2.0, "b": -1.0, "threshold": 0.084, "fitted_on": "val", "n": 10, "method": "platt"}
    out = fuse_fracture(0.1, box, 0.3, threshold=0.084, calibration=cal)
    z = 2.0 * math.log(0.2 / 0.8) - 1.0
    assert out["probability"] == pytest.approx(1 / (1 + math.exp(-z)))
    assert out["raw_probability"] == pytest.approx(0.2) and out["fracture_present"]
    block = {"method": "platt", "a": 2.0, "b": -1.0, "threshold": 0.084, "fitted_on": "val",
             "n": 10, "applies_to": "probability"}  # fmt: skip
    assert out["calibration"] == block
    edge = fuse_fracture(0.0, box, 0.0, threshold=0.084, calibration=cal)  # logit clipped at 1e-12
    assert 0.0 < edge["probability"] < 1e-9 and not edge["fracture_present"]


def test_axis_bones_measure_at_the_models_size_and_map_axes_to_the_image():
    """T-068: the axis model's post-processing as one pure function. A 16 x 64 image sits in
    the 32 x 32 canvas at scale 0.5 with 12 px on top: angles stay, axes map back."""
    from orthoagent.data.fracture_axes import CHANNELS, FragmentAxis, line_masks, predicted_bones
    from orthoagent.tools.heads import axis_bones

    frags = [FragmentAxis("radius", "proximal", (8.0, 14.0), (8.0, 26.0)),
             FragmentAxis("radius", "distal", (8.0, 14.0), (20.0, 12.0))]  # fmt: skip
    prob = line_masks(frags, 32, 1.5).astype(np.float32) * np.float32(0.875)
    assert prob.shape == (len(CHANNELS), 32, 32)
    out = axis_bones(prob, (16, 64))
    ref = predicted_bones(prob)
    assert out["ulna"] == {"status": "NO_FRAGMENTS"} and out["radius"]["status"] == "OK"
    assert out["radius"]["angulation_deg"] == ref["radius"]["angulation_deg"]
    for key in ("proximal_axis", "distal_axis"):
        model_px = np.asarray(ref["radius"][key])
        expected = (model_px - [0.0, 12.0]) / 0.5
        np.testing.assert_allclose(np.asarray(out["radius"][key]), expected, atol=1e-9)
    same = axis_bones(prob, (32, 32))  # no letterbox: axes untouched
    np.testing.assert_allclose(np.asarray(same["radius"]["distal_axis"]),
                               np.asarray(ref["radius"]["distal_axis"]))  # fmt: skip
