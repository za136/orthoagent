import math

import numpy as np
import pytest

from orthoagent.data.synthetic import render_sample
from orthoagent.tools.geometry import (
    angulation_from_masks,
    displacement,
    fit_axis,
    line_angle_deg,
)


def test_sample_is_pure_function_of_seed_split_index():
    a = render_sample(7, size=48, split="val", seed=3)
    b = render_sample(7, size=48, split="val", seed=3)
    c = render_sample(7, size=48, split="train", seed=3)
    assert np.array_equal(a.image, b.image)
    assert not np.array_equal(a.image, c.image)
    assert a.image.dtype == np.float32 and a.image.min() >= 0.0 and a.image.max() <= 1.0


def test_fracture_rate_and_ground_truth_fields():
    samples = [render_sample(i, size=32, fracture_rate=0.5) for i in range(400)]
    rate = np.mean([s.fracture_present for s in samples])
    assert 0.4 < rate < 0.6
    for s in samples:
        if s.fracture_present:
            assert 5.0 <= s.angulation_deg <= 35.0
            assert s.crack_box_xyxy is not None and s.distal_mask is not None
            assert not (s.proximal_mask & s.distal_mask).any()
        else:
            assert s.angulation_deg == 0.0 and s.distal_axis is None


@pytest.mark.parametrize("rate", [0.0, 1.0])
def test_fracture_rate_extremes(rate):
    assert all(
        render_sample(i, size=32, fracture_rate=rate).fracture_present == bool(rate)
        for i in range(20)
    )


def test_line_angle_is_acute_and_direction_free():
    h = ((0, 0), (10, 0))
    assert line_angle_deg(h, ((0, 0), (0, 5))) == pytest.approx(90.0)
    assert line_angle_deg(h, ((0, 0), (10, 10))) == pytest.approx(45.0)
    assert line_angle_deg(h, ((10, 10), (0, 0))) == pytest.approx(45.0)  # reversed
    assert line_angle_deg(h, ((0, 0), (-10, 1))) == pytest.approx(math.degrees(math.atan(0.1)))
    with pytest.raises(ValueError):
        line_angle_deg(h, ((1, 1), (1, 1)))


def test_fit_axis_recovers_bar_direction():
    s = render_sample(0, size=128, fracture_rate=0.0)
    true = s.proximal_axis
    assert line_angle_deg(fit_axis(s.proximal_mask), true) < 1.0


def test_angulation_from_masks_matches_ground_truth():
    errs = []
    for i in range(60):
        s = render_sample(i, size=128, fracture_rate=1.0)
        if s.distal_mask.sum() < 50 or s.proximal_mask.sum() < 50:
            continue  # fragment mostly outside the image
        errs.append(
            abs(
                angulation_from_masks(s.proximal_mask, s.distal_mask)["angulation_deg"]
                - s.angulation_deg
            )
        )
    assert len(errs) > 40
    assert np.mean(errs) < 1.0 and max(errs) < 4.0


def test_displacement_never_guesses_mm():
    out = displacement((0, 0), (3, 4), None)
    assert out == {"distance_px": 5.0, "distance_mm": None, "status": "UNCALIBRATED"}
    assert displacement((0, 0), (3, 4), 0.2)["distance_mm"] == pytest.approx(1.0)
