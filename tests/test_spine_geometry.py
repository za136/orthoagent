"""S-1 (spine module): Cobb angles from vertebra-corner landmarks, pure geometry (T-050).

Spines are built from a known tilt per vertebra, so every expected angle is exact.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from orthoagent.tools.spine import cobb_angles


def _rot(t_deg: float) -> np.ndarray:
    t = math.radians(t_deg)
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


def spine(upper: list[float], lower: list[float] | None = None, w=40.0, h=20.0, gap=8.0):
    """(N, 4, 2) corners [top-left, top-right, bottom-left, bottom-right], top vertebra first.

    `upper[i]` / `lower[i]` = the angle (deg) of vertebra i's superior / inferior endplate.
    """
    lower = upper if lower is None else lower
    out = []
    for i, (tu, tl) in enumerate(zip(upper, lower, strict=True)):
        c = np.array([200.0, 50.0 + i * (h + gap)])
        top = c + np.array([0.0, -h / 2])
        bot = c + np.array([0.0, h / 2])
        tl_, tr_ = top + _rot(tu) @ [-w / 2, 0], top + _rot(tu) @ [w / 2, 0]
        bl_, br_ = bot + _rot(tl) @ [-w / 2, 0], bot + _rot(tl) @ [w / 2, 0]
        out.append([tl_, tr_, bl_, br_])
    return np.array(out)


def test_straight_spine_has_no_curve():
    r = cobb_angles(spine([0.0] * 17))
    assert r["status"] == "OK"
    assert r["main_deg"] == pytest.approx(0.0, abs=1e-9)
    assert r["n_vertebrae"] == 17


def test_s_curve_main_proximal_and_distal_angles_are_exact():
    tilts = [0, 5, 10, 15, 10, 0, -10, -20, -10, 0]
    r = cobb_angles(spine(tilts))
    assert r["status"] == "OK"
    # main curve: most tilted pair = vertebra 3 (+15) and vertebra 7 (-20)
    assert r["main_deg"] == pytest.approx(35.0, abs=1e-6)
    assert r["main_end_vertebrae"] == [3, 7]
    # proximal: above vertebra 3, the largest tilt change against it is vertebra 0 (0 vs 15)
    assert r["proximal_deg"] == pytest.approx(15.0, abs=1e-6)
    assert r["proximal_end_vertebrae"] == [0, 3]
    # distal: below vertebra 7, the largest change against it is vertebra 9 (0 vs -20)
    assert r["distal_deg"] == pytest.approx(20.0, abs=1e-6)
    assert r["distal_end_vertebrae"] == [7, 9]


def test_cobb_uses_superior_endplate_above_and_inferior_endplate_below():
    # two wedged vertebrae: the angle is between v0's TOP endplate and v1's BOTTOM endplate
    r = cobb_angles(spine(upper=[4.0, 0.0], lower=[0.0, -7.0]))
    assert r["main_deg"] == pytest.approx(11.0, abs=1e-6)


def test_angles_survive_rotation_translation_and_uniform_scale():
    tilts = [0, 6, 12, 6, -3, -12, -4]
    base = cobb_angles(spine(tilts))
    pts = spine(tilts).reshape(-1, 2)
    moved = (pts @ _rot(17.0).T) * 2.5 + np.array([-30.0, 400.0])
    r = cobb_angles(moved.reshape(-1, 4, 2))
    for k in ("main_deg", "proximal_deg", "distal_deg"):
        assert r[k] == pytest.approx(base[k], abs=1e-6)


def test_a_non_uniform_resize_changes_the_angle():
    # why every spine image is letterboxed, never squashed (the T-026 lesson): a 2:1 squash
    # makes a 15 deg tilt about 28 deg
    pts = spine([0.0, 15.0])
    squashed = pts * np.array([0.5, 1.0])
    assert cobb_angles(squashed)["main_deg"] > 25.0


def test_no_curve_beyond_an_end_vertebra_is_none_not_zero():
    # main curve ends at the first and last vertebra: nothing above or below to measure
    r = cobb_angles(spine([10.0, 0.0, -10.0]))
    assert r["main_end_vertebrae"] == [0, 2]
    assert r["proximal_deg"] is None and r["proximal_end_vertebrae"] is None
    assert r["distal_deg"] is None and r["distal_end_vertebrae"] is None


@pytest.mark.parametrize(
    ("landmarks", "status"),
    [
        (spine([5.0]), "TOO_FEW_VERTEBRAE"),
        (spine([5.0, 0.0])[:0], "TOO_FEW_VERTEBRAE"),
        (
            np.where(np.arange(24).reshape(3, 4, 2) == 5, np.nan, spine([0, 1, 2])),
            "INVALID_LANDMARKS",
        ),
        (spine([0, 1, 2])[:, [1, 0, 3, 2]], "INVALID_LANDMARKS"),  # left and right swapped
        (spine([0, 1, 2])[::-1], "NOT_ORDERED"),  # bottom vertebra first
    ],
)
def test_never_guesses_on_bad_input(landmarks, status):
    r = cobb_angles(landmarks)
    assert r["status"] == status
    assert r["main_deg"] is None and r["proximal_deg"] is None and r["distal_deg"] is None


def test_degenerate_endplate_is_invalid():
    pts = spine([0.0, 3.0, 6.0])
    pts[1, 1] = pts[1, 0]  # top-right on top of top-left: no endplate direction
    assert cobb_angles(pts)["status"] == "INVALID_LANDMARKS"


def test_wrong_array_shape_is_a_programming_error():
    with pytest.raises(ValueError):
        cobb_angles(np.zeros((5, 3, 2)))
