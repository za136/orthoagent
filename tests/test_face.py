"""T-080: face-profile geometry (tools/face.py), checked against values worked out by hand.

The "paper head" is a mesh with one row of points down the middle of the face and four pairs of
points on the upper face. x = the person's left, y = up, z = forward, in mm. Seen from the side:

        N' (0, 100)  bridge of the nose          forward ->
           \\
            Pn (20, 60)  nose tip                every number below follows from these
           /                                     coordinates with a ruler and a protractor
        Sn (10, 50)  base of the nose
        Ls (14, 40)  upper lip
        Li (8, 25)   lower lip
        Pog' (0, 0)  chin
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from orthoagent.tools.face import (
    GNM_HEAD,
    GNM_LANDMARKS,
    Topology,
    measure_profile,
    photo_profile,
    profile,
    view_yaw,
)

# (forward, up) of the midline, top to bottom
CHAIN = {
    "glabella": (2, 115),
    "nasion": (0, 100),
    "bridge": (9, 80),
    "nose_tip": (20, 60),
    "nose_base": (10, 50),
    "above_lip": (11, 45),
    "upper_lip": (14, 40),
    "upper_inner": (10, 34),
    "lower_inner": (6, 31),
    "lower_lip": (8, 25),
    "fold": (-3, 14),
    "chin": (0, 0),
    "chin_low": (-4, -8),
    "menton": (-10, -12),
    "under_chin": (-30, -14),
    "throat": (-45, -16),
    "neck": (-46, -60),
}
NAMES = list(CHAIN)
IDS = {name: i for i, name in enumerate(NAMES)}
PAIRS = [(17, 18), (19, 20), (21, 22), (23, 24)]  # (left, right) points of the upper face
TOPO = Topology(
    name="paper head",
    n_vertices=25,
    upper=tuple(IDS[n] for n in NAMES[:8]),
    lower=tuple(IDS[n] for n in NAMES[8:]),
    glabella=IDS["glabella"],
    nasion=IDS["nasion"],
    nose_tip=IDS["nose_tip"],
    nose_base=IDS["nose_base"],
    upper_lip=(IDS["above_lip"], IDS["upper_inner"]),
    lower_lip=(IDS["lower_inner"], IDS["fold"]),
    chin=(IDS["fold"], IDS["menton"]),
    throat=(IDS["menton"], IDS["neck"]),
    neck=IDS["neck"],
)


def _head(**moved) -> np.ndarray:
    """The paper head; `moved` replaces midline points by (forward, up) or (forward, up, left)."""
    v = np.zeros((25, 3))
    for name, xy in {**CHAIN, **moved}.items():
        f, u, *side = xy
        v[IDS[name]] = [side[0] if side else 0.0, u, f]
    for k, (left, right) in enumerate(PAIRS):
        x, y, z = 30 + 5 * k, 70 + 12 * k, -10 - 5 * k
        v[left], v[right] = [x, y, z], [-x, y, z]
    return v


def _measure(v: np.ndarray) -> dict:
    p = profile(v, TOPO, np.array(PAIRS))
    assert p["status"] == "OK", p
    return measure_profile(p)


def test_the_chin_angle_is_the_bend_at_the_base_of_the_nose():
    """N' -> Sn leans 10 forward in 50 down, Sn -> Pog' 10 back in 50 down: the bend is
    2 x atan(10/50) = 22.62 deg. Positive = convex: the chin sits behind the line."""
    m = _measure(_head())
    assert m["convexity_deg"] == pytest.approx(2 * math.degrees(math.atan(10 / 50)), abs=1e-9)
    # from the glabella (2, 115): the upper part leans 8 forward in 65 down
    glabella = math.degrees(math.atan(8 / 65) + math.atan(10 / 50))
    assert m["convexity_glabella_deg"] == pytest.approx(glabella, abs=1e-9)


def test_a_chin_in_front_of_the_line_gives_a_negative_angle():
    """The straight line N' -> Sn goes on to (20, 0): a chin at (30, 0) is in front of it."""
    m = _measure(_head(chin=(30, 0), fold=(22, 14), chin_low=(28, -8), menton=(20, -12)))
    expected = math.degrees(math.atan(10 / 50) - math.atan(20 / 50))
    assert m["convexity_deg"] == pytest.approx(expected, abs=1e-9) and expected < 0


def test_lips_are_measured_against_the_line_from_nose_tip_to_chin():
    """The line through (20, 60) and (0, 0) is forward = up / 3. At the upper lip (up 40) it is
    at 13.333: the lip (14) is 0.667 in front, times cos(atan(1/3)) square to the line. At the
    lower lip (up 25) it is at 8.333: the lip (8) is 0.333 behind."""
    m = _measure(_head())
    square = math.cos(math.atan(1 / 3))
    assert m["upper_lip_to_e_line_mm"] == pytest.approx((14 - 40 / 3) * square, abs=1e-9)
    assert m["lower_lip_to_e_line_mm"] == pytest.approx((8 - 25 / 3) * square, abs=1e-9)
    assert m["face_height_mm"] == pytest.approx(100.0, abs=1e-9)


def test_the_other_profile_numbers_by_hand():
    m = _measure(_head())
    # nose tip - nose base - upper lip: 45 deg above and atan(10/4) below the horizontal
    assert m["nasolabial_deg"] == pytest.approx(45 + math.degrees(math.atan(10 / 4)), abs=1e-9)
    # chin - throat - neck: the chin lies 4 up in 35, the neck 1 back in 44 down
    neck = 90 + math.degrees(math.atan(4 / 35) + math.atan(1 / 44))
    assert m["neck_deg"] == pytest.approx(neck, abs=1e-9)
    # N' -> Sn runs on at forward = (100 - up) / 5: the upper lip is 2 in front of it, the
    # lower lip 7 behind: a step of -9 square to that line, per 100 mm of face height
    step = -9 * math.cos(math.atan(1 / 5)) / 100
    assert m["lip_step_ratio"] == pytest.approx(step, abs=1e-9)


def test_no_fold_between_chin_and_neck_means_no_neck_angle():
    """The chin runs straight into the neck: the deepest point is the chin's own lowest point,
    so there is no angle to measure. None, never 0 deg (6 of 256 real scans and heads)."""
    straight = {"under_chin": (-16, -30), "throat": (-24, -54), "neck": (-30, -72)}
    m = _measure(_head(**straight))
    assert m["neck_deg"] is None
    assert m["convexity_deg"] == pytest.approx(_measure(_head())["convexity_deg"])


@pytest.mark.parametrize("noise_mm", [-1e-5, 0.0, 1e-5])
def test_rounding_noise_is_not_a_fold(noise_mm):
    """T-082: on a straight line from chin to neck the last float digit decided, so GitHub's
    machine reported a neck angle for a head that has none on the laptop."""
    line = {"under_chin": (-16, -30), "throat": (-24 + noise_mm, -54), "neck": (-30, -72)}
    assert _measure(_head(**line))["neck_deg"] is None


def test_a_shallow_fold_is_still_measured():
    """Flatter than the flattest neck of the 256 people (179.3 deg), and still a number."""
    m = _measure(_head(under_chin=(-16, -30), throat=(-24.05, -54), neck=(-30, -72)))
    assert 179 < m["neck_deg"] < 180


def test_a_chin_off_to_one_side_is_measured_from_the_upper_face():
    """Only the chin moves (5 mm to the person's left). The midplane comes from the upper face,
    so a crooked jaw cannot bend it and hide itself."""
    m = _measure(_head(chin=(0, 0, 5.0)))
    assert m["chin_offset_mm"] == pytest.approx(5.0, abs=1e-9)
    assert _measure(_head())["chin_offset_mm"] == pytest.approx(0.0, abs=1e-9)


def test_turning_and_moving_the_head_changes_nothing():
    rng = np.random.default_rng(3)
    v = _head(chin=(0, 0, 5.0))
    still = _measure(v)
    for _ in range(5):
        q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
        q *= np.sign(np.linalg.det(q))  # a rotation, not a mirror
        turned = _measure(v @ q.T + rng.normal(size=3) * 200)
        assert turned == {k: pytest.approx(x, abs=1e-7) for k, x in still.items()}


def _seen_from(yaw_deg: float, pitch_deg: float = 0.0) -> np.ndarray:
    """The paper head 1 m in front of a camera (x right, y down, z away from the camera). At 0
    it looks into the camera; at +90 the camera sees its left side."""
    a, b = math.radians(yaw_deg), math.radians(pitch_deg)
    turn = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])
    nod = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    to_camera = np.diag([1.0, -1.0, -1.0])  # person's left = image right, up = -y, forward = -z
    return _head() @ (to_camera @ nod @ turn).T + np.array([0.0, 0.0, 1000.0])


@pytest.mark.parametrize("yaw", [0.0, 30.0, 90.0, -90.0, 135.0])
def test_the_turn_of_the_head_is_read_from_where_the_camera_is(yaw):
    """The camera is 1 m away, so the direction to it changes by a few degrees with the exact
    point one looks from: the base of the nose sits up to 3 deg off the head's own turn."""
    assert view_yaw(_seen_from(yaw), TOPO, np.array(PAIRS)) == pytest.approx(yaw, abs=3.0)
    assert view_yaw(_seen_from(yaw, 15.0), TOPO, np.array(PAIRS)) == pytest.approx(yaw, abs=4.0)


def test_the_mouth_gap_ignores_a_jaw_that_sits_to_one_side():
    """Inner lip edges at (10, 34) and (6, 31): 5 mm apart, also with the lower jaw 6 mm off."""
    v = _head()
    assert profile(v, TOPO, np.array(PAIRS))["mouth_gap_mm"] == pytest.approx(5.0)
    v[list(TOPO.lower), 0] += 6.0
    p = profile(v, TOPO, np.array(PAIRS))
    assert p["mouth_gap_mm"] == pytest.approx(5.0) and p["chin_offset_mm"] == pytest.approx(6.0)


def _on_photo(faces: int = 1, roll: float = 0.0, px_per_mm: float = 3.0, **moved):
    """(vertex ids, pixels): the paper head's outline as marked on a side photo. faces = +1: the
    person looks to the right edge. roll: the camera or head is tilted. Pixel rows run down."""
    at = np.array(list({**CHAIN, **moved}.values()), float)
    c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    forward, up = at[:, 0] * c - at[:, 1] * s, at[:, 0] * s + at[:, 1] * c
    return np.arange(17), np.column_stack([400 + faces * px_per_mm * forward, 500 - px_per_mm * up])


@pytest.mark.parametrize("faces", [1, -1])
@pytest.mark.parametrize(("roll", "px_per_mm"), [(0.0, 3.0), (25.0, 0.7), (-40.0, 12.0)])
def test_points_marked_on_a_side_photo_give_the_same_numbers(faces, roll, px_per_mm):
    """The same ruler-and-protractor values as above, whichever way the person looks, however the
    photo is tilted, at any resolution. The 3D head only says how many mm the face is high."""
    ids, px = _on_photo(faces, roll, px_per_mm)
    p = photo_profile(ids, px, TOPO, face_height_mm=100.0)
    assert p["status"] == "OK", p
    m = measure_profile(p)
    assert m["convexity_deg"] == pytest.approx(2 * math.degrees(math.atan(10 / 50)))
    square = math.cos(math.atan(1 / 3))
    assert m["upper_lip_to_e_line_mm"] == pytest.approx((14 - 40 / 3) * square)
    assert m["lower_lip_to_e_line_mm"] == pytest.approx((8 - 25 / 3) * square)
    assert m["nasolabial_deg"] == pytest.approx(45 + math.degrees(math.atan(10 / 4)))
    neck = 90 + math.degrees(math.atan(4 / 35) + math.atan(1 / 44))
    assert m["neck_deg"] == pytest.approx(neck)
    assert m["face_height_mm"] == pytest.approx(100.0)
    assert p["vertices"]["chin"] == IDS["chin"]


def test_the_scale_of_a_photo_comes_from_the_face_height():
    ids, px = _on_photo()
    small, large = (measure_profile(photo_profile(ids, px, TOPO, h)) for h in (90.0, 120.0))
    assert small["convexity_deg"] == pytest.approx(large["convexity_deg"])
    ratio = large["upper_lip_to_e_line_mm"] / small["upper_lip_to_e_line_mm"]
    assert ratio == pytest.approx(120 / 90)


def test_a_photo_of_one_side_says_nothing_about_left_and_right():
    ids, px = _on_photo()
    assert photo_profile(ids, px, TOPO, 100.0)["chin_offset_mm"] is None


@pytest.mark.parametrize(
    ("spoil", "why"),
    [
        (lambda ids, px: (ids[:-1], px[:-1]), "point"),  # the neck point is missing
        (lambda ids, px: (ids, px * np.nan), "finite"),
        (lambda ids, px: (ids, px * 0 + 5.0), "coincide"),
    ],
)
def test_photo_points_that_are_no_profile_give_no_numbers(spoil, why):
    p = photo_profile(*spoil(*_on_photo()), TOPO, 100.0)
    assert p["status"] == "INVALID_HEAD" and why in p["reason"] and p["points"] is None


def test_googles_photo_points_lie_on_the_midline_of_its_head():
    """GNM_LANDMARKS is GNM_HEAD reduced to the points the landmark model marks, in order."""
    for name in ("upper", "lower"):
        whole, some = getattr(GNM_HEAD, name), getattr(GNM_LANDMARKS, name)
        at = [whole.index(i) for i in some]
        assert at == sorted(at) and len(some) >= 10
    assert GNM_LANDMARKS.nose_tip == GNM_HEAD.nose_tip
    assert GNM_LANDMARKS.nose_base == GNM_HEAD.nose_base


def test_the_profile_names_the_vertices_it_used():
    """The overlay looks up the same vertices in the photo, so it draws what was measured."""
    p = profile(_head(), TOPO, np.array(PAIRS))
    want = {k: IDS[k] for k in ("nasion", "nose_tip", "nose_base", "upper_lip", "lower_lip")}
    assert p["vertices"] == {**want, "chin": IDS["chin"], "glabella": IDS["glabella"]}


@pytest.mark.parametrize(
    ("bad", "why"),
    [
        (lambda v: v[:-1], "vertices"),
        (lambda v: np.where(np.arange(25)[:, None] == 3, np.nan, v), "finite"),
        (lambda v: np.zeros_like(v), "midplane"),
        (lambda v: v * 1000.0, "millimetres"),  # metres taken for mm, or the other way round
        (lambda v: v / 1000.0, "millimetres"),
    ],
)
def test_a_head_that_cannot_be_measured_gets_a_status_not_a_number(bad, why):
    p = profile(bad(_head()), TOPO, np.array(PAIRS))
    assert p["status"] == "INVALID_HEAD" and why in p["reason"]
    assert p["points"] is None and p["vertices"] is None and p["chin_offset_mm"] is None


def test_the_table_for_googles_head_is_consistent():
    """Every named vertex is on the midline, each window runs downwards, no vertex twice."""
    t = GNM_HEAD
    assert t.n_vertices == 17821 and max(t.upper + t.lower) < t.n_vertices
    assert len(set(t.upper + t.lower)) == len(t.upper) + len(t.lower)
    assert {t.glabella, t.nasion, t.nose_tip, t.nose_base, *t.upper_lip} <= set(t.upper)
    assert {t.neck, *t.lower_lip, *t.chin, *t.throat} <= set(t.lower)
    for chain, (a, b) in ((t.upper, t.upper_lip), (t.lower, t.lower_lip), (t.lower, t.chin)):
        assert chain.index(a) < chain.index(b)
