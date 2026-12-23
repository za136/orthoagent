"""T-080: the face tools (tools/face_tools.py): what they report, and what they refuse.

    head files ─► FaceCaseStore ─► measure_face_profile ─► numbers + percentile + jaw pattern,
                                   or a status that says why not

The heads are the paper head of test_face.py, laid over the vertices of Google's head, so every
expected number is known by hand. The points marked on the photo are the same outline, unless a
test moves them. The reference table is made up: percentile p has the chin angle
0.3 p degrees, so 0 to 30, and a lip distance of p mm.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from orthoagent.data.head_file import save_head
from orthoagent.tools.face import GNM_HEAD, GNM_LANDMARKS, measure_profile, profile
from orthoagent.tools.face_tools import FaceCaseStore, build_face_registry, load_reference
from tests.test_face import CHAIN

SOURCE = "test model"
CONVEXITY = 2 * math.degrees(math.atan(10 / 50))  # 22.62, test_face.py works it out
UPPER_LIP = (14 - 40 / 3) * math.cos(math.atan(1 / 3))  # 0.63 mm in front of nose tip - chin
LADDER = [float(v) for v in range(0, 101, 5)]  # percentiles 0, 5, ... 100


def _reference(**over) -> dict:
    def m(explained: float, error: float, scale: float = 1.0) -> dict:
        ladder = [scale * v for v in LADDER]
        return {"explained": explained, "error": error, "percentiles": ladder}

    side = {"convexity_deg": m(0.54, 3.41, 0.3), "upper_lip_to_e_line_mm": m(0.8, 1.46)}
    side |= {"neck_deg": m(0.42, 9.7), "chin_offset_mm": m(-0.01, 2.2)}
    front = {"convexity_deg": m(0.29, 5.5, 0.3), "upper_lip_to_e_line_mm": m(0.63, 2.0)}
    views = {
        "side": {"yaw_deg": [70, 110], "read_from": "photo", "measurements": side},
        "front": {"yaw_deg": [0, 20], "read_from": "head", "measurements": front},
    }
    return {
        "source": SOURCE,
        "min_explained": 0.5,
        "max_mouth_gap_mm": 5.5,
        "max_chin_sigma_ratio": 0.012,
        "views": views,
        **over,
    }


# Which vertices play the paper head's named points (test_face.py CHAIN, same order).
ON_HEAD = (12337, 12318, 12324, 12296, 12298, 12273, 12276, 12282, 12280, 12271, 12262, 12260)
ON_HEAD += (12258, 12256, 12340, 12341, 12366)
ON_PHOTO = (12330, 12319, 12323, 12296, 12298, 12274, 12276, 12282, 12280, 12270, 12268, 12261)
ON_PHOTO += (12258, 12346, 12340, 12341, 12368)


def _outline(topo, played_by, moved: dict) -> dict[int, np.ndarray]:
    """Vertex id -> (forward, up). Vertices between two named points lie on the line between."""
    at = np.array(list({**CHAIN, **moved}.values()), float)
    out = {}
    for chain, part in ((topo.upper, slice(0, 8)), (topo.lower, slice(8, 17))):
        xs = [chain.index(i) for i in played_by[part]]
        f, u = (np.interp(range(len(chain)), xs, at[part, j]) for j in (0, 1))
        out |= {i: np.array(xy) for i, *xy in zip(chain, f, u, strict=True)}
    return out


def gnm_paper_head(**moved) -> tuple[np.ndarray, np.ndarray]:
    """(vertices, pairs): the paper head's outline on the midline of Google's head."""
    v = np.zeros((GNM_HEAD.n_vertices, 3))
    for i, (forward, up) in _outline(GNM_HEAD, ON_HEAD, moved).items():
        v[i] = [0.0, up, forward]
    pairs = np.array([[0, 1], [2, 3], [4, 5]])
    for k, (left, right) in enumerate(pairs):
        v[left], v[right] = [30 + 5 * k, 70 + 12 * k, -10], [-30 - 5 * k, 70 + 12 * k, -10]
    return v, pairs


def write_head(
    path: Path,
    yaw: float = 88.0,
    source: str = SOURCE,
    marked: dict | None = None,
    jaw_left_mm: float = 0.0,
    photo_sha256: str = "cd" * 32,
    chin_at: tuple[int, int] = (300, 400),
    chin_sigma_px: float = 1.0,
    **moved,
) -> Path:
    """`moved` changes the person; `marked` only what is marked on the photo (600 x 800)."""
    v, pairs = gnm_paper_head(**moved)
    v[list(GNM_HEAD.lower), 0] += jaw_left_mm
    marks = _outline(GNM_LANDMARKS, ON_PHOTO, {**moved, **(marked or {})})

    def on_photo(forward_up: np.ndarray) -> np.ndarray:  # a side view, 2 px per mm
        return chin_at - 2 * forward_up

    save_head(
        path,
        vertices_mm=v,
        vertices_px=on_photo(v[:, [2, 1]]),
        pairs=pairs,
        landmark_ids=list(marks),
        landmarks_px=on_photo(np.array([*marks.values()])),
        landmark_sigmas_px=[chin_sigma_px if i == ON_PHOTO[11] else 1.0 for i in marks],
        yaw_deg=yaw,
        source=source,
        photo_sha256=photo_sha256,
        photo_wh=(600, 800),
    )
    return path


def _measure(paths, reference=None) -> dict:
    store = FaceCaseStore()
    case_id, _ = store.add(*paths)
    reg = build_face_registry(store, reference or _reference())
    r = reg.call("measure_face_profile", {"case_id": case_id})
    assert r.ok, r.error
    json.dumps(r.output)
    return r.output


def test_the_paper_head_on_googles_mesh_measures_what_the_paper_says():
    v, pairs = gnm_paper_head()
    m = measure_profile(profile(v, GNM_HEAD, pairs))
    assert m["convexity_deg"] == pytest.approx(CONVEXITY)
    assert m["upper_lip_to_e_line_mm"] == pytest.approx(UPPER_LIP)


def test_a_side_photo_gives_the_chin_angle_with_its_error_and_percentile(tmp_path):
    out = _measure([write_head(tmp_path / "s.npz")])
    assert out["status"] == "OK" and out["views"] == ["side"]
    assert out["convexity_deg"] == 22.6 and out["convexity_error_deg"] == 3.4
    assert out["convexity_percentile"] == 75  # 22.62 / 0.3 = 75.4
    assert out["upper_lip_to_e_line_mm"] == 0.6 and out["upper_lip_to_e_line_error_mm"] == 1.5
    assert out["jaw_pattern"] == "WITHIN_USUAL_RANGE"


def test_a_side_view_is_measured_on_the_photo_not_on_the_guessed_head(tmp_path):
    """The marked chin sits 10 mm further back than the head's: Sn -> Pog' now leans 20 back in
    50 down. A front view is still measured on the head: a photo from the front shows no depth."""
    back = {k: (CHAIN[k][0] - 10, CHAIN[k][1]) for k in CHIN_POINTS}
    side = _measure([write_head(tmp_path / "s.npz", marked=back)])
    expected = math.degrees(math.atan(10 / 50) + math.atan(20 / 50))
    assert side["convexity_deg"] == round(expected, 1) == 33.1
    front = _measure([write_head(tmp_path / "f.npz", yaw=2.0, marked=back)])
    assert front["upper_lip_to_e_line_mm"] == 0.6


def test_a_chin_that_runs_into_the_neck_has_no_neck_angle(tmp_path):
    """5 of the 218 usable side photos: there is no fold to measure, and the rest still counts."""
    ref = _reference()
    ref["views"]["side"]["measurements"]["neck_deg"]["explained"] = 0.52
    out = _measure([write_head(tmp_path / "a.npz")], ref)
    assert out["neck_deg"] == 97.8  # 90 + atan(4/35) + atan(1/44), test_face.py works it out
    assert out["neck_percentile"] == 98 and out["neck_error_deg"] == 9.7
    straight = {"under_chin": (-16, -30), "throat": (-24, -54), "neck": (-30, -72)}
    out = _measure([write_head(tmp_path / "s.npz", **straight)], ref)
    assert out["status"] == "OK" and out["convexity_deg"] == 22.6
    assert not [k for k in out if k.startswith("neck")]
    assert out["not_measured"]["neck_deg"] == "NOT_FOUND"


def test_the_millimetres_come_from_the_height_of_the_3d_head(tmp_path):
    """The same outline on the photo, but the person's face is 120 mm high instead of 100: every
    distance grows by a fifth (1.2 x 0.632 = 0.76 mm) and no angle changes."""
    tall = {k: (1.2 * forward, 1.2 * up) for k, (forward, up) in CHAIN.items()}
    tall["lower_inner"] = tall["upper_inner"]  # keep the mouth closed
    out = _measure([write_head(tmp_path / "s.npz", marked=CHAIN, **tall)])
    assert out["upper_lip_to_e_line_mm"] == 0.8 and out["convexity_deg"] == 22.6


def test_an_open_mouth_is_read_from_the_3d_head(tmp_path):
    """Its limit was set on the lip gaps of the 256 heads, not on those of the marked points."""
    apart = {"lower_inner": (6, 24), "lower_lip": (8, 20)}
    together = {k: CHAIN[k] for k in apart}
    assert _measure([write_head(tmp_path / "a.npz", marked=apart)])["status"] == "OK"
    opened = write_head(tmp_path / "b.npz", marked=together, **apart)
    assert _measure([opened])["status"] == "MOUTH_OPEN"


def test_photo_points_that_are_no_profile_are_refused(tmp_path):
    flat = {k: (0.0, 0.0) for k in CHAIN}
    out = _measure([write_head(tmp_path / "s.npz", marked=flat)])
    assert out["status"] == "INVALID_HEAD" and "convexity_deg" not in out


@pytest.mark.parametrize(
    ("chin_at", "lost"),
    [
        ((39, 400), "nose tip"),  # the nose tip is 40 px in front of the chin: column -1
        ((600, 400), "chin"),  # the last column is 599
        ((300, 800), "chin"),  # the last row of the photo is 799
        ((300, 199), "nose bridge"),  # 200 px above the chin
    ],
)
@pytest.mark.parametrize("yaw", [88.0, 3.0])
def test_a_photo_that_cuts_off_the_profile_is_refused(tmp_path, chin_at, lost, yaw):
    """The models still guess where the missing part would be. 30 of the 256 test photos were cut
    off, and there the error doubled (T-080)."""
    out = _measure([write_head(tmp_path / "s.npz", yaw=yaw, chin_at=chin_at)])
    assert out["status"] == "FACE_CUT_OFF" and lost in out["reason"]
    assert "convexity_deg" not in out and out["jaw_pattern"] == "UNKNOWN"


def test_a_profile_that_just_fits_into_the_photo_is_measured(tmp_path):
    assert _measure([write_head(tmp_path / "s.npz", chin_at=(40, 799))])["status"] == "OK"


@pytest.mark.parametrize(("sigma", "status"), [(2.3, "OK"), (2.5, "CHIN_HIDDEN")])
def test_a_chin_the_model_cannot_place_is_refused(tmp_path, sigma, status):
    """A beard. The limit is 1.2% of the face height, which is 200 px here: 2.4 px."""
    out = _measure([write_head(tmp_path / "s.npz", chin_sigma_px=sigma)])
    assert out["status"] == status
    if status != "OK":
        assert "beard" in out["reason"] and "convexity_deg" not in out


def test_what_the_photo_cannot_show_is_named_not_guessed(tmp_path):
    """The neck angle and the chin offset exist in the 3D head, but the model does not know them
    (it explains less than half of the differences between people). The bite is never visible."""
    out = _measure([write_head(tmp_path / "s.npz")])
    assert out["not_measured"] == {
        "chin_offset_mm": "NOT_RELIABLE_FROM_PHOTO",
        "neck_deg": "NOT_RELIABLE_FROM_PHOTO",
        "bite": "NOT_VISIBLE",
    }
    assert "neck_deg" not in out and "chin_offset_mm" not in out


def test_a_front_photo_alone_gives_no_chin_angle(tmp_path):
    out = _measure([write_head(tmp_path / "f.npz", yaw=-3.0)])
    assert out["status"] == "OK" and out["views"] == ["front"]
    assert "convexity_deg" not in out and out["jaw_pattern"] == "UNKNOWN"
    assert out["not_measured"]["convexity_deg"] == "NEEDS_SIDE_PHOTO"
    assert out["upper_lip_to_e_line_mm"] == 0.6 and out["upper_lip_to_e_line_error_mm"] == 2.0


def test_with_both_photos_each_number_comes_from_the_view_that_measures_it_best(tmp_path):
    front = write_head(tmp_path / "f.npz", yaw=2.0, upper_lip=(16, 40))
    out = _measure([front, write_head(tmp_path / "s.npz", yaw=-92.0)])
    assert out["views"] == ["front", "side"]
    assert out["convexity_deg"] == 22.6 and out["upper_lip_to_e_line_mm"] == 0.6  # not the front's
    assert out["upper_lip_to_e_line_error_mm"] == 1.5


@pytest.mark.parametrize(
    ("chin_forward", "pattern"),
    [(10, "WITHIN_USUAL_RANGE"), (18, "CHIN_FORWARD"), (-10, "CHIN_BACK")],
)
def test_the_jaw_pattern_is_the_outer_tenth_of_the_reference_group(tmp_path, chin_forward, pattern):
    """Chin moved forward by 10, 18 or -10 mm: angles 11.3, 2.2 and 33.1 deg. The outer tenths of
    the made-up group start at 3 deg (chin forward) and 27 deg (chin back)."""
    moved = {k: (x + chin_forward, y) for k, (x, y) in CHAIN.items() if k in CHIN_POINTS}
    v, pairs = gnm_paper_head(**moved)
    angle = measure_profile(profile(v, GNM_HEAD, pairs))["convexity_deg"]
    out = _measure([write_head(tmp_path / "s.npz", **moved)])
    assert out["convexity_deg"] == round(angle, 1) and out["jaw_pattern"] == pattern
    assert 1 <= out["convexity_percentile"] <= 99  # "percentile 0" would claim too much


CHIN_POINTS = ("fold", "chin", "chin_low", "menton", "under_chin", "throat", "neck")


@pytest.mark.parametrize(
    ("over", "status"),
    [
        ({"yaw": 45.0}, "UNSUPPORTED_VIEW"),
        ({"yaw": 150.0}, "UNSUPPORTED_VIEW"),
        ({"source": "another model"}, "UNKNOWN_MODEL"),
        ({"lower_inner": (6, 24), "lower_lip": (8, 20)}, "MOUTH_OPEN"),
        ({"glabella": (np.nan, 115)}, "INVALID_HEAD"),
    ],
)
def test_a_head_we_cannot_judge_gets_a_status_and_no_numbers(tmp_path, over, status):
    out = _measure([write_head(tmp_path / "s.npz", **over)])
    assert out["status"] == status and out["reason"]
    assert not [k for k in out if k.endswith(("_deg", "_mm", "_percentile"))]


def test_two_photos_from_the_same_side_are_refused(tmp_path):
    out = _measure([write_head(tmp_path / "a.npz"), write_head(tmp_path / "b.npz", yaw=80.0)])
    assert out["status"] == "DUPLICATE_VIEW"


def test_the_lines_behind_the_numbers_are_in_the_photos_pixels(tmp_path):
    out = _measure([write_head(tmp_path / "s.npz")])
    g = out["geometry"]["side"]
    # nasion (0, 100), base of the nose (10, 50), chin (0, 0) at 2 px per mm
    assert g["profile_px"] == [[300.0, 200.0], [280.0, 300.0], [300.0, 400.0]]
    assert g["e_line_px"] == [[260.0, 280.0], [300.0, 400.0]]
    assert out["photos"]["side"] == {"sha256": "cd" * 32, "size_wh": [600, 800]}


def test_the_case_id_follows_the_files_not_their_names_or_order(tmp_path):
    a, b = write_head(tmp_path / "a.npz"), write_head(tmp_path / "b.npz", yaw=0.0)
    (tmp_path / "c.npz").write_bytes(a.read_bytes())
    ids = {FaceCaseStore().add(*p)[0] for p in ((a, b), (b, a), (tmp_path / "c.npz", b))}
    assert len(ids) == 1 and next(iter(ids)).startswith("face-")
    assert FaceCaseStore().add(a)[0] not in ids


def test_a_bad_file_gives_no_case(tmp_path):
    (tmp_path / "x.npz").write_text("nope")
    case_id, problem = FaceCaseStore().add(tmp_path / "x.npz")
    assert case_id is None and "x.npz" in problem


def test_the_shipped_reference_table_allows_what_the_test_on_256_people_supports():
    """configs/calibration/face-gnm3-gmr-vitl.json, written by scripts/face/eval_ava.py."""
    root = Path(__file__).parents[1]
    ref = load_reference(root / "configs/calibration/face-gnm3-gmr-vitl.json")
    script = (root / "scripts/face/photo_to_head.py").read_text()
    assert f'SOURCE = "{ref["source"]}"' in script  # the table belongs to what the script makes
    assert ref["min_explained"] == 0.5  # fixed before the last 160 people were measured
    allowed = {
        view: {k for k, m in v["measurements"].items() if m["explained"] >= ref["min_explained"]}
        for view, v in ref["views"].items()
    }
    lips = {"upper_lip_to_e_line_mm", "lower_lip_to_e_line_mm"}
    side = {"convexity_deg", "lip_step_ratio", "nasolabial_deg", "neck_deg"}
    assert allowed == {"side": lips | side, "front": lips | {"chin_offset_mm"}}
    assert {k: v["read_from"] for k, v in ref["views"].items()} == {
        "side": "photo",
        "front": "head",
    }
    for v in ref["views"].values():
        assert v["yaw_deg"][0] < v["yaw_deg"][1]
        for m in v["measurements"].values():
            assert len(m["percentiles"]) == 21 and m["percentiles"] == sorted(m["percentiles"])
            assert m["error"] > 0


def test_an_unknown_case_is_an_error_the_agent_can_read(tmp_path):
    r = build_face_registry(FaceCaseStore(), _reference()).call(
        "measure_face_profile", {"case_id": "face-000000000000"}
    )
    assert not r.ok and "unknown case" in r.error
