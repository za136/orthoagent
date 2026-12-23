"""T-080: the face tools (tools/face_tools.py): what they report, and what they refuse.

    head files ─► FaceCaseStore ─► measure_face_profile ─► numbers + percentile + jaw pattern,
                                   or a status that says why not

The heads are the paper head of test_face.py, laid over the vertices of Google's head, so every
expected number is known by hand. The reference table is made up: percentile p has the chin angle
0.3 p degrees, so 0 to 30, and a lip distance of p mm.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from orthoagent.data.head_file import save_head
from orthoagent.tools.face import GNM_HEAD, measure_profile, profile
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
        "side": {"yaw_deg": [70, 110], "measurements": side},
        "front": {"yaw_deg": [0, 20], "measurements": front},
    }
    return {
        "source": SOURCE,
        "min_explained": 0.5,
        "max_mouth_gap_mm": 5.5,
        "views": views,
        **over,
    }


def gnm_paper_head(**moved) -> tuple[np.ndarray, np.ndarray]:
    """(vertices, pairs): the paper head's outline on the midline of Google's head. The vertices
    between two named points lie on the straight line between them."""
    at = {k: np.array(xy, float) for k, xy in {**CHAIN, **moved}.items()}
    t = GNM_HEAD
    corners = [
        (t.upper, [(t.glabella, "glabella"), (t.nasion, "nasion"), (12324, "bridge")]),
        (t.upper, [(t.nose_tip, "nose_tip"), (t.nose_base, "nose_base")]),
        (t.upper, [(t.upper_lip[0], "above_lip"), (12276, "upper_lip")]),
        (t.upper, [(t.upper[-1], "upper_inner")]),
        (t.lower, [(t.lower[0], "lower_inner"), (12271, "lower_lip"), (t.chin[0], "fold")]),
        (t.lower, [(12260, "chin"), (12258, "chin_low"), (t.chin[1], "menton")]),
        (t.lower, [(12340, "under_chin"), (12341, "throat"), (t.neck, "neck")]),
    ]
    v = np.zeros((t.n_vertices, 3))
    for chain in (t.upper, t.lower):
        where = [(chain.index(i), at[n]) for c, named in corners if c is chain for i, n in named]
        xs = [k for k, _ in where]
        for j in (0, 1):  # forward -> z, up -> y
            v[list(chain), 2 - j] = np.interp(range(len(chain)), xs, [xy[j] for _, xy in where])
    pairs = np.array([[0, 1], [2, 3], [4, 5]])
    for k, (left, right) in enumerate(pairs):
        v[left], v[right] = [30 + 5 * k, 70 + 12 * k, -10], [-30 - 5 * k, 70 + 12 * k, -10]
    return v, pairs


def write_head(path: Path, yaw: float = 88.0, source: str = SOURCE, **moved) -> Path:
    v, pairs = gnm_paper_head(**moved)
    px = np.column_stack([300 - 2 * v[:, 2], 400 - 2 * v[:, 1]])  # a side view, 2 px per mm
    fields = dict(vertices_mm=v, vertices_px=px, pairs=pairs, yaw_deg=yaw, source=source)
    save_head(path, **fields, photo_sha256="cd" * 32, photo_wh=(600, 800))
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
    assert allowed["side"] == lips | {"convexity_deg", "lip_step_ratio"}
    assert allowed["front"] == lips | {"chin_offset_mm"}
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
