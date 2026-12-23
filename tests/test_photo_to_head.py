"""T-080: the parts of scripts/face/photo_to_head.py that need no face model.

The script runs in its own environment (Google's GNM), but imports that only when it loads the
model, so its own logic is tested here: which video frames it keeps, how it averages the two
readings of a photo, and that the 3D page is one self-contained file.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_face_tools import gnm_paper_head

SCRIPT = Path(__file__).parents[1] / "scripts/face/photo_to_head.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("photo_to_head", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("turns", "kept"),
    [
        ([-60.0, -5.0, 3.0, 40.0, 84.0, 97.0], {"front": 2, "side": 4}),  # 84 is 6 off, 97 is 7
        ([12.0, -88.0, -120.0], {"front": 0, "side": 1}),  # the right side counts too
        ([25.0, 45.0, 60.0], {}),  # nothing near enough to a tested view
        ([None, 90.0, float("nan")], {"side": 1}),  # frames without a face
        ([], {}),
    ],
)
def test_a_video_keeps_its_best_front_and_side_frame(script, turns, kept):
    assert script.pick_views(turns) == kept


def test_two_readings_of_a_photo_are_averaged(script):
    a = {"vertices_mm": np.zeros((2, 3)), "vertices_px": np.zeros((2, 2)), "yaw_deg": 80.0}
    b = {"vertices_mm": np.full((2, 3), 4.0), "vertices_px": np.ones((2, 2)), "yaw_deg": 90.0}
    m = script.average([a, b])
    assert (m["vertices_mm"] == 2.0).all() and (m["vertices_px"] == 0.5).all()
    assert m["yaw_deg"] == pytest.approx(85.0)


def test_averaging_two_turns_around_the_back_does_not_say_front(script):
    r = {"vertices_mm": np.zeros((1, 3)), "vertices_px": np.zeros((1, 2))}
    m = script.average([{**r, "yaw_deg": 170.0}, {**r, "yaw_deg": -170.0}])
    assert abs(m["yaw_deg"]) == pytest.approx(180.0)


def test_the_3d_page_is_one_file_with_the_head_inside(script, tmp_path):
    v, pairs = gnm_paper_head()
    head = SimpleNamespace(
        triangles_group=lambda name: np.array([[0, 1, 2], [2, 1, 3]]),
        vertex_group_mask=lambda name: np.arange(len(v)) == 12276,
    )
    script.write_viewer(tmp_path / "h.html", SimpleNamespace(head=head, pairs=pairs), v, -92.0)
    page = (tmp_path / "h.html").read_text()
    assert not re.search(r"https?://|src=|@import", page)  # nothing is loaded from elsewhere
    data = json.loads(re.search(r"const D = (\{.*\});", page)[1])
    assert data["yaw"] == -90 and len(data["lines"]) == 2
    # bridge of the nose, base of the nose, chin of the paper head: (x, up, forward)
    assert data["lines"][0]["points"] == [[0, 100, 0], [0, 50, 10], [0, 0, 0]]
