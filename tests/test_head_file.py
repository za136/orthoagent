"""T-080: the head file that scripts/face/photo_to_head.py writes and `orthoagent face` reads."""

from __future__ import annotations

import numpy as np
import pytest

from orthoagent.data.head_file import OK, UNREADABLE, read_head, save_head


def _fields(**over) -> dict:
    v = np.arange(30, dtype=np.float32).reshape(10, 3)
    return {
        "vertices_mm": v,
        "vertices_px": v[:, :2] * 2,
        "pairs": np.array([[0, 1], [2, 3]]),
        "landmark_ids": np.array([7, 2]),
        "landmarks_px": np.array([[10.5, 20.0], [30.0, 40.25]]),
        "landmark_sigmas_px": np.array([1.5, 0.75]),
        "yaw_deg": 88.5,
        "source": "some model 1.0",
        "photo_sha256": "ab" * 32,
        "photo_wh": (640, 480),
        **over,
    }


def test_a_head_file_comes_back_as_it_was_written(tmp_path):
    save_head(tmp_path / "side.npz", **_fields())
    h = read_head(tmp_path / "side.npz")
    assert h.status == OK and h.detail is None
    assert np.array_equal(h.vertices_mm, _fields()["vertices_mm"])
    assert np.array_equal(h.vertices_px, _fields()["vertices_px"])
    assert h.pairs.tolist() == [[0, 1], [2, 3]]
    assert h.landmark_ids.tolist() == [7, 2]
    assert h.landmarks_px.tolist() == [[10.5, 20.0], [30.0, 40.25]]
    assert h.landmark_sigmas_px.tolist() == [1.5, 0.75]
    assert (h.yaw_deg, h.source, h.photo_wh) == (88.5, "some model 1.0", (640, 480))
    assert h.photo_sha256 == "ab" * 32


@pytest.mark.parametrize(
    ("over", "why"),
    [
        ({"vertices_mm": np.zeros((10, 2))}, "vertices_mm"),
        ({"vertices_px": np.zeros((9, 2))}, "vertices_px"),
        ({"pairs": np.array([[0, 10]])}, "pairs"),
        ({"pairs": np.zeros((0, 2), dtype=int)}, "pairs"),
        ({"landmarks_px": np.zeros((3, 2))}, "landmarks_px"),
        ({"landmark_sigmas_px": np.zeros(3)}, "landmark_sigmas_px"),
        ({"landmark_ids": np.array([2, 2])}, "landmark_ids"),  # one vertex, two places
        ({"yaw_deg": float("nan")}, "yaw_deg"),
    ],
)
def test_a_head_file_with_impossible_content_is_refused(tmp_path, over, why):
    save_head(tmp_path / "h.npz", **_fields(**over))
    h = read_head(tmp_path / "h.npz")
    assert h.status == UNREADABLE and why in h.detail and h.vertices_mm is None


def test_other_files_are_refused_with_a_reason(tmp_path):
    (tmp_path / "photo.jpg").write_bytes(b"\xff\xd8\xff\xe0 not a head")
    np.savez(tmp_path / "other.npz", something=np.zeros(3))
    np.savez(tmp_path / "code.npz", vertices_mm=np.array([{"a": 1}], dtype=object))
    for name in ("photo.jpg", "other.npz", "code.npz", "missing.npz"):
        h = read_head(tmp_path / name)
        assert h.status == UNREADABLE and h.detail, name
