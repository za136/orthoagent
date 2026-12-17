"""T-062: visual receipts. Every measured number gets its geometry, drawn on the user's own image
and labelled with the call id the report cites.

    tool outputs ─► receipts() ─► [{call_id, shape: box | line, points (file pixels), label, value}]
                                        └─► render_overlay(image) ─► RGB PNG (+ legend and caution)
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from orthoagent.tools.receipts import BOX, DISTAL, PROXIMAL, receipts, render_overlay
from tests.test_analyze import _analyze, _save, _xray

DET = {
    "case_id": "file-x",
    "fracture_present": True,
    "probability": 0.83,
    "box_xyxy": [40.0, 50.0, 120.0, 90.0],
    "source": "m",
}
NEG = {**DET, "fracture_present": False, "probability": 0.03, "box_xyxy": None}
NO_BOX = {**DET, "box_xyxy": None}  # a classifier alone says "fracture" but not where
ONE = {
    "case_id": "synth-test-0001",
    "status": "OK",
    "angulation_deg": 23.07,
    "proximal_axis": [[10.0, 10.0], [20.0, 60.0]],
    "distal_axis": [[22.0, 70.0], [60.0, 110.0]],
    "source": "oracle",
}
WRIST = {
    "case_id": "file-x",
    "status": "OK",
    "angulation_deg": 6.53,
    "bone": "radius",
    "bones": {
        "radius": {
            "status": "OK",
            "angulation_deg": 6.53,
            "proximal_axis": [[100.0, 20.0], [104.0, 80.0]],
            "distal_axis": [[104.0, 90.0], [115.0, 150.0]],
        },
        "ulna": {"status": "NO_FRAGMENTS"},
    },
    "source": "m",
}
UNAVAILABLE = {"case_id": "file-x", "status": "UNAVAILABLE", "reason": "...", "source": "none"}


def _calls(*outputs):
    return [
        {
            "call_id": f"r{i + 1}",
            "tool": "detect_fracture" if "fracture_present" in o else "measure_angulation",
            "output": o,
        }
        for i, o in enumerate(outputs)
    ]


def test_every_measured_number_gets_its_geometry_and_its_call_id():
    rs = receipts(_calls(DET, WRIST))
    assert [(r["call_id"], r["shape"], r.get("bone")) for r in rs] == [
        ("r1", "box", None),
        ("r2", "line", "radius"),
        ("r2", "line", "radius"),
    ]
    box, prox, dist = rs
    assert box["points"] == [[40.0, 50.0], [120.0, 90.0]] and box["value"] == 0.83
    assert prox["points"] == WRIST["bones"]["radius"]["proximal_axis"]
    assert prox["role"] == "proximal"
    assert dist["points"] == WRIST["bones"]["radius"]["distal_axis"] and dist["value"] == 6.53
    assert "6.53" in dist["label"] and "r2" in dist["label"] and "0.83" in box["label"]
    json.dumps(rs)  # receipts are plain data: JSON for the web canvas and MedOS later


def test_a_single_fragment_pair_is_drawn_too():
    rs = receipts(_calls(ONE))
    assert [r["role"] for r in rs] == ["proximal", "distal"] and rs[1]["value"] == 23.07


@pytest.mark.parametrize("output", [NEG, NO_BOX, UNAVAILABLE, {"error": "boom"}])
def test_nothing_is_drawn_where_no_geometry_was_measured(output):
    assert receipts(_calls(output)) == []


def test_a_bone_without_fragments_gets_no_lines():
    rs = receipts(_calls(WRIST))
    assert {r["bone"] for r in rs} == {"radius"}


def _grey(h=200, w=160, v=0.25):
    return np.full((h, w), v, np.float32)


def _at(rgb, x, y):
    return tuple(int(c) for c in rgb[round(y), round(x)])


def test_the_overlay_draws_each_receipt_where_its_numbers_say():
    img = _grey()
    rgb = render_overlay(img, receipts(_calls(DET, WRIST)))
    assert rgb.shape == (200, 160, 3) and rgb.dtype == np.uint8
    assert _at(rgb, 80, 90) == BOX  # bottom edge of the box (its label sits above the top)
    (x0, y0), (x1, y1) = WRIST["bones"]["radius"]["proximal_axis"]  # 3/4: clear of the box label
    assert _at(rgb, x0 + 3 * (x1 - x0) / 4, y0 + 3 * (y1 - y0) / 4) == PROXIMAL
    (x0, y0), (x1, y1) = WRIST["bones"]["radius"]["distal_axis"]
    assert _at(rgb, x0 + (x1 - x0) / 4, y0 + (y1 - y0) / 4) == DISTAL
    grey = round(0.25 * 255)
    assert _at(rgb, 5, 5) == (grey, grey, grey)  # untouched away from the receipts


def test_the_overlay_keeps_the_image_size_and_says_what_it_is():
    rgb = render_overlay(_grey(), [])
    assert rgb.shape == (200, 160, 3)
    assert (rgb[:150] == round(0.25 * 255)).all()  # only the footer is drawn
    assert (rgb[-12:] != round(0.25 * 255)).any()  # the caution footer


def test_analyze_draws_the_receipts_on_the_users_file(tiny_runs, tmp_path, capsys):
    from PIL import Image

    u8 = np.round(_xray(150, 110) * 255).astype(np.uint8)
    png = _save(tmp_path / "x.png", u8)
    out_png = tmp_path / "x.receipts.png"
    code, out = _analyze(capsys, png, "--checkpoint", tiny_runs.cls, "--detector", tiny_runs.det,
                         "--threshold", "0", "--overlay", out_png)  # fmt: skip
    assert code == 0 and out["overlay"] == str(out_png)
    (box,) = [r for r in out["receipts"] if r["shape"] == "box"]
    det = next(c for c in out["tool_calls"] if c["tool"] == "detect_fracture")
    assert box["call_id"] == det["call_id"]
    assert box["points"] == [det["output"]["box_xyxy"][:2], det["output"]["box_xyxy"][2:]]
    with Image.open(out_png) as im:
        assert im.size == (110, 150) and im.mode == "RGB"
