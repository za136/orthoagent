"""Fragment-axis labels (D-023, T-026) on a tiny fake of the REAL CVAT XML (verified 2026-12-10
at RobustBonePoseEstimation@30c7df2: <image name=... width height><box label="proximales
Knochenfragment" xtl ytl xbr ybr rotation><attribute name="Knochen">Radius</attribute>).
Never downloads."""

from __future__ import annotations

import math

import numpy as np
import pytest

from orthoagent.data.fracture_axes import (
    FragmentAxis,
    angle_between_deg,
    bone_angles,
    box_corners,
    clean_mask,
    line_masks,
    parse_cvat,
    principal_direction,
    read_folds,
)

XML = """<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <image id="0" name="0003_0662359226_01_WRI-R1_M011.png" width="704" height="1130">
    <box label="metaphysäre Viereck" source="file" occluded="0" xtl="185" ytl="573" xbr="477"
         ybr="865" rotation="13.50" z_order="0"></box>
    <box label="distales Knochenfragment" source="manual" occluded="0" xtl="100" ytl="100"
         xbr="140" ybr="300" z_order="0">
      <attribute name="Knochen">Radius</attribute>
    </box>
    <box label="proximales Knochenfragment" source="manual" occluded="0" xtl="100" ytl="300"
         xbr="140" ybr="500" rotation="90" z_order="0">
      <attribute name="Knochen">Radius</attribute>
    </box>
    <box label="distales Knochenfragment" source="manual" occluded="0" xtl="300" ytl="100"
         xbr="340" ybr="300" z_order="0">
      <attribute name="Knochen">Ulna</attribute>
    </box>
  </image>
  <image id="1" name="0004_1_01_WRI-L1_F010.png" width="500" height="900">
    <box label="metaphysäre Viereck" source="file" occluded="0" xtl="1" ytl="1" xbr="9"
         ybr="9" z_order="0"></box>
  </image>
  <image id="2" name="0005_1_01_WRI-L2_F010.png" width="500" height="900"></image>
</annotations>
"""


def test_box_corners_match_cvat_rotation():
    # unrotated: tl, tr, br, bl
    np.testing.assert_allclose(box_corners(0, 0, 4, 2, 0.0), [(0, 0), (4, 0), (4, 2), (0, 2)])
    # 90 deg clockwise about the centre (2, 1): the top edge becomes the right edge
    c = box_corners(0, 0, 4, 2, 90.0)
    np.testing.assert_allclose(c[:2], [(3.0, -1.0), (3.0, 3.0)], atol=1e-12)


def test_parse_cvat_keeps_fragments_with_bone_and_skips_others(tmp_path):
    p = tmp_path / "annotations1.xml"
    p.write_text(XML, encoding="utf-8")
    labels = parse_cvat([p])
    assert set(labels) == {"0003_0662359226_01_WRI-R1_M011"}  # metaphyseal-only / empty: no axes
    frags = labels["0003_0662359226_01_WRI-R1_M011"]
    assert {(f.bone, f.location) for f in frags} == {
        ("radius", "distal"),
        ("radius", "proximal"),
        ("ulna", "distal"),
    }
    d = next(f for f in frags if f.bone == "radius" and f.location == "distal")
    # axis = midpoint of the top edge -> midpoint of the bottom edge
    assert d.p0 == pytest.approx((120.0, 100.0)) and d.p1 == pytest.approx((120.0, 300.0))
    prox = next(f for f in frags if f.location == "proximal")
    # rotated by 90 deg: the axis is horizontal through the centre (120, 400)
    assert prox.p0[1] == pytest.approx(400.0) and prox.p1[1] == pytest.approx(400.0)


def test_bone_angles_only_for_bones_with_both_fragments():
    frags = [
        FragmentAxis("radius", "proximal", (0.0, 0.0), (0.0, 10.0)),
        FragmentAxis("radius", "distal", (0.0, 10.0), (10.0, 20.0)),  # 45 deg to the shaft
        FragmentAxis("ulna", "distal", (5.0, 5.0), (5.0, 9.0)),
    ]
    assert bone_angles(frags) == pytest.approx({"radius": 45.0})


def test_read_folds(tmp_path):
    p = tmp_path / "cv.csv"
    p.write_text("PatID,ValSplitIndex\nA_1,0\nB_2,3\n")
    assert read_folds(p) == {"A_1": 0, "B_2": 3}


def test_line_masks_draw_each_channel_and_principal_direction_recovers_it():
    frags = [
        FragmentAxis("radius", "proximal", (20.0, 60.0), (20.0, 10.0)),
        FragmentAxis("radius", "distal", (20.0, 10.0), (50.0, 5.0)),
    ]
    m = line_masks(frags, size=64, radius=1.5)
    assert m.shape == (4, 64, 64) and m.dtype == bool
    assert m[0].sum() > 0 and m[1].sum() > 0 and not m[2].any() and not m[3].any()
    u = principal_direction(m[0])
    assert abs(u @ np.array([0.0, 1.0])) == pytest.approx(1.0, abs=1e-6)
    v = principal_direction(m[1])
    assert angle_between_deg(u, v) == pytest.approx(90 - math.degrees(math.atan2(5, 30)), abs=1.5)
    assert principal_direction(np.zeros((8, 8), bool)) is None


def test_clean_mask_keeps_the_largest_component():
    m = np.zeros((40, 40), bool)
    m[5:35, 18:21] = True  # the line
    m[2:4, 2:4] = True  # a speck
    c = clean_mask(m)
    assert c[20, 19] and not c[2, 2]
    assert not clean_mask(np.zeros((5, 5), bool)).any()


def test_mask_axis_spans_the_mask_along_its_direction():
    from orthoagent.data.fracture_axes import mask_axis

    m = np.zeros((40, 40), bool)
    m[10:31, 19:22] = True  # vertical bar x 19..21, y 10..30
    p0, p1 = mask_axis(m)
    ends = sorted([tuple(np.round(p0, 6)), tuple(np.round(p1, 6))], key=lambda p: p[1])
    np.testing.assert_allclose(ends, [(20.5, 10.5), (20.5, 30.5)], atol=1e-6)  # pixel centres
    assert mask_axis(np.zeros((5, 5), bool)) is None


def test_predicted_bones_reports_status_per_bone_and_the_fallback_raises_coverage():
    from orthoagent.data.fracture_axes import predicted_bones

    frags = [
        FragmentAxis("radius", "proximal", (20.0, 60.0), (20.0, 30.0)),
        FragmentAxis("radius", "distal", (20.0, 30.0), (35.0, 5.0)),
        FragmentAxis("ulna", "proximal", (45.0, 60.0), (45.0, 30.0)),
        FragmentAxis("ulna", "distal", (45.0, 30.0), (47.0, 8.0)),
    ]
    prob = line_masks(frags, 64, radius=2.0).astype(np.float32)
    prob[3] *= 0.3  # a faint ulna distal fragment: below the 0.5 threshold
    out = predicted_bones(prob)
    assert out["radius"]["status"] == "OK" and out["ulna"]["status"] == "NO_FRAGMENTS"
    expected = math.degrees(math.atan2(15, 25))
    assert out["radius"]["angulation_deg"] == pytest.approx(expected, abs=1.0)
    assert len(out["radius"]["proximal_axis"]) == 2
    fb = predicted_bones(prob, rel=0.5)  # retry at half the channel's peak
    assert fb["ulna"]["status"] == "OK"
    assert fb["ulna"]["angulation_deg"] == pytest.approx(math.degrees(math.atan2(2, 22)), abs=1.5)
    # a channel that is noise everywhere stays a miss: its peak is below min_peak
    prob[3] = 0.05
    assert predicted_bones(prob, rel=0.5)["ulna"]["status"] == "NO_FRAGMENTS"


def test_summarize_errors_is_the_papers_per_image_mean_with_per_bone_coverage():
    from orthoagent.data.fracture_axes import summarize_errors

    nan = float("nan")
    s = summarize_errors(
        [
            {"radius": 2.0, "ulna": 4.0},  # image mean 3.0
            {"radius": 1.0, "ulna": nan},  # ulna not labelled: image mean 1.0
            {"radius": 6.0, "ulna": None},  # ulna missed: the paper's mean skips it -> 6.0
            {"radius": None, "ulna": nan},  # nothing scored: not in the mean, still a miss
        ]
    )
    assert s["angle_mae"] == pytest.approx(10 / 3) and s["angle_median"] == 3.0
    assert s["n_images"] == 3 and s["coverage"] == pytest.approx(4 / 6)
    assert s["coverage_radius"] == pytest.approx(3 / 4) and s["n_labelled_radius"] == 4
    assert s["coverage_ulna"] == pytest.approx(1 / 2) and s["n_labelled_ulna"] == 2


def test_pooled_folds_are_scored_as_one_set_of_images(tmp_path):
    from orthoagent.evals.axis_eval import evaluate_axes, pool_summaries
    from orthoagent.tools.xray_tools import GrazCaseStore, OracleAxisSegmenter
    from tests.test_grazpedwri import fake_axis_cache

    store = GrazCaseStore(str(fake_axis_cache(tmp_path)))
    folds = sorted({store.cache.items[store.cache.position(c[5:])]["axis_fold"]
                    for c in store.axis_case_ids()})  # fmt: skip
    per_fold = [evaluate_axes(OracleAxisSegmenter().bones, store, store.axis_case_ids(f))
                for f in folds[:2]]  # fmt: skip
    pooled = pool_summaries([r["rows"] for r in per_fold])
    assert pooled["n_images"] == sum(r["summary"]["n_images"] for r in per_fold)
    assert pooled["coverage"] == 1.0 and pooled["angle_mae"] < 1.5


def test_mask_axis_uses_pixel_centres_like_line_masks_and_fit_axis():
    """agy review 2026-12-14: line_masks draws on pixel centres (c + 0.5) and fit_axis fits on
    them, but mask_axis used corners (c), so its endpoints sat 0.5 px off. Angles never moved;
    overlay endpoints (T-062) and TS golden fixtures (T-068) would."""
    from orthoagent.data.fracture_axes import mask_axis
    from orthoagent.tools.geometry import fit_axis

    m = line_masks([FragmentAxis("radius", "proximal", (20.0, 10.0), (20.0, 50.0))], 64, 1.5)[0]
    p0, p1 = mask_axis(m)
    assert p0[0] == pytest.approx(20.0, abs=1e-9) and p1[0] == pytest.approx(20.0, abs=1e-9)
    np.testing.assert_allclose(np.array([p0, p1]), np.array(fit_axis(m)), atol=1e-9)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize(
    "line, first_end",
    [(((12.0, 50.0), (30.0, 8.0)), "upper"), (((10.0, 20.0), (50.0, 20.0)), "left")],
)
def test_axis_endpoints_do_not_depend_on_the_eigen_solver_sign(monkeypatch, sign, line, first_end):
    """T-068: LAPACK may return either sign of the principal eigenvector, and a port's 2 x 2
    solver its own. The upper end comes first (the left end for an exactly horizontal axis), so
    golden fixtures, receipts and overlays agree on every machine."""
    from orthoagent.data.fracture_axes import mask_axis
    from orthoagent.tools.geometry import fit_axis

    m = line_masks([FragmentAxis("radius", "proximal", *line)], 64, 1.5)[0]
    real = np.linalg.eigh
    monkeypatch.setattr(np.linalg, "eigh", lambda a: (lambda w, v: (w, sign * v))(*real(a)))
    d = principal_direction(m)
    (x0, y0), (x1, y1) = fit_axis(m)
    q0, q1 = mask_axis(m)
    if first_end == "upper":
        assert d[1] > 0 and y0 < y1
    else:
        assert d[1] == 0 and d[0] > 0 and y0 == y1 and x0 < x1
    np.testing.assert_allclose([q0, q1], [(x0, y0), (x1, y1)], atol=1e-9)
