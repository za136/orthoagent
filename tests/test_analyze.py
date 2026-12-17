"""T-060: `orthoagent analyze <file>`: any PNG/JPG/DICOM through the same tools, models and gate.

file ─► read_image (8-bit levels, bone bright, spacing status) ─► FileCaseStore (file-<sha>)
     ─► each model letterboxes for itself (D-040) ─► geometry mapped back to the file's pixels
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from orthoagent.data.fracatlas import letterbox_params
from orthoagent.data.letterbox import Letterbox

# ── the letterbox: the caches' recipe, rectangular, exactly invertible ─────────────────────

SHAPES = [(300, 200), (200, 300), (448, 448), (1, 500), (2500, 2048), (37, 41)]


@pytest.mark.parametrize("hw", SHAPES)
def test_a_square_letterbox_is_the_cache_recipe(hw):
    h, w = hw
    lb = Letterbox.fit((h, w), (448, 448))
    scale, nw, nh, px, py = letterbox_params(w, h, 448)
    assert (lb.scale, lb.new_hw, lb.pad_xy) == (scale, (nh, nw), (px, py))


def test_apply_gives_the_model_the_cache_pixels_bit_for_bit():
    """FracAtlas prepare / GRAZ _load_resized: uint8, Pillow bilinear with reducing_gap=3,
    centred on a zero canvas. A file must reach the model as its cache row would have."""
    from PIL import Image

    rng = np.random.default_rng(0)
    for h, w in [(300, 200), (123, 457), (900, 700)]:
        u8 = rng.integers(0, 256, (h, w), dtype=np.uint8)
        _, nw, nh, px, py = letterbox_params(w, h, 448)
        cache = np.zeros((448, 448), np.uint8)
        small = Image.fromarray(u8).resize((nw, nh), Image.Resampling.BILINEAR, reducing_gap=3.0)
        cache[py : py + nh, px : px + nw] = np.asarray(small)
        got = Letterbox.fit((h, w), (448, 448)).apply(u8.astype(np.float32) / 255)
        assert got.dtype == np.float32 and got.shape == (448, 448)
        assert np.array_equal(np.round(got * 255).astype(np.uint8), cache)


def test_a_rectangular_target_centres_the_image_and_pads_with_zeros():
    img = np.full((100, 300), 0.5, np.float32)  # wide image into a tall spine canvas
    lb = Letterbox.fit(img.shape, (1024, 512))
    out = lb.apply(img)
    (nh, nw), (px, py) = lb.new_hw, lb.pad_xy
    assert out.shape == (1024, 512) and nw == 512 and px == 0
    assert np.all(out[py : py + nh, px : px + nw] == np.float32(round(0.5 * 255) / 255))
    assert not out[:py].any() and not out[py + nh :].any()


@pytest.mark.parametrize("dst", [(448, 448), (1024, 512), (224, 224)])
@pytest.mark.parametrize("src", [(2500, 2048), (2800, 1100), (300, 900), (448, 448)])
def test_the_round_trip_to_original_pixels_is_exact(src, dst):
    lb = Letterbox.fit(src, dst)
    pts = np.random.default_rng(1).uniform(0, 1, (50, 2)) * [src[1], src[0]]  # (x, y)
    np.testing.assert_allclose(lb.to_original(lb.to_target(pts)), pts, rtol=0, atol=1e-9)
    box = [10.5, 20.25, src[1] - 3.0, src[0] - 7.5]
    np.testing.assert_allclose(lb.box_to_original(lb.box_to_target(box)), box, atol=1e-9)
    # the whole image lands inside the target, and its binding side fills it
    (x0, y0), (x1, y1) = lb.to_target(np.array([[0.0, 0.0], [src[1], src[0]]]))
    assert x0 >= 0 and y0 >= 0 and x1 <= dst[1] + 1e-9 and y1 <= dst[0] + 1e-9
    assert min(dst[1] - (x1 - x0), dst[0] - (y1 - y0)) == pytest.approx(0, abs=1e-6)


def test_an_image_already_at_the_model_size_passes_unchanged():
    img = np.random.default_rng(2).random((64, 64)).astype(np.float32)
    lb = Letterbox.fit(img.shape, (64, 64))
    assert lb.identity and lb.apply(img) is img
    assert lb.box_to_original([1.0, 2.0, 3.0, 4.0]) == [1.0, 2.0, 3.0, 4.0]


# ── reading a file: PNG / JPG like the caches, DICOM with explicit statuses ────────────────


def _save(path, arr, **kw):
    from PIL import Image

    Image.fromarray(arr).save(path, **kw)
    return path


def test_an_8bit_png_is_read_as_it_is(tmp_path):
    from orthoagent.data.image_file import read_image

    u8 = np.random.default_rng(3).integers(0, 256, (40, 70), dtype=np.uint8)
    r = read_image(_save(tmp_path / "a.png", u8))
    assert r.status == "OK" and r.format == "png" and r.image.dtype == np.float32
    assert np.array_equal(r.image, u8.astype(np.float32) / 255)
    assert (r.spacing_mm, r.spacing_status) == (None, "UNCALIBRATED")


def test_a_colour_png_becomes_grey_like_the_fracatlas_cache(tmp_path):
    from PIL import Image

    from orthoagent.data.image_file import read_image

    rgb = np.random.default_rng(4).integers(0, 256, (30, 20, 3), dtype=np.uint8)
    r = read_image(_save(tmp_path / "c.png", rgb))
    grey = np.asarray(Image.fromarray(rgb).convert("L"))
    assert r.status == "OK" and np.array_equal(r.image, grey.astype(np.float32) / 255)


def test_a_16bit_png_keeps_its_own_window_like_the_graz_cache(tmp_path):
    from orthoagent.data.grazpedwri import to_uint8
    from orthoagent.data.image_file import read_image

    u16 = np.random.default_rng(5).integers(0, 65536, (50, 30), dtype=np.uint16)
    u16[0, 0] = 65535  # GRAZPEDWRI-DX PNGs use the full 16-bit range
    r = read_image(_save(tmp_path / "g.png", u16))
    assert r.status == "OK" and np.array_equal(r.image, to_uint8(u16).astype(np.float32) / 255)


def test_12bit_data_in_a_16bit_png_is_not_crushed_to_black(tmp_path):
    from orthoagent.data.image_file import read_image

    u16 = np.random.default_rng(6).integers(0, 4096, (50, 30), dtype=np.uint16)
    u16[0, 0] = 4095
    r = read_image(_save(tmp_path / "t.png", u16))
    assert r.status == "OK" and r.image.max() == 1.0  # its top 8 bits: >> 4, not >> 8
    assert np.array_equal(r.image, (u16 >> 4).astype(np.float32) / 255)


def test_a_jpeg_is_read(tmp_path):
    from orthoagent.data.image_file import read_image

    ramp = np.tile(np.arange(0, 256, 2, dtype=np.uint8), (64, 1))
    r = read_image(_save(tmp_path / "j.jpg", ramp, quality=95))
    assert r.status == "OK" and r.format == "jpeg" and r.image.shape == (64, 128)
    assert np.abs(r.image * 255 - ramp).max() < 8  # lossy, but the same picture


def test_unreadable_input_gets_a_status_never_an_exception(tmp_path):
    from orthoagent.data.image_file import read_image

    text = tmp_path / "notes.png"
    text.write_text("not an image")
    full = _save(tmp_path / "full.png", np.random.default_rng(7).integers(0, 256, (64, 64), "u1"))
    cut = tmp_path / "cut.png"
    cut.write_bytes(full.read_bytes()[: full.stat().st_size // 2])
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    for p in (text, cut, empty, tmp_path / "missing.png"):
        r = read_image(p)
        assert r.status == "UNREADABLE" and r.image is None and r.detail, p.name


def test_a_blank_image_is_refused(tmp_path):
    from orthoagent.data.image_file import read_image

    r = read_image(_save(tmp_path / "b.png", np.full((32, 32), 7, np.uint8)))
    assert r.status == "BLANK_IMAGE" and r.image is None


def _dicom(path, px, *, transfer=None, photometric="MONOCHROME2", **tags):
    """A minimal DX file. px: (rows, cols) or (frames, rows, cols) or (rows, cols, 3)."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.encaps import encapsulate
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    transfer = transfer or ExplicitVRLittleEndian
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.1"  # DX for presentation
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = transfer
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.PatientName, ds.PatientID = "DX", "Doe^Jane", "SECRET-123"
    colour = px.ndim == 3 and px.shape[-1] == 3
    if px.ndim == 3 and not colour:
        ds.NumberOfFrames = px.shape[0]
    ds.Rows, ds.Columns = (px.shape[0], px.shape[1]) if colour else px.shape[-2:]
    ds.SamplesPerPixel = 3 if colour else 1
    if colour:
        ds.PlanarConfiguration = 0
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = 8 if px.dtype == np.uint8 else 16
    ds.BitsStored = tags.pop("BitsStored", ds.BitsAllocated)
    ds.HighBit, ds.PixelRepresentation = ds.BitsStored - 1, 0
    if transfer.is_compressed:  # bytes no installed decoder can read
        ds.PixelData = encapsulate([b"\xff\xd8\xff\xf7" + b"\x00" * 64])
        ds["PixelData"].VR = "OB"
    else:
        ds.PixelData = px.tobytes()
    for k, v in tags.items():
        setattr(ds, k, v)
    ds.save_as(path, enforce_file_format=True)
    return path


def _linear_window(x, c, w):
    """DICOM PS3.3 C.11.2.1.2.1 (LINEAR), as [0, 1]."""
    x = np.asarray(x, np.float64)
    y = (x - (c - 0.5)) / (w - 1) + 0.5
    return np.where(x <= c - 0.5 - (w - 1) / 2, 0.0, np.where(x > c - 0.5 + (w - 1) / 2, 1.0, y))


RAMP12 = (np.arange(64 * 48).reshape(64, 48) * 3 % 4096).astype(np.uint16)


def test_a_dicom_window_is_applied_and_its_detector_spacing_is_approximate(tmp_path):
    pytest.importorskip("pydicom")
    from orthoagent.data.image_file import read_image

    p = _dicom(tmp_path / "w.dcm", RAMP12, BitsStored=12, WindowCenter=2048, WindowWidth=1024,
               ImagerPixelSpacing=[0.143, 0.143])  # fmt: skip
    r = read_image(p)
    want = np.round(_linear_window(RAMP12, 2048, 1024) * 255) / 255
    assert r.status == "OK" and r.format == "dicom"
    np.testing.assert_allclose(r.image, want, atol=1e-7)
    assert r.spacing_mm == (0.143, 0.143) and r.spacing_status == "APPROX_DETECTOR_MM"


def test_monochrome1_is_inverted_so_bone_is_bright(tmp_path):
    pytest.importorskip("pydicom")
    from orthoagent.data.image_file import read_image

    tags = dict(BitsStored=12, WindowCenter=2048, WindowWidth=1024)
    m2 = read_image(_dicom(tmp_path / "m2.dcm", RAMP12, **tags))
    m1 = read_image(_dicom(tmp_path / "m1.dcm", RAMP12, photometric="MONOCHROME1", **tags))
    assert m1.status == "OK" and any("MONOCHROME1" in n for n in m1.notes)
    np.testing.assert_allclose(m1.image, 1 - m2.image, atol=1 / 255 + 1e-7)


def test_without_a_window_p1_p99_keeps_bone_contrast_despite_a_lead_marker(tmp_path):
    pytest.importorskip("pydicom")
    from orthoagent.data.image_file import read_image

    body = np.random.default_rng(8).integers(1000, 2000, (64, 64)).astype(np.uint16)
    body[:2, :2] = 65535  # a saturated lead "L" marker
    r = read_image(_dicom(tmp_path / "p.dcm", body))
    assert r.status == "OK" and any("p1" in n for n in r.notes)
    assert 0.3 < float(np.median(r.image)) < 0.7  # min/max would put it near 0.02
    assert r.image[0, 0] == 1.0


def test_rescale_slope_and_intercept_come_before_the_window(tmp_path):
    pytest.importorskip("pydicom")
    from orthoagent.data.image_file import read_image

    p = _dicom(tmp_path / "r.dcm", RAMP12, BitsStored=12, RescaleSlope=2, RescaleIntercept=-100,
               WindowCenter=4000, WindowWidth=3000)  # fmt: skip
    want = np.round(_linear_window(RAMP12 * 2.0 - 100, 4000, 3000) * 255) / 255
    np.testing.assert_allclose(read_image(p).image, want, atol=1e-7)


def test_a_voi_lut_sequence_is_applied(tmp_path):
    pytest.importorskip("pydicom")
    from pydicom.dataelem import DataElement
    from pydicom.dataset import Dataset

    from orthoagent.data.image_file import read_image

    lut = Dataset()
    lut.LUTDescriptor = [256, 0, 8]  # 256 entries from input 0, 8-bit output
    lut.add(DataElement(0x00283006, "US", list(range(255, -1, -1))))  # LUTData: reversed
    u8 = (np.arange(64 * 48).reshape(64, 48) % 256).astype(np.uint8)
    r = read_image(_dicom(tmp_path / "l.dcm", u8, VOILUTSequence=[lut]))
    assert r.status == "OK" and np.array_equal(r.image, (255 - u8).astype(np.float32) / 255)


@pytest.mark.parametrize(
    ("tags", "status", "spacing"),
    [
        ({"PixelSpacing": [0.1, 0.1], "PixelSpacingCalibrationType": "GEOMETRY"},
         "CALIBRATED_MM", (0.1, 0.1)),
        ({"PixelSpacing": [0.1, 0.1], "PixelSpacingCalibrationType": "FIDUCIAL",
          "ImagerPixelSpacing": [0.12, 0.12]}, "CALIBRATED_MM", (0.1, 0.1)),
        ({"PixelSpacing": [0.15, 0.15]}, "APPROX_DETECTOR_MM", (0.15, 0.15)),
        ({"ImagerPixelSpacing": [0.2, 0.2]}, "APPROX_DETECTOR_MM", (0.2, 0.2)),
        ({}, "UNCALIBRATED", None),
    ],
)  # fmt: skip
def test_the_spacing_status_says_how_far_millimetres_go(tmp_path, tags, status, spacing):
    pytest.importorskip("pydicom")
    from orthoagent.data.image_file import read_image

    r = read_image(_dicom(tmp_path / "s.dcm", RAMP12, BitsStored=12, **tags))
    assert r.status == "OK" and (r.spacing_status, r.spacing_mm) == (status, spacing)


def test_dicoms_we_cannot_read_honestly_get_explicit_statuses(tmp_path):
    pytest.importorskip("pydicom")
    from pydicom.uid import JPEGLSLossless

    from orthoagent.data.image_file import read_image

    u8 = (np.arange(32 * 32).reshape(32, 32) % 256).astype(np.uint8)
    cases = {
        "UNSUPPORTED_DICOM_COMPRESSION": _dicom(tmp_path / "c.dcm", u8, transfer=JPEGLSLossless),
        "UNSUPPORTED_IMAGE": [
            _dicom(tmp_path / "mf.dcm", np.stack([u8, u8])),  # multi-frame
            _dicom(tmp_path / "rgb.dcm", np.stack([u8] * 3, -1), photometric="RGB"),
            _dicom(tmp_path / "ns.dcm", u8, PixelSpacing=[0.1, 0.2]),  # non-square pixels
        ],
    }
    for status, paths in cases.items():
        for p in paths if isinstance(paths, list) else [paths]:
            r = read_image(p)
            assert (r.status, r.image) == (status, None) and r.detail, p.name


def test_a_dicom_is_recognised_without_its_extension(tmp_path):
    pytest.importorskip("pydicom")
    from orthoagent.data.image_file import read_image

    p = _dicom(tmp_path / "IMG0001", RAMP12, BitsStored=12, WindowCenter=2048, WindowWidth=4096)
    assert read_image(p).format == "dicom"


def test_patient_data_never_leaves_the_dicom_reader(tmp_path):
    pytest.importorskip("pydicom")
    from orthoagent.data.image_file import read_image

    r = read_image(_dicom(tmp_path / "x.dcm", RAMP12, BitsStored=12))
    text = repr(r) + json.dumps(r.info())
    assert "Doe" not in text and "SECRET" not in text


def test_a_dicom_without_pydicom_says_how_to_install_it(tmp_path, monkeypatch):
    pytest.importorskip("pydicom")
    import sys

    from orthoagent.data.image_file import read_image

    p = _dicom(tmp_path / "x.dcm", RAMP12, BitsStored=12)
    monkeypatch.setitem(sys.modules, "pydicom", None)  # import pydicom -> ImportError
    r = read_image(p)
    assert r.status == "DICOM_READER_MISSING" and "--extra dicom" in r.detail


# ── the file case store: content-hash ids, never the file name ─────────────────────────────


def test_file_cases_are_named_by_content_never_by_file_name(tmp_path):
    from orthoagent.tools.xray_tools import FileCaseStore

    u8 = np.random.default_rng(9).integers(0, 256, (40, 60), dtype=np.uint8)
    a = _save(tmp_path / "Mueller_Hans_wrist.png", u8)
    b = tmp_path / "copy.png"
    b.write_bytes(a.read_bytes())
    store = FileCaseStore()
    cid, read = store.add(a)
    assert re.fullmatch(r"file-[0-9a-f]{12}", cid) and "Mueller" not in cid and read.status == "OK"
    assert store.add(b)[0] == cid and store.case_ids("test") == [cid]
    case = store.get(cid)
    assert case.truth is None and np.array_equal(case.image, read.image)
    assert case.to_original([1.0, 2.0, 3.0, 4.0]) == [1.0, 2.0, 3.0, 4.0]  # file pixels
    with pytest.raises(KeyError, match="unknown case id"):
        store.get("file-000000000000")
    bad = tmp_path / "bad.png"
    bad.write_text("x")
    assert store.add(bad)[0] is None and store.case_ids("test") == [cid]


def test_the_agent_finds_a_file_case_id_anywhere_in_the_request():
    from orthoagent.agent.backends import find_case_id

    assert find_case_id("Assess case file-0123456789ab.") == "file-0123456789ab"
    assert find_case_id("Please look at file-0123456789ab for me") == "file-0123456789ab"


# ── our models letterbox for themselves (D-040) ────────────────────────────────────────────


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """A classifier and a detector trained for two steps on a fake 64-px FracAtlas cache."""
    pytest.importorskip("torch")
    from orthoagent.core.config import RunConfig
    from orthoagent.data.fracatlas import prepare
    from orthoagent.train.trainer import Trainer
    from tests.test_fracatlas import make_fake_fracatlas

    tmp = tmp_path_factory.mktemp("t060")
    prepare(make_fake_fracatlas(tmp), tmp / "cache", size=64)

    def train(task, model):
        cfg = RunConfig.model_validate(
            {
                "name": f"t060-{task}",
                "task": task,
                "data": {"name": "fracatlas", "root": str(tmp / "cache"), "image_size": 64},
                "model": {"name": model},
                "train": {"max_steps": 2, "batch_size": 4, "eval_every_steps": 2},
            }
        )
        return Trainer(cfg, output_root=tmp / "runs", echo=False).fit().run_dir

    return SimpleNamespace(cls=train("classification", "tiny_cnn"),
                           det=train("detection", "centernet_resnet18"))  # fmt: skip


def _xray(h, w, seed=10):
    """8-bit levels, like every image read_image returns."""
    rng = np.random.default_rng(seed)
    return (np.round(rng.random((h, w)) * 255) / 255).astype(np.float32)


def test_our_models_letterbox_any_image_for_themselves(runs):
    from orthoagent.tools.predictors import DetectorFracturePredictor, ModelFracturePredictor
    from orthoagent.tools.xray_tools import Case

    cls, det = ModelFracturePredictor(runs.cls), DetectorFracturePredictor(runs.det)
    img = _xray(90, 50)
    lb = Letterbox.fit(img.shape, (64, 64))
    case, boxed = Case("file-a", img), Case("file-a", lb.apply(img))
    assert cls.probability(case) == cls.probability(boxed)
    got, ref = det.boxes(case, k=3), det.boxes(boxed, k=3)
    for (box, s), (ref_box, ref_s) in zip(got, ref, strict=True):
        assert s == ref_s  # same pixels in, same score out; the box comes back in file pixels
        np.testing.assert_allclose(box, lb.box_to_original(ref_box), atol=1e-4)


def test_the_axis_model_maps_its_axes_back_to_the_file_pixels():
    torch = pytest.importorskip("torch")
    from orthoagent.data.fracture_axes import FragmentAxis, line_masks, predicted_bones
    from orthoagent.tools.predictors import ModelAxisSegmenter
    from orthoagent.tools.xray_tools import Case

    axes = [
        FragmentAxis("radius", "proximal", (20.0, 4.0), (22.0, 28.0)),
        FragmentAxis("radius", "distal", (23.0, 34.0), (33.0, 58.0)),
        FragmentAxis("ulna", "proximal", (44.0, 4.0), (44.0, 28.0)),
        FragmentAxis("ulna", "distal", (44.0, 34.0), (47.0, 58.0)),
    ]
    logits = torch.from_numpy(np.where(line_masks(axes, 64, 2.0), 8.0, -8.0).astype(np.float32))
    seg = ModelAxisSegmenter.__new__(ModelAxisSegmenter)  # a stub net with a known output
    seg.cfg = SimpleNamespace(data=SimpleNamespace(image_size=64))
    seg.model = lambda x: logits[None]
    seg.threshold, seg.rel, seg.device, seg._torch = 0.5, None, "cpu", torch
    img = np.zeros((150, 400), np.float32)  # a wide file, letterboxed into 64 x 64
    lb = Letterbox.fit(img.shape, (64, 64))
    got = seg.bones(Case("file-w", img))
    ref = predicted_bones(logits.sigmoid().numpy())
    for bone in ("radius", "ulna"):
        assert got[bone]["status"] == ref[bone]["status"] == "OK"
        assert got[bone]["angulation_deg"] == pytest.approx(ref[bone]["angulation_deg"])
        for key in ("proximal_axis", "distal_axis"):
            want = lb.to_original(np.asarray(ref[bone][key], np.float64))
            np.testing.assert_allclose(np.asarray(got[bone][key]), want, atol=1e-9)


# ── the command ───────────────────────────────────────────────────────────────────────────


def _analyze(capsys, *argv) -> tuple[int, dict]:
    from orthoagent.cli import main

    code = main(["analyze", *map(str, argv)])
    return code, json.loads(capsys.readouterr().out)


def test_analyze_gives_a_grounded_report_on_a_file_outside_every_dataset(runs, tmp_path, capsys):
    u8 = np.round(_xray(120, 80) * 255).astype(np.uint8)
    png = _save(tmp_path / "my wrist.png", u8)
    code, out = _analyze(capsys, png, "--checkpoint", runs.cls, "--detector", runs.det,
                         "--threshold", "0")  # fmt: skip
    assert code == 0 and out["grounded"] is True and out["violations"] == []
    assert re.fullmatch(r"file-[0-9a-f]{12}", out["case_id"])
    assert out["report"]["case_id"] == out["case_id"]
    assert out["image"] == {
        "status": "OK", "format": "png", "size_hw": [120, 80],
        "spacing_mm": None, "spacing_status": "UNCALIBRATED", "notes": [],
    }  # fmt: skip
    det, ang = (next(c for c in out["tool_calls"] if c["tool"] == t)
                for t in ("detect_fracture", "measure_angulation"))  # fmt: skip
    assert det["output"]["fracture_present"] is True and len(det["output"]["box_xyxy"]) == 4
    assert "+model:" in det["output"]["source"]  # the D-016 ensemble of our two models
    assert ang["output"]["status"] == "UNAVAILABLE"  # no fragment model unless --axis-model


def test_a_dicom_and_its_png_get_the_same_answer(runs, tmp_path, capsys):
    pytest.importorskip("pydicom")
    u8 = np.round(_xray(100, 140, seed=11) * 255).astype(np.uint8)
    png = _save(tmp_path / "x.png", u8)
    # stored inverted (MONOCHROME1) and windowed C=128 W=256, which maps x to x / 255 exactly
    dcm = _dicom(tmp_path / "x.dcm", 255 - u8, photometric="MONOCHROME1",
                 WindowCenter=128, WindowWidth=256, ImagerPixelSpacing=[0.1, 0.1])  # fmt: skip
    argv = ["--checkpoint", runs.cls, "--detector", runs.det]
    _, a = _analyze(capsys, png, *argv)
    _, b = _analyze(capsys, dcm, *argv)
    assert b["image"]["spacing_status"] == "APPROX_DETECTOR_MM"
    out = [next(c["output"] for c in o["tool_calls"] if c["tool"] == "detect_fracture")
           for o in (a, b)]  # fmt: skip
    for o in out:
        o.pop("case_id")
    assert out[0] == out[1] and a["grounded"] and b["grounded"]


def test_analyze_refuses_an_unreadable_file_and_runs_no_tool(runs, tmp_path, capsys):
    bad = tmp_path / "scan.png"
    bad.write_text("no pixels here")
    code, out = _analyze(capsys, bad, "--checkpoint", runs.cls)
    assert code == 2 and out["image"]["status"] == "UNREADABLE" and out["tool_calls"] == []
    assert out["grounded"] is False and out["report"] is None


def test_analyze_needs_one_of_our_models(tmp_path, capsys):
    from orthoagent.cli import main

    png = _save(tmp_path / "x.png", np.zeros((8, 8), np.uint8))
    assert main(["analyze", str(png)]) == 2
    assert "--checkpoint" in capsys.readouterr().err
