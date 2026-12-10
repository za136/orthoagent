"""GRAZPEDWRI-DX adapter (T-022) on a tiny fake of the REAL dataset.csv (verified 2026-12-09
from figshare 14825193: filestem, patient_id, ..., fracture_visible, metal, pixel_spacing).
Never downloads."""

from __future__ import annotations

import pytest

from orthoagent.data.grazpedwri import patient_split, read_index

HEADER = (
    "﻿filestem,patient_id,study_number,timehash,gender,age,laterality,projection,"
    "initial_exam,ao_classification,cast,diagnosis_uncertain,osteopenia,fracture_visible,"
    "metal,pixel_spacing,device_manufacturer\n"
)


def fake_ao(p, k):
    """Paediatric AO codes like the real column's: radius and ulna (k 0), radius only or both
    bones by patient (k 1), none (k 2)."""
    return ["23r-M/3.1; 23u-E/7", "23-M/3.1" if p % 2 else "23r-M/3.1", ""][k % 3]


def fake_csv(path, n_patients=40, per_patient=3):
    rows = []
    for p in range(1, n_patients + 1):
        for k in range(per_patient):
            frac = "1" if (p + k) % 3 == 0 else ""
            stem = f"{p:04d}_{1000 + k}_01_WRI-L{k % 2 + 1}_M010"
            ao = fake_ao(p, k)
            rows.append(f"{stem},{p},1,{1000 + k},M,10.5,L,{k % 2 + 1},1,{ao},,,,{frac},,0.144,X\n")
    path.write_text(HEADER + "".join(rows), encoding="utf-8")


def test_read_index_parses_labels_and_patients(tmp_path):
    fake_csv(tmp_path / "dataset.csv", n_patients=4)
    items = read_index(tmp_path / "dataset.csv")
    assert len(items) == 12 and items[0]["id"] == "0001_1000_01_WRI-L1_M010"
    assert items[0]["patient"] == 1 and items[0]["age"] == 10.5
    assert sum(it["fractured"] for it in items) == 4  # empty fracture_visible = not fractured
    assert items[0]["projection"] == 1 and items[0]["pixel_spacing_mm"] == 0.144
    assert items[0]["ao"] == "23r-M/3.1; 23u-E/7" and items[2]["ao"] is None  # empty = None


def test_ao_bones_reads_the_paediatric_ao_codes():
    """AO PCCF: bone 2 (forearm), segment 1-3, then r(adius) / u(lna); no letter = both bones.
    Codes of other bones (7x = hand) name neither."""
    from orthoagent.data.grazpedwri import ao_bones

    assert ao_bones("23r-M/3.1") == {"radius"}
    assert ao_bones("23-M/3.1") == {"radius", "ulna"}
    assert ao_bones("23r-M/3.1; 23u-E/7") == {"radius", "ulna"}
    assert ao_bones("22u-D/4.1") == {"ulna"}
    assert ao_bones("72B(b)") == set() and ao_bones(None) == set() and ao_bones("") == set()


def test_add_ao_codes_patches_an_existing_cache_index(tmp_path):
    """The AO code joined the cache after the T-026 cache was built: patch index.json from
    dataset.csv instead of decoding 16 GB of PNGs again."""
    import json

    from orthoagent.data.grazpedwri import add_ao_codes

    root = fake_axis_cache(tmp_path)
    index = json.loads((root / "index.json").read_text())
    want = {it["id"]: it["ao"] for it in index["items"]}
    assert any(want.values())  # prepare() writes it now
    for it in index["items"]:
        del it["ao"]
    (root / "index.json").write_text(json.dumps(index))
    assert add_ao_codes(root, tmp_path / "raw" / "dataset.csv") == len(want)
    patched = json.loads((root / "index.json").read_text())
    assert {it["id"]: it["ao"] for it in patched["items"]} == want


def test_patient_split_never_splits_a_patient_and_is_seeded(tmp_path):
    fake_csv(tmp_path / "dataset.csv")
    items = read_index(tmp_path / "dataset.csv")
    split = patient_split(items, val_frac=0.25, seed=0)
    by_patient: dict[int, set[str]] = {}
    for it in items:
        by_patient.setdefault(it["patient"], set()).add(split[it["id"]])
    assert all(len(s) == 1 for s in by_patient.values())
    n_val = sum(s == {"val"} for s in by_patient.values())
    assert n_val == 10  # 25% of 40 patients
    assert patient_split(items, val_frac=0.25, seed=0) == split
    assert patient_split(items, val_frac=0.25, seed=1) != split
    with pytest.raises(ValueError):
        patient_split(items, val_frac=1.0)


# ------------------------------------------------------------------ cache (prepare)
def make_fake_graz(root, n_patients=6):
    """The real layout: dataset.csv, folder_structure.zip (yolov5/labels/<stem>.txt) and
    images_part{1,2}.zip holding flat 16-bit PNGs (verified 2026-12-10: mode I;16, full range)."""
    import io
    import zipfile

    import numpy as np
    from PIL import Image

    root.mkdir(parents=True, exist_ok=True)
    fake_csv(root / "dataset.csv", n_patients=n_patients, per_patient=2)
    items = read_index(root / "dataset.csv")
    sizes = [(60, 100), (100, 60), (80, 80)]
    with (
        zipfile.ZipFile(root / "folder_structure.zip", "w") as fz,
        zipfile.ZipFile(root / "images_part1.zip", "w") as z1,
        zipfile.ZipFile(root / "images_part2.zip", "w") as z2,
    ):
        fz.writestr("yolov5/meta.yaml", "names: [x]\n")
        for k, it in enumerate(items):
            w, h = sizes[k % 3]
            arr = np.full((h, w), 1000, dtype=np.uint16)
            arr[h // 4 : h // 2, w // 4 : w // 2] = 65535  # bright block = the "fracture"
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            (z1 if k % 2 == 0 else z2).writestr(f"{it['id']}.png", buf.getvalue())
            lines = ["8 0.1 0.9 0.1 0.05"]  # class 8 = text marker
            if it["fractured"]:  # class 3 = fracture, normalised cx cy w h
                lines.append("3 0.375 0.375 0.25 0.25")
            fz.writestr(f"yolov5/labels/{it['id']}.txt", "\n".join(lines) + "\n")
    return items


def test_to_uint8_keeps_the_16bit_window():
    import numpy as np

    from orthoagent.data.grazpedwri import to_uint8

    out = to_uint8(np.array([0, 255, 256, 65535], dtype=np.uint16))
    assert out.dtype == np.uint8 and out.tolist() == [0, 0, 1, 255]
    assert to_uint8(np.array([7], dtype=np.uint8)).tolist() == [7]


def test_prepare_builds_a_letterbox_cache_the_fracatlas_reader_understands(tmp_path):
    import numpy as np

    from orthoagent.data.fracatlas import FracAtlasCache, letterbox_params
    from orthoagent.data.fracture_axes import FragmentAxis
    from orthoagent.data.grazpedwri import prepare

    items = make_fake_graz(tmp_path / "raw")
    first = items[0]["id"]
    axes = {first: [FragmentAxis("radius", "proximal", (30.0, 90.0), (30.0, 50.0))]}
    summary = prepare(
        tmp_path / "raw", tmp_path / "cache", size=32, val_frac=0.34, axes=axes, folds={first: 3}
    )
    assert summary["n"] == len(items) and sum(summary["per_split"].values()) == len(items)
    assert summary["with_axes"] == 1
    cache = FracAtlasCache(tmp_path / "cache")
    assert cache.images.shape == (len(items), 32, 32) and cache.images.dtype == np.uint8
    by_id = {it["id"]: it for it in cache.items}
    # every patient in one split
    splits: dict[int, set] = {}
    for it in cache.items:
        splits.setdefault(it["patient"], set()).add(it["split"])
    assert all(len(s) == 1 for s in splits.values())
    # labels, boxes (fracture class only) and calibration in cache pixels
    it = by_id[first]  # 60 x 100 image (w x h)
    scale, nw, nh, px, py = letterbox_params(60, 100, 32)
    assert it["orig_wh"] == [60, 100] and it["region"] == "hand" and it["views"] == ["frontal"]
    assert it["mm_per_px"] == pytest.approx(0.144 / scale)
    frac = next(x for x in cache.items if x["fractured"])
    assert len(frac["boxes_xyxy"]) == 1 and {o["cls"] for o in frac["objects"]} >= {"fracture"}
    assert not any(x["boxes_xyxy"] for x in cache.items if not x["fractured"])
    w, h = frac["orig_wh"]
    s2, _, _, px2, py2 = letterbox_params(w, h, 32)
    x0, y0, x1, y1 = frac["boxes_xyxy"][0]
    assert x0 == pytest.approx(0.25 * w * s2 + px2, abs=0.01)
    assert y1 == pytest.approx(0.5 * h * s2 + py2, abs=0.01)
    # the bright 16-bit block survives the 8-bit conversion
    n = cache.position(frac["id"])
    img = cache.image(n)
    assert img.max() == 255 and img[img > 0].min() <= 4  # 1000 >> 8 == 3
    # fragment axes in cache pixels, with their fold
    ax = it["axes"][0]
    assert ax["bone"] == "radius" and it["axis_fold"] == 3
    assert ax["p0"] == pytest.approx([30 * scale + px, 90 * scale + py], abs=1e-6)
    assert "axes" not in by_id[items[1]["id"]]


def fake_axis_cache(tmp_path, size=64):
    """A GRAZ cache where every image has a radius fracture (both fragments) and some an ulna
    one; folds follow the patient, as in the real split."""
    from orthoagent.data.fracture_axes import FragmentAxis
    from orthoagent.data.grazpedwri import prepare

    items = make_fake_graz(tmp_path / "raw", n_patients=10)
    axes, folds = {}, {}
    for k, it in enumerate(items):
        w, h = (60, 100) if k % 3 == 0 else (100, 60) if k % 3 == 1 else (80, 80)
        frags = [
            FragmentAxis("radius", "proximal", (w * 0.4, h * 0.9), (w * 0.4, h * 0.5)),
            FragmentAxis("radius", "distal", (w * 0.4, h * 0.5), (w * 0.4 + 0.2 * w, h * 0.1)),
        ]
        if k % 2 == 0:
            frags += [
                FragmentAxis("ulna", "proximal", (w * 0.7, h * 0.9), (w * 0.7, h * 0.5)),
                FragmentAxis("ulna", "distal", (w * 0.7, h * 0.5), (w * 0.7, h * 0.2)),
            ]
        axes[it["id"]] = frags
        folds[it["id"]] = it["patient"] % 5
    prepare(tmp_path / "raw", tmp_path / "cache", size=size, axes=axes, folds=folds)
    return tmp_path / "cache"
