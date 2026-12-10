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


def fake_csv(path, n_patients=40, per_patient=3):
    rows = []
    for p in range(1, n_patients + 1):
        for k in range(per_patient):
            frac = "1" if (p + k) % 3 == 0 else ""
            stem = f"{p:04d}_{1000 + k}_01_WRI-L{k % 2 + 1}_M010"
            rows.append(f"{stem},{p},1,{1000 + k},M,10.5,L,{k % 2 + 1},1,,,,,{frac},,0.144,X\n")
    path.write_text(HEADER + "".join(rows), encoding="utf-8")


def test_read_index_parses_labels_and_patients(tmp_path):
    fake_csv(tmp_path / "dataset.csv", n_patients=4)
    items = read_index(tmp_path / "dataset.csv")
    assert len(items) == 12 and items[0]["id"] == "0001_1000_01_WRI-L1_M010"
    assert items[0]["patient"] == 1 and items[0]["age"] == 10.5
    assert sum(it["fractured"] for it in items) == 4  # empty fracture_visible = not fractured
    assert items[0]["projection"] == 1 and items[0]["pixel_spacing_mm"] == 0.144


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
