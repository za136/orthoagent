"""GRAZPEDWRI-DX (T-022): paediatric wrist radiographs for pretraining the fracture models.

Source: figshare 14825193 (Nagy et al., Scientific Data 2022, doi:10.1038/s41597-022-01328-z),
dataset licence CC BY 4.0 (stated in the paper). Layout verified 2026-12-09:

    dataset.csv              one row per image: filestem, patient_id, age, laterality,
                             projection (1 AP, 2 lateral, 3 oblique), fracture_visible ("1" or
                             empty), metal, pixel_spacing, ...
    folder_structure.zip     yolov5/labels/<filestem>.txt (class 3 = fracture, meta.yaml),
                             supervisely/, pascalvoc/ annotations
    images_part{1..4}.zip    the PNGs (~16 GB)

20,327 images of 6,091 patients aged 0.2-19 (median 11): open growth plates, unlike adult
FracAtlas, so pretraining on it is an ablation (T-022 measures gain or loss), never assumed
useful. 67% of images show a fracture (FracAtlas: 18%). Patient ids exist, so the split is by
patient (docs/modules/A_fracture_xray.md). Only train/val: the test set that matters is
FracAtlas test.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def read_index(csv_path: str | Path) -> list[dict]:
    """dataset.csv -> one dict per image (id = filestem), in file order."""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        return [
            {
                "id": r["filestem"],
                "patient": int(r["patient_id"]),
                "fractured": r["fracture_visible"].strip() == "1",
                "age": float(r["age"]),
                "laterality": r["laterality"],
                "projection": int(r["projection"]) if r["projection"] else None,
                "metal": r["metal"].strip() == "1",
                "pixel_spacing_mm": float(r["pixel_spacing"]) if r["pixel_spacing"] else None,
            }
            for r in csv.DictReader(f)
        ]


def patient_split(items: list[dict], *, val_frac: float = 0.15, seed: int = 0) -> dict[str, str]:
    """image id -> "train" | "val"; every image of a patient lands in the same split. Seeded:
    the sorted patient ids are permuted and the first round(val_frac * n_patients) are val."""
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")
    patients = sorted({it["patient"] for it in items})
    order = np.random.default_rng(seed).permutation(len(patients))
    val = {patients[i] for i in order[: round(val_frac * len(patients))]}
    return {it["id"]: "val" if it["patient"] in val else "train" for it in items}
