"""FracAtlas adapter on a tiny fake copy of the REAL layout (verified from FracAtlas.zip).

Never downloads. The fake mimics dataset.csv columns, the Fractured/Non_fractured folders, the
COCO polygon file and the official split CSVs (which list fractured images only)."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from orthoagent.data.fracatlas import (
    FracAtlasCache,
    blank_truncated_tail,
    letterbox_params,
    make_split,
    prepare,
    read_official_split,
    read_source,
)

COLS = "image_id,hand,leg,hip,shoulder,mixed,hardware,multiscan,fractured,fracture_count,frontal,lateral,oblique"  # noqa: E501


def make_fake_fracatlas(root, n=48, sizes=((90, 110), (110, 90), (200, 250))):
    """n images; every 3rd fractured with one polygon; regions cycle; varied sizes."""
    from PIL import Image

    src = root / "FracAtlas"
    for d in ("images/Fractured", "images/Non_fractured", "Annotations/COCO JSON"):
        (src / d).mkdir(parents=True, exist_ok=True)
    (src / "Utilities" / "Fracture Split").mkdir(parents=True)
    regions = ["hand", "leg", "hip", "shoulder"]
    rows, images, anns, fractured = [], [], [], []
    rng = np.random.default_rng(0)
    for i in range(n):
        name = f"IMG{i:07d}.jpg"
        w, h = sizes[i % len(sizes)]
        frac = i % 3 == 0
        reg = regions[i % 4]
        flags = {k: int(k == reg) for k in regions}
        if i % 7 == 5:  # a mixed-region image (leg + hip)
            flags["hip"] = 1
        mixed = int(sum(flags.values()) > 1)
        rows.append(
            f"{name},{flags['hand']},{flags['leg']},{flags['hip']},{flags['shoulder']},{mixed},"
            f"0,0,{int(frac)},{int(frac)},1,0,0"
        )
        arr = (rng.random((h, w)) * 60).astype(np.uint8)
        if frac:
            x, y, bw, bh = w * 0.3, h * 0.4, w * 0.25, h * 0.2
            arr[int(y) : int(y + bh), int(x) : int(x + bw)] = 250
            images.append({"id": len(images), "width": w, "height": h, "file_name": name})
            poly = [x, y, x + bw, y, x + bw, y + bh, x, y + bh]
            anns.append(
                {
                    "id": len(anns),
                    "iscrowd": 0,
                    "image_id": images[-1]["id"],
                    "category_id": 1,
                    "segmentation": [poly],
                    "bbox": [x, y, bw, bh],
                    "area": bw * bh,
                }
            )
            fractured.append(name)
        folder = "Fractured" if frac else "Non_fractured"
        Image.fromarray(arr, mode="L").save(src / "images" / folder / name, quality=95)
    (src / "dataset.csv").write_text(COLS + "\n" + "\n".join(rows) + "\n")
    coco = {"info": {}, "images": images, "annotations": anns, "categories": [{"id": 1}]}
    (src / "Annotations/COCO JSON/COCO_fracture_masks.json").write_text(json.dumps(coco))
    k1, k2 = int(len(fractured) * 0.7), int(len(fractured) * 0.85)
    parts = {"train": fractured[:k1], "valid": fractured[k1:k2], "test": fractured[k2:]}
    for split, names in parts.items():
        with open(src / "Utilities/Fracture Split" / f"{split}.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["image_id"])
            wr.writerows([[x] for x in names])
    return src


@pytest.fixture
def fake_src(tmp_path):
    return make_fake_fracatlas(tmp_path)


@pytest.fixture
def fake_cache(fake_src, tmp_path):
    prepare(fake_src, tmp_path / "cache", size=64)
    return FracAtlasCache(tmp_path / "cache")


def test_read_source_matches_csv(fake_src):
    recs = read_source(fake_src)
    assert len(recs) == 48
    assert recs[0].image_id == "IMG0000000" and recs[0].fractured
    assert recs[0].file == "Fractured/IMG0000000.jpg"
    assert recs[1].file.startswith("Non_fractured/")
    assert recs[5].region == "mixed" and recs[1].region == "leg"


def test_split_keeps_official_fractured_split_and_is_deterministic(fake_src):
    recs, off = read_source(fake_src), read_official_split(fake_src)
    a, b = make_split(recs, off), make_split(recs, off)
    assert a == b
    every = [i for ids in a.values() for i in ids]
    assert sorted(every) == sorted(r.image_id for r in recs)  # each image exactly once
    assert len(every) == len(set(every))
    for split in ("train", "val", "test"):
        for i in off[split]:
            assert i in a[split]
    assert make_split(recs, off, seed=1) != a  # seed actually matters


def test_letterbox_params():
    scale, nw, nh, px, py = letterbox_params(373, 454, 448)
    assert nh == 448 and nw == round(373 * 448 / 454) and py == 0 and px == (448 - nw) // 2


def test_prepare_cache_geometry(fake_cache):
    c = fake_cache
    assert c.images.shape == (48, 64, 64) and c.images.dtype == np.uint8
    it = c.items[0]
    assert it["fractured"] and it["mask_index"] == 0 and len(it["boxes_xyxy"]) == 1
    x0, y0, x1, y1 = it["boxes_xyxy"][0]
    mask = c.mask(0)
    ys, xs = np.nonzero(mask)
    # the rasterised polygon fills its own box (within a pixel)
    assert abs(xs.min() - x0) <= 1.5 and abs(xs.max() + 1 - x1) <= 1.5
    assert abs(ys.min() - y0) <= 1.5 and abs(ys.max() + 1 - y1) <= 1.5
    # and the bright square drawn into the fake image lies under the mask
    img = c.image(0).astype(float)
    assert img[mask].mean() > 150 > img[~mask].mean()
    assert not c.mask(1).any()  # non-fractured: empty mask


def test_dataset_contract_and_deterministic_augmentation(fake_cache):
    torch = pytest.importorskip("torch")
    from orthoagent.data.datasets import FracAtlasDataset

    ds = FracAtlasDataset(
        fake_cache, "train", image_size=48, seed=0, augment=True, with_mask=True, with_boxes=True
    )
    x = ds[0]
    assert x["image"].shape == (1, 48, 48) and x["image"].dtype == torch.float32
    assert float(x["image"].min()) >= 0.0 and float(x["image"].max()) <= 1.0
    assert x["label"].dtype == torch.long and x["mask"].shape == (1, 48, 48)
    assert torch.equal(ds[0]["image"], x["image"])  # same (seed, epoch, i) -> same sample
    ds.set_epoch(1)
    assert not torch.equal(ds[0]["image"], x["image"])  # new epoch -> new augmentation
    val = FracAtlasDataset(fake_cache, "val", image_size=64, seed=0, augment=False)
    v = val[0]
    n = fake_cache.indices("val")[0]
    assert torch.allclose(v["image"][0], torch.from_numpy(fake_cache.image(n) / 255.0).float())


def test_augmented_boxes_follow_the_mask(fake_cache):
    """The box transform and the image/mask warp are the same geometry."""
    pytest.importorskip("torch")
    from orthoagent.data.datasets import FracAtlasDataset

    ds = FracAtlasDataset(
        fake_cache, "train", image_size=64, seed=3, augment=True, with_mask=True, with_boxes=True
    )
    checked = 0
    for i in range(len(ds)):
        x = ds[i]
        if not len(x["boxes"]) or not x["mask"].any():
            continue
        ys, xs = np.nonzero(x["mask"][0].numpy())
        bx0, by0, bx1, by1 = x["boxes"][0]
        # an axis-aligned box of a rotated rectangle contains the rectangle's mask
        assert xs.min() >= bx0 - 1.5 and xs.max() + 1 <= bx1 + 1.5
        assert ys.min() >= by0 - 1.5 and ys.max() + 1 <= by1 + 1.5
        checked += 1
    assert checked >= 3


def test_classification_trains_and_resumes_bit_exact_on_fracatlas(fake_cache, tmp_path):
    torch = pytest.importorskip("torch")
    from orthoagent.core.checkpoint import CheckpointManager
    from orthoagent.core.config import RunConfig
    from orthoagent.train.trainer import Trainer

    cfg = RunConfig.model_validate(
        {
            "name": "t-fa",
            "data": {
                "name": "fracatlas",
                "root": str(fake_cache.root),
                "image_size": 32,
                "augment": True,
            },
            "model": {"name": "tiny_cnn"},
            "train": {
                "max_steps": 8,
                "batch_size": 4,
                "eval_every_steps": 4,
                "ckpt_every_steps": 2,
                "log_every_steps": 2,
                "num_workers": 0,
            },
        }
    )
    a = Trainer(cfg, output_root=tmp_path / "a", echo=False).fit()
    Trainer(cfg, output_root=tmp_path / "b", stop_after_steps=5, echo=False).fit()
    b = Trainer(cfg, output_root=tmp_path / "b", echo=False).fit()
    assert b.resumed_from == 5 and b.finished
    assert "val_auroc" in a.last_eval and "val_sens_at_spec90" in a.last_eval
    wa = CheckpointManager.load(CheckpointManager(a.run_dir / "checkpoints").latest())["model"]
    wb = CheckpointManager.load(CheckpointManager(b.run_dir / "checkpoints").latest())["model"]
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k


def test_truncated_jpeg_gray_tail_is_blanked():
    arr = np.full((10, 8), 40, dtype=np.uint8)
    arr[7:] = 128  # Pillow's fill for missing data
    arr[6, :3] = 128  # a partial row stays (mostly real pixels)
    out = blank_truncated_tail(arr)
    assert (out[7:] == 0).all() and (out[6, :3] == 128).all() and (out[:6] == 40).all()
