"""Module B data + 3D U-Net: OAIZIB adapter on fake zips in the REAL layout, model, sliding
window, training + bit-exact resume on CPU."""

from __future__ import annotations

import gzip
import json
import zipfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nib = pytest.importorskip("nibabel")

from orthoagent.data.oaizib import OAIZIBCache, case_ids_from_zip, make_split, prepare  # noqa: E402
from orthoagent.models.unet3d import UNet3D, gaussian_weight, sliding_window  # noqa: E402

pytestmark = pytest.mark.torch
SHAPE = (16, 24, 24)  # real volumes: (160, 384, 384)


def fake_volume(seed: int):
    """Femur on top, tibia below, cartilage plates between them (labels 1-5)."""
    rng = np.random.default_rng(seed)
    lab = np.zeros(SHAPE, np.uint8)
    lab[:, :, 15:] = 1
    lab[:, :, 13:15] = 2
    lab[:, :, :8] = 3
    lab[:8, :, 8:10] = 4
    lab[8:, :, 8:11] = 5
    img = (lab.astype(np.int16) * 40 + rng.integers(0, 30, SHAPE)).astype(np.int16)
    return img, lab


def make_fake_oaizib(root, n_tr=6, n_ts=2):
    aff = np.diag([0.7, 0.36458334, 0.36458334, 1.0])
    for kind, ids in (("Tr", range(1, n_tr + 1)), ("Ts", range(100, 100 + n_ts))):
        with (
            zipfile.ZipFile(root / f"images{kind}.zip", "w") as zi,
            zipfile.ZipFile(root / f"labels{kind}.zip", "w") as zl,
        ):
            for i in ids:
                img, lab = fake_volume(i)
                cid = f"oaizib_{i:03d}"
                zi.writestr(
                    f"images{kind}/{cid}_0000.nii.gz",
                    gzip.compress(nib.Nifti1Image(img, aff).to_bytes()),
                )
                zl.writestr(
                    f"labels{kind}/{cid}.nii.gz",
                    gzip.compress(nib.Nifti1Image(lab, aff).to_bytes()),
                )
    return root


@pytest.fixture(scope="module")
def cache_root(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("oai")
    src = make_fake_oaizib(tmp)
    prepare(src, tmp / "cache")
    return tmp / "cache"


def test_prepare_reads_real_layout(cache_root):
    c = OAIZIBCache(cache_root)
    assert len(c.items) == 8 and {it["split"] for it in c.items} == {"train", "val", "test"}
    assert c.image(0).dtype == np.uint8 and c.image(0).shape == SHAPE
    assert set(np.unique(c.label(0))) == {0, 1, 2, 3, 4, 5}
    assert c.spacing(0) == pytest.approx((0.7, 0.3646, 0.3646), abs=1e-3)


def test_split_and_ids():
    tr = [f"oaizib_{i:03d}" for i in range(1, 41)]
    s = make_split(tr, ["oaizib_500"])
    assert (
        len(s["val"]) == 4 and not set(s["val"]) & set(s["train"]) and s["test"] == ["oaizib_500"]
    )
    assert make_split(tr, []) == make_split(tr, [])


def test_unet3d_shapes_and_checkpointing_gives_same_gradients():
    torch.manual_seed(0)
    m = UNet3D(base=4, depth=3)
    assert m.divisor == (4, 8, 8)
    x = torch.rand(1, 1, 8, 16, 16)
    assert m(x).shape == (1, 6, 8, 16, 16)
    m2 = UNet3D(base=4, depth=3, checkpointing=True)
    m2.load_state_dict(m.state_dict())
    g = []
    for net in (m, net2 := m2):
        net.train()
        net.zero_grad()
        net(x).square().mean().backward()
        g.append(net.head.weight.grad.clone())
    assert torch.allclose(g[0], g[1], atol=1e-6) and net2.checkpointing


def test_sliding_window_equals_full_pass_for_a_pointwise_model():
    class Pointwise(torch.nn.Module):
        def forward(self, x):
            return torch.cat([x, 1 - x, x * 0], 1) * 5

    vol = torch.rand(1, 10, 20, 18)
    out = sliding_window(Pointwise(), vol, (8, 8, 8), n_classes=3)
    full = (Pointwise()(vol[None])[0]).softmax(0)
    assert out.shape == (3, 10, 20, 18) and torch.allclose(out, full, atol=1e-5)
    assert gaussian_weight((8, 8, 8)).max() == 1.0


def test_seg3d_trains_evaluates_and_resumes_bit_exact(cache_root, tmp_path):
    from orthoagent.core.checkpoint import CheckpointManager
    from orthoagent.core.config import RunConfig
    from orthoagent.train.trainer import Trainer

    cfg = RunConfig.model_validate(
        {
            "name": "t-knee",
            "task": "segmentation3d",
            "data": {
                "name": "oaizib",
                "root": str(cache_root),
                "patch_size": [16, 32, 32],
                "train_size": 16,
                "val_size": 1,
                "augment": True,
            },
            "model": {"name": "unet3d", "base_channels": 4},
            "train": {
                "max_steps": 4,
                "batch_size": 2,
                "eval_every_steps": 4,
                "ckpt_every_steps": 2,
                "log_every_steps": 2,
            },
        }
    )
    a = Trainer(cfg, output_root=tmp_path / "a", echo=False).fit()
    Trainer(cfg, output_root=tmp_path / "b", stop_after_steps=2, echo=False).fit()
    b = Trainer(cfg, output_root=tmp_path / "b", echo=False).fit()
    assert b.resumed_from == 2 and b.finished
    assert 0.0 <= a.last_eval["val_dice_cartilage"] <= 1.0
    wa = CheckpointManager.load(CheckpointManager(a.run_dir / "checkpoints").latest())["model"]
    wb = CheckpointManager.load(CheckpointManager(b.run_dir / "checkpoints").latest())["model"]
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k
    assert json.loads((a.run_dir / "meta.json").read_text())["segments"]
    assert case_ids_from_zip  # imported API stays public


def test_eval_knee_reports_dice_and_thickness_error(cache_root, tmp_path):
    from orthoagent.core.config import RunConfig
    from orthoagent.train.evaluate_knee import eval_knee, summarize_knee
    from orthoagent.train.trainer import Trainer

    cfg = RunConfig.model_validate(
        {
            "name": "t-knee-ev",
            "task": "segmentation3d",
            "data": {
                "name": "oaizib",
                "root": str(cache_root),
                "patch_size": [16, 32, 32],
                "train_size": 4,
                "val_size": 1,
            },
            "model": {"name": "unet3d", "base_channels": 4},
            "train": {"max_steps": 2, "batch_size": 2, "eval_every_steps": 2},
        }
    )
    res = Trainer(cfg, output_root=tmp_path, echo=False).fit()
    from orthoagent.tools.cartilage import STRUCTURES, cartilage_thickness

    st = tuple(STRUCTURES)
    info, rows = eval_knee(
        res.run_dir, "test", device="cpu", thickness=cartilage_thickness, structures=st
    )
    assert info["n"] == 2 and "dice_femoral_cartilage" in rows[0]
    assert rows[0]["thick_true_medial_tibial_cartilage"] == pytest.approx(0.73, abs=0.05)
    s = summarize_knee(rows, st)
    assert "dice_cartilage_mean" in s and "thickness_coverage_femoral_cartilage" in s


def test_bench_axes_for_3d():
    from orthoagent.core.config import RunConfig
    from orthoagent.train.bench import apply_variant, parse_grid

    cfg = RunConfig.model_validate({"name": "x", "model": {"name": "unet3d"}})
    vs = parse_grid(["patch=32x64x64,64x128x128", "checkpointing=0,1", "batch_size=2"])
    assert len(vs) == 4
    v = apply_variant(cfg, vs[-1])
    assert v.data.patch_size == (64, 128, 128) and v.model.checkpointing and v.train.batch_size == 2


def test_volume_dataset_copes_with_read_only_memmaps():
    """The cache hands out read-only memmaps. torch.from_numpy on one shares its memory, which
    torch warns about (only once per process) and writing to would be undefined behaviour.
    The dataset must hand torch its own copy of the label."""
    from orthoagent.data.datasets import OAIZIBVolumeDataset

    src = np.zeros(SHAPE, np.uint8)
    src.flags.writeable = False

    class RO:
        def indices(self, split):
            return [0]

        def image(self, n):
            return src

        label = image

    item = OAIZIBVolumeDataset(RO(), "val")[0]
    assert item["label"].shape == SHAPE
    assert not np.shares_memory(item["label"].numpy(), src)
