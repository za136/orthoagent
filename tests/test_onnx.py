"""T-067: our trained models as ONNX files, held to PyTorch (D-044).

<run>/checkpoints ─► export-onnx ─► <run>/onnx/ model.onnx        float32
                                                model.fp16w.onnx  weights stored as float16
                                                model.int8w.onnx  weights stored as int8
                                                manifest.json     what each file is (+ sha256)
predictor(runtime="onnx…") ─► the same letterbox, tools/heads.py and tool outputs; no torch
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from orthoagent.tools.predictors import (  # noqa: E402
    DetectorFracturePredictor,
    EnsemblePredictor,
    ModelAxisSegmenter,
    ModelFracturePredictor,
)
from orthoagent.tools.xray_tools import Case  # noqa: E402
from tests.test_analyze import _analyze, _save, _xray  # noqa: E402

PRED = {
    "cls": ModelFracturePredictor,
    "cls_r18": ModelFracturePredictor,
    "det": DetectorFracturePredictor,
    "axis": ModelAxisSegmenter,
}
HEADS = {  # the layers that make each output stay float32 in every variant (D-040)
    "cls": ("head.",),
    "cls_r18": ("backbone.fc.",),
    "det": ("hm.", "wh.", "off."),
    "axis": ("head.",),
}
SHAPES = [(64, 64), (90, 50), (40, 120)]  # square, tall and wide files: each model letterboxes


@pytest.fixture(scope="module")
def runs(tiny_runs, tiny_axis_run):
    return {
        "cls": tiny_runs.cls,
        "cls_r18": tiny_runs.cls_r18,
        "det": tiny_runs.det,
        "axis": tiny_axis_run.run,
    }


@pytest.fixture(scope="module")
def exported(runs):
    from orthoagent.train.export import export_run

    return {name: export_run(run) for name, run in runs.items()}


def test_export_writes_each_variant_and_a_manifest_that_describes_it(runs, exported):
    from orthoagent.core.config import RunConfig

    d, m = runs["det"] / "onnx", exported["det"]
    assert json.loads((d / "manifest.json").read_text()) == m
    assert m["run_id"] == runs["det"].name and m["task"] == "detection"
    assert RunConfig.model_validate(m["config"]).data.image_size == 64
    assert m["input"]["name"] == "image" and m["input"]["shape"] == [1, 1, 64, 64]
    assert m["outputs"] == {"hm": [1, 1, 16, 16], "wh": [1, 2, 16, 16], "off": [1, 2, 16, 16]}
    files = m["variants"]
    assert set(files) == {"fp32", "fp16w", "int8w"}
    for f in files.values():
        data = (d / f["file"]).read_bytes()
        assert f["bytes"] == len(data) and f["sha256"] == hashlib.sha256(data).hexdigest()
    assert files["fp32"]["max_abs_vs_torch"] < 1e-3
    assert files["fp16w"]["bytes"] < 0.55 * files["fp32"]["bytes"]
    assert files["int8w"]["bytes"] < 0.3 * files["fp32"]["bytes"]


@pytest.mark.parametrize("name", list(PRED))
def test_onnx_heads_match_pytorch(runs, exported, name):
    ref, got = PRED[name](runs[name]), PRED[name](runs[name], runtime="onnx")
    assert got.name == f"{ref.name}/onnx" and got.run_id == ref.run_id
    for h, w in SHAPES:
        case = Case("file-x", _xray(h, w))
        a, b = ref.heads(case), got.heads(case)
        assert a.keys() == b.keys()
        assert max(float(np.abs(a[k] - b[k]).max()) for k in a) < 1e-3


def _close(a: dict, b: dict) -> None:
    assert a["fracture_present"] == b["fracture_present"]
    assert abs(a["probability"] - b["probability"]) < 1e-4
    assert (a["box_xyxy"] is None) == (b["box_xyxy"] is None)
    if a["box_xyxy"] is not None:
        assert np.abs(np.subtract(a["box_xyxy"], b["box_xyxy"])).max() < 0.05


def test_onnx_predictors_give_the_same_answers(runs, exported):
    both = ("torch", "onnx")
    cls = [ModelFracturePredictor(runs["cls_r18"], runtime=r) for r in both]
    det = [DetectorFracturePredictor(runs["det"], threshold=0.0, runtime=r) for r in both]
    ens = [EnsemblePredictor(c, d, threshold=0.0) for c, d in zip(cls, det, strict=True)]
    axis = [ModelAxisSegmenter(runs["axis"], runtime=r) for r in both]
    for h, w in SHAPES:
        case = Case("file-x", _xray(h, w))
        for ref, got in (cls, det, ens):
            _close(ref.predict(case), got.predict(case))
        a, b = (s.bones(case) for s in axis)
        assert {k: v["status"] for k, v in a.items()} == {k: v["status"] for k, v in b.items()}


def test_answers_can_come_from_heads_already_computed(runs, exported):
    """onnx-check runs each network once per case: the decision is made from those heads."""
    det = DetectorFracturePredictor(runs["det"], threshold=0.0, runtime="onnx")
    case = Case("file-x", _xray(90, 50))
    assert det.predict(case, heads=det.heads(case)) == det.predict(case)


@pytest.mark.parametrize("name", list(PRED))
def test_weight_only_variants_keep_the_heads_in_float32(runs, exported, name):
    for variant in ("fp16w", "int8w"):
        f = exported[name]["variants"][variant]
        graph = onnx.load(str(runs[name] / "onnx" / f["file"])).graph
        dtype = {i.name: i.data_type for i in graph.initializer}
        kept = f["kept_float"]
        assert kept and all(k.startswith(HEADS[name]) for k in kept)
        assert all(dtype[k] == onnx.TensorProto.FLOAT for k in kept)
        small = {onnx.TensorProto.FLOAT16, onnx.TensorProto.INT8}
        assert any(t in small for t in dtype.values())  # the trunk is stored smaller


@pytest.mark.parametrize(("variant", "rel"), [("fp16w", 0.01), ("int8w", 0.1)])
def test_weight_only_variants_stay_close_to_float32(runs, exported, variant, rel):
    case = Case("file-x", _xray(64, 64))
    for name in PRED:
        a = PRED[name](runs[name], runtime="onnx").heads(case)
        b = PRED[name](runs[name], runtime=f"onnx-{variant}").heads(case)
        for k in a:
            assert np.isfinite(b[k]).all()
            assert np.abs(a[k] - b[k]).max() <= rel * np.abs(a[k]).max() + 1e-3


def test_a_run_without_an_export_says_how_to_make_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="export-onnx"):
        ModelFracturePredictor(tmp_path, runtime="onnx")


def test_a_file_that_does_not_match_its_manifest_is_refused(runs, exported, tmp_path):
    d = shutil.copytree(runs["det"] / "onnx", tmp_path / "onnx")
    raw = bytearray((d / "model.onnx").read_bytes())
    raw[-1] ^= 0xFF
    (d / "model.onnx").write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="sha256"):
        DetectorFracturePredictor(d, runtime="onnx")


def test_the_onnx_runtime_runs_without_torch(runs, exported, tmp_path, capsys):
    png = _save(tmp_path / "x.png", np.round(_xray(120, 80) * 255).astype(np.uint8))
    argv = ["analyze", str(png), "--checkpoint", str(runs["cls_r18"]), "--detector",
            str(runs["det"]), "--axis-model", str(runs["axis"]), "--threshold", "0"]  # fmt: skip
    script = (
        "import sys\n"
        "sys.modules['torch'] = sys.modules['torchvision'] = None  # importing them now fails\n"
        "from orthoagent.cli import main\n"
        f"sys.exit(main({argv + ['--runtime', 'onnx']!r}))\n"
    )
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout)
    code, ref = _analyze(capsys, *argv[1:])
    assert code == 0 and got["grounded"] is True
    a = {c["tool"]: c["output"] for c in ref["tool_calls"]}
    b = {c["tool"]: c["output"] for c in got["tool_calls"]}
    source = b["detect_fracture"]["source"]  # the ensemble: both members ran on ONNX
    assert source.count("/onnx") == 2
    assert source.replace("/onnx", "") == a["detect_fracture"]["source"]
    assert abs(a["detect_fracture"]["probability"] - b["detect_fracture"]["probability"]) <= 1e-4
    assert a["measure_angulation"]["status"] == b["measure_angulation"]["status"]


def test_export_onnx_command_writes_where_asked(runs, tmp_path, capsys):
    from orthoagent.cli import main

    out = tmp_path / "cls-onnx"
    code = main(["export-onnx", "--run", str(runs["cls"]), "--out", str(out), "--variants", "fp32"])
    m = json.loads(capsys.readouterr().out)
    assert code == 0 and set(m["variants"]) == {"fp32"} and (out / "model.onnx").exists()
    assert ModelFracturePredictor(out, runtime="onnx").run_id == runs["cls"].name
    with pytest.raises(FileNotFoundError, match="int8w"):
        ModelFracturePredictor(out, runtime="onnx-int8w")


def test_onnx_check_holds_the_fracture_models_to_pytorch_on_a_split(
    runs, exported, tiny_runs, capsys
):
    from orthoagent.cli import main
    from orthoagent.tools.xray_tools import FracAtlasCaseStore

    argv = ["onnx-check", "--checkpoint", str(runs["cls_r18"]), "--detector", str(runs["det"]),
            "--data-root", str(tiny_runs.cache), "--split", "val",
            "--variants", "fp32,int8w"]  # fmt: skip
    code = main(argv)
    out = json.loads(capsys.readouterr().out)["detect_fracture"]
    n = len(FracAtlasCaseStore(str(tiny_runs.cache)).case_ids("val"))
    assert set(out) == {"fp32", "int8w"} and out["fp32"]["n_cases"] == n > 0
    assert out["fp32"]["flips"] == 0 and out["fp32"]["max_abs_heads"] < 1e-3 and out["fp32"]["pass"]
    assert code == (0 if all(s["pass"] for s in out.values()) else 1)


@pytest.mark.parametrize("fold", [None, "all"])
def test_onnx_check_scores_the_axis_model_on_its_own_fold_or_all(
    runs, exported, tiny_axis_run, capsys, fold
):
    """Default: the run's own (held-out) fold. `--fold all`: every labelled wrist, which also
    holds the ONNX file to PyTorch on the images the model was trained on."""
    from orthoagent.cli import main
    from orthoagent.tools.xray_tools import GrazCaseStore

    argv = ["onnx-check", "--axis-model", str(runs["axis"]), "--data-root",
            str(tiny_axis_run.cache), "--variants", "fp32"]  # fmt: skip
    code = main(argv + (["--fold", fold] if fold else []))
    res = json.loads(capsys.readouterr().out)
    out = res["measure_angulation"]["fp32"]
    store = GrazCaseStore(str(tiny_axis_run.cache))
    own, every = store.axis_case_ids(tiny_axis_run.fold), store.axis_case_ids()
    assert 0 < len(own) < len(every)  # the fixture can tell the two apart
    n, label = (len(every), "fold all") if fold else (len(own), f"fold {tiny_axis_run.fold}")
    assert code == 0 and out["n_cases"] == n and res["cases"].endswith(label)
    assert out["status_flips"] == 0 and out["pass"]


class _Store:
    def get(self, case_id):
        return Case(case_id, np.zeros((8, 8), np.float32))


class _Fracture:
    def __init__(self, p, box=(1.0, 1.0, 5.0, 5.0)):
        self.p, self.box = p, list(box)

    def heads(self, case):
        return {"logits": np.array([[0.0, self.p]], np.float32)}

    def predict(self, case, heads=None):
        present = self.p >= 0.5
        return {"fracture_present": present, "probability": self.p,
                "box_xyxy": self.box if present else None}  # fmt: skip


class _Axes:
    def __init__(self, angle, status="OK"):
        self.angle, self.status = angle, status

    def heads(self, case):
        return {"logits": np.full((1, 4, 2, 2), self.angle, np.float32)}

    def bones(self, case, heads=None):
        if self.status != "OK":
            return {"radius": {"status": self.status}}
        axis = ((0.0, 0.0), (1.0, 1.0))
        return {"radius": {"status": "OK", "angulation_deg": self.angle,
                           "proximal_axis": axis, "distal_axis": axis}}  # fmt: skip


def test_the_comparison_counts_flips_and_holds_angles_to_a_quarter_degree():
    from orthoagent.evals.onnx_parity import compare_axes, compare_fracture

    res = compare_fracture(_Fracture(0.6), {"x": _Fracture(0.4), "y": _Fracture(0.61)}, _Store(),
                           ["a", "b"])  # fmt: skip
    assert res["x"]["summary"]["flips"] == 2 and not res["x"]["summary"]["pass"]
    assert res["y"]["summary"]["flips"] == 0 and res["y"]["summary"]["pass"]
    assert res["y"]["summary"]["max_d_probability"] == pytest.approx(0.01)
    variants = {"ok": _Axes(10.2), "far": _Axes(10.3), "flip": _Axes(10.0, "NO_FRAGMENTS")}
    res = compare_axes(_Axes(10.0), variants, _Store(), ["a"])
    assert res["ok"]["summary"]["pass"]
    assert res["ok"]["summary"]["max_d_angle_deg"] == pytest.approx(0.2)
    assert not res["far"]["summary"]["pass"]
    assert res["flip"]["summary"]["status_flips"] == 1 and not res["flip"]["summary"]["pass"]
