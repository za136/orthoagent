"""orthoagent command line. Run `orthoagent -h` or `orthoagent <command> -h`.

train        train a model from a YAML config (resumes automatically)
smoke        CPU end-to-end check: train, simulated preemption, resume, eval
run-id       print the run id a config maps to
synth        write a PNG grid of synthetic X-rays for eyeballing
tools        print the agent tool schemas (what the LLM sees)
agent        run the agent on one case and print the report + grounding result
analyze      T-060: one image file (PNG/JPG/DICOM) -> our models, tools and gate -> JSON
face         T-080: 3D heads from photos (scripts/face/photo_to_head.py) -> jaw profile -> JSON
export-onnx  T-067: a trained run -> ONNX files (float32, fp16/int8 weights) + manifest.json
onnx-check   T-067: the same cases through PyTorch and the ONNX files (D-044 criteria)
eval-agent   score an agent over N synthetic cases
bench        images/s of a config under a grid of precision/workers/layout/compile (T-013)
prep-fracatlas  decode + letterbox FracAtlas into a uint8 cache; writes/uses the split file
prep-grazpedwri  GRAZPEDWRI-DX uint8 cache (+ D-023 fragment axes); writes/uses the split file
eval-scenarios  T-032 harder agent eval: pass rate per scenario type
gate-redteam T-077 crafted lies the gate must reject + honest reports it must accept
golden       T-068 write (or --check) the golden fixtures a TypeScript port must reproduce
ask          T-046: one agent for X-ray and knee cases (the case id picks the tools)
regrade      re-score stored eval-scenarios rows (with trajectories) under the current gate
sft-data     T-033 teacher trajectories (chat + tool calls JSONL) for LLM fine-tuning
knee-agent   the knee agent (Module B) on one MRI: segment_knee + cartilage_thickness
eval-knee-agent  knee agent reports vs manual-label thickness
eval-knee    score a knee 3D run: per-structure Dice + cartilage thickness error vs manual labels
prep-kneekl  build the knee KL X-ray cache from the Chen 2018 zip (T-044)
eval-model   score a trained run on a split: per-image JSONL + summary by region/view/hardware
mcp          T-037: the tools + the grounding gate (check_report) for any MCP client (stdio)
eval-axis    T-026 fragment-axis angle error of an axis run on its D-023 fold (+ coverage)
compare-auroc DeLong paired AUROC test of two eval-model JSONLs (same split), by group
calibrate-classifier T-049 temperature for a classifier run, fitted on val (ECE, NLL)
calibrate-ensemble   T-049 Platt + operating point for the D-016 ensemble, fitted on val
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

_RUNTIMES = ("torch", "onnx", "onnx-fp16w", "onnx-int8w")  # = tools.predictors.RUNTIMES (T-067)


def _predictor(args: argparse.Namespace, runtime: str | None = None):
    """(predictor, model configs) built once per process and runtime (T-067), cached on args."""
    runtime = runtime or getattr(args, "runtime", None) or "torch"
    cache = vars(args).setdefault("_preds", {})
    if runtime in cache:
        return cache[runtime]
    from orthoagent.tools.xray_tools import OracleFracturePredictor

    predictor, cfgs = OracleFracturePredictor(), []
    classifier = None
    threshold = getattr(args, "threshold", None)  # None: the model's default operating point
    if getattr(args, "checkpoint", None):
        from orthoagent.tools.predictors import ModelFracturePredictor

        classifier = ModelFracturePredictor(
            args.checkpoint, threshold=0.5 if threshold is None else threshold, runtime=runtime
        )
        if not getattr(args, "detector", None):  # in the ensemble its raw score is fused
            classifier.calibration = _model_calibration(args, classifier.run_id)  # T-049
        predictor = classifier
        cfgs.append(classifier.cfg)
    if getattr(args, "detector", None):
        from orthoagent.tools.predictors import DetectorFracturePredictor, EnsemblePredictor

        detector = DetectorFracturePredictor(
            args.detector, threshold=args.det_threshold, runtime=runtime
        )
        predictor = detector
        if classifier:  # D-016, calibrated with its val operating point when a file exists
            predictor = EnsemblePredictor(classifier, detector, threshold=threshold)
            predictor.calibration = _model_calibration(args, predictor.run_id)  # T-049
        cfgs.append(detector.cfg)
    cache[runtime] = (predictor, cfgs)
    return cache[runtime]


_XRAY_DATA = {  # dataset -> (default cache dir, HF cache pulled when the dir is missing)
    "fracatlas": ("data/fracatlas-448", "Zainul123/orthoagent-data/fracatlas-448"),
    "grazpedwri": ("data/grazpedwri-448", "Zainul123/orthoagent-data/grazpedwri-448"),
}


def _store(args: argparse.Namespace):
    if getattr(args, "_store", None) is not None:
        return args._store
    from orthoagent.tools.xray_tools import FracAtlasCaseStore, GrazCaseStore, SyntheticCaseStore

    if args.dataset in _XRAY_DATA:
        from orthoagent.data.fracatlas import ensure_cache

        root, hub = _XRAY_DATA[args.dataset]
        root = ensure_cache(args.data_root or root, args.hub_dataset or hub)
        cls = GrazCaseStore if args.dataset == "grazpedwri" else FracAtlasCaseStore
        args._store = cls(str(root))
    else:
        _, cfgs = _predictor(args)
        size = cfgs[0].data.image_size if cfgs else args.size
        args._store = SyntheticCaseStore(size=size, seed=args.seed)
    return args._store


def _segmenter(args: argparse.Namespace):
    """Fragment segmenter for measure_angulation: synthetic -> oracle masks; GRAZ wrists with
    --axis-model -> our axis U-Net (T-026) or 'oracle' (D-023 label axes); otherwise none
    exists for real images (UNAVAILABLE)."""
    if getattr(args, "_seg", None) is not None:
        return args._seg
    from orthoagent.tools.xray_tools import (
        OracleAxisSegmenter,
        OracleFragmentSegmenter,
        UnavailableFragmentSegmenter,
    )

    axis = getattr(args, "axis_model", None)
    if args.dataset == "synthetic":
        seg = OracleFragmentSegmenter()
    elif args.dataset == "grazpedwri" and axis == "oracle":
        seg = OracleAxisSegmenter()
    elif args.dataset == "grazpedwri" and axis:
        from orthoagent.tools.predictors import ModelAxisSegmenter

        runtime = getattr(args, "runtime", None) or "torch"
        seg = ModelAxisSegmenter(axis, rel=args.axis_rel, device=args.device, runtime=runtime)
    else:
        seg = UnavailableFragmentSegmenter()
    args._seg = seg
    return seg


def _registry(args: argparse.Namespace):
    """(store, fresh registry). Cheap after the first call: models and cache are cached."""
    from orthoagent.tools.xray_tools import build_xray_registry

    store = _store(args)
    return store, build_xray_registry(store, _predictor(args)[0], _segmenter(args))


def _backend(args: argparse.Namespace):
    from orthoagent.agent.backends import OpenAICompatBackend, RuleBackend

    if args.backend == "rule":
        return RuleBackend()
    return OpenAICompatBackend(
        args.base_url, args.model, temperature=getattr(args, "temperature", 0.0)
    )


def cmd_train(args: argparse.Namespace) -> int:
    from orthoagent.core.config import load_config
    from orthoagent.train.trainer import Trainer

    cfg = load_config(args.config)
    res = Trainer(
        cfg, output_root=args.output_root, resume=args.resume, stop_after_steps=args.stop_after
    ).fit()
    print(
        json.dumps(
            {
                "run_id": res.run_id,
                "run_dir": str(res.run_dir),
                "step": res.step,
                "stop_reason": res.stop_reason,
                "resumed_from": res.resumed_from,
                "last_eval": res.last_eval,
            },
            indent=2,
        )
    )
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    from orthoagent.core.config import load_config
    from orthoagent.core.metrics import read_metrics
    from orthoagent.train.trainer import Trainer

    cfg = load_config(args.config)
    half = cfg.train.max_steps // 2
    with tempfile.TemporaryDirectory() as tmp:
        first = Trainer(cfg, output_root=tmp, stop_after_steps=half, echo=False).fit()
        assert first.stop_reason == "stop_after" and first.step == half, first
        second = Trainer(cfg, output_root=tmp, echo=False).fit()
        assert second.resumed_from == half and second.finished, second
        losses = [r["loss"] for r in read_metrics(second.run_dir / "metrics.jsonl") if "loss" in r]
        assert losses[-1] < losses[0], f"loss did not decrease: {losses[0]} -> {losses[-1]}"
        print(
            f"SMOKE OK  run={second.run_id}  steps={second.step}  "
            f"loss {losses[0]:.3f} -> {losses[-1]:.3f}  {second.last_eval}"
        )
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from orthoagent.core.config import load_config
    from orthoagent.train.bench import format_table, parse_grid, run_bench

    rows = run_bench(
        load_config(args.config),
        parse_grid(args.grid),
        steps=args.steps,
        warmup=args.warmup,
        out_jsonl=args.out,
        echo=lambda line: print(line, flush=True),
    )
    print(format_table(rows))
    return 0 if all(r["status"] == "ok" for r in rows) else 1


def cmd_prep_kneekl(args: argparse.Namespace) -> int:
    from orthoagent.data.kneekl import prepare

    print(json.dumps(prepare(args.src, args.out)))
    return 0


def cmd_prep_fracatlas(args: argparse.Namespace) -> int:
    from orthoagent.data.fracatlas import make_split, prepare, read_official_split, read_source

    split_file = Path(args.split_file)
    if split_file.exists():  # committed split: never regenerated (module A doc)
        split = json.loads(split_file.read_text())["splits"]
    else:
        split = make_split(read_source(args.src), read_official_split(args.src), seed=0)
        split_file.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "dataset": "fracatlas",
            "rule": "official split for fractured images; non-fractured: seed-0 random split "
            "stratified by region with the official proportions (D-013)",
            "counts": {k: len(v) for k, v in split.items()},
            "splits": split,
        }
        split_file.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote new split file {split_file}: commit it")
    print(json.dumps(prepare(args.src, args.out, size=args.size, split=split), indent=2))
    return 0


def cmd_prep_grazpedwri(args: argparse.Namespace) -> int:
    from orthoagent.data import fracture_axes as fa
    from orthoagent.data.grazpedwri import patient_split, prepare, read_index

    items = read_index(Path(args.src) / "dataset.csv")
    split_file = Path(args.split_file)
    if split_file.exists():  # committed split: never regenerated
        val = set(json.loads(split_file.read_text())["val_patients"])
        split = {it["id"]: "val" if it["patient"] in val else "train" for it in items}
    else:
        split = patient_split(items, val_frac=0.15, seed=0)
        val_patients = sorted({it["patient"] for it in items if split[it["id"]] == "val"})
        doc = {
            "dataset": "grazpedwri",
            "rule": "patient-level: seed-0 permutation of the sorted patient ids, first 15% = val"
            " (data/grazpedwri.py patient_split); no test split (FracAtlas test is the test)",
            "counts": {s: sum(v == s for v in split.values()) for s in ("train", "val")},
            "val_patients": val_patients,
        }
        split_file.parent.mkdir(parents=True, exist_ok=True)
        split_file.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote new split file {split_file}: commit it")
    axes = folds = None
    if args.axes_repo:
        axes, folds = fa.load_labels(fa.fetch_pinned(args.axes_repo))
    summary = prepare(
        args.src, args.out, size=args.size, split=split, axes=axes, folds=folds,
        workers=args.workers,
    )  # fmt: skip
    print(json.dumps(summary, indent=2))
    return 0


def _eval_device(choice: str) -> str:
    """--device auto = the GPU when there is one (a VM), else the CPU (the laptop)."""
    if choice != "auto":
        return choice
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def cmd_eval_model(args: argparse.Namespace) -> int:
    import numpy as np

    from orthoagent.train.evaluate import (
        load_run,
        predict_kl_split,
        predict_split,
        summarize,
        summarize_kl,
        write_jsonl,
        youden_threshold,
    )

    if load_run(args.run)[0].data.name == "kneekl":  # T-044: grades, no threshold
        info, rows = predict_kl_split(
            args.run, args.split, data_root=args.data_root, device=_eval_device(args.device)
        )
        if args.out:
            write_jsonl(rows, args.out)
        text = json.dumps({**info, **summarize_kl(rows)}, indent=2)
        if args.summary:
            Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
            Path(args.summary).write_text(text + "\n")
        print(text)
        return 0
    threshold = None
    device = _eval_device(args.device)
    if args.split != "val":  # operating point chosen on val, applied unchanged to test
        _, val_rows = predict_split(args.run, "val", data_root=args.data_root, device=device)
        threshold = youden_threshold(
            np.array([r["score"] for r in val_rows]), np.array([r["label"] for r in val_rows])
        )
    info, rows = predict_split(args.run, args.split, data_root=args.data_root, device=device)
    if args.out:
        write_jsonl(rows, args.out)
    summary = {**info, **summarize(rows, info["task"], threshold)}
    text = json.dumps(summary, indent=2)
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(text + "\n")
    print(text)
    return 0


def cmd_eval_knee(args: argparse.Namespace) -> int:
    from orthoagent.tools.cartilage import STRUCTURES, cartilage_thickness
    from orthoagent.train.evaluate_knee import eval_knee, summarize_knee, write

    structures = tuple(STRUCTURES)
    info, rows = eval_knee(
        args.run,
        args.split,
        limit=args.limit or None,
        data_root=args.data_root,
        thickness=cartilage_thickness,
        structures=structures,
    )
    if args.out:
        write(rows, args.out)
    summary = {**info, **summarize_knee(rows, structures)}
    text = json.dumps(summary, indent=2)
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(text + "\n")
    print(text)
    return 0


def cmd_run_id(args: argparse.Namespace) -> int:
    from orthoagent.core.config import load_config, run_id

    print(run_id(load_config(args.config)))
    return 0


def cmd_synth(args: argparse.Namespace) -> int:
    from orthoagent.data.synthetic import render_sample, write_png_grid

    samples = [
        render_sample(i, size=args.size, split=args.split, seed=args.seed) for i in range(args.n)
    ]
    write_png_grid(samples, args.out)
    labels = [f"F{s.angulation_deg:.0f}" if s.fracture_present else "-" for s in samples]
    print(f"wrote {args.out}: {' '.join(labels)}  (F<deg> = fractured, '-' = intact)")
    return 0


def cmd_tools(args: argparse.Namespace) -> int:
    _, reg = _registry(args)
    print(json.dumps(reg.schemas(), indent=2))
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:  # pragma: no cover - talks stdio to a client
    """T-037: serve the tools + the grounding gate (check_report) over MCP stdio."""
    import anyio

    from orthoagent.agent.mcp_server import serve_stdio

    reg = _combined_registry(args) if args.combined else _registry(args)[1]
    anyio.run(serve_stdio, reg)
    return 0


def cmd_agent(args: argparse.Namespace) -> int:
    from orthoagent.agent.loop import run_agent

    _, reg = _registry(args)
    run = run_agent(_backend(args), reg, f"Assess case {args.case}.")
    for r in run.results.values():
        print(f"tool {r.call_id} {r.tool}({r.args}) -> {json.dumps(r.for_llm())}")
    print(run.final_text)
    print(
        "GROUNDED" if run.grounded else f"NOT GROUNDED: {[v.model_dump() for v in run.violations]}"
    )
    return 0 if run.grounded else 1


ANALYZE_CAUTION = (
    "Research and education use only, not for diagnosis. Nothing checks yet that the file is a "
    "radiograph of a region our models know (input guard T-061)."
)


def cmd_analyze(args: argparse.Namespace) -> int:
    """T-060: one image file through our models, the X-ray tools and the gate; JSON out.
    Exit 0 grounded, 1 not grounded, 2 the file was refused (its status) or no model given."""
    import time

    from orthoagent.agent.loop import run_agent
    from orthoagent.tools.receipts import receipts, render_overlay
    from orthoagent.tools.xray_tools import (
        FileCaseStore,
        UnavailableFragmentSegmenter,
        build_xray_registry,
    )

    if not (args.checkpoint or args.detector):
        print(
            "analyze needs our models: --checkpoint RUN (classifier) and/or --detector RUN "
            "(CenterNet); both together are the D-016 ensemble. A file has no ground truth for "
            "an oracle.",
            file=sys.stderr,
        )
        return 2
    t0 = time.perf_counter()
    store = FileCaseStore()
    case_id, read = store.add(args.file)
    out = {
        "file": args.file,
        "case_id": case_id,
        "image": read.info(),
        "tool_calls": [],
        "final_text": None,
        "report": None,
        "grounded": False,
        "violations": [],
        "receipts": [],
        "overlay": None,
        "caution": ANALYZE_CAUTION,
    }
    if case_id is not None:
        if args.axis_model:  # the user says it is a wrist: nothing checks it yet (T-061)
            from orthoagent.tools.predictors import ModelAxisSegmenter

            seg = ModelAxisSegmenter(
                args.axis_model, rel=args.axis_rel, device=args.device, runtime=args.runtime
            )
        else:
            seg = UnavailableFragmentSegmenter()
        reg = build_xray_registry(store, _predictor(args)[0], seg)
        run = run_agent(_backend(args), reg, f"Assess case {case_id}.")
        out.update(
            tool_calls=[
                {"call_id": r.call_id, "tool": r.tool, "args": r.args, "output": r.for_llm()}
                for r in run.results.values()
            ],
            final_text=run.final_text,
            report=run.report.model_dump() if run.report is not None else None,
            grounded=run.grounded,
            violations=[v.model_dump() for v in run.violations],
        )
        out["receipts"] = receipts(out["tool_calls"])  # T-062: the geometry behind each number
        if args.overlay:
            from PIL import Image

            rgb = render_overlay(store.get(case_id).image, out["receipts"])
            Image.fromarray(rgb).save(args.overlay)
            out["overlay"] = args.overlay
    out["seconds"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(out, indent=2))
    if case_id is None:
        return 2
    return 0 if out["grounded"] else 1


FACE_REFERENCE = "configs/calibration/face-gnm3-gmr-vitl.json"
FACE_CAUTION = (
    "Research and education use only, not for diagnosis. The 3D head is a model's guess from a "
    "photo; docs/experiments/T-080.md says how far off it can be."
)


def _photo_overlay(photo: str, store, case_id: str, rs: list[dict], out: str) -> str | None:
    """Draw the receipts of the view this photo shows; returns what is wrong, or None."""
    import hashlib

    import numpy as np
    from PIL import Image, ImageOps

    from orthoagent.tools.receipts import render_overlay

    raw = Path(photo).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    geometry = [r for r in rs if r.get("view") and r["photo_sha256"] == sha]
    if not geometry:
        known = any(h.photo_sha256 == sha for h in store.get(case_id))
        return (
            "the profile was not measured, so there is nothing to draw"
            if known
            else f"{photo} is not the photo any of these heads was made from (iPhone photo or "
            "video: use the PNG that photo_to_head.py saved next to the head)"
        )
    with Image.open(photo) as im:  # the same upright photo that photo_to_head.py saw
        grey = np.asarray(ImageOps.exif_transpose(im).convert("L"), dtype=np.float32) / 255.0
    Image.fromarray(render_overlay(grey, geometry)).save(out)
    return None


def cmd_face(args: argparse.Namespace) -> int:
    """T-080: 3D heads of one person -> jaw profile (+ sleep-apnea score) -> gate -> JSON.
    Exit 0 grounded, 1 not grounded, 2 a file was refused."""
    from orthoagent.agent.backends import FaceRuleBackend
    from orthoagent.agent.loop import run_agent
    from orthoagent.agent.report import FaceReport
    from orthoagent.tools.clinical import build_clinical_registry
    from orthoagent.tools.face_tools import FaceCaseStore, build_face_registry, load_reference
    from orthoagent.tools.receipts import receipts
    from orthoagent.tools.registry import merge_registries

    if args.overlay and not args.photo:
        print("face: --overlay draws on a photo; add --photo", file=sys.stderr)
        return 2
    store = FaceCaseStore()
    case_id, problem = store.add(*args.heads)
    out = {"files": args.heads, "case_id": case_id, "problem": problem, "tool_calls": []}
    out |= {"final_text": None, "report": None, "grounded": False, "violations": []}
    out |= {"receipts": [], "overlay": None, "caution": FACE_CAUTION}
    if case_id is None:
        print(json.dumps(out, indent=2))
        return 2
    registry = merge_registries(
        build_face_registry(store, load_reference(args.reference)), build_clinical_registry()
    )
    answers = {
        "neck_cm": args.neck_cm,
        "bmi": args.bmi,
        "snores": {"yes": True, "no": False}.get(args.snores),
        "age_years": args.age,
        "sex": args.sex,
    }
    run = run_agent(
        FaceRuleBackend(answers), registry, f"Assess case {case_id}.", report_model=FaceReport
    )
    out["tool_calls"] = [
        {"call_id": r.call_id, "tool": r.tool, "args": r.args, "output": r.for_llm()}
        for r in run.results.values()
    ]
    out |= {"final_text": run.final_text, "grounded": run.grounded}
    out["report"] = run.report.model_dump() if run.report is not None else None
    out["violations"] = [v.model_dump() for v in run.violations]
    photos = next(iter(run.results.values())).output.get("photos", {})
    out["receipts"] = [
        {**r, "photo_sha256": photos[r["view"]]["sha256"]} for r in receipts(out["tool_calls"])
    ]
    if args.overlay:
        wrong = _photo_overlay(args.photo, store, case_id, out["receipts"], args.overlay)
        if wrong:
            print(f"face: {wrong}", file=sys.stderr)
            return 2
        out["overlay"] = args.overlay
    print(json.dumps(out, indent=2))
    return 0 if run.grounded else 1


def _knee(args: argparse.Namespace):
    """(store, registry, backend) for Module B. --segmenter: a 3D U-Net run, else manual labels."""
    from orthoagent.agent.backends import KneeRuleBackend, OpenAICompatBackend
    from orthoagent.data.oaizib import ensure_cache
    from orthoagent.tools.knee_tools import (
        KneeCaseStore,
        OracleKneeSegmenter,
        build_knee_registry,
    )

    store = KneeCaseStore(str(ensure_cache(args.data_root, args.hub_dataset)))
    if args.segmenter:
        from orthoagent.tools.predictors import ModelKneeSegmenter

        seg = ModelKneeSegmenter(args.segmenter, device=args.device)
        seg.calibration = _model_calibration(args, seg.run_id)
    else:
        seg = OracleKneeSegmenter()
    backend = (
        KneeRuleBackend()
        if args.backend == "rule"
        else OpenAICompatBackend(args.base_url, args.model)
    )
    return store, _with_kl(args, build_knee_registry(store, seg)), backend


def cmd_export_onnx(args: argparse.Namespace) -> int:
    """T-067: a trained run -> ONNX files + manifest.json (D-044); prints the manifest."""
    from orthoagent.train.export import export_run

    variants = tuple(v.strip() for v in args.variants.split(",") if v.strip())
    print(json.dumps(export_run(args.run, args.out, variants=variants), indent=2))
    return 0


def cmd_onnx_check(args: argparse.Namespace) -> int:
    """T-067 (D-044): the same cases through PyTorch and the ONNX files, per variant: flipped
    decisions or statuses, moved numbers, raw-output gaps. Exit 0 when every variant passes."""
    from orthoagent.data.fracatlas import ensure_cache
    from orthoagent.evals.onnx_parity import (
        MAX_ABS_HEADS,
        MAX_D_ANGLE_DEG,
        compare_axes,
        compare_fracture,
    )
    from orthoagent.tools.xray_tools import FracAtlasCaseStore, GrazCaseStore

    fracture = bool(args.checkpoint or args.detector)
    if fracture == bool(args.axis_model):
        print("onnx-check: give --checkpoint/--detector or --axis-model", file=sys.stderr)
        return 2
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    runtime = {v: "onnx" if v == "fp32" else f"onnx-{v}" for v in variants}
    dataset = "fracatlas" if fracture else "grazpedwri"
    root, hub = _XRAY_DATA[dataset]
    root = str(ensure_cache(args.data_root or root, args.hub_dataset or hub))
    if fracture:
        ref = _predictor(args, "torch")[0]
        others = {v: _predictor(args, r)[0] for v, r in runtime.items()}
        store = FracAtlasCaseStore(root)
        ids, tool, cases = store.case_ids(args.split, args.n), "detect_fracture", args.split
        res = compare_fracture(ref, others, store, ids)
    else:
        from orthoagent.tools.predictors import ModelAxisSegmenter

        ref = ModelAxisSegmenter(args.axis_model, rel=args.axis_rel)
        others = {
            v: ModelAxisSegmenter(args.axis_model, rel=args.axis_rel, runtime=r)
            for v, r in runtime.items()
        }
        store = GrazCaseStore(root)
        fold = ref.cfg.data.fold if args.fold is None else args.fold
        fold = None if fold == "all" else int(fold)  # all: every labelled wrist
        ids = store.axis_case_ids(fold)[: args.n]
        tool, cases = "measure_angulation", f"fold {'all' if fold is None else fold}"
        res = compare_axes(ref, others, store, ids)
    if args.out:
        with open(args.out, "w") as f:
            for v, r in res.items():
                f.writelines(json.dumps({"variant": v, **row}) + "\n" for row in r["rows"])
    out = {
        tool: {v: r["summary"] for v, r in res.items()},
        "cases": f"{dataset} {cases}",
        "criteria": {"flips": 0, "max_abs_heads_fp32": MAX_ABS_HEADS,
                     "max_d_angle_deg": MAX_D_ANGLE_DEG},
    }  # fmt: skip
    print(json.dumps(out, indent=2))
    return 0 if all(r["summary"]["pass"] for r in res.values()) else 1


def _model_calibration(args: argparse.Namespace, run_id: str) -> dict | None:
    """A model run's calibration (T-048 knee thickness offsets, T-049 classifier temperature):
    --calibration PATH, or 'none', or configs/calibration/<run_id>.json if it exists."""
    choice = getattr(args, "calibration", None)
    if choice == "none":
        return None
    path = Path(choice) if choice else Path("configs/calibration") / f"{run_id}.json"
    if not path.exists():
        if choice:
            raise FileNotFoundError(path)
        return None
    cal = json.loads(path.read_text())
    if cal.get("run_id") != run_id:
        raise ValueError(f"{path} calibrates {cal.get('run_id')}, not {run_id}")
    return cal


def cmd_calibrate_thickness(args: argparse.Namespace) -> int:
    """T-048: fit the per-plate thickness bias on val rows; Bland-Altman before/after."""
    from orthoagent.evals.knee_eval import bland_altman, fit_thickness_offsets

    def rows(path: str) -> list[dict]:
        return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]

    val = rows(args.val)
    cal = fit_thickness_offsets(val, run_id=args.run_id, split="val")
    report = {"calibration": cal, "val": {}, "test": {}}
    for name, rs in (("val", val), ("test", rows(args.test) if args.test else None)):
        if rs is not None:
            report[name] = {
                "raw": bland_altman(rs, {}),
                "calibrated": bland_altman(rs, cal["mean_offset_mm"]),
            }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(cal, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if args.summary:
        Path(args.summary).write_text(json.dumps(report, indent=2) + "\n")
    return 0


def cmd_calibrate_classifier(args: argparse.Namespace) -> int:
    """T-049: fit a classifier run's temperature on val eval-model rows (fracture scores or KL
    logits); metrics before/after on val and, if given, test."""
    from orthoagent.evals.calibration import fit_classifier_calibration, report_metrics

    def rows(path: str) -> list[dict]:
        return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]

    val = rows(args.val)
    cal = fit_classifier_calibration(val, run_id=args.run_id, split="val")
    report: dict = {"calibration": cal}
    for name, rs in (("val", val), ("test", rows(args.test) if args.test else None)):
        if rs is not None:
            report[name] = report_metrics(rs, cal["temperature"])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(cal, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(report, indent=2) + "\n")
    return 0


def cmd_calibrate_ensemble(args: argparse.Namespace) -> int:
    """T-049: the D-016 ensemble's calibration: Platt on the fused val score, plus the val
    operating point (Youden) for its decision; metrics on val and, if given, test."""
    from orthoagent.evals.calibration import ensemble_report, fit_ensemble_calibration

    def rows(path: str) -> list[dict]:
        return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]

    cv, dv = rows(args.cls_val), rows(args.det_val)
    cal = fit_ensemble_calibration(cv, dv, run_id=args.run_id, split="val")
    report: dict = {"calibration": cal, "val": ensemble_report(cv, dv, cal)}
    if args.cls_test and args.det_test:
        report["test"] = ensemble_report(rows(args.cls_test), rows(args.det_test), cal)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(cal, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(report, indent=2) + "\n")
    return 0


def cmd_compare_auroc(args: argparse.Namespace) -> int:
    """DeLong paired AUROC test of two eval-model JSONLs on the same split, overall and by group."""
    from orthoagent.evals.compare import compare_rows

    def rows(path: str) -> list[dict]:
        return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]

    res = {"names": list(args.names), **compare_rows(rows(args.a), rows(args.b), by=args.by)}
    na, nb = args.names
    print(
        f"{'':24s} {'n':>4s} {'pos':>4s} {na:>8s} {nb:>8s} {'a - b':>7s} {'95% CI':>17s} {'p':>7s}"
    )

    def line(label: str, r: dict) -> None:
        if "note" in r:
            print(f"{label:24s} {r['n']:4d} {r['n_positive']:4d}  ({r['note']})")
            return
        ci = f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
        print(
            f"{label:24s} {r['n']:4d} {r['n_positive']:4d} {r['auroc_a']:8.3f} {r['auroc_b']:8.3f}"
            f" {r['delta']:+7.3f} {ci:>17s} {r['p']:7.3f}" + (" *" if "caution" in r else "")
        )

    line("overall", res["overall"])
    for g in args.by:
        for v, r in res[f"by_{g}"].items():
            line(f"{g}={v}", r)
    print("* fewer than 10 positives or negatives: p and CI only indicative")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    return 0


def _with_kl(args: argparse.Namespace, reg):
    """Add kl_grade (knee X-rays, T-044) when the KL cache is available (local or on the Hub)."""
    from orthoagent.data.kneekl import ensure_cache
    from orthoagent.tools.knee_tools import KneeXrayStore, OracleKLGrader, build_kl_registry
    from orthoagent.tools.registry import merge_registries

    try:
        root = ensure_cache(args.kl_root, args.kl_hub)
    except Exception as e:  # noqa: BLE001 - knee MRI tools still work without it
        print(f"[kl_grade unavailable: {type(e).__name__}: {e}]", file=sys.stderr)
        return reg
    if args.kl_grader:
        from orthoagent.tools.predictors import ModelKLGrader

        grader = ModelKLGrader(args.kl_grader, device=args.device)
        grader.calibration = _model_calibration(args, grader.run_id)  # T-049
    else:
        grader = OracleKLGrader()
    return merge_registries(reg, build_kl_registry(KneeXrayStore(str(root)), grader))


def cmd_knee_agent(args: argparse.Namespace) -> int:
    from orthoagent.agent.loop import KNEE_SYSTEM_PROMPT, run_agent
    from orthoagent.agent.report import KneeReport

    _, reg, backend = _knee(args)
    run = run_agent(
        backend,
        reg,
        f"Measure the cartilage thickness in knee MRI {args.case}.",
        system_prompt=KNEE_SYSTEM_PROMPT,
        report_model=KneeReport,
    )
    for r in run.results.values():
        print(f"tool {r.call_id} {r.tool}({r.args}) -> {json.dumps(r.for_llm())}")
    print(run.final_text)
    print(
        "GROUNDED" if run.grounded else f"NOT GROUNDED: {[v.model_dump() for v in run.violations]}"
    )
    return 0 if run.grounded else 1


def cmd_eval_knee_agent(args: argparse.Namespace) -> int:
    from orthoagent.evals.knee_eval import evaluate_knee_agent

    store, reg, backend = _knee(args)
    extra = {}
    if args.combined:  # T-046: X-ray tools offered too (as distractors), combined prompt
        from orthoagent.agent.loop import COMBINED_SYSTEM_PROMPT
        from orthoagent.agent.report import REPORT_MODELS
        from orthoagent.tools.registry import merge_registries
        from orthoagent.tools.xray_tools import (
            OracleFracturePredictor,
            OracleFragmentSegmenter,
            SyntheticCaseStore,
            build_xray_registry,
        )

        xs = SyntheticCaseStore(size=64)
        knee_reg = reg
        reg = merge_registries(
            knee_reg,
            build_xray_registry(xs, OracleFracturePredictor(), OracleFragmentSegmenter()),
        )
        extra = {
            "system_prompt": COMBINED_SYSTEM_PROMPT,
            "report_model": REPORT_MODELS,
        }
    res = evaluate_knee_agent(
        backend, reg, store, n=args.n, split=args.split, out_jsonl=args.out, **extra
    )
    print(json.dumps(res, indent=2))
    if args.summary:
        Path(args.summary).write_text(json.dumps(res, indent=2) + "\n")
    return 0


def cmd_regrade(args: argparse.Namespace) -> int:
    from orthoagent.evals.scenarios import regrade, summarize_scenarios

    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines() if line.strip()]
    store, _ = _registry(args)
    new = regrade(rows, store)
    changed = sum(a["passed"] != b["passed"] for a, b in zip(rows, new, strict=True))
    res = {**summarize_scenarios(new, args.backend_name), "regraded_changed": changed}
    if args.out:
        Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in new))
    text = json.dumps(res, indent=2)
    if args.summary:
        Path(args.summary).write_text(text + "\n")
    print(text)
    return 0


def _knee_registry(args: argparse.Namespace):
    """Knee tools for --combined runs (cached on args: the 3D model loads once)."""
    if getattr(args, "_knee_reg_parts", None) is None:
        from orthoagent.data.oaizib import ensure_cache
        from orthoagent.tools.knee_tools import KneeCaseStore, OracleKneeSegmenter

        store = KneeCaseStore(str(ensure_cache(args.knee_root, args.knee_hub)))
        if args.segmenter:
            from orthoagent.tools.predictors import ModelKneeSegmenter

            seg = ModelKneeSegmenter(args.segmenter, device=args.device)
        else:
            seg = OracleKneeSegmenter()
        args._knee_reg_parts = (store, seg)
    from orthoagent.tools.knee_tools import build_knee_registry

    return _with_kl(args, build_knee_registry(*args._knee_reg_parts))


def _combined_registry(args: argparse.Namespace):
    from orthoagent.tools.registry import merge_registries

    return merge_registries(_registry(args)[1], _knee_registry(args))


def cmd_ask(args: argparse.Namespace) -> int:
    """T-046: one agent, both modules: the case id decides which tools it needs."""
    from orthoagent.agent.backends import OpenAICompatBackend, RouterRuleBackend
    from orthoagent.agent.loop import COMBINED_SYSTEM_PROMPT, run_agent
    from orthoagent.agent.report import REPORT_MODELS

    backend = (
        RouterRuleBackend()
        if args.backend == "rule"
        else OpenAICompatBackend(args.base_url, args.model)
    )
    run = run_agent(
        backend,
        _combined_registry(args),
        args.question or f"Please assess case {args.case}.",
        system_prompt=COMBINED_SYSTEM_PROMPT,
        report_model=REPORT_MODELS,
    )
    for r in run.results.values():
        print(f"tool {r.call_id} {r.tool}({r.args}) -> {json.dumps(r.for_llm())[:400]}")
    print(run.final_text)
    print(
        "GROUNDED" if run.grounded else f"NOT GROUNDED: {[v.model_dump() for v in run.violations]}"
    )
    return 0 if run.grounded else 1


def cmd_golden(args: argparse.Namespace) -> int:
    """T-068: the golden fixtures (tests/golden/): written from the code, or checked."""
    from orthoagent.evals import golden

    if args.check:
        problems = golden.check(args.out)
        for line in problems:
            print(line, file=sys.stderr)
        print(json.dumps({"golden": args.out, "current": not problems, "problems": len(problems)}))
        return 1 if problems else 0
    print(json.dumps({"golden": args.out, "cases": golden.write(args.out)}))
    return 0


def cmd_gate_redteam(args: argparse.Namespace) -> int:
    """T-077: crafted lies the gate must reject, honest reports it must accept."""
    from orthoagent.evals.gate_redteam import run

    summary = run(n=args.n, teacher=args.teacher)
    text = json.dumps(summary, indent=2)
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(text + "\n")
    print(text)
    return 0


def cmd_eval_scenarios(args: argparse.Namespace) -> int:
    from orthoagent.evals.scenarios import SCENARIOS, evaluate_scenarios

    store, _ = _registry(args)
    scen = tuple(args.scenarios.split(",")) if args.scenarios else SCENARIOS
    if getattr(_segmenter(args), "available", True):  # angulation exists: no such scenario
        scen = tuple(x for x in scen if x != "unavailable")
    combined = {}
    if args.combined:  # T-046: the knee tools are offered too, with the combined prompt
        from orthoagent.agent.backends import RouterRuleBackend
        from orthoagent.agent.loop import COMBINED_SYSTEM_PROMPT

        combined = {"system_prompt": COMBINED_SYSTEM_PROMPT}
    backend = RouterRuleBackend() if args.combined and args.backend == "rule" else _backend(args)
    res = evaluate_scenarios(
        backend,
        (lambda: _combined_registry(args)) if args.combined else (lambda: _registry(args)[1]),
        store,
        case_ids=store.case_ids(args.split, args.pool or None),
        scenarios=scen,
        per_scenario=args.per_scenario,
        seed=args.seed,
        out_jsonl=args.out,
        progress=(lambda line: print(line, flush=True)) if args.verbose else None,
        prompts=args.prompts,
        repeats=args.repeats,
        with_tools=args.with_tools,
        **combined,
    )
    print(json.dumps(res, indent=2))
    if args.summary:
        Path(args.summary).write_text(json.dumps(res, indent=2) + "\n")
    return 0


def cmd_sft_from_runs(args: argparse.Namespace) -> int:
    """T-039 (D-025): keep the passing, re-gated runs of a sampled student as SFT examples."""
    from orthoagent.evals.sft import examples_from_runs, write_dataset

    rows = [
        json.loads(line)
        for path in args.rows
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]
    import numpy as np

    from orthoagent.evals.sft import DATASET_CARD_RFT, mix_with_base, write_splits

    examples, stats = examples_from_runs(rows, max_per_request=args.max_per_request)
    if args.base_data:  # a round's training data: the teacher's + the filtered samples
        base = {
            name: [
                json.loads(x)
                for x in (Path(args.base_data) / f"{name}.jsonl").read_text().splitlines()
                if x.strip()
            ]
            for name in ("train", "val")
        }
        splits = mix_with_base(examples, base, val_frac=args.val_frac, seed=args.seed)
        stats["base_data"] = Path(args.base_data).name
        stats["base"] = {name: len(part) for name, part in base.items()}
        stats.update({name: len(part) for name, part in splits.items()})
        write_splits(splits, stats, args.out, card=DATASET_CARD_RFT)
    else:
        order = np.random.default_rng(args.seed).permutation(len(examples))  # val: random slice
        examples = [examples[int(i)] for i in order]
        write_dataset(examples, stats, args.out, val_frac=args.val_frac, card=DATASET_CARD_RFT)
    print(json.dumps(stats, indent=2))
    return 0


def cmd_eval_axis(args: argparse.Namespace) -> int:
    """T-026: angle error of axis runs (or the label oracle) against the D-023 labels, each on
    its own fold, for one or more post-processing variants (one forward pass per case). Several
    runs (folds 1-4) add `pooled`: the paper's aggregate over all their images."""
    from orthoagent.data.fracatlas import ensure_cache
    from orthoagent.data.fracture_axes import predicted_bones
    from orthoagent.evals.axis_eval import evaluate_axes, pool_summaries
    from orthoagent.tools.xray_tools import GrazCaseStore, OracleAxisSegmenter

    if len(args.run) > 1 and ("oracle" in args.run or args.fold is not None):
        raise SystemExit("several --run: model runs only, each scored on its own data.fold")
    store = GrazCaseStore(str(ensure_cache(args.data_root, args.hub_dataset)))
    results, rows_by_variant = [], {}
    sink = open(args.out, "w") if args.out else None  # noqa: SIM115 - closed below
    for run in args.run:
        fold, variants = args.fold, {}
        if run == "oracle":
            variants["oracle"] = OracleAxisSegmenter().bones
        else:
            from orthoagent.tools.predictors import ModelAxisSegmenter

            seg = ModelAxisSegmenter(run, device=args.device, runtime=args.runtime)
            fold = seg.cfg.data.fold if fold is None else fold
            probs: dict[str, object] = {}

            def prob(case, seg=seg, probs=probs):
                if case.case_id not in probs:
                    probs[case.case_id] = seg.probabilities(case)
                return probs[case.case_id]

            for r in args.rel:
                rel = None if r == "none" else float(r)
                variants[f"threshold={args.threshold},rel={r}"] = lambda case, rel=rel, prob=prob: (
                    predicted_bones(prob(case), args.threshold, rel)
                )
        ids = store.axis_case_ids(fold)
        res = {"run": run, "fold": fold, "n_cases": len(ids), "variants": {}}
        for name, fn in variants.items():
            r = evaluate_axes(fn, store, ids)
            res["variants"][name] = r["summary"]
            rows_by_variant.setdefault(name, []).append(r["rows"])
            for row in r["rows"] if sink else []:
                sink.write(json.dumps({"run": run, "fold": fold, "variant": name, **row}) + "\n")
        results.append(res)
    if sink:
        sink.close()
    out: dict = results[0]
    if len(results) > 1:
        out = {
            "runs": results,
            "pooled": {
                "folds": [r["fold"] for r in results],
                "n_cases": sum(r["n_cases"] for r in results),
                "variants": {k: pool_summaries(v) for k, v in rows_by_variant.items()},
            },
        }
    print(json.dumps(out, indent=2))
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(out, indent=2) + "\n")
    return 0


def cmd_sft_data(args: argparse.Namespace) -> int:
    from orthoagent.evals.sft import generate, write_dataset
    from orthoagent.tools.xray_tools import (
        OracleFracturePredictor,
        OracleFragmentSegmenter,
        SyntheticCaseStore,
        build_xray_registry,
    )

    synth = SyntheticCaseStore(size=args.size, seed=args.seed)

    def synth_reg():
        return build_xray_registry(synth, OracleFracturePredictor(), OracleFragmentSegmenter())

    sources = [("synthetic", synth, synth_reg)]
    if args.dataset == "fracatlas":  # real cases, tools backed by --checkpoint/--detector
        sources.append(("fracatlas", _store(args), lambda: _registry(args)[1]))
    examples, stats = generate(sources, n=args.n, split="train", seed=args.seed)
    write_dataset(examples, stats, args.out)
    print(json.dumps(stats, indent=2))
    return 0


def _mix_registry(knee_root: str, kl_root: str):
    """Every module's tools (oracles): what the multi-module student is offered (T-046)."""
    from orthoagent.tools.knee_tools import (
        KneeCaseStore,
        KneeXrayStore,
        OracleKLGrader,
        OracleKneeSegmenter,
        build_kl_registry,
        build_knee_registry,
    )
    from orthoagent.tools.registry import merge_registries
    from orthoagent.tools.xray_tools import (
        OracleFracturePredictor,
        OracleFragmentSegmenter,
        SyntheticCaseStore,
        build_xray_registry,
    )

    xs = SyntheticCaseStore(size=64)
    return merge_registries(
        build_xray_registry(xs, OracleFracturePredictor(), OracleFragmentSegmenter()),
        build_knee_registry(KneeCaseStore(knee_root), OracleKneeSegmenter()),
        build_kl_registry(KneeXrayStore(kl_root), OracleKLGrader()),
    )


def _knee_shard(job: tuple) -> tuple[list[dict], dict]:
    """One process's share of knee examples (module level: picklable for the process pool).
    prompt "combined": every module's tools + the combined prompt (v2); "knee": the knee tools
    + the knee prompt, as eval-knee-agent serves them (v3). v3 also widens the user turns."""
    from orthoagent.agent.loop import COMBINED_SYSTEM_PROMPT, KNEE_SYSTEM_PROMPT
    from orthoagent.agent.report import REPORT_MODELS, KneeReport
    from orthoagent.evals import sft

    kind, ids, knee_root, kl_root, unknown_every, seed, prompt, v3 = (*job, "combined", False)[:8]
    if prompt == "knee":
        from orthoagent.tools.knee_tools import (
            KneeCaseStore,
            KneeXrayStore,
            OracleKLGrader,
            OracleKneeSegmenter,
            build_kl_registry,
            build_knee_registry,
        )
        from orthoagent.tools.registry import merge_registries

        reg = merge_registries(
            build_knee_registry(KneeCaseStore(knee_root), OracleKneeSegmenter()),
            build_kl_registry(KneeXrayStore(kl_root), OracleKLGrader()),
        )
        system, model = KNEE_SYSTEM_PROMPT, KneeReport
    else:
        reg = _mix_registry(knee_root, kl_root)
        system, model = COMBINED_SYSTEM_PROMPT, REPORT_MODELS
    pool = None
    if v3:
        pool = sft.V3_KNEE_MRI_PROMPTS if kind == "oaizib" else sft.V3_KNEE_XR_PROMPTS
    ex, rej = sft.knee_examples(
        kind, ids, lambda: reg, system_prompt=system, report_model=model,
        unknown_every=unknown_every, seed=seed, prompt_name=prompt, prompts=pool,
    )  # fmt: skip
    return ex, dict(rej)


def cmd_sft_mix(args: argparse.Namespace) -> int:
    """SFT v2 (T-046): v1 X-ray examples re-posed under the combined prompt + knee examples.
    --v3 (T-038, D-025): every module prompt and the combined one, varied surface, n examples."""
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np

    from orthoagent.agent.loop import COMBINED_SYSTEM_PROMPT
    from orthoagent.data.kneekl import ensure_cache as kl_cache
    from orthoagent.data.oaizib import ensure_cache as knee_cache
    from orthoagent.evals import sft
    from orthoagent.tools.knee_tools import KneeCaseStore, KneeXrayStore

    knee_root = str(knee_cache(args.knee_root, args.knee_hub))
    kl_root = str(kl_cache(args.kl_root, args.kl_hub))
    schemas = _mix_registry(knee_root, kl_root).schemas()
    v1 = []
    for name in ("val", "train"):
        v1 += [json.loads(x) for x in (Path(args.base) / f"{name}.jsonl").read_text().splitlines()]
    rng = np.random.default_rng(args.seed)
    mri = KneeCaseStore(knee_root).case_ids("train", None)
    xr = KneeXrayStore(kl_root).case_ids("train")
    mri = [mri[i] for i in rng.permutation(len(mri))[: args.knee_mri]]
    xr = [xr[i] for i in rng.permutation(len(xr))[: args.knee_xr]]
    w = max(1, args.workers)
    # v3: alternate cases between the knee prompt (knee tools) and the combined one (all tools)
    prompts = (("knee", 0, 2), ("combined", 1, 2)) if args.v3 else (("combined", 0, 1),)
    jobs = []
    for prompt, start, step in prompts:
        sx, sm = xr[start::step], mri[start::step]
        jobs.append(("kneekl", sx, knee_root, kl_root, 12, args.seed, prompt, args.v3))
        jobs += [
            ("oaizib", sm[i::w], knee_root, kl_root, 12, args.seed + i, prompt, args.v3)
            for i in range(w)
        ]
    knee, rejected = [], Counter()
    with ProcessPoolExecutor(max_workers=w) as pool:
        for ex, rej in pool.map(_knee_shard, jobs):
            knee += ex
            rejected.update(rej)
    if args.v3:
        examples, stats = sft.build_v3(
            v1, knee, n=args.n, combined_prompt=COMBINED_SYSTEM_PROMPT, schemas=schemas,
            seed=args.seed,
        )  # fmt: skip
        stats = {"base": args.base, **stats, "rejected": dict(rejected)}
        sft.write_dataset(examples, stats, args.out, card=sft.DATASET_CARD_V3)
        print(json.dumps(stats, indent=2))
        return 0
    base = [sft.recombine(e, COMBINED_SYSTEM_PROMPT, schemas) for e in v1]
    examples = base + knee
    order = rng.permutation(len(examples))
    examples = [examples[i] for i in order]
    stats = {
        "n": len(examples),
        "base": args.base,
        "by_dataset": dict(Counter(e["meta"]["dataset"] for e in examples)),
        "by_scenario": dict(Counter(e["meta"]["scenario"] for e in examples)),
        "rejected": dict(rejected),
    }
    sft.write_dataset(examples, stats, args.out, card=sft.DATASET_CARD_V2)
    print(json.dumps(stats, indent=2))
    return 0


def cmd_eval_agent(args: argparse.Namespace) -> int:
    from orthoagent.evals.agent_eval import evaluate_agent

    store, reg = _registry(args)
    ids = None
    if getattr(args, "axis_fold", None) is not None:  # T-026: the D-023 cases of one fold
        if args.dataset != "grazpedwri":
            raise SystemExit("--axis-fold needs --dataset grazpedwri")
        ids = store.axis_case_ids(args.axis_fold)
    res = evaluate_agent(
        _backend(args), reg, store, n=args.n or None, split=args.split, case_ids=ids,
        out_jsonl=args.out,
    )  # fmt: skip
    print(json.dumps(res, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="orthoagent", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train from a YAML config")
    t.add_argument("--config", required=True)
    t.add_argument("--output-root", default=None)
    t.add_argument("--resume", choices=["auto", "never"], default="auto")
    t.add_argument("--stop-after", type=int, default=None, help="simulate preemption at step N")
    t.set_defaults(fn=cmd_train)

    s = sub.add_parser("smoke", help="CPU train + preempt + resume check")
    s.add_argument("--config", default="configs/fracture/cls_smoke.yaml")
    s.set_defaults(fn=cmd_smoke)

    b = sub.add_parser("bench", help="throughput of a config under a settings grid")
    b.add_argument("--config", required=True)
    b.add_argument(
        "--grid",
        action="append",
        default=[],
        help="axis=v1,v2 (repeatable; cartesian product). Axes: precision, num_workers, "
        "batch_size, channels_last, compile",
    )
    b.add_argument("--steps", type=int, default=50, help="timed steps per measurement")
    b.add_argument("--warmup", type=int, default=10, help="untimed steps first")
    b.add_argument("--out", default=None, help="append one JSON row per variant here")
    b.set_defaults(fn=cmd_bench)

    ct = sub.add_parser("calibrate-thickness", help="T-048: knee thickness bias fitted on val")
    ct.add_argument("--val", required=True, help="eval-knee per-volume JSONL on val")
    ct.add_argument("--test", default=None, help="same on test: Bland-Altman check only")
    ct.add_argument("--run-id", required=True)
    ct.add_argument("--out", default=None, help="write the calibration (configs/calibration/)")
    ct.add_argument("--summary", default=None)
    ct.set_defaults(fn=cmd_calibrate_thickness)

    cc = sub.add_parser("calibrate-classifier", help="T-049: classifier temperature fitted on val")
    cc.add_argument("--val", required=True, help="eval-model --out JSONL on val")
    cc.add_argument("--test", default=None, help="same on test: metrics only, never fitted")
    cc.add_argument("--run-id", required=True)
    cc.add_argument("--out", default=None, help="write the calibration (configs/calibration/)")
    cc.add_argument("--summary", default=None)
    cc.set_defaults(fn=cmd_calibrate_classifier)

    ce = sub.add_parser(
        "calibrate-ensemble", help="T-049: D-016 ensemble Platt calibration + val operating point"
    )
    ce.add_argument("--cls-val", required=True, help="eval-model --out JSONL, classifier, val")
    ce.add_argument("--det-val", required=True, help="the same for the detector")
    ce.add_argument("--cls-test", default=None, help="classifier on test: metrics only")
    ce.add_argument("--det-test", default=None, help="detector on test: metrics only")
    ce.add_argument("--run-id", required=True, help="<classifier run id>+<detector run id>")
    ce.add_argument("--out", default=None, help="write the calibration (configs/calibration/)")
    ce.add_argument("--summary", default=None)
    ce.set_defaults(fn=cmd_calibrate_ensemble)

    ca = sub.add_parser("compare-auroc", help="DeLong paired AUROC test of two eval-model runs")
    ca.add_argument("--a", required=True, help="eval-model --out JSONL of model A")
    ca.add_argument("--b", required=True, help="same split, model B")
    ca.add_argument("--names", nargs=2, default=["a", "b"], metavar=("A", "B"))
    ca.add_argument(
        "--by", nargs="*", default=["region", "view", "hardware"],
        choices=["region", "view", "hardware"],
    )  # fmt: skip
    ca.add_argument("--out", default=None, help="results JSON")
    ca.set_defaults(fn=cmd_compare_auroc)

    ea = sub.add_parser("eval-axis", help="T-026: fragment-axis angle error (D-023 labels)")
    ea.add_argument(
        "--run", required=True, nargs="+",
        help="axis run dir(s) or .pt, or 'oracle' (labels); several runs (folds 1-4) are pooled",
    )  # fmt: skip
    ea.add_argument("--fold", type=int, default=None, help="default: the run's data.fold")
    ea.add_argument("--threshold", type=float, default=0.5)
    ea.add_argument(
        "--rel", nargs="+", default=["none"],
        help="faint-fragment fallback(s): 'none' (the paper) or a fraction of the channel peak",
    )  # fmt: skip
    ea.add_argument("--data-root", default="data/grazpedwri-448")
    ea.add_argument("--hub-dataset", default="Zainul123/orthoagent-data/grazpedwri-448")
    ea.add_argument("--device", default="cpu")
    ea.add_argument("--runtime", choices=_RUNTIMES, default="torch", help="T-067")
    ea.add_argument("--out", default=None, help="per-case rows (JSONL)")
    ea.add_argument("--summary", default=None)
    ea.set_defaults(fn=cmd_eval_axis)

    ex = sub.add_parser("export-onnx", help="T-067: a trained run -> ONNX files + manifest")
    ex.add_argument("--run", required=True, help="run directory (its latest checkpoint)")
    ex.add_argument("--out", default=None, help="output directory (default: <run>/onnx)")
    ex.add_argument(
        "--variants", default="fp32,fp16w,int8w",
        help="comma list: fp32, fp16w (float16 weights), int8w (int8 weights)",
    )  # fmt: skip
    ex.set_defaults(fn=cmd_export_onnx)

    oc = sub.add_parser("onnx-check", help="T-067: PyTorch vs the ONNX files on real cases")
    oc.add_argument("--checkpoint", default=None, help="classifier run (+ --detector: D-016)")
    oc.add_argument("--detector", default=None, help="detector run")
    oc.add_argument("--threshold", type=float, default=None)
    oc.add_argument("--det-threshold", type=float, default=0.3)
    oc.add_argument("--calibration", default=None, help="model calibration JSON or none")
    oc.add_argument("--axis-model", default=None, help="axis run, scored on its D-023 fold")
    oc.add_argument("--axis-rel", type=float, default=None)
    oc.add_argument("--fold", default=None, help="axis fold, or 'all' (default: the run's own)")
    oc.add_argument("--variants", default="fp32", help="comma list of fp32, fp16w, int8w")
    oc.add_argument("--split", default="test", help="FracAtlas split for the fracture models")
    oc.add_argument("--n", type=int, default=None, help="the first N cases only")
    oc.add_argument("--data-root", default=None)
    oc.add_argument("--hub-dataset", default=None)
    oc.add_argument("--out", default=None, help="per-case rows (JSONL)")
    oc.set_defaults(fn=cmd_onnx_check)

    sm = sub.add_parser("sft-mix", help="SFT v2: v1 under the combined prompt + knee examples")
    sm.add_argument("--base", default="data/sft-v1")
    sm.add_argument("--out", default="data/sft-v2")
    sm.add_argument("--knee-mri", type=int, default=364, help="train MRIs (364 = all)")
    sm.add_argument("--knee-xr", type=int, default=800, help="train knee X-rays")
    sm.add_argument("--workers", type=int, default=3)
    sm.add_argument("--seed", type=int, default=0)
    sm.add_argument("--knee-root", default="data/oaizib-u8")
    sm.add_argument("--knee-hub", default="Zainul123/orthoagent-data/oaizib-u8")
    sm.add_argument("--kl-root", default="data/kneekl-224")
    sm.add_argument("--kl-hub", default="Zainul123/orthoagent-data/kneekl-224")
    sm.add_argument(
        "--v3", action="store_true",
        help="T-038: module + combined prompts, varied surface, re-gated (use --out data/sft-v3)",
    )  # fmt: skip
    sm.add_argument("--n", type=int, default=2000, help="--v3: examples to draw")
    sm.set_defaults(fn=cmd_sft_mix)

    pf = sub.add_parser("prep-fracatlas", help="build the FracAtlas uint8 cache")
    pf.add_argument("--src", required=True, help="unzipped FracAtlas/ folder")
    pf.add_argument("--out", default="data/fracatlas-448")
    pf.add_argument("--size", type=int, default=448)
    pf.add_argument("--split-file", default="configs/splits/fracatlas.json")
    pf.set_defaults(fn=cmd_prep_fracatlas)

    pg = sub.add_parser("prep-grazpedwri", help="build the GRAZPEDWRI-DX cache (T-022/T-026)")
    pg.add_argument("--src", default="data/raw/grazpedwri", help="dataset.csv + the figshare zips")
    pg.add_argument("--out", default="data/grazpedwri-448")
    pg.add_argument("--size", type=int, default=448)
    pg.add_argument("--split-file", default="configs/splits/grazpedwri.json")
    pg.add_argument(
        "--axes-repo",
        default="data/raw/rbpe",
        help="checkout of the D-023 labels (cloned at the pinned commit); '' = no axes",
    )
    pg.add_argument("--workers", type=int, default=4)
    pg.set_defaults(fn=cmd_prep_grazpedwri)

    pk = sub.add_parser("prep-kneekl", help="build the knee KL-grade X-ray cache (T-044)")
    pk.add_argument("--src", required=True, help="the Chen 2018 / Kaggle zip")
    pk.add_argument("--out", default="data/kneekl-224")
    pk.set_defaults(fn=cmd_prep_kneekl)

    em = sub.add_parser("eval-model", help="score a trained FracAtlas run on a split")
    em.add_argument("--run", required=True, help="run dir (runs/<id>) or checkpoint .pt")
    em.add_argument(
        "--split",
        default="val",
        choices=["train", "val", "test", "auto_test"],
        help="auto_test: knee KL only (the test patients, automatic crops; D-018)",
    )
    em.add_argument("--data-root", default=None, help="override the cache location")
    em.add_argument("--out", default=None, help="per-image JSONL")
    em.add_argument("--summary", default=None, help="summary JSON")
    em.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda"], help="auto: GPU if any"
    )
    em.set_defaults(fn=cmd_eval_model)

    ek = sub.add_parser("eval-knee", help="score a knee 3D segmentation run")
    ek.add_argument("--run", required=True)
    ek.add_argument("--split", default="val", choices=["train", "val", "test"])
    ek.add_argument("--limit", type=int, default=0, help="first N volumes (0 = all)")
    ek.add_argument("--data-root", default=None)
    ek.add_argument("--out", default=None)
    ek.add_argument("--summary", default=None)
    ek.set_defaults(fn=cmd_eval_knee)

    r = sub.add_parser("run-id", help="print the run id of a config")
    r.add_argument("--config", required=True)
    r.set_defaults(fn=cmd_run_id)

    y = sub.add_parser("synth", help="write a PNG grid of synthetic X-rays")
    y.add_argument("--out", default="synth.png")
    y.add_argument("--n", type=int, default=16)
    y.add_argument("--size", type=int, default=128)
    y.add_argument("--split", default="train")
    y.add_argument("--seed", type=int, default=0)
    y.set_defaults(fn=cmd_synth)

    def kl_args(q: argparse.ArgumentParser) -> None:
        q.add_argument("--kl-grader", default=None, help="KL classifier run (default: oracle)")
        q.add_argument("--kl-root", default="data/kneekl-224")
        q.add_argument("--kl-hub", default="Zainul123/orthoagent-data/kneekl-224")

    def agent_args(q: argparse.ArgumentParser) -> None:
        q.add_argument("--backend", choices=["rule", "openai"], default="rule")
        q.add_argument("--base-url", default="http://localhost:11434/v1")
        q.add_argument("--model", default="medgemma2-e4b")
        q.add_argument(
            "--temperature", type=float, default=0.0, help="LLM sampling (0 = greedy, evals)"
        )
        q.add_argument(
            "--checkpoint",
            default=None,
            help="run dir or .pt of a trained classifier (replaces the oracle)",
        )
        q.add_argument(
            "--threshold", type=float, default=None,
            help="decision threshold: classifier alone default 0.5; ensemble default the val "
            "operating point of its calibration file (else 0.5)",
        )  # fmt: skip
        q.add_argument("--detector", default=None, help="run dir of a trained CenterNet")
        q.add_argument("--det-threshold", type=float, default=0.3, help="detector threshold")
        q.add_argument(
            "--dataset", choices=["synthetic", "fracatlas", "grazpedwri"], default="synthetic"
        )
        q.add_argument("--data-root", default=None, help="cache dir (default data/<name>-448)")
        q.add_argument("--hub-dataset", default=None, help="HF cache used when it is missing")
        q.add_argument(
            "--axis-model", default=None,
            help="grazpedwri: axis run for measure_angulation (T-026), or 'oracle' (label axes)",
        )  # fmt: skip
        q.add_argument("--axis-rel", type=float, default=None, help="axis faint-fragment fallback")
        q.add_argument("--size", type=int, default=128)
        q.add_argument("--seed", type=int, default=0)
        # knee side, for --combined / ask (T-046)
        q.add_argument("--segmenter", default=None, help="3D U-Net run (default: manual labels)")
        q.add_argument("--calibration", default=None, help="model calibration JSON or none")
        q.add_argument("--device", default="cpu")
        q.add_argument("--knee-root", default="data/oaizib-u8")
        q.add_argument("--knee-hub", default="Zainul123/orthoagent-data/oaizib-u8")
        kl_args(q)

    tl = sub.add_parser("tools", help="print tool schemas")
    agent_args(tl)
    tl.set_defaults(fn=cmd_tools)

    mc = sub.add_parser("mcp", help="T-037: serve the tools + check_report over MCP stdio")
    agent_args(mc)
    mc.add_argument("--combined", action="store_true", help="knee tools too (both modules)")
    mc.set_defaults(fn=cmd_mcp)

    a = sub.add_parser("agent", help="run the agent on one case")
    a.add_argument("--case", default="synth-test-0001")
    agent_args(a)
    a.set_defaults(fn=cmd_agent)

    an = sub.add_parser(
        "analyze", help="T-060: one PNG/JPG/DICOM file through our models, tools and gate"
    )
    an.add_argument("file", help="an X-ray image file: PNG, JPG or DICOM (--extra dicom)")
    an.add_argument("--checkpoint", default=None, help="classifier run dir (T-021)")
    an.add_argument("--detector", default=None, help="CenterNet run dir (T-023)")
    an.add_argument(
        "--threshold", type=float, default=None,
        help="decision threshold (default: the model's or its calibration file's val point)",
    )  # fmt: skip
    an.add_argument("--det-threshold", type=float, default=0.3, help="detector threshold")
    an.add_argument(
        "--axis-model", default=None,
        help="axis run (T-026) for measure_angulation; only for wrist radiographs, which "
        "nothing checks yet (T-061)",
    )  # fmt: skip
    an.add_argument("--axis-rel", type=float, default=None, help="axis faint-fragment fallback")
    an.add_argument("--calibration", default=None, help="model calibration JSON or none")
    an.add_argument("--device", default="cpu")
    an.add_argument(
        "--runtime", choices=_RUNTIMES, default="torch",
        help="T-067: torch, or the ONNX files of export-onnx (onnx, onnx-fp16w, onnx-int8w)",
    )  # fmt: skip
    an.add_argument("--backend", choices=["rule", "openai"], default="rule")
    an.add_argument("--base-url", default="http://localhost:11434/v1")
    an.add_argument("--model", default="medgemma2-e4b")
    an.add_argument("--temperature", type=float, default=0.0)
    an.add_argument(
        "--overlay", default=None,
        help="T-062: write the receipts (boxes, axes, call ids) drawn on the file to this PNG",
    )  # fmt: skip
    an.set_defaults(fn=cmd_analyze)

    fa = sub.add_parser(
        "face", help="T-080: jaw profile of 3D heads predicted from photos (+ sleep-apnea score)"
    )
    fa.add_argument(
        "heads", nargs="+",
        help="head files (.npz) of ONE person from scripts/face/photo_to_head.py: side, front",
    )  # fmt: skip
    fa.add_argument("--reference", default=FACE_REFERENCE, help="reference table (T-080)")
    fa.add_argument("--photo", default=None, help="the photo one of the heads was made from")
    fa.add_argument("--overlay", default=None, help="write that photo with the lines to this PNG")
    fa.add_argument("--neck-cm", type=float, default=None, help="neck size, for the sleep score")
    fa.add_argument("--bmi", type=float, default=None, help="body mass index")
    fa.add_argument("--age", type=int, default=None, help="age in years")
    fa.add_argument("--sex", choices=["male", "female"], default=None)
    fa.add_argument("--snores", choices=["yes", "no"], default=None)
    fa.set_defaults(fn=cmd_face)

    def knee_args(q: argparse.ArgumentParser) -> None:
        q.add_argument("--backend", choices=["rule", "openai"], default="rule")
        q.add_argument("--base-url", default="http://localhost:11434/v1")
        q.add_argument("--model", default="medgemma2-e4b")
        q.add_argument(
            "--segmenter", default=None, help="3D U-Net run dir (default: manual labels)"
        )
        q.add_argument("--calibration", default=None, help="model calibration JSON or none")
        q.add_argument("--device", default="cpu")
        q.add_argument("--data-root", default="data/oaizib-u8")
        q.add_argument("--hub-dataset", default="Zainul123/orthoagent-data/oaizib-u8")
        kl_args(q)

    ak = sub.add_parser("ask", help="T-046: one agent for X-ray AND knee cases")
    ak.add_argument("--case", default="synth-test-0001")
    ak.add_argument("--question", default=None, help="free text (must contain the case id)")
    agent_args(ak)
    ak.set_defaults(fn=cmd_ask)

    rg = sub.add_parser("regrade", help="re-score stored eval-scenarios rows with the current gate")
    rg.add_argument("--rows", required=True)
    rg.add_argument("--backend-name", default="stored")
    rg.add_argument("--out", default=None)
    rg.add_argument("--summary", default=None)
    agent_args(rg)
    rg.set_defaults(fn=cmd_regrade)

    ka = sub.add_parser("knee-agent", help="run the knee agent (Module B) on one MRI")
    ka.add_argument("--case", default="oaizib_001")
    knee_args(ka)
    ka.set_defaults(fn=cmd_knee_agent)

    ke = sub.add_parser("eval-knee-agent", help="score the knee agent vs manual-label thickness")
    ke.add_argument("--n", type=int, default=10, help="cases (0 = the whole split)")
    ke.add_argument("--split", default="test")
    ke.add_argument("--out", default=None)
    ke.add_argument("--summary", default=None)
    ke.add_argument("--combined", action="store_true", help="T-046: X-ray tools offered too")
    knee_args(ke)
    ke.set_defaults(fn=cmd_eval_knee_agent)

    sd = sub.add_parser("sft-data", help="T-033 teacher trajectories for fine-tuning")
    sd.add_argument("--n", type=int, default=4000)
    sd.add_argument("--out", default="data/sft")
    agent_args(sd)
    sd.set_defaults(fn=cmd_sft_data)

    e = sub.add_parser("eval-agent", help="score an agent over N cases")
    e.add_argument("--n", type=int, default=50, help="cases (0 = the whole split)")
    e.add_argument("--split", default="test")
    e.add_argument("--out", default=None, help="per-case JSONL output")
    e.add_argument(
        "--axis-fold", type=int, default=None,
        help="grazpedwri: score the D-023 fragment-axis cases of this fold (T-026)",
    )  # fmt: skip
    agent_args(e)
    e.set_defaults(fn=cmd_eval_agent)

    gr = sub.add_parser("gate-redteam", help="T-077 red-team the grounding gate")
    gr.add_argument("--n", type=int, default=4, help="synthetic cases per base-run kind")
    gr.add_argument(
        "--teacher", action="append", default=[],
        help="glob of SFT JSONL rows that must stay grounded (repeatable; quote it)",
    )  # fmt: skip
    gr.add_argument("--summary", default=None, help="also write the summary JSON here")
    gr.set_defaults(fn=cmd_gate_redteam)

    go = sub.add_parser("golden", help="T-068 golden fixtures for the TypeScript port")
    go.add_argument("--out", default="tests/golden", help="the fixture folder")
    go.add_argument("--check", action="store_true", help="compare, write nothing; 1 = stale")
    go.set_defaults(fn=cmd_golden)

    es = sub.add_parser("eval-scenarios", help="T-032 harder agent eval")
    es.add_argument("--split", default="test")
    es.add_argument("--pool", type=int, default=200, help="cases to draw from (0 = whole split)")
    es.add_argument("--per-scenario", type=int, default=20)
    es.add_argument("--scenarios", default=None, help="comma list (default: all)")
    es.add_argument("--out", default=None, help="per-run JSONL")
    es.add_argument("--summary", default=None, help="summary JSON")
    es.add_argument("-v", "--verbose", action="store_true")
    es.add_argument("--combined", action="store_true", help="T-046: offer the knee tools too")
    es.add_argument(  # T-039: the harness as a sampler of training trajectories
        "--prompts", choices=["eval", "train"], default="eval",
        help="paraphrase/injection/distractor pools: eval, or the disjoint SFT pools (T-033)",
    )  # fmt: skip
    es.add_argument("--repeats", type=int, default=1, help="runs per picked case (sampling)")
    es.add_argument(
        "--with-tools", action="store_true", help="rows record the tool schemas offered (SFT)"
    )
    agent_args(es)
    es.set_defaults(fn=cmd_eval_scenarios)

    sr = sub.add_parser("sft-from-runs", help="T-039: passing eval-scenarios rows -> SFT data")
    sr.add_argument("--rows", nargs="+", required=True, help="eval-scenarios --with-tools JSONL")
    sr.add_argument("--out", required=True, help="dataset dir (train.jsonl, val.jsonl, stats)")
    sr.add_argument("--max-per-request", type=int, default=2)
    sr.add_argument(
        "--base-data", default=None, help="dataset dir (train/val.jsonl) to mix the samples into"
    )
    sr.add_argument("--val-frac", type=float, default=0.05)
    sr.add_argument("--seed", type=int, default=0)
    sr.set_defaults(fn=cmd_sft_from_runs)
    return p


if __name__ == "__main__":
    sys.exit(main())
