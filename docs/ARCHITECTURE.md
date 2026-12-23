# Architecture

This document explains how orthoagent is put together and how to extend it. For why a choice was
made, see `DECISIONS.md` (D-xxx).

## 1. Layers and import rules

```
            ┌────────────────────────── cli.py ──────────────────────────┐
            │                                                             │
         evals ──────────► agent ──────────► tools ──────────► models    │
            │                                  │  └──────────► data      │
            └──────────────────────────────────┴──────────────► core ◄───┘
                                     train ──► models, data, core
```

| Package | May import | Purpose |
|---|---|---|
| `core` | nothing internal | config, run identity, atomic files, checkpoints, RNG, metrics, run stores |
| `data` | core | dataset generators/adapters; the per-task **batch contract** |
| `models` | core | network definitions only (no training logic) |
| `train` | core, data, models | generic trainer, resumable sampler, tasks (what to train) |
| `tools` | core, data, models | deterministic tools the agent can call; predictors wrapping our models |
| `agent` | core, tools | loop, backends, report contract, grounding gate |
| `evals` | core, data, tools, agent | score agents/models against ground truth |
| `cli` | everything | wiring only |

Enforced by `tests/test_architecture.py`, which also checks that `tools/`, `agent/`, `evals/`
and the light `core/` modules never import torch at module level. So the agent can run on a
machine with no ML stack: it talks to models through tools, and those tools import torch lazily.

## 2. Flow 1: training (laptop → cloud → laptop)

```
laptop                         GitHub                 Kaggle T4x2 / Colab L4·A100           HF Hub (private)
──────                         ──────                 ───────────────────────────           ────────────────
edit code + config
scripts/verify.sh (CPU) ──►  git push  ──► launcher clones exact SHA ──► orthoagent train ──► <run_id>/checkpoints/step_N.pt
                                            (scripts/kaggle/run.py)      --resume auto        <run_id>/latest.json, meta.json,
                                                                         │  ▲                  metrics.jsonl, config.yaml
                                                                         │  └── pulls run if not local
session dies ──────────────────────────────► relaunch anywhere ────────► resumes at last checkpoint
laptop: uv run orthoagent eval-agent --checkpoint runs/<run_id>   (after pulling the run)
```

**The done-check on a second machine (T-082, D-047).** `.github/workflows/verify.yml` runs all of
`scripts/verify.sh` on every pull request and on `main`, in two clean environments: the documented
install (`--extra torch`, Python 3.10) and every extra (Python 3.12), where a skipped test fails.

**Run identity (D-006).** `run_id = <config.name>-<sha256(config minus output paths)[:8]>`.
The same YAML always maps to the same run on every machine. That is how Kaggle can resume a
run that Colab started. Code version is not part of the id (a bug fix must be able to resume).
Each training segment records its git SHA, host, device, world size, precision and torch
version in `meta.json`.

**Run directory:**
```
runs/<run_id>/
  config.yaml                 the exact config (as validated)
  meta.json                   run id, config hash, segments[] (one per launch/resume)
  metrics.jsonl               one JSON line per log/eval step (pd.read_json(lines=True))
  checkpoints/step_XXXXXXXX.pt
  checkpoints/latest.json     {"file": ..., "step": ...}; written after the checkpoint, atomically
```

**What a checkpoint contains** (`train/trainer.py::_save`): model weights (unwrapped from
DDP), optimizer state, LR scheduler state, GradScaler state (fp16), optimizer step, RNG states
(python, numpy, torch, CUDA), run id, config hash, full config. On load, the config hash must
match or training refuses to continue.

**Why resume is bit-exact on CPU** (`tests/test_training.py::test_resume_is_bit_exact`):
- Data order is a pure function of (seed, epoch) via `ResumableSampler`, which can start mid-epoch.
- The DataLoader gets a private `torch.Generator`, so building a loader never consumes the
  global RNG. Otherwise dropout would depend on how many times we resumed.
- RNG state is restored last, after everything that might consume randomness during setup.
- Resume always happens at an optimizer-step boundary (`micro = step * grad_accum`).
On GPU, resume is exact up to non-deterministic CUDA kernels (`deterministic: false` in GPU
configs for speed).

**Checkpoint triggers:** every `ckpt_every_steps`, every `ckpt_every_minutes` (wall clock),
at `max_steps`, on SIGTERM (Kaggle/Colab shutdown), and at `--stop-after N` (tests). Under DDP,
ranks agree on every stop/save decision via all-reduce.

**Precision:** `fp16` on T4/P100 (with GradScaler), `bf16` on L4/A100 (no scaler). Requesting
`bf16` on a pre-Ampere GPU falls back to fp16. CPU always runs fp32.

**Multi-GPU:** launch with `torchrun --nproc_per_node=N` (the Kaggle launcher does this
automatically when it sees 2 GPUs). The trainer reads `WORLD_SIZE/RANK/LOCAL_RANK`, wraps the
model in DDP, splits data by rank, skips gradient sync on non-final accumulation micro-batches
(`no_sync`), and evaluates/saves only on rank 0. The same path runs on CPU with the gloo
backend in `test_ddp_two_processes_on_cpu`.

## 3. Flow 2: the agent

```
user: "Assess case X"
   │
   ▼
backend.chat(messages, tool_schemas) ──► tool_calls ──► ToolRegistry.call ──► ToolResult{call_id, output}
   ▲                                                                              │
   └──────────────────── tool messages (JSON outputs) ◄───────────────────────────┘
   │
   ▼  (no more tool calls)
final text ──► parse_report(text, ReportModel) ──► check_report (grounding gate) ──► AgentRun
```

- **Backends** (`agent/backends.py`) all implement `chat(messages, tools) -> AssistantTurn`:
  - `RuleBackend` (X-ray) / `KneeRuleBackend` (knee): deterministic baselines with no LLM. The
    floor any LLM agent must beat, and the teachers for SFT data (T-033).
  - `ScriptedBackend`: replays turns, for tests.
  - `OpenAICompatBackend`: any `/v1/chat/completions` server (Ollama, llama.cpp server, vLLM,
    LM Studio). Local MedGemma/Gemma and our fine-tuned model run through this.
- **Tools** (`tools/registry.py`): a name, a description, a pydantic params model and a
  function that returns a JSON dict. `schemas()` emits the OpenAI function format. `call()`
  validates arguments, never raises (errors come back as `ok=false` results) and assigns call
  ids. The loop puts the `call_id` inside each tool message's JSON content too, because chat
  templates (Gemma) drop `tool_call_id`, and the model must be able to cite it.
- **Report contracts** (`agent/report.py`): `FractureReport` (Module A) and `KneeReport`
  (Module B), both `{case_id, findings[], impression}`. Each finding cites `evidence` = the
  call_ids it used (a lone string is accepted as a one-item list, D-017). `run_agent` takes
  `system_prompt` and `report_model`, so one loop serves every module.
- **Grounding gate** (`agent/grounding.py`): generic over report contracts. Every numeric
  finding field (whatever its name) must be a rounding of a number
  in the cited tool outputs, and every number in the impression text must be a rounding of
  some tool number. `fracture_present` must not contradict the detector. The report must be about the case
  the user asked for (`CASE_MISMATCH`, T-031: no silent "correction" of a misspelt id). Cited calls must exist
  and must have succeeded. Inside the impression, a clause that names one measured bone or
  curve must state that one's value (`ENTITY_MISMATCH`, T-074).
  Words need a source too (T-083, D-049). Each text field of a finding declares where its value comes from
  (`json_schema_extra` in `report.py`: `from`, `about` or `place`). `agent/words.py` reads the impression
  clause by clause: a verdict must repeat a tool's answer, and a disease, an injury, a treatment or a body
  part must stand in a tool output (`UNGROUNDED_WORD`). Clauses that claim nothing ("not assessed") are
  skipped. English only. Violation codes are listed in the docstring of `grounding.py`.
- **Swappable components behind tools** (`tools/xray_tools.py`): `CaseStore` (where images
  come from), `FracturePredictor`, `FragmentSegmenter`. Oracles (ground truth) exist so the
  whole agent stack can be built and evaluated before the models exist (D-004).
  `tools/predictors.py` replaces the oracles with runs we trained: `ModelFracturePredictor`,
  `DetectorFracturePredictor`, `EnsemblePredictor` (mean probability, D-016).
- **Any image file** (T-060, D-042): `FileCaseStore` reads a PNG, JPG or DICOM with
  `data/image_file.read_image` and names the case `file-<sha256[:12]>`, never by its file
  name. An unreadable or unsupported file gets an explicit status instead of pixels.
  `orthoagent analyze <file>` runs it through our models, the tools and the gate.
- **Pixel frames.** A case image is either a dataset cache row (already letterboxed to the
  model's size; `Case.scale`/`pad_xy` map it to the original) or a file's original pixels
  (scale 1). Each model letterboxes the case image to its own input size
  (`data/letterbox.Letterbox`, the caches' recipe, exactly invertible) and maps its boxes and
  axes back, so a predictor's geometry is always in the case image's pixels.

  ```
  file pixels ──Letterbox.apply──► model input (S×S, or 1024×512 for a spine) ──model──► box / axes
       ▲                                                                                   │
       └───────────────────────── Letterbox.to_original (exact inverse) ◄─────────────────┘
  ```
- **Visual receipts** (T-062, D-043): `tools/receipts.receipts(tool_calls)` turns tool outputs
  into plain data: one box or line per measured number, in the file's pixels, labelled with the
  number and the call id the report cites. `render_overlay` draws them on the image with a
  caution footer (`analyze --overlay out.png`). The web canvas (T-069) and MedOS (T-071) draw
  the same list.
- **Two runtimes, one model** (T-067, D-044): the fracture classifier, the detector and the axis
  model run on PyTorch (`--runtime torch`, the checkpoint) or on ONNX Runtime (`--runtime onnx`,
  `onnx-fp16w`, `onnx-int8w`: the files `orthoagent export-onnx` writes, no torch needed). The
  runtime only runs the network; what comes before and after is shared, so the answers agree
  whenever the raw outputs do:
  ```
  case ─► letterbox ─► network ─► raw heads ─► tools/heads.py ─► probability, boxes, axes
                       PyTorch      heads(case)   softmax · sigmoid · CenterNet peaks
                       or ONNX                    (the browser port mirrors it, T-068)
  ```
  `train/export.py` writes `<run>/onnx/` (float32 + two weight-only variants + `manifest.json`
  with sha256; a file that does not match is refused). `evals/onnx_parity.py` behind
  `orthoagent onnx-check` runs real cases through both runtimes and counts flipped decisions,
  moved numbers and raw-output gaps.
- **Golden fixtures** (T-068, D-045): everything after the network is a pure function that a
  browser port can copy:
  - `tools/heads.py`: `detector_boxes`, `fuse_fracture`, `axis_bones`;
  - `tools/xray_tools.py`: `fracture_output`, `bone_output` (the tool fields, rounded);
  - `data/letterbox.py`, `data/fracture_axes.py`, `tools/geometry.py`, `tools/spine.py`.

  `evals/golden.py` (`orthoagent golden`) runs them on synthetic, seeded inputs and writes
  `tests/golden/<family>.json`. Each case holds its input, the expected output and a
  tolerance. `tests/test_golden.py` fails when the files no longer match the code, so Python
  stays the truth and the TypeScript port (T-069) must reproduce every case.
- **Knee tools** (`tools/knee_tools.py`): `KneeCaseStore` (OAIZIB cache) and a `KneeSegmenter`
  (`OracleKneeSegmenter` = manual labels, or `predictors.ModelKneeSegmenter` = our 3D U-Net).
  One segmentation per case is cached and shared by `segment_knee` and `cartilage_thickness`.
  Knee X-rays: `KneeXrayStore` (KL cache) + a `KLGrader` (`OracleKLGrader` or
  `predictors.ModelKLGrader`) behind `kl_grade` (`build_kl_registry`).
- **Spine geometry** (`tools/spine.py`, Phase 4): `cobb_angles(landmarks)`, Cobb angles from
  4 corners per vertebra, pure numpy; its agent tools come with T-054 (docs/modules/S_spine_xray.md).
- **Face photos** (T-080, D-046; docs/modules/F_face_photo.md). Google's model needs its own
  libraries, so it stays outside the package. A file is the border:
  ```
  photo / video ─► scripts/face/photo_to_head.py ─► head file (.npz) ─► tools/face_tools.py ─► FaceReport
                   Google GNM, own environment        data/head_file.py   tools/face.py (geometry)
                                                                          + configs/calibration/face-*.json
  ```
  - The head file holds the 3D head (mm, and its place on the photo), the turn, 24 points marked
    on a side photo with how unsure the model is of each, the model's name and the photo's hash.
  - `face_tools.read_view` turns one head file into a profile. The evaluation
    (`scripts/face/eval_ava.py`) scores this same function.
  - The reference table decides what is reported: a measurement that explained less than half of
    the real differences between 256 scanned people gets a status instead of a number.
  - `tools/clinical.py` holds the published scores (NoSAS). Input: answers. No image involved.
  - `orthoagent face` wires it: `FaceRuleBackend` → tools → `FaceReport` → gate → lines drawn on
    the photo (`tools/receipts.py`).
- **One agent for all modules** (T-046): `registry.merge_registries(...)` joins the X-ray and
  knee registries (a duplicate tool name raises), `COMBINED_SYSTEM_PROMPT` routes by case-id
  prefix, `parse_report(text, (FractureReport, KneeReport))` accepts either contract, and the
  rule teacher `RouterRuleBackend` dispatches to `RuleBackend` / `KneeRuleBackend`.

## 4. Flow 3: evaluation

- `evals/agent_eval.py` runs the X-ray agent over N cases (synthetic or FracAtlas) and reports
  grounded_rate, detection accuracy/sensitivity/specificity, angulation_mae_deg (where truth
  exists), mean_turns and violation_counts.
- `evals/scenarios.py` (T-032) stresses the agent: paraphrase, injection, tool_error,
  unknown_case, distractors, unavailable. Rows stream to JSONL with full trajectories.
  Summaries also report `duplicate_call_rate` and `mean_turns` (T-039: a pass/fail check
  cannot see wasted calls).
- `evals/gate_redteam.py` (T-077) tests the gate itself: the mutations in
  `evals/gate_redteam_cases.py` (append-only) turn correct runs into lies it must reject;
  honest re-phrasings and teacher rows must pass (`orthoagent gate-redteam`).
- Self-improvement (D-041): `.rsi/project.toml` names the guards and targets, and which eval
  files are frozen or append-only for the harness in `~/rsi-harness` (`rsi judge`).
- `evals/knee_eval.py` (T-045) compares the knee report's thickness with the same tool run on
  the manual labels (`--combined`: all modules' tools on offer, combined prompt).
- `evals/scenarios.regrade` re-scores stored trajectories under the current gate, so a gate fix
  never needs a GPU rerun (`orthoagent regrade`).
- LLM runs: `scripts/colab/llm_eval.sh REPO FILE TAG [--stages xray,knee,combined]` serves a
  GGUF with llama.cpp on a Colab GPU and pushes every result to the Hub (D-015).
- Fine-tuning (T-034/T-035, D-019): `scripts/sft/train_gemma4_qlora.py` (Unsloth QLoRA,
  tool-output spans masked by `evals/sft.train_spans`), wrapped end-to-end with GGUF export and
  base-vs-fine-tuned eval by `scripts/colab/sft_e2e.sh`.
The comparison grid that drives decisions:

| Backend \ tools | oracle tools | our models as tools |
|---|---|---|
| rule baseline | 1.0 / 1.0 / ~0.1° (sanity) | cost of our models alone |
| base LLM (MedGemma 2 E4B) | cost of the LLM's reasoning | full system |
| fine-tuned LLM | gain from fine-tuning | full system, target |

Fine-tuning is justified only when the "base LLM + oracle tools" cell is clearly below the rule
baseline (D-005).

## 5. Extension recipes

### Adding a dataset (e.g. FracAtlas)
1. `src/orthoagent/data/<name>.py`: an adapter that yields samples honouring the batch contract
   in `data/datasets.py` (classification: `image` float32 [1,H,W] in [0,1], `label` int64).
   Do resizing and normalization to [0,1] here.
2. Add the name to `DataConfig.name` (Literal) and route it in `build_*_datasets`.
3. Tests: a tiny fake folder in `tmp_path` that mimics the real layout. Never download in tests.
4. Document the layout, splits and caveats in the module doc.

### Adding a task (detection, segmentation, landmarks, 3D)
1. Implement the `Task` protocol in `train/tasks.py` (build_datasets, build_model, loss,
   evaluate), or in `train/tasks_<name>.py` if large. Register it in `build_task` and in
   `RunConfig.task`.
2. Model code goes in `models/`. The trainer does not change.
3. Add a `configs/<module>/<task>_smoke.yaml` and a resume test for the new task (copy
   `test_resume_is_bit_exact`).

### Adding a tool
1. Pure computation goes in `tools/geometry.py` (or a new pure module) with unit tests against
   hand-computed values.
2. The agent-facing wrapper goes in `tools/<module>_tools.py`: pydantic params, JSON output
   with rounded numbers, an explicit `status` for every non-OK case.
3. If the tool emits a new number, add it to the report contract and make sure grounding
   covers it. Add an eval metric for it.
4. If the tool answers a question in words (a grade, a side, yes/no), teach `agent/words.py` the question
   (`_claims`) and the answer (`_answers`), with lies in the red-team first.

### Adding a bone module
dataset adapter(s) + task(s) + tools + report contract + eval + `docs/modules/<X>.md`.
Everything else (trainer, cloud seam, registry, loop, gate, backends) is reused.

## 6. Known limits (honest list)

- **Grounded is not correct (D-037).** The gate checks that a number came from a tool, not that
  the tool was valid for the image. Until the input guard (T-061) exists, nothing refuses a
  chest X-ray, and routing uses the case-id prefix. `analyze <file>` (T-060) takes any file, so
  this gap is now real: on public files it gave grounded but wrong answers (IDEAS A-x16).
- **The gate reads numbers, not words** (measured 2026-12-23, IDEAS G-18). "No fracture is seen"
  passes on a case where the tool found one. No stored LLM report has done this (0 of 8,872),
  but nothing would stop it.
- A face photo shows skin. Module F reports profile numbers with their error, never a jaw
  diagnosis, and its reference group is 256 mostly young, lighter-skinned volunteers (D-046).
- Synthetic X-rays are bars on noise. They test plumbing and geometry, not clinical realism.
- Real-image angulation needs fragment masks or bone-axis landmarks. FracAtlas masks outline
  the fracture, not the fragments (see the module A doc, open problem A-1).
- Pixel distances are not millimetres on X-rays without a calibration marker. Tools return
  `UNCALIBRATED` instead of mm.
- The Kaggle launcher is written but not yet exercised live (Colab is the GPU workhorse; HubStore
  is verified live since T-012).
