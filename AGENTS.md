# AGENTS.md — orthoagent

Instructions for any AI coding agent (Claude Code, Codex, Gemini, Cursor, ...) or human
working in this repo. Read this file fully before touching anything.

## What this repo is (30 seconds)

**orthoagent** builds domain-specific AI agents for human bones. Each agent:
1. calls **perception models we train ourselves** (fracture detection, segmentation, ...),
2. turns their outputs into clinical numbers with **deterministic geometry tools**
   (angulation, cartilage thickness, ...),
3. writes a structured report that a **grounding gate** checks: every number must come from a
   tool call. The language model chooses and explains; it never invents a measurement.

Module A = fracture X-rays (2D). Module B = knee bone + cartilage (3D MRI). Module S = spine
X-rays (started). Module F = face photos (a side test, D-046). More bones later
(docs/VISION.md). Training runs on free Kaggle/Colab GPUs; laptops do code, tests and local
agent inference.

## Start every session like this

1. Read `docs/HANDOFF.md` — where we are, what is next, what is unverified.
2. Read only what the task needs:
   - `docs/SPEC.md` — phases, task table (T-xxx), acceptance criteria
   - `docs/ARCHITECTURE.md` — layers, import rules, data/agent/training flows, extension recipes
   - `docs/DECISIONS.md` — why things are the way they are (D-xxx). Don't relitigate without a new D-entry.
   - `docs/modules/A_fracture_xray.md`, `docs/modules/B_knee_mri.md`, `docs/modules/S_spine_xray.md`, `docs/modules/F_face_photo.md` — per-module design
   - `docs/RUNBOOK_CLOUD.md` — Kaggle/Colab/HF Hub workflow
   - `docs/DEPLOYMENT.md` — how people and agents use it: website (in-browser), local MCP, MedOS contracts (D-039)
   - `docs/LEARNING.md` — concept map (what each task teaches); `docs/GLOSSARY.md` — terms
   - `docs/IDEAS.md` — improvement backlog and future modules
   - `docs/PRIOR_ART.md` — what already exists outside this repo (reuse data/labels/protocols; D-024)
   - `docs/learn/STUDY_GUIDE.md` (beginner map) and `docs/learn/LOGBOOK.md` (session diary; rule 11)
   - `docs/reviews/` — dated direction reviews: where to go next and the reasoning behind it
3. Run `scripts/verify.sh -q` before changing code, so you know the baseline is green.

## Commands

| Command | What |
|---|---|
| `uv sync --extra torch` | install (CPU torch locally; Kaggle/Colab use their CUDA torch) |
| `scripts/verify.sh` | **the done-check**: ruff lint + format check + all tests (incl. 2-rank DDP on CPU) + smoke |
| `scripts/verify.sh -q` | same without the DDP test (~1.5 min on a 4-core laptop) |
| `uv run orthoagent smoke` | train → simulated preemption → resume → loss fell (~20 s CPU) |
| `uv run orthoagent train --config C.yaml [--stop-after N]` | train; resumes automatically |
| `uv run orthoagent agent --case synth-test-0002` | run the agent on one case (rule backend, oracle tools) |
| `uv run orthoagent agent --backend openai --model M --base-url URL` | same with a real LLM (Ollama/llama.cpp) |
| `uv run orthoagent analyze FILE --checkpoint runs/<cls> --detector runs/<det> [--overlay out.png]` | T-060: any PNG/JPG/DICOM (`--extra dicom`) through our models, the tools and the gate; JSON out; T-062: `--overlay` draws the receipts; T-067: `--runtime onnx` runs the ONNX files (no torch) |
| `uv run orthoagent export-onnx --run runs/<id>` | T-067: the run as ONNX files (`--extra onnx`): float32 + weight-only fp16/int8 + `manifest.json`, into `runs/<id>/onnx/` |
| `uv run orthoagent onnx-check --checkpoint runs/<cls> --detector runs/<det> --variants fp32,fp16w,int8w` | T-067: PyTorch vs the ONNX files on the real test split (`--axis-model runs/<axis>` for the angles); exit 0 = every variant passes D-044 |
| `uv run scripts/face/photo_to_head.py data/face/side.jpg data/face/front.jpg` | T-080: photos or a video of a face → 3D head files, a page to turn the head, an `.obj` (into `data/face/`; own environment, first run downloads 3.5 GB). Keep faces in `data/face/`: the repo is public and the rest of the folder is mirrored |
| `uv run orthoagent face HEAD.npz [HEAD.npz] [--photo P --overlay O.png] [--neck-cm N --bmi B --age A --sex S --snores yes]` | T-080: jaw profile with errors and percentiles, grounded report; the answers add the NoSAS sleep-apnea score |
| `uv run orthoagent golden [--check]` | T-068: write (or compare) `tests/golden/`, the input → output cases the TypeScript port must reproduce |
| `uv run orthoagent eval-agent --n 50 [--checkpoint runs/<id>]` | score an agent; `--checkpoint` swaps the oracle for our model |
| `uv run orthoagent synth --out s.png` | eyeball synthetic X-rays |
| `uv run orthoagent tools` | print the tool JSON schemas the LLM sees |
| `uv run orthoagent mcp [--combined]` | serve the tools + grounding gate over MCP stdio (`--extra mcp`; RUNBOOK) |
| `uv run orthoagent eval-axis --run runs/<id>` | T-026 fragment-axis angle error on the run's D-023 fold |
| `uv run orthoagent gate-redteam [--teacher 'data/sft-v*/*.jsonl']` | T-077: crafted lies the gate must reject, honest reports it must accept |
| `~/rsi-harness/plugin/bin/rsi status` | self-improvement loop (D-041): open round, budget, baseline; during a round, files frozen in `.rsi/project.toml` are off limits |
| `scripts/kaggle/push.sh C.yaml` | run a committed+pushed config on Kaggle |

## Engineering rules (how we work, not bureaucracy)

1. **Test first for behaviour.** New behaviour → failing test → code → green. Bug → regression test first.
2. **`scripts/verify.sh` green before every commit.** Never weaken a test to make it pass; fix the code or raise the test.
   GitHub repeats it on two clean machines for every pull request (T-082). Red there and green here is a real bug: find the cause.
3. **Respect the import layers** (ARCHITECTURE.md; enforced by `tests/test_architecture.py`).
   `tools/`, `agent/`, `evals/` must import without torch at module level.
4. **Numbers come from tools.** Agents/LLMs never compute or estimate measurements. A new
   clinical number = a new deterministic tool + tests + grounding coverage.
5. **Never guess.** Missing calibration, unreadable input, out-of-range → an explicit status
   (`UNCALIBRATED`, `NO_FRAGMENTS`, error) — never a plausible-looking number.
6. **One config = one experiment.** Configs are YAML in `configs/`; the config hash names the
   run (D-006). To change an experiment, copy the config; don't mutate one that has runs.
7. **Training must survive disconnects.** Anything new in the training loop that holds state
   (RNG, sampler, EMA weights, ...) must go into the checkpoint, and `test_resume_is_bit_exact`
   must stay green.
8. **Keep docs alive.** When you finish a task: update `docs/HANDOFF.md` (state + next),
   tick the task in `docs/SPEC.md`, add a D-entry for any real decision, add discovered ideas to
   `docs/IDEAS.md`. A future agent must be able to continue from the docs alone.
9. **Commits:** small, one task each, message `feat(T-0xx): ...` / `fix(T-0xx): ...` /
   `docs: ...`. Work on a branch; `main` stays green.
10. **Large files never in git**: datasets → `data/` or Kaggle Datasets / HF datasets;
    checkpoints → `runs/` + HF Hub (`core/store.py`).
11. **Teach and log.** The owner is learning from this project. After any session with real
    work: (a) add an entry on top of `docs/learn/LOGBOOK.md` (template at its bottom: TL;DR,
    what, why, how, new folders/files/architecture/infra, new words, next, 3 recall questions);
    (b) update `docs/learn/STUDY_GUIDE.md` where the map changed (directory map, flows, infra,
    "where we are", glossary Part 9 for every new term); (c) end the reply to the owner with a
    plain-language what / why / how explanation. Write for a reader who forgets and loses the
    thread: short chunks, TL;DR first, a diagram or analogy, no unexplained jargon.

## Repo map

```
src/orthoagent/
  core/       config (pydantic, hash → run id) · fsutil (atomic writes) · checkpoint · rng · metrics (JSONL) · store (HF Hub mirror)
  data/       synthetic.py (deterministic fracture X-rays + exact ground truth) · datasets.py (torch Datasets, batch contract) · head_file.py (the 3D head file of module F) · image_file.py (read one PNG/JPG/DICOM, explicit statuses) · letterbox.py (fit into a model's canvas, exact inverse)
  models/     classifier.py (TinyCNN, torchvision backbones)
  train/      trainer.py (AMP, grad accum, DDP, resumable) · sampler.py (resumable, rank-aware) · tasks.py (what to train) · export.py (a run → ONNX files)
  tools/      geometry.py (pure math) · spine.py (Cobb angles, pure math) · face.py (face profile, pure math) · face_tools.py (module F tool + refusals) · clinical.py (published scores: NoSAS) · registry.py (typed tools → JSON schemas) · xray_tools.py (Module A tools) · predictors.py (our models as tools; PyTorch or ONNX runtime) · heads.py (raw outputs → numbers, numpy) · receipts.py (geometry behind each number, drawn on the image)
  agent/      loop.py · backends.py (rule / scripted / OpenAI-compatible) · report.py (output contract) · grounding.py (the gate) · words.py (which words need a tool)
  evals/      agent_eval.py (agent vs ground truth) · onnx_parity.py (PyTorch vs ONNX, case by case) · golden.py (fixtures for the TS port)
  cli.py      `orthoagent ...`
configs/      YAML experiments (configs/fracture/, later configs/knee/)
scripts/      verify.sh · smoke.sh · kaggle/{push.sh, run.py} · face/ (Google's face model + the T-080 evaluation)
.github/      workflows/verify.yml: GitHub runs verify.sh on every pull request (T-082)
tests/        one file per area; test_architecture.py enforces layers; golden/ = the T-068 fixtures
docs/         see "Start every session" above
```
