# Decisions (ADR log)

Each entry records the context, the decision, and what would make us revisit it. Add new entries
at the bottom with the next number. Don't edit old decisions; supersede them with a new entry.

## D-001: Standalone repo, not inside MedOS
**Context.** The MedOS monorepo (`~/LAB`) enforces strict rules: mypy strict, no randomness
outside its I/O layer (test-enforced) and hash-chained ledgers. ML training is randomness and
experimentation on every line.
**Decision.** orthoagent is its own repo. MedOS ideas we reuse as patterns, not imports:
deterministic gates (our grounding gate), pure-core vs edge, `never guess` statuses, and
Colab-for-GPU. A later export of meshes/reports into MedOS's `anatomy_model`/`viz_bundle` JSON
is possible (its three.js viewer `apps/labviz` could show our outputs).
**Revisit if** we want MedOS's viewer or workplace UI on top of orthoagent outputs. Then write an
exporter, still without merging repos.

## D-002: Replace the original 4-layer pelvic "TraumaTwin" plan with bone modules A → B
**Context.** The original plan started with 3D pelvic CT reduction (PENGWIN; data access after
the challenge unclear) and pelvic FEA (ligaments, sacroiliac joint contact; hard to validate).
That is the slowest path to learning training, and the CPU laptops can't carry the FEA dataset
generation.
**Decision.** Module A (2D fracture X-rays: FracAtlas, GRAZPEDWRI-DX) first for fast,
complete learning loops. Then Module B (3D knee MRI, OAI-ZIB: femur, tibia, cartilage) for real
GPU work. Physics moves to a later module built on module B meshes.
**Revisit if** PENGWIN data becomes easy to get and module A/B infrastructure is done. Then it
becomes "Module P", a 3D point-cloud reduction task on the same platform.

## D-003: Agents propose, tools compute, the grounding gate checks
**Context.** LLMs invent plausible numbers. Medical measurements must be traceable.
**Decision.** The LLM only selects tools and writes text. All numbers come from deterministic
tools over model outputs. `agent/grounding.py` rejects any report number that is not a
rounding of a tool-output number, plus ghost/failed evidence and contradictions.
**Revisit never** for numbers. The gate's rules can grow (units, ranges, laterality).

## D-004: Agent first, own models later (oracle tools)
**Context.** Waiting for trained models would block agent and eval work for weeks.
**Decision.** Every model-backed tool has an oracle implementation that reads ground truth. We
build and evaluate the full agent stack on oracles, then swap in our models one at a time. The
eval shows the accuracy each model costs.
**Revisit if** a module has no ground truth to build an oracle from. Then start with a simple
classical baseline instead.

## D-005: Fine-tune the LLM only when evals show where the base model fails
**Context.** Tool calling often works with prompting alone. Fine-tuning without an eval is guessing.
**Decision.** Order: rule baseline → base MedGemma 2 E4B via the OpenAI-compatible backend →
eval grid → fine-tune (QLoRA on Colab) only on the measured failure types → re-eval →
quantize/export.
**Revisit if** the base model already matches the rule baseline on the harder eval set
(T-032). Then spend the effort on perception models instead.

## D-006: Run id = config name + config hash; git SHA recorded per segment
**Context.** Kaggle and Colab sessions die. A different machine must find and resume the same
run. Bug fixes must not orphan a run.
**Decision.** `run_id = name-sha256(config minus output paths)[:8]`. `meta.json.segments[]`
records git SHA, host, device, world size, precision and torch version for every launch.
**Revisit if** we need sweeps with many runs per config. Then add an explicit `variant` field
to the config.

## D-007: Hugging Face Hub as the shared checkpoint store
**Context.** We need a free store reachable from Kaggle, Colab and both laptops, with a CLI and
large-file support. Google Drive works from Colab only, and Kaggle outputs are tied to one
kernel.
**Decision.** Private HF model repo (`<user>/orthoagent-runs`). Each run lives under
`<run_id>/`. We push the latest checkpoint + small files and delete pruned checkpoints
remotely. Token via `HF_TOKEN`.
**Revisit if** upload speed from Kaggle becomes a bottleneck for big 3D checkpoints. Then push
less often, or push model-only checkpoints between full ones.

## D-008: Own implementations for learning, off-the-shelf as baselines
**Context.** The learning goal says "from first principles". The usefulness goal says "match
the state of the art".
**Decision.** We write the training loop, detector head (CenterNet-style), U-Nets, tools and
agent loop ourselves. Off-the-shelf models (Ultralytics YOLO, nnU-Net, TotalSegmentator) run as
baselines on the same splits, so we always know how far our version is from strong defaults.
**Revisit per task.** If a baseline is far ahead and the learning is done, the baseline can
become the production tool.

## D-009: Development machine = the 16 GB laptop; the 8 GB / GeForce 940M laptop is a client
**Context.** The 8 GB machine already has ~5 GB in use. Local 4-bit LLM inference
(~5 GB for an E4B-class model), dataset preprocessing and the IDE do not fit next to each other.
The 940M (Maxwell, CUDA 11.4 driver) cannot run current CUDA PyTorch.
**Decision.** Phase 0 was built on the 8 GB machine (CPU only, fine). From T-010 on, all
development happens on the 16 GB laptop (clone from GitHub). GPU training is always
Kaggle/Colab.
**Revisit if** a local GPU appears.

## D-010: Python + PyTorch only; no C++ until profiling demands it
**Context.** C++/nanobind was considered for performance and for its learning value.
**Decision.** No C++ now. Add it only for a measured hot loop (likely candidates: 3D distance
transforms for cartilage thickness, mesh processing in module C), with a pure-Python reference
implementation kept for tests.

## D-011: Colab Pro via the `colab` CLI is the default GPU runner; Kaggle is secondary
**Context.** T-012 (2026-12-07): the Kaggle GPU kernel sat `QUEUED` for over an hour, the Kaggle
CLI cannot cancel it, and CLI-pushed Kaggle versions get no secrets (needs a click in the editor).
The user has Colab Pro (~200 compute units) and `google-colab-cli` drives a GPU VM end to end
from the laptop (new → upload → exec → stop), so an agent can run and babysit training itself.
**Decision.** Launch GPU runs on Colab through the CLI (RUNBOOK_CLOUD.md). Use Kaggle for free
T4x2 (DDP) runs and when Colab units run low. Both resume the same run from the HF Hub (D-007).
**Revisit if** Colab units run out or Kaggle's queue becomes reliable.

## D-012: New config fields are hashed only when set; throughput is measured by `bench`
**Context.** T-013 adds `train.channels_last` and `train.compile`. Hashing every field (D-006)
would change the run id of every existing config, orphaning runs on the Hub (e.g.
`cls-synth-gpu-0744136a`). Throughput needs many settings compared on one VM, which separate
training configs (one run id each) would make slow and wasteful of Colab units.
**Decision.** Fields added after runs exist go in `config._HASH_IF_SET` with their default: they
enter the hash only when they differ from it, so old configs keep their run id (tested). Execution
settings are compared with `orthoagent bench` (one process, many variants, no checkpoints); only
the winning settings go into a new training config.
**Revisit if** `_HASH_IF_SET` grows long; then version the hash scheme instead.
