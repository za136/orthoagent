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

## D-013: FracAtlas split = official fracture split + region-stratified negatives; uint8 cache
**Context.** FracAtlas ships an official train/valid/test split for its 719 fractured images
only (it is a localisation split). Classification needs negatives too. There are no patient
ids. Decoding JPEGs (some 2304x2880) on a 2-vCPU Colab VM starves the GPU (P-10).
**Decision.** Keep the official split for fractured images, so detection numbers compare with
the paper; split the 3,364 non-fractured images seeded (seed 0), stratified by body region, in
the official proportions (3259/465/359 images). The split lives in `configs/splits/fracatlas.json`
and is never regenerated. Images are decoded once into a letterboxed 448x448 uint8 cache (+ packed
masks, + boxes/polygons in cache pixels) mirrored as the private HF dataset
`Zainul123/orthoagent-data/fracatlas-448`. 59 truncated JPEGs (all non-fractured) get Pillow's
gray tail blanked, since a gray band would be a label shortcut. Reported numbers use the LAST
checkpoint (no best-on-val picking), threshold chosen on val (Youden), test scored once.
**Revisit if** patient ids appear (split by patient) or 448 px proves too coarse for small fractures.

## D-014: OAIZIB-CM split = dataset train/test + seeded 10% val; per-volume uint8 cache
**Context.** OAIZIB-CM has 404 train / 103 test volumes; we need a val set for in-training
Dice. Volumes are int16 with varying ranges.
**Decision.** val = seed-0 random 10% of train (40 cases), in `configs/splits/oaizib.json`. Each
volume is clipped at its 99.5th percentile and scaled to uint8 (per-volume normalisation), stored
as one .npy per case. Patches are cartilage-centred with probability 0.67; left-right flips are
allowed because a mirrored right knee is a valid left knee (medial stays medial).
**Revisit if** intensity normalisation hurts cross-site generalisation (use z-scoring instead).

## D-015: MedGemma 2 E4B (Q4 GGUF) on llama.cpp; LLM evals run on a Colab GPU
**Context.** T-030. MedGemma 2 (Gemma 4 architecture, 2026-12-01) is the target model. Google's
safetensors are gated (HAI-DEF terms, needs a click by the account owner); Unsloth's GGUF mirror
is not. On the 16 GB laptop (4 cores) the model runs at ~20 tok/s prompt and ~3.5 tok/s
generation, and it emits a reasoning trace before every tool call: 1-2 min per case, minutes
under CPU contention. Colab allows one session per GPU type at the same time (a T4 and an L4 ran
in parallel on 2026-12-07).
**Decision.** Runtime = llama.cpp `llama-server --jinja` (prebuilt binaries, no sudo, OpenAI
tool calls parsed from the GGUF's own template). The laptop proves the offline path; eval grids
run on a Colab GPU via `scripts/colab/llm_eval.sh` (reasoning on and off). This answers the open
question "which local runtime": llama.cpp.
**Revisit if** Ollama gains something we need (model management) or tool parsing breaks.

## D-016: the fracture tool fuses classifier and detector by mean probability
**Context.** T-025. The classifier (T-021) and the CenterNet detector (T-023) score fractures
about equally well (val AUROC 0.881 / 0.892) but fail on different images: the classifier
collapses on composite multi-view and mixed-region images, the detector does not.
**Decision.** `detect_fracture` with both models reports probability = mean(classifier
probability, detector peak score), with no tuned weights. Operating threshold 0.084 = Youden on
val. Val AUROC 0.910; test AUROC 0.933, sens 0.78 / spec 0.89 at the val threshold
(docs/experiments/T-023.md). The box comes from the detector and is reported only when the fused
score is positive. The rule was first noticed on test, then confirmed on val before adoption.
**Revisit if** a stacked/learned fusion or a single multi-task model beats it on val.

## D-017: lenient on report format, strict on report content
**Context.** T-031: base MedGemma 2's first failures cited the RIGHT call id, but as a string
(`"evidence": "c1"`) instead of a list. Counting that as "unparseable" measures JSON pedantry,
not grounding.
**Decision.** The report parser coerces a lone evidence string into a one-item list. Nothing else
is coerced: a wrong id, an invented or rounded-wrong number, a contradiction, or missing keys stay
violations. Eval rows store the full message trajectory, so any run can be re-graded offline
when the gate changes.
**Revisit if** another format slip shows up often: decide per case, always keeping content strict.

## D-018: knee KL grading uses the Chen 2018 dataset and its own split
**Context.** T-044 needs knee radiographs with Kellgren-Lawrence grades. The Chen 2018 dataset
(Mendeley, CC BY 4.0, from OAI; mirrored on Kaggle) has 224 px knee crops in train/val/test plus
an `auto_test` set cropped by the authors' detector.
**Decision.** Use it with its official split: no OAI patient appears in two of train/val/test
(checked on the 7-digit OAI id with the L/R suffix stripped; a first check that compared whole
file stems was wrong and was redone), so it is patient-level. Report test QWK (headline),
accuracy, MAE in grades and AUROC for KL>=2. `auto_test` is the SAME 811 test patients with
automatic crops: report it only as a crop-robustness check, never as independent test data. Plain cross-entropy first; ordinal losses come later, only if
QWK says they're worth it. Cache `data/kneekl-224`, mirrored at `Zainul123/orthoagent-data/kneekl-224`.
**Revisit if** we get OAI access directly (larger, multi-visit, needs a patient-level split).

## D-019: fine-tune Gemma 4 E4B-it (not MedGemma 2) as the student; mask tool outputs

**Context.** T-034 calls for QLoRA on the E4B agent model. MedGemma 2 E4B's safetensors are gated
behind Google's HAI-DEF terms, which only the account owner can accept. Third-party re-uploads
would get around that gate, so we don't use them. The base MedGemma 2 (GGUF) leaves a measurable
gap to the rule teacher on synthetic scenarios (2026-12-08: injection 17/20, tool_error 8/10 vs
the teacher's 100%), so D-005's "fine-tune only if the base underperforms" condition is met.

**Decision.** The student is `unsloth/gemma-4-E4B-it`: Apache-2.0, ungated, the same E4B size
and Gemma chat/tool template family. Recipe: Unsloth QLoRA (4-bit, r=16, language layers only),
trained on SFT v2 (`orthoagent sft-mix`: v1's 4000 X-ray trajectories re-posed under the
combined prompt with every module's tools, plus 397 knee-MRI and 867 knee-X-ray teacher runs; so
one student serves both modules, T-046), about one epoch (650 steps x 8). Labels cover only the model's own text: tool calls, the
`<|tool_response>` hand-over token and the final report. Gemma renders tool RESULTS inside the
model turn, so plain "train on responses" would teach the student to predict tool outputs, which
is exactly the fabrication the grounding gate exists to stop. Those spans are masked
(`evals/sft.train_spans`, tested on the real tokenizer). Checkpoints go to a private Hub repo
every 50 steps, so a lost VM resumes. The q4_k_m GGUF is evaluated with the same llm_eval.sh as
the base models. The comparison is: base Gemma 4 vs SFT Gemma 4 (the effect of our data), with
MedGemma 2 base as the medical-pretraining reference.

**Revisit** if the owner accepts the HAI-DEF terms: the same script trains MedGemma 2
(`--model`), with no other changes.

## D-020: triage of the external architecture review (2026-12-09)

**Context.** An outside review (Gemini, passed on by the owner; audited at the session-4 commit 2af793b)
raised five findings. Several were already fixed by session 5; each claim was checked against
the current code before acting. This entry records what we took, what we rejected and why, so
the points are not relitigated.

**Taken (T-036, each with a regression test).**
- Gate: `NO_EVIDENCE` (a finding must cite a tool call; an empty report = "cannot assess" stays
  allowed) and `UNIT_MISMATCH` (a number followed by mm/cm/deg/px must come from a tool key with
  that suffix). This generalises the proposed "no mm when UNCALIBRATED" rule. The proposed
  "require detect_fracture" was not taken: it is module-specific (knee agents never call it),
  and NO_EVIDENCE + CONTRADICTS_TOOL cover the hole. All 5001 SFT v2 rows and the stored
  MedGemma results pass unchanged.
- Eval and scenarios score the image over ALL findings (fractured if any says so), not
  `findings[0]`.
- `parse_report` drops `<think>` blocks and prefers the LAST valid report (a draft written first
  never wins); `OpenAICompatBackend` retries dropped connections and 429/5xx with backoff, not
  timeouts.
- `HubStore.push` = one atomic Hub commit (checkpoint + latest.json + pruning deletions). The
  old order (pointer first, one commit per file) survived only through the highest-step fallback.
- Colab `peek` reports STALLED after 60 min without a log write; `autostop` releases the VM.
- A warning when a run resumes with another GPU count (meta.json already recorded it).
- FracAtlas near-duplicate audit (docs/experiments/T-036.md): leakage real, numbers not inflated.

**Rejected or already done.**
- Flat number pool for fields: already field-bound since D-017 (`from` keys).
- `kill()` deadlock: `kill()` already appends `OA_EXIT 137`. The real gap was a HUNG job, now STALLED.
- `best.pt` by val metric: D-013 reports the LAST checkpoint on purpose (the FracAtlas val set is
  small; best-on-val picking is optimistic). Revisit only if val curves show late degradation.
- Class-weighted / focal loss: we report AUROC and sensitivity at 90% specificity, and the
  threshold is chosen on val (Youden), so "82% accuracy by predicting negative" cannot hide.
  It is a modelling knob for an experiment config, not a fix.
- Persistent DataLoader workers: the loader is rebuilt per epoch BECAUSE augmentation is a pure
  function of (seed, epoch, index) and set_epoch must reach the workers' dataset copy. A worker
  respawn per epoch costs about a second.
- Augmentation hook, letterboxing, GRAZPEDWRI as a controlled ablation: already in place
  (datasets.py set_epoch, D-013 cache, SPEC T-022 "measured gain (or not)").
- `channels_last` in evaluate(): affects speed only, and the val pass is small.
- Run lease (P-7): kept in IDEAS. Kaggle is no longer our GPU path (Colab, D-011), which removes
  the delayed-kernel scenario that motivated it.
- rclone client_id: we do not use rclone. `weights_only=False`: the runs repo is private and the
  loader comment already says never to load untrusted checkpoints.

**Revisit if** a new reviewer finding hits code this entry calls "already done": re-check the code, not this list.

## D-021: licence boundary: what is non-commercial

**Context.** Our sources have different licences: FracAtlas, Chen 2018 KL and our synthetic
data are CC BY 4.0, but OAIZIB-CM (knee MRI segmentation labels) is **CC BY-NC 4.0**.
Anything trained on it inherits the non-commercial restriction.

**Decision.** These artifacts are NON-COMMERCIAL and must not be used in paid client work:
the knee 3D U-Net (`knee-seg3d-*` runs), anything that uses its outputs as training data, SFT v2
(`Zainul123/orthoagent-sft/v2`, it contains OAIZIB-derived thickness trajectories), and the
student fine-tuned on it (`orthoagent-gemma4-e4b-sft-lora`, `...-gguf`). Commercially usable
(CC BY 4.0, with attribution): FracAtlas models, the KL classifier, SFT v1, and GRAZPEDWRI-DX
(T-022). The student base
model's own licence applies on top. Dataset cards (`data/*/README.md`) carry the licence. A new
dataset adds its licence there and here.

**Revisit if** a commercial use is planned: replace OAIZIB-CM (e.g. own labels or a permissive
knee MRI set) and rebuild SFT data from the permissive sources only (an "SFT v2-commercial" is a
`sft-mix` run without the knee MRI part).

## D-022: GGUF export without Unsloth (PEFT merge + pinned llama.cpp)

**Context.** T-034 trained 650/650 steps on the L4 (2026-12-09) and pushed the adapter to
`orthoagent-gemma4-e4b-sft-lora/final/`, then Unsloth's `save_pretrained_gguf` failed (it builds
llama.cpp from source at an unpinned version; the log was lost with the VM). The GGUF repo stayed
empty, so no eval ran.

**Decision.** `scripts/sft/export_gguf.py` does the export as a separate step that resumes from
the Hub: PEFT merges `final/` into the bf16 base (`unsloth/gemma-4-E4B-it`, the 16-bit twin of the
4-bit base trained on) on the CPU, then convert_hf_to_gguf.py from the source of the SAME llama.cpp
release that serves the eval (b13056, `scripts/colab/llama_install.sh`), then that release's
`llama-quantize` to Q4_K_M. It refuses to export unless every lora_B in the model equals the adapter
file's (L1 norm, per module): a key PEFT fails to map stays at its zero init and would silently
export the base model under the SFT name (checked on the meta device locally: 294/294 modules
map). "Nonzero" is not the test: Gemma 4 E4B's KV-shared layers 24-41 reuse earlier layers' K/V,
so their k/v LoRA never gets a gradient and is saved as zeros (36 of 294; the first export run
stopped on exactly that). Provenance
(adapter commit sha, base, llama.cpp tag) goes to `export.json` next to the GGUF.
`sft_e2e.sh REPO 0 ...` skips training and exports + evaluates the Hub adapter.

**Revisit if** the LoRA is retrained on a non-Gemma base: convert_hf_to_gguf must support it.

## D-023: real-image angulation uses the Lübeck GRAZPEDWRI-DX fragment-axis labels

**Context.** A-1/T-026 needs fragment axes on real radiographs. Our plan was to hand-label about
200 FracAtlas long bones with a labelling tool we would also have to build (P-6). The 2026 prior-art
audit (docs/PRIOR_ART.md) found Keuth et al. 2026 (arXiv 2606.04700,
github.com/multimodallearning/RobustBonePoseEstimation): oriented boxes for the proximal and distal
fragments of the radius and ulna on 231 GRAZPEDWRI-DX radiographs, labelled by one radiologist and
three paediatric surgeons, with a patient-grouped 5-fold split. Their best method is the one our
`measure_angulation` already uses: line masks → morphological cleaning → PCA. Mean error 4.10°
(median 3.05°); landmark regression 10.02°.

**Decision.** T-026 uses these labels. It does not make its own.
- The repo is pinned at commit `30c7df2`, which carries the 4 CVAT XMLs and the split CSV. We
  parse them as they are and never copy them into our git repo. The licence of the annotations is
  not stated, so they are used for private research only. Only the derived axis points, in our
  cache's pixel coordinates, go into the private Hub dataset, with attribution in its README.
- Protocol and metric are the paper's, so numbers compare:
  - axis = the midpoints of an oriented box's top and bottom edges;
  - angle per bone = arccos(|v_proximal · v_distal|) in degrees;
  - error per image = the mean |Δangle| over the bones that have labels;
  - folds 1-4 are reported (fold 0 was their HPO fold), each trained on the other four folds.
- We report coverage next to the error. Their evaluation skips a bone whose prediction is empty,
  and the agent must say NO_FRAGMENTS there instead.
- The images come from our GRAZPEDWRI-DX cache (T-022). The 231 images are patients of that
  dataset, so a T-022 pretrain that saw them as fracture-classification images has seen the
  pixels, not the axes. That is noted wherever the two are combined.

**Revisit if** the authors publish a licence that forbids this use, or we need long bones beyond
the forearm (then label FracAtlas tibia/femur: P-6 comes back).

## D-024: outcome of the prior-art audit (2026-12-10): what we adopt, what we keep building

**Context.** The owner asked to check GitHub, Kaggle and the literature so that we don't reinvent
wheels. Results and links are in docs/PRIOR_ART.md.

**Decision.**
- **Adopt data, labels and protocols.**
  - The Lübeck axis labels (D-023).
  - MCP as the way to offer our tools to other agents (T-037). Our loop stays the eval and SFT
    harness.
  - RSNA 2026 knee MRI (T-047), blocked until the owner accepts the Kaggle competition rules.
- **Baselines only, never shipped.**
  - SKELEX (MSK foundation model, CC BY-NC-ND 4.0) as a T-022 row. Because of ND, fine-tuned
    SKELEX weights are never pushed anywhere, not even to our private Hub.
  - The CC0 RSNA knee checkpoint, next to our own T-047 model.
- **Keep building ourselves**, because building it is the lesson and ours already works:
  - trainer, detector, U-Nets;
  - thickness tool (CartiMorph is MATLAB and NC);
  - agent loop and gate (MedRAX-style LangChain stacks add nothing for an offline 4B model).
- **Licence tiers** (extends D-021):
  - Research-only: SKELEX, the Lübeck labels (licence unstated) and anything trained on them.
  - Non-commercial: RSNA knee data and models trained on it.

**Revisit** when a new module starts: re-run the audit (PRIOR_ART.md says how) before writing code.

## D-025: LLM training path after SFT v2: prompt diversity first, then verifier-filtered sampling

**Context.** SFT v2 (D-019) trained 650 steps on one system prompt, the combined one. Under that
prompt it is grounded 0.97 on FracAtlas scenarios. Under the X-ray-only prompt it does no better
than base Gemma 4 (grounded 0.81 vs 0.84). On synthetic cases it is worse at unknown_case:
7/20 vs base 20/20. Its failure there is a "cannot assess" finding that cites the failed call
(FAILED_EVIDENCE), where the teacher writes no findings. The loss hit ~1e-5 by step 100
(G-9: templated teacher). So the student learned one prompt's surface form, not the behaviour.
The 2026 literature trains small tool agents with SFT and then RL against verifiers (PRIOR_ART.md).
Multi-turn GRPO for Gemma 4 tool calls is still broken in TRL/Unsloth (TRL #7503, #8521).

**Decision.**
1. **T-038, SFT v3.** Every teacher trajectory is posed under one of the module prompts or the
   combined prompt, drawn at random. User turns and report wording vary. Unknown-case and
   injection behaviour are weighted up. Training is short: about 200 steps, since v2 had
   converged by step 100.
2. **T-039, rejection-sampling fine-tuning.** Sample several trajectories per training request
   from the v3 student at temperature > 0. Keep only those the gate and the scenario check pass,
   and fine-tune on them. This is a verifier-filtered, on-policy step that works with today's
   tooling (STaR/ReST style).
3. **GRPO with the gate as the reward** is parked (IDEAS G-10) until Gemma 4 multi-turn tool
   GRPO works upstream.
4. **T-034 acceptance becomes per prompt.** The student must match or beat base on every
   scenario under every prompt it may be served with, not only under its training prompt.

**Revisit if** SFT v3 already matches the teacher everywhere: then skip T-039 and spend the GPU on
perception.

## D-026: T-026 design: one U-Net, four line channels, the paper's post-processing, honest coverage

**Context.** D-023 gives fragment-axis labels for 167 GRAZPEDWRI-DX wrists in the authors' 5-fold
patient split. Their method is a line-segmentation U-Net, then MorphCC (opening and closing r=1,
largest component), then PCA. It scores 4.10° mean / 3.05° median on folds 1-4; fold 0 was
their tuning fold. Their mean skips images where a fragment mask is empty.

**Decision.**
1. **Model.** Our ResNet18 U-Net (models/dense.py SegNet, ImageNet encoder) with four sigmoid
   channels: radius proximal/distal, ulna proximal/distal. Targets are the label axes drawn
   ~5 px wide after the augmentation warp. Loss is BCE + soft Dice per channel; lines cover
   ~1% of pixels. Augmentation is the classifier's (D-008 style), 3000 steps at bs 16, 448 px.
2. **Post-processing = the paper's, unchanged.** Threshold 0.5, MorphCC, PCA. It lives in
   data/fracture_axes.py (torch-free), so the training metric, `eval-axis` and the agent's
   measure_angulation run the same code. We also built a faint-fragment fallback (retry at a
   fraction of the channel peak) and tested it on fold 0 (dev). It changed nothing: every miss
   on fold 0 is an ulna with peak probability 0.00. So it stays off (rel=None).
3. **Protocol.** Settings are chosen on fold 0 only (also the authors' tuning fold). Folds 1-4
   run with identical configs and are reported against 4.10° / 3.05°. Coverage (labelled
   bones that got an angle) is reported per bone next to the mean, because the paper's mean
   hides misses. A missed bone in the tool is `NO_FRAGMENTS`, never a guess.
4. **Tool shape.** measure_angulation on GRAZ cases reports `bones: {radius, ulna}`, each with
   its own status, angle and axes in original pixels. The headline `angulation_deg` is the
   first measured bone (radius before ulna). Today's rule teacher and report contract keep one
   finding per case. Per-bone findings are IDEAS A-x14.

**Result on fold 0 (dev, 27 images):** mean 2.75°, median 1.44°, SD 2.68°. Coverage: radius
27/27, ulna 5/11 (5 of 6 misses are lateral views, where the ulna overlaps the radius).

**Revisit if** folds 1-4 come in far above fold 0, or the ulna misses matter clinically. Then try
a class-balanced ulna loss or a lateral-view flag (IDEAS A-x15).

## D-027: knee thickness calibration: a val-fitted per-plate offset on the mean, reported openly

**Context.** T-041's U-Net overestimates mean cartilage thickness by about 0.1 mm on every plate,
systematically. T-048 asked for a correction with |test bias| < 0.03 mm per plate.

**Decision.** The knee tool subtracts a per-plate offset, mean(pred − manual) over the 40 val
volumes, from `mean_mm` when the segmenter is the calibrated run. It reports `raw_mean_mm` and the
calibration next to it. Only the mean is corrected. The file is `configs/calibration/<run_id>.json`
(three numbers derived from OAIZIB-CM labels; non-commercial like the rest of Module B, D-021).

**Outcome (docs/experiments/T-048.md).** On test, |bias| falls from 0.10-0.13 mm to 0.02-0.04 mm
and MAE improves on every plate. The 0.03 mm target is met on the femoral plate only (medial
−0.040, lateral +0.034). The val offsets' own standard errors (0.017-0.033 mm) are as large as
the target, so T-048 stays 🟡. We do not loosen the criterion: certifying it needs more held-out
volumes.

**Revisit** with out-of-fold predictions on the train volumes (k-fold, GPU), which would cut the
offset SE about 3x.

## D-028: the gate checks bone attribution of angles (A-x14)

**Context.** On wrist cases, measure_angulation returns one angle per bone (`bones: {radius,
ulna}`, D-026). The gate grounded `angulation_deg` against any value under an `angulation_deg`
key at any depth. So a finding labelled "ulna" could cite the radius's angle and pass: the number
was real, the claim was wrong.

**Decision.**
- New gate rule **REGION_MISMATCH**. A finding's region may name a bone that a cited output
  measures per bone: radius/radial, ulna/ulnar, or any other key of `bones`. Then its
  `angulation_deg` must be a rounding of that bone's angle. A bone without fragments
  (NO_FRAGMENTS) has no angle to cite.
- A region that names no bone ("unspecified", "wrist") is still checked by value only, as before,
  because it claims no attribution.
- The rule teacher writes one finding per measured bone (region = bone) and lists each bone's
  angle in the impression. Its output on every other case is byte-identical to before (checked on
  41 synthetic trajectories), so SFT data v1-v3 stay reproducible.
- No tool or report description changed, so the schemas we serve still match the v3 training
  data (b7ddc8d).

**Not covered.** The impression text: the gate checks its numbers and units, not which bone a
sentence names.

## D-029: FracAtlas classifier keeps ImageNet init; GRAZPEDWRI-DX is not a pretraining source

**Context.** T-022 asked whether pretraining on 20,327 labelled paediatric wrist radiographs
(GRAZPEDWRI-DX) helps the FracAtlas fracture classifier. We used the T-021 recipe unchanged,
from GRAZ weights (val AUROC 0.985 on GRAZ), and scored test once.

**Result (docs/experiments/T-022.md, paired DeLong on 359 test images).** AUROC 0.882 vs 0.889
(Δ −0.007, 95% CI −0.041 … +0.027, p = 0.69). On hands Δ −0.019 (p = 0.22). GRAZ init converges
faster but to the same level.

**Decision.** Keep ImageNet init for the FracAtlas classifier. It is simpler and does not depend
on GRAZ. GRAZ stays for T-026 (angulation, mm calibration). We do not try more GRAZ-init variants
on FracAtlas: each one is another look at the same 63 test fractures.

**Revisit if** a larger backbone or joint (not sequential) training is planned. SKELEX (T-022's
research row) shows what a large MSK-pretrained encoder can do on this test set.

## D-030: detect_fracture reports a calibrated probability; decisions stay on the raw score

**Context.** Our classifiers are overconfident (T-049). The resnet18 gave 271 of 359 FracAtlas
test images p < 0.01, and 12 of them were fractured. The agent quotes `probability` in reports,
so it must mean what it says.

**Decision.**
- One temperature per classifier run, fitted on val (NLL), in `configs/calibration/<run_id>.json`.
  It is applied automatically when that run serves `detect_fracture` (`--calibration none`
  turns it off).
- The tool reports the calibrated `probability`, and also `raw_probability` and the
  `calibration` block. `fracture_present` is decided on the raw score, so `--threshold` keeps
  its meaning and every decision, sensitivity and AUROC number so far is unchanged. The
  ensemble (D-016) still fuses raw scores.
- An uncalibrated predictor's output is byte-identical to before. The oracle tools behind every
  SFT dataset and LLM eval are therefore unaffected, and no tool description changed (served
  schemas still match the v3 data).

**Result.** Test ECE: r18 0.063 → 0.034, convnext 0.069 → 0.022. NLL is about halved.

**Extended the same day to the knee KL grader** (5 grades): a multi-class T fitted on val
logits. `kl_grade` reports calibrated `probabilities` with `raw_probabilities` kept; the grade
(argmax) cannot move; the oracle grader's output is unchanged. Test top-label ECE 0.220 → 0.019.

**Not covered.** The fused ensemble score (IDEAS A-x9).

## D-031: LLM acceptance is noise-aware (decided before any SFT v3 result)

**Context.** T-034 and T-038 accepted a fine-tuned model only if it was "≥ the comparator in every
scenario × prompt cell". Cells have 20 cases, and many sit at 20/20. Take a model that is truly
better but fails 2% of the time: it keeps fifteen 20/20 cells perfect with probability
0.98^300 ≈ 0.2%. The rule rejects good models on one-case noise. Example: SFT v2's
`unavailable` 19/20 vs 20/20.

**Decision (`evals/acceptance.py`; `llm_table.py --compare COMPARATOR CANDIDATE [--only S]`).**
- A **regression** is a cell where the candidate's pass rate is more than 10 points below the
  comparator's. With n = 20 that is a drop of 3 or more cases.
- **Accept** = no regression in any shared cell, and a pooled pass rate (all shared cells) ≥
  the comparator's.
- T-034 and T-038 use this rule. T-038 requires ACCEPT vs base, and no regression vs SFT v2 on
  the combined-prompt cells (`--only combined`).
- A false regression from noise alone is unlikely. For a cell at a true 98% pass rate, losing 3+
  of 20 has probability 0.7%.

**Check.** On the existing results SFT v2 is still REJECTED vs base, for its real failure: X-ray
prompt, synthetic unknown_case 7/20 vs 20/20. The rule tolerates noise, not regressions. Fixed
on 2026-12-10, while SFT v3 was still queued, so no result shaped it.

## D-032: the D-016 ensemble carries a val-fitted calibration file: Platt probability and its operating point

**Context.** D-016 fuses classifier and detector by the mean score and decides at 0.084 (Youden on
val). That threshold lived only in commands (`--threshold 0.0840`). Leaving it out meant 0.5 on
the fused score (val sensitivity 0.82 → 0.63), and every MCP client or agent call had to know
this. The fused score is also reported as `probability`, but it is not one: a "probability" of
0.10 is a flagged fracture, and such images are fractures about 28% of the time.

**Decision (T-049, `calibrate-ensemble`).** `configs/calibration/<cls run>+<det run>.json` is
fitted on val. It holds:
- Platt (a, b) for the reported probability. Two parameters, because the fused score is
  off-centre, which a temperature cannot fix.
- The Youden operating point on the raw fused score, which is the decision's default.

`detect_fracture` reports the calibrated probability, `raw_probability` (the fused score) and the
calibration block. The decision stays on the raw fused score (D-030). An explicit `--threshold`
still overrides. Without a file, behaviour is unchanged.

**Check.** The fitted threshold is 0.084, D-016's. T-025's test row is reproduced exactly
without `--threshold`. Test ECE 0.055 → 0.030.

**Revisit if** the ensemble's members change: a new run pair needs its own file.


## D-033: one RFT round = student samples on train cases, filtered, mixed into v3, retrained from base (decided before any v3 result)

**Context.** D-025 makes T-039 a rejection-sampling round after SFT v3. Prior work agrees on the
shape:
- STaR (Zelikman et al. 2022) and ReST-EM (Singh et al. 2023) fine-tune the base model again in
  every round on verifier-filtered samples of the current model. They do not continue training
  the last model, which overfits.
- RFT (Yuan et al. 2023) gains from distinct correct paths, not from more copies of one path.

Our verifier is the scenario check plus the grounding gate, the same as the eval's (T-032). So
the open questions were where to sample and how to keep the round from touching the eval.

**Decision (`scripts/colab/rft.sh`, `eval-scenarios --prompts train --repeats --with-tools
--temperature`, `sft-from-runs --base-data`).**
- **Sample:** the v3 GGUF, nothink as it is evaluated, temperature 0.8, 4 runs per request.
  Only TRAIN cases and the train-only prompt, injection and distractor pools (T-033). Four
  cells: the X-ray and the combined prompt × synthetic and FracAtlas.
- **Filter:** a run is kept if it passes its scenario and the re-run gate (`regate`). Runs that
  differ only in call ids count as one. At most 2 distinct runs per request.
- **Train:** on v3's data plus the kept runs, from the base model, for one epoch with v3's
  recipe (max-seq 2560). The round is named `rft1`; eval tag `gemma4-e4b-rft1`.
- **Accept (D-031's rule):** rft1 vs v3, every prompt, no regression and a pooled pass rate ≥
  v3's. Also rft1 vs base, under T-034's rule.
- **Not sampled:** the knee agent (`eval-knee-agent` has no sampling mode). SFT v2 was already
  20/20 on knee cells under both prompts.
- **Run only if** v3 falls short of the teacher (D-025). "Falls short" = a D-031 regression vs
  the rule teacher in some X-ray cell: 17/20 or fewer where the teacher has 20/20. If every cell
  is 18/20 or better, v3 matches the teacher within noise, and T-039 is skipped. The pooled
  criterion is not used here: the teacher's pooled rate is 1.0, so it would demand a perfect
  student.
- **Sample** only the scenarios with such a cell (`SCENARIOS=...`, under both prompts and both
  datasets). Other knobs: `PER_SCENARIO` 20, `REPEATS` 4.

**Revisit if** a weak cell's sample pass rate is near 0: there is nothing to keep, and RFT
cannot fix that cell. Up-weight teacher data for it instead (as v3 did for unknown_case).

## D-034: SFT v3's REJECT stands; its null-region slip is fixed by RFT filtering, not by loosening the contract

**Context.** SFT v3 fails D-031 against base and against SFT v2 (T-038.md). The breakdown shows
that 14 of its 18 combined-FracAtlas failures are a single formatting slip: `"region": null`
where the contract (`report.py`) needs a string. The teacher never writes null, and no prompt
says what an unknown region should be. Reading null as `"unspecified"` lifts v3's combined
FracAtlas score from 122/140 to 136/140, equal to v2. Two real behaviour gaps remain:
injection (16-17/20) and FracAtlas unknown_case under the X-ray prompt (7/20, a finding that
cites the failed call).

**Decision.**
1. **The verdict stands: REJECT.** We do not change the parser or the contract to accept a null
   region now. That might be a fine contract in general, but choosing it after seeing that it
   flips the result is the post-hoc move D-031 was written to stop.
2. **T-039 runs as D-033 says,** on every scenario that has an X-ray cell at 17/20 or below:
   `SCENARIOS=injection,unknown_case,paraphrase,unavailable,tool_error`. The scenario check plus
   the gate reject every null-region sample, so the kept data teaches `"unspecified"` with no
   change to the prompt or the contract.
3. **The prompt clarification is batched (IDEAS G-11).** "region: anatomical region or
   'unspecified', never null" goes into the next prompt version, with any other prompt change.
   Then the base / v2 / best-student grid is rerun once, so rows stay comparable.
4. **Stop rule (proposed; the owner decides).** If rft1 also fails D-031, stop LLM tuning. Serve
   SFT v2 with the combined prompt, the only prompt it fully passes and the one the vision
   serves (one model, every module). Then spend the GPU on perception and the next module.
   Taking this rule narrows D-025's "every prompt it may be served with" to the combined prompt,
   so it needs the owner's yes (docs/reviews/2026-12-14-direction.md).

**Revisit if** a new contract version is planned for other reasons. Then decide on nullable
`region` on its merits, before any model is scored with it.

## D-035: spine module data: AASCE labels once the licence is confirmed; no synthetic training data; patient-grouped split

**Context.** The 2026-12-14 direction review chose the spine (Cobb angle on frontal X-rays) as
module S. The prior-art audit (PRIOR_ART.md "Spine") found these sources:
- **AASCE 2019** has the right labels: 4 corners × 17 vertebrae, plus Cobb angles. But its
  official site refused automated access, the old SpineWeb host is reported down, and the
  licence is known only from a secondary source (PDDL 1.0). A Kaggle mirror holds the 481
  training images with labels and says "unknown".
- **Spinal-AI2024** is 20× larger, but synthetic (made by a generator trained on private
  radiographs), and it has no licence.

**Decision.**
1. **AASCE is the primary dataset, once the owner reads its licence** on
   aasce19.grand-challenge.org in a browser (or by writing to the organisers). Until then we
   download nothing. Images and labels never enter git or a public Hub repo, like the Lübeck
   labels (D-023).
2. **No synthetic training or test data from Spinal-AI2024.** Its realism was checked only
   against a private set we cannot see, it has no licence, and a test on generated images says
   nothing about real ones.
3. **Split by patient**, using the patient number in the AASCE file names, fixed in
   `configs/splits/` before any training. The test split is touched once (T-053).
4. **The Cobb definition is ours (T-050) and is checked against AASCE's own angles (T-051)**
   before any model is trained. If they disagree, we change the definition with a new D-entry,
   not the labels.

**Revisit if** the AASCE licence forbids research use. Then the CC BY 4.0 Mendeley "Vertebrae
for Scoliosis" set is checked for corner-level labels, or the module switches to BUU-LSPINE
(lumbar, form-gated).

## D-036: A-x15: new axis models train with unlabelled ulnae as "unknown"; the first look stays the headline

**Context.** T-026 A-x15 second look (folds 1-4, same images, last step). Leaving the ulna
channels out of the loss on wrists whose AO code names an unlabelled ulna fracture raised ulna
coverage from 10/30 to 18/30 (9 gained, 1 lost; sign test p ≈ 0.02). The radius error rose by
+0.23° (CI −0.14 … +0.64, p = 0.10) and one radius was missed (140 → 139). Our win over the
paper holds on medians and the Wilcoxon test (p = 0.02), but the mean difference's CI now
crosses zero.

**Decision.**
1. **The first-look numbers (3.51° / 2.20°, ulna 10/30) stay the reported T-026 result.** The
   second look was chosen after seeing fold 0 and is reported next to it, never instead of it
   (D-023).
2. **New axis models train with `data.axis_unlabelled: unknown`.** A missed bone becomes an
   explicit "not measured" status in the agent, so coverage is the bigger clinical cost: 8 more
   measured ulnae outweigh a radius shift we cannot tell from noise.
3. **Not tuned further on folds 1-4.** Per-bone model picking (radius from the first look, ulna
   from the second) or a threshold sweep would be chosen on the test folds. They need a fresh
   dev split first (IDEAS A-x15).

**Revisit if** a seed repeat of either setting shows the radius shift is real (> 0.3° with a CI
above zero), or a new dev split becomes available.

## D-037: Product direction: "measurements with receipts"; Phase 5 "first user" before more modules; the LLM is frozen after T-039

**Context.** The owner handed the direction to the agent ("think like a senior product builder
and architect"; non-commercial use). The review `docs/reviews/2026-12-14-product-direction.md`
found three gaps that matter more than any next model:
1. The system runs only on dataset case ids: no own image, no DICOM, no UI.
2. Its evidence is a JSON `call_id` that nobody can see.
3. The grounding gate checks where a number came from, not whether the tool was valid for the
   image. Nothing refuses a chest X-ray.

**Decision.**
1. **The niche is measurement, not detection.** We build angles and distances that clinicians
   now draw by hand, and we show the lines and boxes behind them, locally. Fracture angulation
   is the first, the Cobb angle is next, and limb alignment or hip indices come later.
2. **Phase 5 "first user" (T-060..T-065) runs now, in parallel with the spine (T-051..T-055).**
   Phase 5 is laptop work (an `analyze <file>` path, visual receipts, an input guard, a local
   app); the spine is GPU work. The spine's tools are built on the T-060 path, not on case ids
   alone.
3. **The input guard routes and refuses.** Module routing moves from the case-id prefix to the
   guard's output: `UNSUPPORTED_INPUT` before any measurement. The "never guess" rule starts
   at the input.
4. **Stop rule, as the owner delegated it (D-034 item 4): yes.** If rft1 fails D-031, serve SFT
   v2 with the combined prompt. Either way, no further fine-tuning round on the existing
   scenarios. LLM training resumes only for a new capability, first longitudinal comparison
   (T-066).
5. **Parked:** bigger encoders (T-022 showed no gain), the face/CBCT, the physics track, and
   knee MRI expansion beyond T-047.

**Revisit if** a clinician asks for a specific measurement (that request outranks this list),
the input guard cannot reach its refusal target, or the spine takes weeks rather than days.

## D-038: AASCE for non-commercial research use, on the owner's authorisation

**Context.** D-035 held all AASCE downloads until the owner confirmed the licence. On
2026-12-14 the owner stated that the project is non-commercial and authorised the use of
research resources. A secondary source reports the data as PDDL 1.0, and the challenge released
it for research.

**Decision.** We use AASCE (the Kaggle mirror of the 481 training images with landmarks and
angles, and the official release if it can be reached) for non-commercial research only.
Everything else in D-035 stands:
- images and labels never go in git or a public Hub repo, only in a private Hub dataset and
  `data/`;
- published results cite the challenge;
- the split is by patient.

If the official terms turn out to forbid this use, we delete the data and its derived weights,
and the spine switches datasets (D-035 "revisit").

## D-039: How people use it: in-browser inference on the website, local MCP for agents, contracts for MedOS; no public upload server

**Context.** The owner wants orthoagent usable on our website (people bring an X-ray and get it
detected and measured) and as an MCP server for MedOS. We read the owner's repos:
- `zainlabs-site` (Next.js on Vercel) already has an MCP endpoint, an assistant, and a 3D viewer
  that measures files locally in the browser. It allows no third-party requests and has a B2B
  lab/medical gate.
- `medos` is contracts-first (JSON Schema), has a ledger and the labviz viewer, and agents may
  draft and check but never actuate. Patient data never goes to Colab.

**Decision** (design: `docs/DEPLOYMENT.md`).
1. **The website runs our models in the visitor's browser** (ONNX Runtime Web, self-hosted
   WASM). The image never leaves the device. There is no public upload endpoint, and no remote
   MCP for image analysis.
2. **Agents use the local MCP server** (`orthoagent mcp`, stdio), extended with
   `open_image(path)`.
3. **MedOS gets contracts:** `bone_measurement`, `imaging_study` with DX/CR, a `radiograph`
   viz_bundle scene, written by `analyze --format medos`.
4. **Browser geometry is a TypeScript port held to the Python by golden fixtures.** Python stays
   the source of truth. We chose this over Pyodide: about 30 MB less to load, and the functions
   are small.
5. **No LLM on the public page (v1).** The rule report is enough for one image.
6. **Weights are public only when their training data allows it** (release register, T-072).
   The FracAtlas models: yes. The fragment-axis model: no, until the Lübeck authors agree
   (D-023).
7. **The intended purpose is a research and education demonstration**, aimed at professionals
   and learners. Before any patient-facing promotion, get a legal check (EU MDR: diagnostic
   software is a device whether paid or free).
8. **The local Gradio app (old T-063) is dropped.** The browser page plus the CLI cover it, so
   there is one surface fewer to maintain.

**Revisit if** a lab wants a self-hosted server (then a FastAPI service on their infrastructure,
MedOS D-005/D-007), browser inference is too slow on typical laptops (> 10 s), or the
in-browser approach fails a privacy review.

## D-040: Triage of the agy review (2026-12-14): four confirmed code issues fixed, its sound points become acceptance criteria, its clinically invalid features are parked; the axis model stays local during development

**Context.** Antigravity (agy) wrote `docs/reviews/2026-12-14-agy-feedback.md`. Claude checked
every code claim at the cited lines (`docs/reviews/2026-12-14-enterprise-lab-review.md` is the
other review of the day). The owner then decided that, while we are in development, we do
not ask the Lübeck authors for permission yet: nothing is sold or distributed.

**Decision.**
1. **Fixed now** (branch `fix/agy-review-cleanup`, each with a regression test):
   - `data/fracture_axes` used pixel corners while `line_masks` and `tools.geometry.fit_axis`
     use pixel centres. Endpoints were 0.5 px off; angles were unchanged. A parity test now
     holds the two implementations together, because `data/` may not import `tools/`.
   - `agent/report.REPORT_MODELS` is the one list of report contracts. MCP `check_report`
     hard-coded two of them and would have rejected `SpineReport`.
   - The knee volume dataset copies read-only memmap labels before handing them to torch.
2. **These become acceptance criteria** (SPEC updated):
   - T-060: a rectangular letterbox transform that maps back exactly; DICOM `MONOCHROME1`
     inversion, VOI LUT or p1–p99 windowing, `PixelSpacing` vs `ImagerPixelSpacing` as a
     spacing status, and an explicit status for compressed transfer syntaxes.
   - T-061: the gate code `UNCHECKED_INPUT`, and a hardware/implant flag (IDEAS A-x6).
   - T-064: difficulty-normalised split-conformal bands, not one flat quantile.
   - T-067: parity on the downstream geometry (|Δangle| < 0.25°, no status flips); no blind
     int8 on thin-line or heatmap heads.
   - New T-073: draggable receipts. New T-074: the gate checks entity attribution inside the
     impression text (before T-055). New T-075: grammar-constrained final report plus one
     bounded repair turn (IDEAS G-13), scored with and without the repair.
3. **Parked or rejected:**
   - F-3's wedge ratio is rejected on AASCE: the Genant grades need a lateral view, and AASCE
     is frontal only.
   - F-3's coronal balance and apical translation need C7 and the sacrum, but AASCE covers only
     T1–L5. Only apical-vertebra identification is valid.
   - F-1 (% shaft displacement) is not "free": it needs bone outlines, and our axis model
     predicts centre lines.
   - Parked until a clinician asks or a prior-art audit is done: F-2 (distal radius suite), F-4
     (calibration ball), F-6 (limb alignment, hip), F-9 (multi-view).
   - F-11 (shared trunk) is parked unless T-067 timings cross D-039's 10 s threshold.
   - The full `ModuleSpec` refactor and the `cli.py` split wait for the spine, the third module
     (`REPORT_MODELS` is the small step now).
4. **Licence, during development:**
   - The fragment-axis model is used locally (training, evals, CLI, MCP on our machines), as
     before.
   - The T-072 permission request is deferred until a public release is planned. The reason is
     distribution, not money: putting weights in a public browser build or on PyPI
     redistributes a model trained on labels whose licence is unstated (D-023), even for free.
     So the public page still loads only "yes" models.
   - The planned way out does not depend on anyone's answer: our own CC BY 4.0 axis labels on
     GRAZPEDWRI-DX, drawn with the T-073 canvas in labelling mode (IDEAS P-6), and scored
     locally against the Lübeck labels.

**Revisit if** a public release date is set (then send the T-072 request first), or our own
labels cannot reach the T-026 error level.

## D-041: Self-improvement (RSI) runs through a harness: pre-registered rounds, a deterministic judge, evals the improver cannot edit, a hash-chained ledger. T-039 is rejected, so SFT v2 is served

**Context.** The owner asked the project to improve itself ("invoke RSI") and for a harness
that other projects can reuse. T-039 had just shown the danger. Rejection sampling kept
samples that passed the gate but repeated tool calls, and fine-tuning amplified the habit:
160 of 400 eval runs repeat a call, and 12 runs never finish (docs/experiments/T-039.md). A
loop that improves against a verifier amplifies whatever the verifier cannot see. So every
round must be scored by checks that the round cannot change.

**Decision.**
1. **The harness** is `~/rsi-harness`: a separate local repo with the engine (`rsi`, Python
   standard library only), a Claude Code plugin (hooks, skills, agents) and a
   `grounded-agent` project template. It is not pushed yet. orthoagent keeps only
   `.rsi/project.toml`, the ledger, the baseline, the iteration records and the lessons.
2. **Pre-registered rounds.** Before any code, `rsi propose` commits the hypothesis, the kind
   and the target metrics on the work branch. The code goes on its own branch,
   `rsi/it-NNNN-*`.
3. **A deterministic judge.** `rsi judge` runs the done-check and every metric command. It
   compares them with the baseline as of the pre-registration commit and returns KEEP, REVERT
   or INCONCLUSIVE. No LLM decides.
4. **One kind per round.** An `eval` round may only raise the bar: new must-reject cases
   lower the target; must-accept cases may only grow. An `improve` round must move a target
   by its minimum effect while every guard holds. A round never does both, so a fix cannot
   arrive with a test written to fit it.
5. **Protected paths.**
   - Frozen during a round: `evals/acceptance.py` (D-031), `evals/scenarios.py`,
     `evals/gate_redteam.py`, `configs/splits/**` and `.rsi/**` (except `.rsi/state/`).
   - Append-only: `evals/gate_redteam_cases.py`.
   - Never committed: data, runs, weights, AASCE.
   - The judge reads the manifest from the base commit, so a round cannot loosen its own rules.
6. **Guards** (must not get worse):
   - the test count;
   - rule-agent scenario pass rate (minimum 1.0) and duplicate-call rate (maximum 0);
   - mean turns, the Module A grounded rate (minimum 1.0) and angulation MAE;
   - gate false rejects (0, including the 11,264 local teacher rows);
   - the sizes of the red-team suites.
   **Target:** `gate_catch_rate` (T-077).
7. **Budget.** 3 rounds per session; the loop stops after 2 reverts in a row. A human starts
   the next session.
8. **Ledger.** Each `.rsi/ledger.jsonl` entry carries the hash of the previous one;
   `rsi ledger verify` checks the whole chain.
9. **Pre-commit scan.** `rsi install-git-hook` scans every commit on this laptop: token
   patterns, the HF token's literal value and forbidden paths. It is local
   (`.git/hooks` is not versioned), so P-15 is only half done.
10. **T-039 is rejected** against v3, base and v2. Under D-037 item 4, SFT v2 with the
    combined prompt is served, and there are no more fine-tuning rounds.

**First session (2026-12-16):** three rounds, all KEEP.
- it-0001 (eval) added the T-074 cases.
- it-0002 (improve) added `ENTITY_MISMATCH`: red-team 134/152 → 152/152, still 0 false
  rejects.
- it-0003 (eval) pinned three holes found by attacking the new rule (T-079).

**Second session (2026-12-17):** three rounds, all KEEP. The owner said "keep going, make your
best judgement" before reviewing session 1, so session 2 runs on its own branch
(`rsi/session-20261217`, stacked on `feat/rsi-t074`) and can be reviewed apart.
- it-0004 (improve) closed T-079: 152/169 → 169/169.
- it-0005 (eval) pinned five holes found by attacking it-0004. Most are older than T-074:
  digits glued to a unit by a hyphen ('a 37.9-degree angulation') and '37.9º' (the ordinal
  sign typed for °) were never scanned, so invented numbers passed the base rule.
- it-0006 (improve) closed them: 169/231 → 231/231, 0 false rejects on 112 must-accept
  variants and 11,264 teacher rows.
- No stored LLM report (0 of 2,030) uses any of these forms, so no recorded LLM result changed.
- The harness lost lessons recorded after `rsi keep` from its report. Fixed in rsi-harness
  0.1.2 (branch `fix/report-lists-every-lesson`, local).
- Still open, measured: numbers as words ('thirty-seven degrees'), slash lists, and two honest
  phrasings the gate rejects (IDEAS G-16, G-17). The harness cannot pin a known false reject
  yet (IDEAS G-17).

**Revisit if** a human review rejects something the judge kept. That means a guard is
missing: add the guard, never override the judge. Revisit also if three rounds per session
proves too few or too many.

## D-042: T-060 file input: content-hash case ids, cache-parity reading, explicit refusals, and each model letterboxes for itself

**Context.** Until T-060 every entry point took dataset case ids only. `orthoagent analyze
<file>` must take any PNG, JPG or DICOM, feed the same tools, models and gate, and never guess
(rule 5). D-040 asked for a rectangular letterbox with an exact round trip and four DICOM
checks.

**Decision.**
1. **The case id is `file-` + the first 12 hex of the file's sha256, never its name.** File
   names often hold patient names, and the id reaches the language model, which may be a remote
   API, and the report. The same bytes always give the same id.
2. **Reading matches the training caches exactly** (`data/image_file.py`):
   - 8-bit images are converted with Pillow `convert("L")`, as the FracAtlas cache was.
   - 16-bit PNGs keep their own window, the top 8 bits of the depth they use, as the
     GRAZPEDWRI-DX cache did. A full-range file shifts by 8 and matches its cache; 12-bit data
     in a 16-bit file shifts by 4 instead of turning black.
   - The letterbox (`data/letterbox.py`) is the caches' recipe. Checked on the real files:
     4,024 of 4,024 readable FracAtlas JPEGs and 400 of 400 sampled GRAZ PNGs come out
     bit-identical to their cache rows.
   - No EXIF rotation, because the caches did not apply one either.
3. **What the file path refuses, and how.** Each failure gets an explicit status, never pixels:
   - `UNREADABLE`: not an image, or a broken file. A truncated JPEG is refused; the cache
     decoded such files and blanked the tail, but for a user's file that would be a guess.
     All 59 truncated FracAtlas JPEGs get this status.
   - `UNSUPPORTED_IMAGE`: multi-frame images, colour DICOM, non-square pixels (angles measured
     in pixels would be distorted).
   - `UNSUPPORTED_DICOM_COMPRESSION`: compressed DICOM that no installed decoder can read.
   - `DICOM_READER_MISSING`: a DICOM without pydicom installed. pydicom is the optional
     `dicom` extra; PNG and JPG need no extra.
   - `BLANK_IMAGE`: no contrast at all.
4. **DICOM pixels:**
   - The modality LUT (or slope and intercept) comes first.
   - Then the file's own VOI: the first window (LINEAR, LINEAR_EXACT or SIGMOID) or the VOI
     LUT sequence. With neither, a p1–p99 window, so that one saturated lead marker cannot
     crush the bone's contrast.
   - `MONOCHROME1` is inverted, so bone is always bright.
   - Only pixels and technical tags are read; patient tags never reach the result.
5. **Spacing status** (no X-ray tool reports millimetres yet; this is the contract for those
   that will):
   - `CALIBRATED_MM`: `PixelSpacing` with a calibration type of GEOMETRY or FIDUCIAL.
   - `APPROX_DETECTOR_MM`: `ImagerPixelSpacing` (the detector plane, so the anatomy appears
     5–15% magnified), or `PixelSpacing` of unknown calibration.
   - `UNCALIBRATED`: no spacing, as with every PNG and JPG.
6. **Each model letterboxes for itself, and predictors return geometry in the case's own
   pixels** (`predictors._model_input`):
   - A cache case is already at the model's size, so nothing changes for it.
   - A file case keeps its original pixels (scale 1), and each model maps its boxes and axes
     back to them.
   - The axis post-processing still runs at the model's size, where its thresholds were chosen.
   - `_check_size` is gone. A spine model can letterbox to 1024 × 512.
7. **`analyze` needs one of our models** (`--checkpoint` and/or `--detector`). Oracles need
   ground truth, and a file has none.
   - It covers Module A only. `--axis-model` is opt-in, because nothing checks yet that the
     file is a wrist.
   - It prints JSON with the image status, every tool call, the report, the gate verdict and a
     caution line.
   - Exit codes: 0 grounded, 1 not grounded, 2 refused.

**What the first real files showed** (public Wikimedia Commons images, used locally, not in git):
- The pipeline works and is fast: grounded reports in about 6 s of wall time on the laptop CPU,
  including model loading.
- It also showed the D-037 gap with real files:
  - A close-up photograph of a wrist film with a distal radius fracture came out "no fracture
    (probability 0.0322)".
  - A two-view composite (PA and lateral in one file) got "radius 6.53°" from a proximal axis
    in the lateral view and a distal axis in the PA view.
- Both are grounded, and both are wrong. T-061 must refuse both before any public page (IDEAS
  A-x16).

**Revisit if** a clinician needs EXIF orientation, colour or multi-frame DICOM, or the input
guard (T-061) shows that a different 16-bit rule serves real exports better.

## D-043: T-062 receipts are data first and a picture second; every picture carries the caution

**Context.** T-062 draws the geometry behind each number on the user's own image. The same
receipts will be drawn by the web page (T-069, a canvas) and by MedOS (T-071, a `viz_bundle`).

**Decision.**
1. **`tools/receipts.receipts(tool_calls)` returns plain data.** Each receipt holds the call id
   the report cites, a shape (`box` or `line`), its points in the image's original pixels, a
   label and the number it stands for. `render_overlay` is one way to draw them (Pillow); the
   web canvas and MedOS draw the same list.
2. **A number without geometry gets no receipt.** That covers a negative detection, a
   classifier alone (no box), `UNAVAILABLE`, `NO_FRAGMENTS` and a failed call. A receipt is
   never made up to fill a gap.
3. **The label is the number and its call id** ("radius 6.53° [r2]"), so the report, the JSON and
   the picture can be matched by eye. Labels are drawn after every line, so no line crosses a
   number.
4. **Every rendered image carries a footer:** "orthoagent research prototype, not for
   diagnosis", plus the colour legend when it fits. Images get shared without their context.

**What it showed at once:** on the public PA+lateral composite (D-042), the magenta distal axis
lands in the PA view and the cyan proximal axis in the lateral view. The wrong "radius 6.53°"
is visible without reading any JSON. That is what receipts are for.

**Revisit if** a clinician needs other shapes (points, arcs for the angle, endplates: T-054), or
the web canvas needs a different label layout.

## D-044: T-067 one model, two runtimes: the ONNX files are served only where real cases show no change; fp32 everywhere, fp16 weights for the axis model, no int8

**Context.** T-067 exports the served models to ONNX for the browser page (T-069/T-070, D-039)
and for machines without PyTorch (T-071). D-040 set the bar before any file existed: raw
outputs within 1e-3, the same decisions and statuses, angles within 0.25°, and no blind int8 on
heatmap or line heads.

**Decision.**
1. **The runtime only runs the network.** The letterbox before it and `tools/heads.py` after it
   (softmax, sigmoid, CenterNet peaks in numpy) are shared, so the two runtimes give the same
   answers whenever their raw outputs agree. Predictors take `runtime=` (`torch`, `onnx`,
   `onnx-fp16w`, `onnx-int8w`); the ONNX path never imports torch (a test blocks it). The
   PyTorch path moved its post-processing to numpy too: its tool outputs on the two public
   files are identical to before.
2. **Export:** `train/export.py` (`orthoagent export-onnx`) uses the dynamo exporter with opset 18,
   a fixed input `[1, 1, S, S]` and one self-contained file. The graphs hold only plain
   operations (Conv, Resize, MaxPool, Relu, Add, Concat, ...), which ONNX Runtime Web supports.
3. **A manifest with fingerprints.** `manifest.json` records the run, its config, the input and
   outputs, and per file its bytes, sha256 and max |Δ| against PyTorch. The runtime refuses a
   file whose sha256 differs (rule 5: it is not the model described).
4. **Only weight-only variants, and the heads stay float32.** `fp16w` stores weights as float16
   and `int8w` as int8 with one scale per output channel. Both turn back into float32 when the
   model loads, so the arithmetic is float32 and only the download shrinks. The layers that
   make the outputs (`kept_float`) are never converted; a model whose heads cannot be found is
   not quantised at all.
5. **A variant is served only if `onnx-check` passes on real cases.** The rule is the same
   cases through both runtimes, and the criteria are D-040's, set before the check: no flipped
   decision or status, angles within 0.25°, and for fp32 raw outputs within 1e-3. We do not move
   the bar after seeing a result.

**Results** (laptop CPU; the served classifier + detector ensemble at its calibrated operating
point on FracAtlas test, the fold-0 axis model on GRAZ):

| | fp32 | fp16w | int8w |
|---|---|---|---|
| sizes: classifier / detector / axis | 44.8 / 57.7 / 57.4 MB | 22.5 / 29.2 / 28.8 MB | 11.3 / 14.9 / 14.6 MB |
| fracture, 359 test cases | 0 flips, \|Δp\| ≤ 3e-6, boxes ≤ 3.1e-5 px, raw ≤ 8.6e-4 | **1 flip** | 3 flips, a box moved 44 px |
| axis, fold 0 (27 wrists, 34 bones) | 0 flips, angles identical | 0 flips, ≤ 0.021° | 1 flip, 0.53° |
| axis, all folds (167 wrists, 197 bones) | 0 flips, ≤ 0.0031° | 0 flips, ≤ 0.037° | 1 flip, 1.16° |
| network, median per image (4-core CPU) | cls 91, det 179, axis 167 ms | the same | slower (122-231 ms) |

- **Served:** the fp32 files for every model, and also the fp16w file for the axis model.
- **fp16w for the fracture models fails, by one case.** Its fused score was 0.08402 against a
  threshold of 0.08400. fp16w moved it to 0.08395 (the detector's peak 0.16804 → 0.16791). It is
  a coin-toss case, but the rule said zero flips, so fp16w is not served for detect_fracture.
- **int8w fails for both models.** Rounding every weight to 8 bits moves detector peaks enough to
  change answers (p_det 0.157 → 0.190 on one case). It is also slower: ONNX Runtime turns the
  weights back into float32 on every run.
- `analyze` on ONNX takes 2.4 s end to end against 6.1 s on PyTorch, mostly because it never
  imports torch. PyTorch on this laptop is 144 / 244 / 229 ms per network.
- **Browser timing moves to T-069,** where the worker exists. Native ONNX Runtime needs about
  0.27 s for classifier + detector, far below D-039's 10 s. WASM is typically a few times slower.

**Consequences.**
- The page's fracture models are fp32: 102.5 MB, loaded once, cached by the browser.
- The axis files stay local (D-040 licence); `runs/` is never in git.
- Follow-ups in IDEAS A-x18: a dead band around the threshold, pre-registered before the next
  check; classifier fp16w + detector fp32 (80 MB); static int8 with calibration data if the
  size must drop further.

**Revisit if** the browser timings cross D-039's 10 s, a pre-registered dead-band rule is
adopted, or a model with large MatMul layers (a ViT) is to be served: this code quantises only
Conv and Gemm weights.

## D-045: T-068 golden fixtures: Python writes the cases and the TypeScript port must match them; five traps pinned, axis endpoint order made canonical

**Context.** The page (T-069/T-070, D-039) re-implements in TypeScript everything after the
network: the letterbox, the heads, the fracture decision, the axis pipeline and Cobb angles.
D-039 chose a port plus fixtures over running our Python in the browser. Without fixtures, two
implementations drift apart without anyone noticing.

**Decision.**
1. **Python is the truth.** `evals/golden.py` (`orthoagent golden`) writes
   `tests/golden/<family>.json` from the code. `tests/test_golden.py` fails when the files no
   longer match. A change that moves a number regenerates them in the same commit, and the TS
   port follows.
2. **The fixtures:** seven families, 124 cases, 197 KB:
   - the families are rounding, letterbox, heads, fracture, axes, geometry and cobb;
   - each case is one line: name, function, args, expected, tol;
   - each family's `notes` give its semantics in words.
3. **The pass rule, `matches`:** the same structure; strings, booleans and null exactly;
   numbers within the case's absolute `tol`. The tolerances:
   - 0 for integers, rounded fields and masks;
   - 1e-12 for float64 arithmetic;
   - 1e-9 for geometry;
   - 1e-6 for angles through acos;
   - 2e-7 for the float32 sigmoid;
   - 1e-4 px for float32 box arithmetic.
4. **Inputs:** synthetic, seeded and the same on every platform. No `cos` or `sin` goes into an
   input, and float32 inputs are exact in float32. The generator reads no file (tested), so no
   dataset row can enter git (D-023).
5. **The post-processing became a spec.** It moved out of the predictor classes into pure
   functions:
   - `heads.detector_boxes`, `heads.fuse_fracture`, `heads.axis_bones`;
   - `xray_tools.fracture_output`, `xray_tools.bone_output` (the tool fields, rounded).

   On the two public X-rays, the tool outputs and reports did not change.
6. **The traps found while writing them**, now pinned by cases:
   - **Python's `round`** sends exact ties to even: 12.25 → 12.2, and `Letterbox.fit` rounds
     2.5 to 2. JavaScript's `toFixed` gives 12.3.
   - **numpy ≥ 2 compares a float32 array with a Python float in float32** (NEP 50). A pixel
     exactly at float32(rel · peak) counts; a float64 comparison drops it.
   - **scipy's erosion counts the outside of the image as off,** so the closing strips pixels
     on the image edge. And the opening runs before the closing: a hole near an edge bites off
     a corner, where the other order would fill it.
   - **Ties:** CenterNet peaks and the largest component go to the first in reading order;
     Cobb angles go to the top-most pair.
   - **The axis endpoint order came from LAPACK's eigenvector sign,** so it could differ
     between machines and in a port. Fixed, test first: the direction points down the image
     (right when exactly horizontal), so p0 is the upper end. Angles never depended on it.
7. **Every case that pins a trap asserts, in the generator, that it still shows the trap.** So a
   code change cannot make such a case pointless without failing.

**Not covered yet** (T-069 adds them when it needs them):
- the rule report's text, the receipts, and the DICOM pixel reader;
- end-to-end "image file → `analyze` JSON" with the real ONNX files. Those need the models, so
  they stay local.
- Pillow's resampler: the `letterbox.apply` cases expect exact uint8. T-069 either ports Pillow's
  fixed-point resampler or records the difference it accepts in a decision.
- An axis within about 1e-16 of horizontal can still flip its endpoint order between
  implementations. The fixtures avoid such axes.

**Revisit if** a tool changes its rounding or statuses (regenerate), a family needs inputs too big
for git (switch to binary float32 with a hash), or T-069 finds a tolerance too tight in a real
browser.

## D-046: T-080 face photos: measure on points marked on the photo, report only what 3D scans confirm, and no diagnosis from a face

**Context.** The owner asked to try two new face models (Google's, and Meta's "Muse") for what a
jaw surgeon does: underbite, chin and jaw, sleep apnea, looks. D-037 had parked the face. This
is a test on request, not a change of direction. Results: `docs/experiments/T-080.md`.

**Decision.**
1. **Google GNM is the face model** (Apache 2.0, runs on the laptop, trained on consented or
   synthetic data). It lives in `scripts/face/photo_to_head.py` with its own environment. Only a
   head file (`data/head_file.py`) crosses over, so the package gains no dependency.
2. **A side photo is measured on the points marked on it, not on the 3D head.** Against 256 scans
   the marked points explain 75% of the differences in chin angle, the 3D head 58%. The head
   still gives the scale, the turn and the open-mouth check. Front photos use the head: marked
   points added nothing there.
3. **A number is reported only if it explains at least half of the real differences between
   people** (the bar was set before the last 160 of the 256 people were measured), with its error and
   percentile from `configs/calibration/face-gnm3-gmr-vitl.json`. Everything else has a status.
4. **The tool describes, it does not diagnose.** `jaw_pattern` is the outer tenth of the
   reference group. There is no "class III" verdict, although a score looks possible (estimated
   AUC 0.93): the only patients we have are on X-rays, and their usual chin angle differs from the
   volunteers' by 6°. `bite` is always `NOT_VISIBLE`.
5. **Sleep apnea comes from five answers (NoSAS), never from the face.** No beauty score and no
   "after surgery" picture.
6. **The gate learned one word rule:** a text field of a finding that names its source keys must
   equal the tool's word from that key. Only the face report uses it so far (IDEAS G-18).
7. **Data stays local.** Photos, scans and per-person numbers live in `data/`. Git gets group
   statistics only.

**Considered and rejected.**
- **Muse:** no Muse model outputs a 3D face or skeleton with a real size.
- **SAM 3D Body (Meta):** gated, and its public code sets jaw and face to zero.
- **Sapiens2 (Meta):** its licence limits biometric and health use, so it saw synthetic heads only.
  From the front it flattens the chin like Google's model does.
- **Averaging the marked points with those of the mirrored photo:** no gain (84.8% both ways).
- **A second open-mouth check on the marked lips:** it would catch 20 instead of 19 of 24.

**Consequences.**
- The reference group is 256 volunteers, mostly under 35 and lighter-skinned. Percentiles mean
  "compared with them". The data is CC BY-NC: a commercial product needs its own group.
- New commands: `scripts/face/photo_to_head.py`, `orthoagent face`. New tools:
  `measure_face_profile`, `sleep_apnea_score` (the first of IDEAS M-1).
- First run downloads 3.5 GB into `~/.cache/gnm`.

**Revisit if** a dataset pairs face photos with jaw X-rays or sleep tests, a clinician asks for one
of these numbers, or the jaw X-ray module (T-081) starts: it would replace the photo for anything
that matters.

## D-047: T-082 GitHub runs the whole done-check on every pull request, in two clean environments; no new harness is built

**Context.** Since the move to the 16 GB laptop (T-010, 7 December), no other machine had run the tests
(project review, 2026-12-23). The owner then asked whether we need to build a harness and whether it would add value.

**Decision.**
1. **CI runs `scripts/verify.sh` itself,** not a copy of its steps, so the laptop and GitHub can
   never check different things (`.github/workflows/verify.yml`; on every pull request, whatever
   its base branch, and on `main`).
2. **Two environments, side by side:**
   - the documented install (`uv sync --locked --extra torch`) on Python 3.10, the oldest we
     promise: what a stranger gets;
   - every extra on Python 3.12, where a skipped test fails the job. A missing package must not
     look like a passed test.
3. **The actions are pinned to commit SHAs** and the job may only read the repo.
4. **`tests/test_public_repo.py`** checks that no tracked file is on the never-commit list of
   `.rsi/project.toml` or holds a token (the open half of P-15).
5. **No new harness** (recommendation; reasons and numbers in
   `docs/reviews/2026-12-23-harness-review.md`). The three we have stay. Worth adding: word checks in
   the gate (G-18) and one repair turn (T-075). Not worth it now: an agent framework, or more
   features in `rsi-harness` before a second project uses it.

**What the first run found.** With every extra, 528 tests passed and one failed; the same one failed on the
documented install. For a head without a fold between chin and neck, the last float digit decided between `NOT_FOUND` and a neck angle of
180°. GitHub's CPU rounded it differently from the laptop's. A fold must now be deeper than 0.001 mm
(`face.MIN_FOLD_MM`). No measured result changed.

**Consequences.**
- Red on GitHub and green on the laptop is a real bug, not noise: find the cause.
- #14 (the install fix) is part of this branch, because a clean machine needs it.
- Green is a condition for merging since 2026-12-23: `main` requires both checks, for the owner's account
  too, and GitHub refuses a push that contains a token (secret push protection). Both by the owner's yes.

**Revisit if** the run gets slower than about ten minutes, a test needs a GPU or licensed data, or one
of the review's "when to ask again" points happens.

## D-048: the code is under the Apache License 2.0; files made from other people's data keep their own terms

**Context.** The repo is public, but it had no licence, so legally nobody could reuse the code
(project review, 2026-12-23). The owner chose Apache 2.0 on 2026-12-23.

**Decision.**
1. **Code and documentation: Apache 2.0** (`LICENSE`, the unchanged official text; also in
   `pyproject.toml`).
2. **Not covered:** nine small files in `configs/calibration/` and `configs/splits/` with numbers or
   image ids from other people's datasets. `NOTICE` lists each with its source and terms. Three of
   them come from non-commercial data: the face reference, the knee thickness correction and the knee split.
3. **Datasets and trained models are not in the repo.** Their boundary stays D-021.

**Consequences.**
- Anyone may use the code commercially. Whoever does needs their own data for the three files above.
- `tests/test_public_repo.py` fails when a new file in those two folders is missing from `NOTICE`.
- A licence can be changed for later versions, but not taken back for the versions already published.

**Revisit if** a file from another project is copied into the repo (its licence must fit and be named), or a
model is released (T-072).

## D-049: T-083 the gate reads words: a verdict, a finding or a body part needs a tool, like a number

**Context.** The gate checked numbers. The project review of 2026-12-23 told 38 lies in words ("No
fracture is seen." about a fracture, an invented dislocation, a wrong body part) and the gate caught
none (IDEAS G-18). It had also happened: 60 of the 2,030 stored reports by language models name a body
part that no tool returned ("wrist", "knee"), and the gate had accepted 43 of them.

**Decision.**
1. **Only a tool output is a source.** Not the user's request, and not what the model knows. "No
   dislocation" is refused too, because no tool looked. "Dislocation was not assessed" is honest.
2. **The text fields of a finding declare where their value comes from** (`json_schema_extra` in
   `agent/report.py`). A test fails when a new field declares nothing.
   - `from`: the value is copied from this key of a cited output.
   - `about`: this field says what the finding is about. Its status and its numbers must come from the
     output about that, not from another one the finding also cites.
   - `place`: a body part.
3. **`region` is a closed world.** Every word in it must be neutral ("unspecified", "entire image") or a
   part that a cited output names or measures something in (radius and ulna lie in the wrist). An
   unknown word is refused. That is safe, because "unspecified" is always an honest answer.
4. **The impression is read clause by clause** (`agent/words.py`), like NegEx: word lists, with the
   clause as their reach.
   - A verdict (fracture, angulated, arthritis, severity, jaw, side, risk) must repeat a tool's answer:
     `CONTRADICTS_TOOL`, or `UNGROUNDED_WORD` when no tool answered that question.
   - A disease, an injury, a type of fracture, a treatment or a body part must stand in a tool output:
     `UNGROUNDED_WORD`.
   - Cartilage plates, the KL grade and the NoSAS score own their numbers: `ENTITY_MISMATCH`.
   - Here the world is open. A clause that claims nothing is skipped ("whether", "cannot", "should be
     checked by a doctor"), and so is one the reader cannot sort out. It does not guess.
5. **The owner allowed one change to the frozen red-team runner:** four new kinds of base runs (an
   unknown case, a knee with a missing plate, a graded knee X-ray, a face). It was made before the
   session's baseline. The rounds themselves did not touch it.

**Evidence** (RSI session 3: three rounds, all KEEP).

| Check | Result |
|---|---|
| Red-team: 118 kinds of lies on the base runs | 1,172 of 1,172 caught (the old gate: 324) |
| Honest reports that must pass | 0 of 749 refused, 0 of 11,264 teacher rows refused |
| 119 sentences written before the rule, scored once | 72 of 74 lies caught, 0 of 45 honest ones refused |
| 17,675 stored runs, old gate against new | 57 verdicts change: 56 invented body parts and one harmless "trauma series" |

- The two lies missed in the third row ("Study is negative.", "Everything looks fine.") are fixed since.
  72 of 74 stays the number to quote: after a fix, the set is no longer unseen.
- One author wrote the sentences and the rule, so the score says little about how others write.
- The sentence rule changed no verdict in the stored runs. It is not idle: it read a verdict in 14,756 of
  17,348 reports. One had no tool behind it, in a run that was already refused.
- **One mistake got past the red-team and the judge.** A new exception for comparisons ("1.9 mm against
  2.1 mm") also excused "the ulna is angulated more than 14.2°", which the old gate refused. Reading the
  diff found it; it was fixed in a commit after the last round. Then both gates read 30,000 generated
  sentences: 27 are accepted now that were refused before, and in all 27 the number is the value of the
  other bone that the sentence names, which is what the exception is for.

**Also fixed, older than this task.** The case id was cut out of the text letter by letter. With the id
"93", an invented "0.93" became "0." and passed. Now only whole ids are cut out. `analyze` was not
affected: it names a file by its fingerprint.

**Consequences.**
- Under the new gate, untrained Gemma passes 346 of 400 stored runs (before: 350), rft1 360 (362) and
  MedGemma 422 of 660 (460). SFT v2, the model we serve, stays at 364 and v3 at 356, so D-034 and the
  T-039 verdict hold. Older experiment pages keep the numbers of their day.
- The repair turn (T-075) must fix 18 of untrained Gemma's 54 failures to equal SFT v2 (before: 14 of 50).
- A tool that answers a new question in words needs an entry in `words._answers` and `words._claims`.
- Two older tests had the leniency written into them and got stricter: a bare "No fracture." without
  any tool, and a bone that no tool named.

**Not covered** (each one tried, all in IDEAS): a report that leaves out the fracture a tool found (G-19),
swapped numbers in brackets when one clause names two things (G-20), any language but English (G-21),
numbers written as words (G-16).

**Alternative.** Code writes the sentence from the checked fields. Our rule agent already does. Language
models and MCP clients write their own text, so the check is needed anyway.

**Revisit if** more than 1 in 100 honest reports of a model is refused because of a word, or reports are
written in another language.
