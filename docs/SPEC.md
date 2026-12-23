# SPEC: phases, tasks, acceptance criteria

Status: ✅ done · 🔄 in progress · 🟡 partly done · ⬜ todo · ⛔ blocked on the owner · 🅿️ parked. Task ids are stable, so reference them in
commits (`feat(T-022): ...`). No calendar dates: we order by dependency and value. Before starting a task, check
`docs/PRIOR_ART.md`: if someone already published the data, labels or protocol, reuse them (D-024).

## Phase 0: Walking skeleton (CPU, synthetic data) ✅

Goal: every layer exists and is tested end to end before any real data or GPU.

| ID | Task | Acceptance | Status |
|---|---|---|---|
| T-001 | Repo, uv, ruff, pytest, verify.sh | `scripts/verify.sh` green | ✅ |
| T-002 | Typed config + config-hash run ids | typo in YAML fails; same config → same id | ✅ |
| T-003 | Synthetic fracture X-ray generator with exact ground truth | deterministic per (seed, split, i); rate ≈ requested | ✅ |
| T-004 | Generic trainer: AMP, grad accum, DDP, cosine LR, clipping | 2-rank DDP passes on CPU (gloo) | ✅ |
| T-005 | Preemption-proof checkpoints + resumable sampler + RNG capture | interrupted run == uninterrupted run, bit-exact (CPU) | ✅ |
| T-006 | Geometry tools (line angle, PCA axis, angulation, displacement) | angulation error < 1° mean on synthetic masks | ✅ |
| T-007 | Tool registry + agent loop + backends (rule, scripted, OpenAI-compatible) | rule agent grounded on all synthetic cases | ✅ |
| T-008 | Grounding gate + report contract | invented numbers, contradictions, ghost evidence caught | ✅ |
| T-009 | Agent eval harness | rule+oracle: grounded 1.0, detection 1.0, coverage 1.0 | ✅ |
| T-00A | HF Hub run store + Kaggle launcher (code) | written; exercised in T-012 | ✅ store live (T-012) / ⬜ Kaggle launcher live |

## Phase 1: Module A, fracture X-ray agent

### 1a. Cloud seam, live
| ID | Task | Acceptance | Status |
|---|---|---|---|
| T-010 | Move dev to the 16 GB laptop | `git clone` + `uv sync --extra torch` + `scripts/verify.sh` green there | ✅ 2026-12-07 |
| T-011 | Accounts: Kaggle API token, HF write token, private HF repo `orthoagent-runs`, GitHub token; secrets in Kaggle + Colab | `kaggle kernels list` works; `HF_TOKEN` resolves in both notebooks | ✅ Colab / ⬜ Kaggle secret not yet seen live (GPU queue) |
| T-012 | First cloud run: `cls_synth_gpu.yaml` on Kaggle T4x2; stop it mid-run; resume on Colab (L4) from the HF Hub | `meta.json` has ≥2 segments from different hosts; final val_auroc logged; fix whatever breaks in `HubStore`/launcher | ✅ 2026-12-07 on Colab T4 → fresh Colab T4 (Kaggle queued >1 h; see HANDOFF) |
| T-013 | Throughput lab: images/s for fp32 vs fp16 vs bf16, 1 vs 2 GPUs, num_workers, `channels_last`, `torch.compile` | table in `docs/experiments/T-013.md` with the winning settings applied to GPU configs | ✅ T4 (bf16 + 2-GPU rows pending capacity) |

### 1b. Real data and our own perception models
| ID | Task | Acceptance | Status |
|---|---|---|---|
| T-020 | FracAtlas: download → Kaggle Dataset + HF dataset mirror; adapter `data/fracatlas.py` (verify the real folder layout first); fixed train/val/test split file | adapter test on a fake layout; split committed in `configs/splits/` | ✅ HF mirror (Kaggle Dataset skipped: Colab is the GPU) |
| T-021 | Fracture classifier on FracAtlas (resnet18 → convnext_tiny), ImageNet-pretrained | val AUROC reported; error analysis by body region in `docs/experiments/` | ✅ test AUROC r18 0.889 / convnext 0.899 |
| T-022 | GRAZPEDWRI-DX adapter + uint8 cache (also feeds T-026); pretrain on wrist (20k) → fine-tune on FracAtlas | FracAtlas test AUROC for ImageNet init vs GRAZ-pretrained init, plus SKELEX as a research-only baseline row (D-024); per-region AUROC | ✅ GRAZ init 0.882 vs ImageNet 0.889 test AUROC (paired DeLong p = 0.69; D-029: ImageNet stays). SKELEX (ViT-L MSK MAE, 224 px, research-only) 0.863 vs 0.889 (p = 0.23): no gain from a large MSK encoder either. Page: experiments/T-022.md |
| T-023 | Own detector: CenterNet-style heatmap head on a pretrained backbone (written by us), mAP@0.5 eval | mAP reported; compared against an off-the-shelf YOLO baseline trained on the same split | ✅ CenterNet test AP50 0.275 (fractured-only 0.321) vs YOLO11s 0.321 (0.332), T-023.md |
| T-024 | Fracture-region segmentation (U-Net head) on FracAtlas masks | Dice reported | ✅ test Dice 0.31 (bimodal: 23/63 > 0.5, 32/63 = 0) |
| T-025 | Swap oracles for our models in tools (`ModelFracturePredictor`, detector boxes) | `eval-agent --checkpoint` grid row "rule + our models" filled | ✅ grounded 1.0; sens 0.79 / spec 0.89 (fused) |
| T-026 | Real-image angulation (A-1) on the Lübeck fragment-axis labels for 231 GRAZPEDWRI-DX radiographs (D-023): our line-segmentation U-Net → mask cleaning → PCA axes | mean \|Δangle\| per image on their folds 1-4 vs their 4.10° (median 3.05°), with coverage; `measure_angulation` backed by the model on GRAZ wrist cases | ✅ folds 1-4 (last step, no selection): 3.51° mean / 2.20° median over all 140 images; paired with the paper's own per-image errors on the 132 both measured: 3.28° vs 4.10° mean, 2.18° vs 3.05° median, Wilcoxon p = 0.004 (radius-only like for like: p = 0.005). Coverage: radius 140/140, ulna 10/30. A-x15 second look (D-036): ulna 18/30, radius 139/140, 3.77° / 2.53°. Their checkpoint is selected on the test fold and their angles are measured after an aspect-distorting resize. Page: experiments/T-026.md |

### 1c. The LLM agent
| ID | Task | Acceptance | Status |
|---|---|---|---|
| T-030 | Local LLM backend: MedGemma 2 E4B (4-bit GGUF) via Ollama or llama.cpp on the 16 GB laptop | `orthoagent agent --backend openai` returns a parsed report | ✅ llama.cpp (D-015) |
| T-031 | Eval grid: base LLM + oracle tools vs rule baseline (200 cases) | numbers in `docs/experiments/T-031.md` | ✅ Gemma 4 E4B base under every prompt (X-ray FracAtlas grounded 0.84, combined 0.79, knee 0.95). MedGemma 2: think 0.75-0.79; nothink 0.49-0.57 (unreadable reports, silent endings), so Gemma 4 is the right base for a nothink student. Page: experiments/T-031.md |
| T-032 | Harder eval set: tool errors, ambiguous requests, multi-view cases, distractor tools, prompt variants | ≥5 scenario types, each with its own metric | ✅ 7 scenarios |
| T-033 | SFT data generator: trajectories from rule backend + paraphrased requests + error-recovery cases, in chat/tool-call JSONL | dataset card + 2k–10k examples on the HF Hub | ✅ 4000 (private `Zainul123/orthoagent-sft/v1`) |
| T-034 | QLoRA fine-tune E4B on Colab (TRL/Unsloth), resumable with our checkpoint conventions | D-031 ACCEPT vs base on the T-032 scenarios under every prompt it may be served with: no cell > 10 points worse, pooled pass rate ≥ base (D-025, D-031) | 🟡 SFT v2 (D-019): ≥ base in every cell under its training prompt (combined: grounded 0.97 vs 0.79), but not under the X-ray-only prompt (synthetic unknown_case 7/20 vs 20/20: it cites the failed call; FracAtlas unavailable 19 vs 20) → T-038. Page: experiments/T-034.md |
| T-035 | Export: merge LoRA → GGUF 4-bit (and/or LiteRT-LM) → run offline on the laptop | same eval numbers ±1% vs unquantized | 🔄 q4_k_m GGUF exported (scripts/sft/export_gguf.py, D-022); unquantized comparison not run |
| T-036 | External review hardening (2026-12-09, D-020): gate NO_EVIDENCE + UNIT_MISMATCH, eval over all findings, draft-proof parsing, HTTP retry; one-commit Hub push; stalled-job autostop; FracAtlas near-duplicate audit | regression test per fix; SFT data and stored LLM results unchanged under the stricter gate | ✅ FracAtlas dups don't inflate AUROC (T-036.md) |
| T-037 | MCP server: `orthoagent mcp` serves every registry tool and the grounding gate (`check_report`) over MCP stdio (D-024) | an in-process MCP client test lists the tools, calls one, and gets the gate's verdict on a report; Claude Desktop/Code config in the runbook | ✅ mcp 2.x lowlevel server + per-session ledger; in-process test + a real stdio round trip; RUNBOOK section |
| T-038 | SFT v3: teacher trajectories under every module prompt and the combined one, varied user turns and report wording, ~200 steps (D-025) | D-031 ACCEPT vs base on every scenario × prompt cell, and no D-031 regression vs SFT v2 on the combined-prompt cells | ✅ done, verdict **REJECT** (2026-12-14): vs base, pooled 0.890 vs 0.875, but 3 cells regress; vs v2 (combined), 0.871 vs 0.971. 14 of 18 combined-FracAtlas failures are one slip (`"region": null`); real gaps: injection and FracAtlas unknown_case under the X-ray prompt (D-034). v2 stays the best student. Page: experiments/T-038.md |
| T-039 | Rejection-sampling fine-tuning: sample k trajectories per request from the v3 student, keep the ones the gate and the scenario check pass, fine-tune (D-025) | gain over v3 on T-032 scenarios (skip if v3 already matches the teacher) | ✅ judged 2026-12-16: **REJECT** vs v3, base and v2 (docs/experiments/T-039.md); serve SFT v2 + combined prompt (D-037 item 4). Cause: repeated calls the filter could not see (160/400 runs) |

## Phase 2: Module B, knee bone + cartilage

| ID | Task | Acceptance | Status |
|---|---|---|---|
| T-040 | OAI-ZIB (OAIZIB-CM on HF): adapter for 3D NIfTI, spacing-aware, patch sampler | adapter test on a tiny fake volume | ✅ |
| T-041 | 3D U-Net task written by us: Dice+CE loss, patch training, sliding-window inference | per-structure Dice (FB, FC, TB, TC) reported | ✅ test Dice: cartilage 0.859 (FC 0.880, MTC 0.841, LTC 0.855), bone 0.98; thickness bias +0.1 mm (docs/experiments/T-041.md) |
| T-042 | 3D GPU lessons: AMP, gradient checkpointing, batch/patch trade-offs, memory profiling | `docs/experiments/T-042.md` with peak-memory table | ✅ T4: fp16 3-3.5x fp32; checkpointing -15-20% mem / -20% speed; T-041 setup uses 3.1 of 16 GB |
| T-043 | Cartilage thickness tool (deterministic): thickness maps, medial/lateral regional mean/min | unit tests on synthetic shells of known thickness | ✅ |
| T-044 | Knee X-ray KL-grade classifier (OAI-derived Kaggle dataset) | quadratic-weighted kappa reported | ✅ test QWK 0.811, acc 0.661, AUROC KL≥2 0.920 (docs/experiments/T-044.md); `kl_grade` tool |
| T-045 | Knee agent: tools (segment_knee, cartilage_thickness, kl_grade) + report contract + grounding + eval | eval grid filled for module B | ✅ rule + our U-Net on test (n=103): grounded 1.0, thickness MAE 0.14-0.17 mm (docs/experiments/T-041.md); LLM rows in T-034 |
| T-046 | One LLM for both modules: multi-module tool registry, fine-tune on mixed trajectories | no regression on module A eval | 🔄 combined registry/prompt/router teacher done, rule passes all; LLM run pending |
| T-047 | Knee MRI findings (RSNA 2026 Knee Abnormality Detection, PRIOR_ART.md): our 2.5D slice-window MIL model (+ the CC0 CoAtNet checkpoint as baseline), `knee_findings` tool (12 probabilities), report fields + grounding | mean AUROC on a held-out patient split vs the CC0 checkpoint; knee agent eval row | ⛔ the owner must accept the Kaggle competition rules (data licence: Kaggle rules, non-commercial) |
| T-048 | Thickness bias correction (IDEAS B-x3): per-plate offset fitted on val, applied and reported by the tool | Bland-Altman on val; test \|mean bias\| < 0.03 mm per plate | 🟡 tool + `calibrate-thickness` done; test bias +0.128/+0.099/+0.105 → +0.023/−0.040/+0.034 mm (femoral/medial/lateral), MAE better on all; 2 of 3 plates miss because 40 val volumes give offset SEs of 0.017-0.033 mm (D-027, T-048.md) |
| T-049 | Calibrated fracture probability (IDEAS A-x9): a temperature per classifier run fitted on val, applied by the tool, raw kept; decisions unchanged | test ECE and NLL below raw for every served classifier; `fracture_present` and AUROC unchanged | ✅ r18 T=3.44: test ECE 0.063→0.034, NLL 0.48→0.25; convnext T=4.58: ECE 0.069→0.022; knee KL grader (5 grades, on logits) T=3.02: top-label ECE 0.220→0.019, NLL 1.30→0.82; D-016 ensemble Platt + val operating point: ECE 0.055→0.030, T-025 reproduced without --threshold (D-030, D-032, T-049.md) |

## Phase 4: Module S, spine X-ray (Cobb angle)

Design: `docs/modules/S_spine_xray.md`. Data decisions: D-035, D-038. The spine's tools use the T-060 file path (D-037). Platform clock: started 2026-12-14
with T-050; record the date T-055 first produces a grounded agent eval row.

| ID | Task | Acceptance | Status |
|---|---|---|---|
| T-050 | Cobb geometry (`tools/spine.py`): main / proximal / distal angle + end vertebrae from 4 corners per vertebra; explicit statuses | exact on synthetic spines of known tilt; invariant to rotation, translation, uniform scale; bad input → status + None | ✅ 13 tests (`tests/test_spine_geometry.py`) |
| T-051 | AASCE adapter + patient-grouped split; check T-050's definition against the dataset's own angles from the ground-truth landmarks | adapter test on a fake layout; split in `configs/splits/`; MAE of our angles vs `angles.csv` per angle (definition changed by D-entry if they disagree) | ⬜ unblocked by D-038 (non-commercial research use) |
| T-052 | Landmark model: 4-channel corner heatmaps on our ResNet18 U-Net, letterboxed tall input; group peaks into vertebrae | val landmark error (px) and Cobb MAE; resumable config | ⬜ |
| T-053 | Test once: Cobb MAE + SMAPE per angle, Bland-Altman, on the patient-grouped test split | `docs/experiments/T-053.md` | ⬜ |
| T-054 | Tools `detect_vertebrae`, `measure_cobb` (oracle + our model) and a severity tool with fixed cut-offs | registry schemas; never-guess statuses reach the agent | ⬜ |
| T-055 | `SpineReport` contract + grounding + rule teacher + agent eval; spine joins the combined registry | rule + our model: grounded 1.0; Cobb MAE in the report; no regression in the module A/B evals | ⬜ |

## Phase 5: first user: measurements with receipts (D-037)

Why: docs/reviews/2026-12-14-product-direction.md; how people use it: docs/DEPLOYMENT.md (D-039).
Laptop work, in parallel with Phase 4. **Public launch gate:** T-061, T-064, T-072 done; the intended-purpose text reviewed by the owner.
Research prototype, local-first: images never leave the laptop.

| ID | Task | Acceptance | Status |
|---|---|---|---|
| T-060 | `orthoagent analyze <file>`: an image-file `CaseStore` (PNG/JPG, and DICOM via pydicom: pixels + spacing only) feeding the same tools, models and gate; no ground truth needed | tests on a temp PNG and a synthetic DICOM; rule backend + our models give a grounded report on a file outside every dataset; < 30 s on the laptop CPU. D-040: a rectangular letterbox transform with an exact round trip to original pixels (each model letterboxes for itself); DICOM `MONOCHROME1` inverted, VOI LUT or p1–p99 window, `PixelSpacing` vs `ImagerPixelSpacing` → spacing status, compressed syntax without a decoder → explicit status | ✅ 50 tests (`tests/test_analyze.py`); the file path equals the caches bit for bit on 4,024/4,024 FracAtlas JPEGs and 400/400 GRAZ PNGs; grounded reports on public files outside every dataset in ~6 s CPU (D-042; they also showed wrong answers that T-061 must refuse, IDEAS A-x16) |
| T-061 | Input guard tool `check_input`: modality / body region / view classifier trained on the images we hold (FracAtlas regions, GRAZ wrists, knee X-rays, AASCE spines) + other-region negatives; `UNSUPPORTED_INPUT` before any measurement; module routing from its output, not the case-id prefix | refuses ≥ 95% of an out-of-distribution set, false refusals < 5% on our test images; the gate fails a measurement made without a passing guard (`UNCHECKED_INPUT`, D-040); a hardware/implant flag (IDEAS A-x6) | ⬜ |
| T-062 | Visual receipts: measurement tools return their geometry (axis lines, boxes, endplates) in original-image coordinates; `render_overlay` draws them | letterbox → original mapping exact in tests; overlay drawn for every measured number | ✅ `tools/receipts.py`, `analyze --overlay` (10 tests in `tests/test_receipts.py`; the round trip is T-060's). Endplates come with the spine tools (T-054). On a public two-view composite, the overlay shows at a glance that the angle mixes the two views (D-043) |
| T-063 | ~~Local Gradio app~~ dropped by D-039: the browser page (T-069/T-070) and the CLI cover it | — | 🅿️ |
| T-064 | ± bands: per-tool error band from validation errors (split-conformal, normalised by a deterministic difficulty score such as mask length or peak sharpness, D-040), reported next to each number | test-fold coverage within 5 points of nominal; bands narrower on easy cases than one flat quantile | ⬜ |
| T-065 | Public face: README rewrite, model cards for served models, a short technical note on T-026 (beats the paper under a stricter protocol) | README matches HANDOFF; note in docs/ | 🟡 README done |
| T-066 | Longitudinal comparison: two studies of one patient → change per measurement against fixed thresholds; the LLM's next real job (D-037) | rule teacher grounded 1.0 on synthetic pairs; LLM eval cell added | ⬜ |
| T-067 | ONNX export of the served models + parity: PyTorch vs ONNX outputs, and identical tool outputs on the test cases; fp16/int8 sizes and browser timing | max abs diff < 1e-3 on logits/heatmaps; same statuses and numbers after rounding; per-model size table; D-040: max \|Δangle\| < 0.25° on the val fold and zero status flips for each quantisation tried (no blind int8 on line or heatmap heads) | ✅ D-044: `export-onnx`, `--runtime onnx`, `onnx-check`. fp32 passes everywhere: 0 flips on 359 FracAtlas test cases, raw ≤ 8.6e-4, angles identical on fold 0 and ≤ 0.0031° over all 167 wrists; on the two public files the same report word for word. fp16w passes for the axis model (≤ 0.037°) and fails for the fracture models by one case (0.00002 above the threshold); int8w fails both. Sizes in D-044. Browser timing moved to T-069 (it needs the worker); native: 91 / 179 / 167 ms per network |
| T-068 | Golden fixtures: Python `tools/` writes input → output JSON cases (masks → axes/angles, landmarks → Cobb, boxes); a TS port must reproduce them | fixtures generated by a CLI, checked in (synthetic inputs only); Python test asserts they are current | ✅ D-045: `orthoagent golden` writes 7 families, 124 cases (197 KB) from seeded synthetic inputs; the generator reads no file (tested). `tests/test_golden.py` fails when the files differ from the code: switching `clean_mask` to 4-connectivity fails the 8-connectivity case by name. Pins Python's round (ties to even), float32 thresholds, scipy's edge erosion and the tie rules; the axis endpoint order is now the same on every machine. The report text, receipts, DICOM and Pillow's resampler are left for T-069 |
| T-069 | `web/` package `@orthoagent/web`: worker with ONNX Runtime Web, TS geometry, DICOM pixels-only reader, overlay canvas, rule report, JSON export | Vitest passes all T-068 fixtures; worker runs a sample end to end in a headless browser, with each model's load and run time recorded (moved from T-067, D-044); no network calls except its own model files | ⬜ |
| T-070 | `zainlabs-site` page (in that repo): sample images with attribution, drop-in file, guard → models → overlay → report; intended-purpose text; Datenschutz update | its verify + e2e pass; the page makes no request carrying image data (e2e asserts it) | ⬜ |
| T-071 | Agents and MedOS: MCP `open_image(path)`; `analyze --format medos` writes `imaging_study` (DX/CR), `bone_measurement`, viz_bundle `radiograph`; schemas proposed to the medos repo | the outputs validate against the MedOS schemas; an MCP client test opens a PNG and gets a grounded report | ⬜ |
| T-072 | Model release register (`docs/MODEL_RELEASE.md`): per model, its training data, licence and allowed distribution; permission request to the Lübeck authors for the axis model | register complete; public builds load only "yes" models (a test enforces it) | ⬜ the permission request is deferred until a public release is planned (D-040); the register is still needed |
| T-073 | Draggable receipts (D-040, agy F-7): axis endpoints and endplate corners as handles in `@orthoagent/web`; the TS geometry recomputes live; the export holds `ai_value` and `reviewed_value` (`human_adjusted`). A labelling mode on the same canvas writes our own CC BY 4.0 axis labels on GRAZPEDWRI-DX (IDEAS P-6) | a drag recomputes the angle identically to the Python fixtures; labels export as JSON; a model trained on our labels is scored locally against the Lübeck labels (D-023) | ⬜ after T-069 |
| T-074 | Gate: entity attribution inside the impression text (D-028 gap, agy §5.2): a single-entity clause that states a number must match that entity's tool value (radius/ulna; main/proximal/distal curve) | a swapped "ulna 14.2°" (radius 14.2°, ulna 3.1°) fails; the module A/B evals do not regress | ✅ `ENTITY_MISMATCH` (RSI it-0001/0002, D-041), branch `feat/rsi-t074`: red-team 152/152, 0 false rejects (48 honest variants, 11,264 teacher rows), 0 flips on 2,260 stored LLM runs (none has per-bone or curve outputs yet) |
| T-075 | Grammar-constrained final report (IDEAS G-13) + at most one repair turn that lists the gate's violation codes; a decoding change, not a training round (D-037 freeze holds) | first check that llama.cpp b13056 applies `response_format` with `tools`; D-031 eval of the served student with and without it; the repaired rate is reported separately from first attempts. Measured ceiling (2026-12-23, counted again under the gate of D-049): the gate flags all 412 failed stored runs; fixing 18 of untrained Gemma's 54 failures would equal SFT v2 (364/400); the 94 correct "case not found" answers it also flags must stay correct | ⬜ |
| T-076 | agy review cleanup: pixel-centre PCA parity, `REPORT_MODELS`, copying the read-only memmap label (D-040) | regression tests; verify green | ✅ branch `fix/agy-review-cleanup` |
| T-077 | Gate red-team (`orthoagent gate-redteam`): crafted lies, one per gate rule, on rule-agent runs (synthetic X-ray, X-ray with a tool error, two-bone wrist, one-bone wrist) and hand-built knee/spine runs; must-accept = the base runs, honest re-phrasings, teacher SFT rows (D-041) | every mutation applies and is caught by its rule; false rejects 0 on base runs and all 11,264 teacher rows | ✅ branch `feat/rsi-t074` |
| T-078 | RSI harness on orthoagent (D-041): `.rsi/project.toml` (guards, targets, frozen and append-only evals), pre-registered iterations judged by `rsi judge`, hash-chained ledger | `rsi doctor` OK; baseline committed; every iteration in `.rsi/ledger.jsonl` | ✅ branch `feat/rsi-t074`: session 1 = 3 iterations, all KEEP; `rsi ledger verify` OK |
| T-079 | Close the three gate holes pinned by RSI it-0003 (`KNOWN_GAPS` in tests/test_gate_redteam.py): an angle equal to the finding count (the count allowance must not cover a number with a unit), a swap inside a "respectively" list (pair by position), an entity cut from its number by a comma | `KNOWN_GAPS` empty; gate_catch_rate 1.0; false rejects 0 on must-accept and teacher rows | ✅ RSI session 2 (2026-12-17, branch `rsi/session-20261217`): it-0004 closed the three (169/169); attacking it found five older holes (a hyphenated '37.9-degree' or '6.7-mm' number and '37.9º' were never scanned; a 'respectively' swap hid behind an extra number), pinned by it-0005 and closed by it-0006: red-team 231/231, 0 false rejects on 112 honest variants and 11,264 teacher rows, 0 of 2,260 stored LLM verdicts changed |
| T-082 | GitHub runs all of `scripts/verify.sh` on every pull request and on `main` (`.github/workflows/verify.yml`): the documented install on Python 3.10, and every extra on 3.12 where no test may be skipped; a test that no tracked file is on the never-commit list or holds a token (P-15) | both jobs green on the head of the stack; the new test seen red on planted files | ✅ D-047. The first run went red on one test: a neck angle that depended on the CPU (T-080, fixed). Contains #14, conflicts resolved |
| T-083 | The gate reads words (IDEAS G-18, RSI session 3): the text fields of a finding declare their source (`region`, `structure`, `status`, `kind`), and the impression is read clause by clause (`agent/words.py`): a verdict, a finding, a treatment or a body part needs a tool output that says so | the lies are pinned as red-team cases before any code; then every one is caught with 0 false rejects on the honest variants and all 11,264 teacher rows; every stored run re-graded and every changed verdict read | ✅ D-049, branch `rsi/session-20261223`: 1,172/1,172 lies (before 324), 0/749 honest reports refused; sentences written before the rule: 72/74 lies, 45/45 honest; 57 of 17,675 stored verdicts change, 56 of them invented body parts |

## Side test: the face (session 13, D-046)

Asked for by the owner: Google's and Meta's new face models, tried on what jaw surgeons look at.
Module page: docs/modules/F_face_photo.md. It does not change the order of Phases 4 and 5.

| ID | Task | Acceptance | Status |
|---|---|---|---|
| T-080 | Face photo or video → 3D head → jaw profile with errors, grounded report, lines on the photo; NoSAS sleep-apnea score from answers; tested against real 3D scans and jaw X-rays | a number is reported only if it explains ≥ 50% of the differences between scanned people; refusals for everything a photo cannot show; runs on the laptop | ✅ `scripts/face/`, `orthoagent face`, docs/experiments/T-080.md: side photo chin angle 85% explained, error 1.9° (guessing 4.8°); a front photo only shows a chin off to one side; the bite is never visible |
| T-081 | **Proposed, owner decides:** the jaw on side X-rays (cephalometry): Aariz points (1,000 X-rays, CC BY) → SNA, SNB, ANB, overjet as geometry tools → point-finding model shared with T-052 → `JawReport` | geometry matches the angles worked out from the experts' points; point error and angle error on a held-out split by patient; class II/III and bite against the experts' points | ⬜ after the open PRs are merged and T-052 exists |

## Phase 3: backlog (see IDEAS.md) 🅿️

The spine (S-1) moved up into Phase 4 (direction review 2026-12-14, docs/reviews/).

C physics (knee/femur FEA + neural surrogate), ribs (CT), facial bones (mandible CBCT),
spine MRI/CT (RSNA 2024 lumbar / 2022 cervical Kaggle datasets, PRIOR_ART.md),
bone-density screening from CT HU. Next measurement modules after the spine (D-037): limb
alignment on long-leg X-rays, hip indices; prior-art audit first.
