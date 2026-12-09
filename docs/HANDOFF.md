# HANDOFF: where we are

_Last updated: 2026-12-09 (session 6)._ Keep this short: current state, next task,
what is unverified. History goes in git and DECISIONS.md.

## State
- Branch `fix/review-hardening` (session 6) = `feat/t03x-llm-agent` + T-036: the external review
  triaged in D-020 (gate NO_EVIDENCE/UNIT_MISMATCH, eval over all findings, draft-proof report
  parsing, HTTP retry, one-commit Hub push, STALLED autostop, GPU-count resume warning,
  FracAtlas duplicate audit T-036.md) and the licence boundary D-021 (OAIZIB-derived = NC).
  Neither branch is merged to `main` yet: open the PRs once the GPU jobs below are written up.
- **Module A, real data (T-020…T-025), done except the YOLO baseline and A-1 (real angulation).**
  FracAtlas cache `data/fracatlas-448`, split D-013, on the Hub at
  `Zainul123/orthoagent-data/fracatlas-448`. Results in `docs/experiments/T-021…T-025.md`:
  resnet18 test AUROC 0.889, convnext 0.899, CenterNet (ours) test AP50 0.275, U-Net seg Dice
  0.31; classifier+detector fused (D-016) test AUROC 0.933. Agent "rule + our models" grounded 1.0.
- **Agent / LLM (T-030…T-035).**
  - Grounding gate is generic and field-aware (each report field names its tool keys;
    D-017: lenient format, strict content). Hyphen-joined digits are identifiers, not claims
    (fixed after T-031 showed false positives). `orthoagent regrade` re-scores stored
    trajectories under the current gate.
  - T-033 SFT v1: 4000 teacher trajectories (X-ray only), private `Zainul123/orthoagent-sft/v1`.
    SFT v2 (T-046, `orthoagent sft-mix`): v1 under the combined prompt + 397 knee-MRI + 867
    knee-X-ray runs = 5264, `.../v2` (CC BY-NC: OAIZIB-CM). The fine-tune trains on v2.
  - T-031 MedGemma 2 E4B Q4: **think** results on the Hub (fracatlas + synthetic); the
    **nothink** half was lost with a VM: rerun `llm_eval.sh ... --modes nothink` on an L4.
    Partial think/synthetic: standard 20/20, paraphrase 20/20, injection 17/20, tool_error 18/20,
    unknown_case 18/20 after regrade (13 of those were silent: empty final answer).
    Results are pushed to the Hub after every step: `Zainul123/orthoagent-runs/llm_eval/<TAG>/`.
  - T-034/T-035 (D-019): student = Gemma 4 E4B-it (MedGemma safetensors are gated). QLoRA with
    tool-output masking: `scripts/sft/train_gemma4_qlora.py`; end to end (train, GGUF, eval of
    SFT and base Gemma 4 with `--stages xray,knee,combined`): `scripts/colab/sft_e2e.sh`.
    **Training done** (650/650, 2026-12-09); at session end the L4 `oa-sft` was converting to
    q4_k_m GGUF, then runs the eval of SFT and base (several hours of L4); LoRA checkpoints go to
    `Zainul123/orthoagent-gemma4-e4b-sft-lora` (resumes after a lost VM), GGUF to `...-gguf`.
- **Module B, knee (T-040…T-046).**
  - OAIZIB cache `data/oaizib-u8` (Hub `.../oaizib-u8`), split D-014. 3D U-Net
    `knee-seg3d-unet-3e9415e0` **finished** 16000/16000 (2026-12-09 12:33). Val Dice at 16000:
    cartilage 0.861 (fem 0.879, med tib 0.833, lat tib 0.871), bone 0.984. Test eval + knee
    agent model row + T-042 bench **running** on T4 `oa-knee-eval` (`scripts/colab/knee_eval.sh`;
    a 3D volume takes >9 min on the laptop CPU, so never eval it there) -> Hub
    `orthoagent-runs/knee_eval/knee-seg3d-unet-3e9415e0/` and `bench/`.
  - Knee agent (T-045): `segment_knee`, `cartilage_thickness`, and `kl_grade` (knee X-rays),
    `KneeReport`, `KneeRuleBackend`, `orthoagent knee-agent` / `eval-knee-agent`. With manual
    labels: grounded 1.0, thickness error 0.
  - KL (T-044, D-018): Chen 2018 data, cache `data/kneekl-224` (Hub `.../kneekl-224`).
    `auto_test` = the same test patients with automatic crops (not an independent test set).
    `knee-kl-r18-79cd8080` done: test QWK 0.811 (docs/experiments/T-044.md).
  - T-046: one agent for both modules (`orthoagent ask`, `eval-scenarios --combined`,
    `eval-knee-agent --combined`); the rule teacher passes everything.
- **GPU jobs:** T4 `oa-knee-eval` (knee eval + bench) and L4 `oa-sft` (sft_e2e), each with a laptop
  `ctl.sh autostop` watcher that releases the VM on FINISHED/FAILED/STALLED. No chain scripts
  are running (laptop PIDs at session end: 56129 oa-sft, 58375 oa-knee-eval; logs in the
  session scratchpad). They die if the laptop suspends: then run `colab sessions`, and stop or
  relaunch by hand. Still to launch by hand: MedGemma nothink on L4 (after `oa-sft`). KL r18 and
  YOLO are done.

- **T-022 (started, session 6):** GRAZPEDWRI-DX layout + CC BY 4.0 verified; `data/grazpedwri.py`
  (index, seeded patient split: 17247 train / 3080 val images), `model.init_from` (fine-tune from
  another run). Metadata in `data/raw/grazpedwri/` (dataset.csv, folder_structure.zip). Next:
  a `prep-grazpedwri` uint8 448 letterboxed cache built ON a Colab VM (4 zips, 16 GB; check
  bit depth of the PNGs first) → Hub `orthoagent-data/grazpedwri-448`; configs: classifier
  pretrain on GRAZ, then `fa_cls_r18` + `init_from` vs the T-021 baseline, per-region AUROC
  (expect any gain on hand/wrist only).

## Unverified / known issues
- `train_gemma4_qlora.py` trained 650/650 on the L4 (2026-12-09); whether Unsloth's GGUF export
  for Gemma 4 succeeds was still running at session end (sft_e2e exits "no q4 GGUF produced" if not).
- The strict gate flags an impression that quotes the user's (wrong) number to refute it
  ("differs from the previous report of 41.5 degrees"). Kept strict on purpose; see T-031.
- Kaggle T4x2 DDP still unverified live. Data loading caps the 2-vCPU T4 (IDEAS P-10).
- Hardware shortcut: 97/99 FracAtlas images with metal are fractured (IDEAS A-x6).

## Next task
0. External-review follow-ups are done (D-020); don't redo them. Open item from it: P-7 run lease.
1. When the L4 jobs finish: `uv run python scripts/analysis/llm_table.py medgemma2-e4b-q4
   gemma4-e4b-base gemma4-e4b-sft --out docs/experiments/T-031/` → write
   `docs/experiments/T-031.md` (base models) and `T-034.md` (fine-tuned vs base).
2. When `oa-knee-eval` finishes: download `knee_eval/knee-seg3d-unet-3e9415e0/` (seg-val/test,
   agent-test summaries) → `docs/experiments/T-041.md` and the T-045 model row; `bench/` →
   `docs/experiments/T-042.md`.
3. T-022: approve and launch the GRAZPEDWRI-DX cache build on a Colab VM (see State), then the
   pretrain → FracAtlas fine-tune ablation.
4. Relaunch MedGemma nothink on an L4 once `oa-sft` has released it.
5. PR `feat/t03x-llm-agent` → `main`, then `fix/review-hardening` → `main`.

## Open questions for the human
- T-022: OK to download the 16 GB GRAZPEDWRI-DX images on a Colab VM and push a uint8 cache to
  the private Hub dataset repo?
- The SFT/base Gemma eval takes several L4 hours; stop it early (`ctl.sh stop oa-sft`) if the
  compute units are needed elsewhere.
- MedGemma 2 safetensors are gated (HAI-DEF terms). If you accept them on
  huggingface.co/google/medgemma-2-E4B-it, `train_gemma4_qlora.py --model google/medgemma-2-E4B-it`
  fine-tunes MedGemma itself (D-019).
