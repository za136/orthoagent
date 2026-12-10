# HANDOFF: where we are

_Last updated: 2026-12-10 ~12:00 CET (session 8)._ Keep this short: current state, next task,
what is unverified. History goes in git and DECISIONS.md.

## State
- Session 8 works on `feat/session8-replan` (pushed; PR to `main` open). `main` = PRs #4/#5.
- **Re-plan after a prior-art audit** (docs/PRIOR_ART.md, D-023..D-025). New tasks: T-037,
  T-038, T-039, T-047 (blocked), T-048.
- **Session 8 results:**
  - **T-037 ✅** MCP server: `orthoagent mcp [--combined]` serves every tool plus the grounding
    gate (`check_report`) over stdio. Client configs are in RUNBOOK_CLOUD.md.
  - **T-048 🟡** knee thickness calibration: a val-fitted per-plate offset on `mean_mm`, applied
    automatically for the calibrated run (`configs/calibration/`). Test bias fell from
    0.10-0.13 mm to 0.02-0.04 mm. The < 0.03 mm target is met on femoral only: 40 val volumes
    cannot certify it (D-027).
  - **T-022 answered:** GRAZ wrist pretraining gives no gain on FracAtlas test (0.882 vs 0.889,
    paired DeLong p = 0.69). ImageNet init stays (D-029). The SKELEX reference row is queued.
  - **T-026 🔄** GRAZ cache with the Lübeck fragment axes (private Hub
    `orthoagent-data/grazpedwri-448`) and a 4-channel line U-Net with the paper's
    post-processing (D-026).
    - Fold 0 (dev): 2.75° mean / 1.44° median. Coverage: radius 27/27, ulna 5/11.
    - The agent with the U-Net is grounded 27/27.
    - The gate now checks bone attribution: REGION_MISMATCH (D-028).
    - Folds 1-4 are training.
  - **T-038 🔄** SFT v3 data (2,000 re-gated examples across the three prompts) is on the Hub at
    `orthoagent-sft/v3`. The QLoRA run plus the eval are queued.
  - New tools: `compare-auroc` (paired DeLong), `eval-axis` with several runs (pooled folds),
    `calibrate-thickness`, `eval-agent --axis-fold`.
- **The GitHub repo is PUBLIC.** Lübeck-derived per-image data (label angles, the list of
  labelled images) never goes in git. Commit T-026 aggregates only; per-image rows go to `runs/`
  (D-023). SKELEX weights never leave the VM (D-024).

## GPU jobs in flight
These are laptop background chains (`after.sh` in the session scratchpad). They die if the
laptop suspends or the Claude session ends. Check with `colab sessions` and
`scripts/colab/ctl.sh peek <session>`. **Always `ctl.sh stop` an idle session.**

| session | GPU | job | then |
|---|---|---|---|
| `oa-llm` | L4 | T-031/T-034 evals: base Gemma 4 `combined`, MedGemma 2 E4B `xray,knee,combined` (`scripts/colab/seq.sh`) | `oa-sft3` starts after it |
| `oa-sft3` | L4 | `scripts/colab/sft_v3.sh`: SFT v3, 250 steps → GGUF → eval under every prompt, tag `gemma4-e4b-sft-v3` | — |
| `oa-t4b` | T4 | T-026 folds 1-4 (`graz_axis_unet_r18_f{1..4}.yaml`), started 11:43 | `oa-skelex` starts after it |
| `oa-skelex` | T4 | `scripts/baselines/skelex_fracatlas.sh` (T-022 SKELEX row, metrics only) | — |

If a chain died, relaunch by hand, then run `OA_STALL_MIN=60 scripts/colab/ctl.sh autostop <session> 5`:
- `scripts/colab/launch.sh configs/fracture/fa_cls_r18.yaml --gpu L4 --session oa-sft3 --cmd shell --train-args "scripts/colab/sft_v3.sh"`
  (the config only names the commit; the job resumes from Hub checkpoints)
- `scripts/colab/launch.sh configs/fracture/graz_axis_unet_r18_f1.yaml,configs/fracture/graz_axis_unet_r18_f2.yaml,configs/fracture/graz_axis_unet_r18_f3.yaml,configs/fracture/graz_axis_unet_r18_f4.yaml --gpu T4 --session oa-t4b`
- `scripts/colab/launch.sh configs/fracture/fa_cls_skelex.yaml --gpu T4 --session oa-skelex --cmd shell --train-args "scripts/baselines/skelex_fracatlas.sh"`
  (no Hub checkpoints: a lost VM restarts from scratch; if ViT-L runs out of memory on the T4, use L4)

## When each job lands
1. **T-026 folds 1-4.** Pull each run, score all four, pool:
   ```bash
   for r in graz-axis-unet-r18-f1-b90edfe1 graz-axis-unet-r18-f2-107819cf graz-axis-unet-r18-f3-5d77f121 graz-axis-unet-r18-f4-bff0cb56; do
     uv run python -c "from pathlib import Path; from orthoagent.core.store import HubStore; HubStore('Zainul123/orthoagent-runs').pull(Path('runs/$r'))"; done
   uv run orthoagent eval-axis --run runs/graz-axis-unet-r18-f[1-4]-* --out runs/t026-folds1-4.jsonl \
     --summary docs/experiments/T-026/folds1-4.json
   ```
   Then pair with the paper's own per-image errors (aggregates only; needs the pinned checkout
   in `data/raw/rbpe`, see `fracture_axes.fetch_pinned`):
   `uv run python scripts/analysis/t026_vs_paper.py --rows runs/t026-folds1-4.jsonl --out docs/experiments/T-026/vs-paper.json`.
   Fill the T-026.md table (folds 1-2 are already in), then tick SPEC T-026.
2. **SKELEX.** `snapshot_download('Zainul123/orthoagent-runs', allow_patterns='baselines/skelex-fracatlas/*', local_dir='runs/hub')`,
   then `uv run orthoagent compare-auroc --a runs/hub/baselines/skelex-fracatlas/fa-cls-skelex-e6fda8fe/test.jsonl --b docs/experiments/T-021/r18-test.jsonl --names skelex imagenet-r18 --out docs/experiments/T-022/skelex-vs-r18-delong.json`.
   Fill the T-022.md row, then tick SPEC T-022 ✅.
3. **oa-llm.** `uv run python scripts/analysis/llm_table.py medgemma2-e4b-q4 gemma4-e4b-base gemma4-e4b-sft --out docs/experiments/T-031/`
   → `T-031.md` (base models) and `T-034.md` (SFT v2 vs base, per prompt).
4. **oa-sft3.** Run `llm_table.py gemma4-e4b-base gemma4-e4b-sft gemma4-e4b-sft-v3 --out docs/experiments/T-038/ --compare gemma4-e4b-base gemma4-e4b-sft-v3`,
   then the same with `--compare gemma4-e4b-sft gemma4-e4b-sft-v3 --only combined`. T-038 passes
   if the first verdict is ACCEPT and the second shows no regression (D-031, fixed before the
   result). Go to T-039 (RFT) only if it falls short.

## Unverified / known issues
- The strict gate flags an impression that quotes the user's (wrong) number to refute it. Kept
  strict on purpose (T-031).
- The gate checks bone attribution per finding, not inside the impression text (D-028).
- Kaggle T4x2 DDP is still unverified live. Data loading caps the 2-vCPU T4 (IDEAS P-10).
- Hardware shortcut: 97/99 FracAtlas images with metal are fractured (IDEAS A-x6).
- SKELEX runs at 224 px against our 448 px (not like-for-like). ViT-L at 16 × 2 accumulation on
  a T4 is untested for memory.
- T-026 ulna misses on lateral views (5 of 6 on fold 0): IDEAS A-x15. Any fix is tuned on fold 0
  only. A rerun of folds 1-4 is then a second look and must be reported as one.

## Next task (after the jobs above)
1. Close T-026, T-022, T-031/T-034 and T-038 from their results (recipes above). Then merge the PR.
2. T-039 RFT, only if v3 falls short of the teacher.
3. A-x15 (ulna coverage), T-048 follow-up (out-of-fold calibration on the train volumes: GPU).

## Open questions for the owner
- **T-047:** accept the rules of the Kaggle competition "RSNA Knee Abnormality Detection"
  (kaggle.com/competitions/rsna-knee-abnormality-detection/rules) with the account behind
  `~/.kaggle/access_token`. Only then can we download the data. Read the data-use clause: we
  assume non-commercial research use.
- MedGemma 2 safetensors are gated (HAI-DEF terms). If you accept them on
  huggingface.co/google/medgemma-2-E4B-it, `train_gemma4_qlora.py --model google/medgemma-2-E4B-it`
  fine-tunes MedGemma itself (D-019).
