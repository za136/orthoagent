# HANDOFF: where we are

_Last updated: 2026-12-10 ~16:05 CET (session 8)._ Keep this short: current state, next task,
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
  - **T-026 ✅** GRAZ cache with the Lübeck fragment axes (private Hub
    `orthoagent-data/grazpedwri-448`) and a 4-channel line U-Net with the paper's
    post-processing (D-026).
    - Fold 0 (dev): 2.75° mean / 1.44° median. Coverage: radius 27/27, ulna 5/11.
    - The agent with the U-Net is grounded 27/27.
    - The gate now checks bone attribution: REGION_MISMATCH (D-028).
    - Folds 1-4 (reported): 3.51° / 2.20° (mean / median) on all 140 images. Paired with the
      paper's own per-image errors on the 132 images both measured: 3.28° / 2.18° vs 4.10° / 3.05°,
      Wilcoxon p = 0.004, CI of the mean difference −1.50 … −0.12°. Ulna coverage is poor:
      10/30 (A-x15). Details in T-026.md.
  - **T-038 🔄** SFT v3 is trained (private `orthoagent-gemma4-e4b-sft-v3-lora`, `final/`) and
    exported (private `...-sft-v3-gguf`). Its eval under every prompt is running.
  - **T-039 🟡** RFT tooling is ready (D-033). `eval-scenarios` samples training
    trajectories (`--prompts train --repeats R --with-tools --temperature T`). `sft-from-runs
    [--base-data v3]` keeps the passing, re-gated, distinct runs and mixes them into v3.
    `scripts/colab/rft.sh` runs a whole round on an L4.
  - **T-049 ✅** calibration: the KL grader (temperature 3.02) and the D-016 ensemble (Platt plus
    its operating point, D-032). Both are applied automatically by run id.
  - New tools: `compare-auroc` (paired DeLong), `eval-axis` with several runs (pooled folds),
    `calibrate-thickness`, `calibrate-ensemble`, `eval-agent --axis-fold`.
- **The GitHub repo is PUBLIC.** Lübeck-derived per-image data (label angles, the list of
  labelled images) never goes in git. Commit T-026 aggregates only; per-image rows go to `runs/`
  (D-023). SKELEX weights never leave the VM (D-024).

## GPU jobs in flight
These are laptop background chains (`lane.sh` and `ctl.sh autostop` in the session scratchpad).
They die if the laptop suspends or the Claude session ends, and Colab then reclaims the VM about
20 minutes later. Check with `colab sessions` and `scripts/colab/ctl.sh peek <session>`.
**Always `ctl.sh stop` an idle session.**

| session | GPU | job | started |
|---|---|---|---|
| `oa-llm2` | L4 | `seq.sh`: SFT v3 eval (tag `gemma4-e4b-sft-v3`, nothink, X-ray / knee / combined), then MedGemma 2 nothink (fracatlas, knee, combined) | 15:41 |
| `oa-skelex2` | T4 | `scripts/baselines/skelex_fracatlas.sh` (T-022 SKELEX row, metrics only) | 15:16 |
| `oa-t4d` | T4 | A-x15: `graz_axis_unet_r18_f0_ulnaunk.yaml` (fold 0, unlabelled ulnae left out of the loss) | after SKELEX |

T-026 fold 4 finished (folds 1-4 are reported in T-026.md).

**All four VMs were lost on 2026-12-10, around 12:50 and 14:00.** The cause is in
`~/.config/colab-cli/colab.log`. A session's proxy token lasts about 1 hour. With `--public-api`,
the CLI refreshes it through `GET /v1beta/runtimes`, which returns 403 on this account. Every exec
then failed, and Colab reclaimed the unattended VMs. Fixed in `ctl.sh`: it refreshes through
the legacy listing before each exec (adb0fad). `llm_eval.sh` skips cells already on the Hub.

**An exec's reply can be lost, and a lost reply says nothing about the job.** The 15:00 L4
relaunch never started, but `peek` read the missing log as an empty one and said RUNNING, so the
L4 sat idle for 30 minutes. Since a2d5a04, a VM without a log is `STATUS IDLE`, autostop stops
it, and `launch.sh` retries short setup and launch execs. To see what really runs on a VM, exec
a small diagnostic script (log size and age, `ps`, `nvidia-smi`).

If a chain died, relaunch by hand, then run `OA_STALL_MIN=60 scripts/colab/ctl.sh autostop <session> 5`:
- `scripts/colab/launch.sh configs/fracture/fa_cls_r18.yaml --gpu L4 --session oa-llm2 --cmd shell --train-args "scripts/colab/seq.sh 'scripts/colab/llm_eval.sh Zainul123/orthoagent-gemma4-e4b-sft-v3-gguf gemma4-e4b-sft-Q4_K_M.gguf gemma4-e4b-sft-v3 --stages xray,knee,combined --modes nothink --per-scenario 20' 'scripts/colab/llm_eval.sh unsloth/medgemma-2-E4B-it-GGUF medgemma-2-E4B-it-UD-Q4_K_XL.gguf medgemma2-e4b-q4 --stages xray,knee,combined --modes nothink --per-scenario 20'"`
  (the config only names the commit; finished cells are skipped)
- `scripts/colab/launch.sh configs/fracture/fa_cls_skelex.yaml --gpu T4 --session oa-skelex2 --cmd shell --train-args "scripts/baselines/skelex_fracatlas.sh"`
  (no Hub checkpoints: a lost VM restarts from scratch)

## When each job lands
1. **T-026 folds 1-4 (done 2026-12-10; kept as the recipe for a rerun).** Pull each run, score
   all four, pool:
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
3. **MedGemma nothink (oa-llm2, after v3).** `uv run python scripts/analysis/llm_table.py medgemma2-e4b-q4 gemma4-e4b-base gemma4-e4b-sft --out docs/experiments/T-031/`
   → `T-031.md` (base models) and `T-034.md` (SFT v2 vs base, per prompt).
4. **SFT v3 (oa-llm2).** Run `llm_table.py gemma4-e4b-base gemma4-e4b-sft gemma4-e4b-sft-v3 --out docs/experiments/T-038/ --compare gemma4-e4b-base gemma4-e4b-sft-v3`,
   then the same with `--compare gemma4-e4b-sft gemma4-e4b-sft-v3 --only combined`. T-038 passes
   if the first verdict is ACCEPT and the second shows no regression (D-031, fixed before the
   result). Go to T-039 (RFT) only if it falls short of the teacher (D-025). Then sample the weak
   scenarios (about 4 h on an L4: sampling, training, eval):
   `scripts/colab/launch.sh configs/fracture/fa_cls_r18.yaml --cmd shell --session oa-rft --gpu L4 --train-args "scripts/colab/rft.sh SCENARIOS=injection,unknown_case"`
   (knobs: D-033). Judge rft1 vs v3 with `llm_table.py ... --compare gemma4-e4b-sft-v3 gemma4-e4b-rft1`.

## Unverified / known issues
- The strict gate flags an impression that quotes the user's (wrong) number to refute it. Kept
  strict on purpose (T-031).
- The gate checks bone attribution per finding, not inside the impression text (D-028).
- Kaggle T4x2 DDP is still unverified live. Data loading caps the 2-vCPU T4 (IDEAS P-10).
- Hardware shortcut: 97/99 FracAtlas images with metal are fractured (IDEAS A-x6).
- SKELEX runs at 224 px against our 448 px (not like-for-like). ViT-L at 16 × 2 accumulation on
  a T4 is untested for memory.
- T-026 misses 20 of 30 ulnae on folds 1-4, mostly frontal views. Likely cause: sparse ulna
  labels, with 99 fractured ulnae left unlabelled (IDEAS A-x15). Any fix is tuned on fold 0
  only. A rerun of folds 1-4 is then a second look and must be reported as one.

## Next task (after the jobs above)
1. Close T-026, T-022, T-031/T-034 and T-038 from their results (recipes above). Then merge the PR.
2. T-039 RFT, only if v3 falls short of the teacher (recipe in step 4 above).
3. **A-x15 result** (when `oa-t4d` lands): pull `graz-axis-unet-r18-f0-ulnaunk-0d04e098`, then
   `uv run orthoagent eval-axis --run runs/graz-axis-unet-r18-f0-ulnaunk-0d04e098 runs/graz-axis-unet-r18-f0-05842730 --summary docs/experiments/T-026/f0-ulnaunk.json`.
   Ulna coverage on fold 0 was 5/11 (angle error 2.75° mean). If coverage rises and the error
   holds, rerun folds 1-4 with the setting and report them as a second look (D-023).
4. **T-035** (an L4 hour): `scripts/colab/launch.sh configs/fracture/fa_cls_r18.yaml --cmd shell --session oa-t035 --gpu L4 --train-args "scripts/colab/t035_bf16.sh Zainul123/orthoagent-gemma4-e4b-sft-v3-lora gemma4-e4b-sft-v3"`,
   then `llm_table.py gemma4-e4b-sft-v3 gemma4-e4b-sft-v3-bf16`. Q4_K_M vs bf16, same grid.
5. T-048 follow-up (out-of-fold calibration on the train volumes: GPU).

## Open questions for the owner
- **T-047:** accept the rules of the Kaggle competition "RSNA Knee Abnormality Detection"
  (kaggle.com/competitions/rsna-knee-abnormality-detection/rules) with the account behind
  `~/.kaggle/access_token`. Only then can we download the data. Read the data-use clause: we
  assume non-commercial research use.
- MedGemma 2 safetensors are gated (HAI-DEF terms). If you accept them on
  huggingface.co/google/medgemma-2-E4B-it, `train_gemma4_qlora.py --model google/medgemma-2-E4B-it`
  fine-tunes MedGemma itself (D-019).
