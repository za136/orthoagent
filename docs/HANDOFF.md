# HANDOFF: where we are

_Last updated: 2026-12-14 (session 10)._ Keep this short: current state, next task, what is
unverified. History goes in git, DECISIONS.md and docs/learn/LOGBOOK.md.

## State
- Branch `feat/session8-replan` (PR #6) holds sessions 8-10. `main` = PRs #2-#5.
- **No GPU jobs are running** (`colab sessions`: none, 2026-12-14). Everything queued on
  2026-12-10 finished, and was scored in session 10:
  - **T-038 SFT v3: REJECT** vs base and vs v2 (D-031). 14 of its 18 combined-FracAtlas failures
    are one slip, `"region": null`. The real gaps are injection (16-17/20) and FracAtlas
    unknown_case under the X-ray prompt (7/20). The verdict stands (D-034). **SFT v2 stays the
    best student.** Page: experiments/T-038.md.
  - **T-031 done.** MedGemma 2 with reasoning off is grounded 0.49-0.57 (unreadable reports,
    silent endings), clearly below Gemma 4 base. Fine-tuning Gemma 4 was the right call.
  - **A-x15 fold 0:** ulna coverage 5 → 6 of 11, mean error 2.75° → 2.27°. That is small but
    meets the rule, so the second look on folds 1-4 is next (configs added:
    `graz_axis_unet_r18_f{1..4}_ulnaunk.yaml`).
- **Direction review** (docs/reviews/2026-12-14-direction.md): no new bone until the LLM serving
  choice is settled. The next module is the **spine** (Cobb angle on frontal X-rays, IDEAS S-1).
  The page records the reasoning and what would change it.
- Earlier (session 8): T-037 MCP server ✅, T-022 ✅ (no pretraining gain), T-026 ✅ (3.28° vs the
  paper's 4.10°), T-048 🟡, T-049 ✅.
- **The GitHub repo is PUBLIC.** Lübeck-derived per-image data never goes in git; commit T-026
  aggregates only (D-023). SKELEX weights never leave the VM (D-024).

## Next tasks, in order
1. **T-039, one RFT round** (about 4 h on an L4; D-033, D-034):
   ```bash
   scripts/colab/launch.sh configs/fracture/fa_cls_r18.yaml --cmd shell --session oa-rft --gpu L4 \
     --train-args "scripts/colab/rft.sh SCENARIOS=injection,unknown_case,paraphrase,unavailable,tool_error"
   OA_STALL_MIN=60 scripts/colab/ctl.sh autostop oa-rft 5
   ```
   Judge it with `llm_table.py gemma4-e4b-base gemma4-e4b-sft-v3 gemma4-e4b-rft1 --compare gemma4-e4b-sft-v3 gemma4-e4b-rft1`
   and `--compare gemma4-e4b-base gemma4-e4b-rft1`, plus vs v2 `--only combined`.
   **If rft1 fails:** the proposed stop rule (D-034 item 4; needs the owner's yes) serves SFT v2
   with the combined prompt and ends LLM tuning for now.
2. **A-x15 second look** (4 T4 runs, one VM, one after another):
   `scripts/colab/launch.sh configs/fracture/graz_axis_unet_r18_f1_ulnaunk.yaml,configs/fracture/graz_axis_unet_r18_f2_ulnaunk.yaml,configs/fracture/graz_axis_unet_r18_f3_ulnaunk.yaml,configs/fracture/graz_axis_unet_r18_f4_ulnaunk.yaml --gpu T4`
   Then pull the four runs, `eval-axis --run <the four> --summary docs/experiments/T-026/folds1-4-ulnaunk.json`,
   and report it next to the first look, labelled "second look" (D-023).
3. **T-035** (an L4 hour), on whichever student is served:
   `scripts/colab/launch.sh configs/fracture/fa_cls_r18.yaml --cmd shell --session oa-t035 --gpu L4 --train-args "scripts/colab/t035_bf16.sh <lora repo> <tag>"`.
4. **Spine module (S-1).** Start with the prior-art audit (PRIOR_ART.md rule). First candidate:
   AASCE (609 frontal X-rays, 68 landmarks; licence to verify). Write down the start date: the
   platform claim is "days, not weeks".
5. T-048 follow-up (out-of-fold thickness calibration: GPU).

Colab reminders: a VM nobody talks to is reclaimed in about 20 min, so keep `ctl.sh autostop`
running. Always `ctl.sh stop` an idle session. To see what really runs on a VM, exec a small
diagnostic (log size and age, `ps`, `nvidia-smi`); `peek` on a missing log says IDLE (a2d5a04).

## Unverified / known issues
- Why v3 writes `"region": null` under the combined prompt is a hypothesis (knee-schema nulls
  in the same prompt, fewer combined X-ray examples than v2), not tested (T-038.md).
- The strict gate flags an impression that quotes the user's (wrong) number to refute it. Kept
  strict on purpose (T-031).
- The gate checks bone attribution per finding, not inside the impression text (D-028).
- Kaggle T4x2 DDP is still unverified live. Data loading caps the 2-vCPU T4 (IDEAS P-10).
- Hardware shortcut: 97/99 FracAtlas images with metal are fractured (IDEAS A-x6).

## Open questions for the owner
- **Stop rule (D-034 item 4):** if rft1 fails, serve SFT v2 with the combined prompt only?
  That drops the X-ray-only prompt from D-025's "every prompt" requirement.
- **T-047:** accept the rules of the Kaggle competition "RSNA Knee Abnormality Detection"
  (kaggle.com/competitions/rsna-knee-abnormality-detection/rules) with the account behind
  `~/.kaggle/access_token`. Read the data-use clause: we assume non-commercial research use.
- **MedGemma 2 weights** (gated, HAI-DEF): now low priority. With reasoning off it is weaker than
  Gemma 4 base (T-031).
