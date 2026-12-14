# HANDOFF: where we are

_Last updated: 2026-12-14 ~12:40 CET (session 10)._ Keep this short: current state, next task, what is
unverified. History goes in git, DECISIONS.md and docs/learn/LOGBOOK.md.

## State
- `main` = PRs #6-#8 (sessions 8-10, the spine start, the P-14 fix), all merged 2026-12-14.
- **GPU job running** (started 2026-12-14 ~09:20 UTC from `main` at 546db8a). It has a
  laptop watcher (`ctl.sh autostop`) that stops its VM when the job ends. **The laptop must not
  sleep**: the watcher dies, and Colab reclaims the VM about 20 min later. Colab can also reclaim a
  VM on its own (the T4 on 2026-12-14): relaunching the same command resumes from the Hub.

  | session | GPU | job | then |
  |---|---|---|---|
  | `oa-rft` | L4 | T-039 round `rft1`: sample v3 (5 scenarios × 4 cells × 20 × 4) → build data → QLoRA from base → GGUF → eval under every prompt | judge (step 1 below) |

  The RFT sampling writes only to `/content/rft/rft1/` for about an hour. Since P-14, `peek`
  counts writes there as activity (its watcher also runs with `OA_STALL_MIN=180`). If a chain
  died, relaunch the same command: finished cells and checkpoints resume from the Hub.
- **Session 10 results** (all in docs): T-038 SFT v3 **REJECT** (D-034; 14/18 combined
  failures are `"region": null`); T-031 done (MedGemma nothink weak); A-x15 fold 0: ulna 5 → 6 of
  11. **A-x15 second look (folds 1-4): ulna 10/30 → 18/30, radius +0.23° (noise), one radius
  lost (D-036).** The T4 VM was reclaimed mid-queue at ~11:15; the relaunch (`oa-ax15b`) resumed
  fold 3 from its Hub checkpoint. The direction review is docs/reviews/2026-12-14-direction.md.
- **Spine module started (Phase 4, docs/modules/S_spine_xray.md):** T-050 ✅ Cobb geometry
  (`tools/spine.py`, 13 tests). Prior-art audit done (PRIOR_ART.md, D-035). **T-051 is blocked
  on the owner confirming the AASCE licence.**
- **The GitHub repo is PUBLIC.** Lübeck-derived per-image data never goes in git (D-023); AASCE
  images and labels neither (D-035). SKELEX weights never leave the VM (D-024).

## Next tasks, in order
1. **When `oa-rft` finishes:** compare
   `uv run python scripts/analysis/llm_table.py gemma4-e4b-base gemma4-e4b-sft gemma4-e4b-sft-v3 gemma4-e4b-rft1 --out <dir> --compare gemma4-e4b-sft-v3 gemma4-e4b-rft1`,
   then `--compare gemma4-e4b-base gemma4-e4b-rft1`, then `--compare gemma4-e4b-sft gemma4-e4b-rft1 --only combined`.
   Write `docs/experiments/T-039.md` (also: how many samples were kept per scenario, and how
   many null-region answers rft1 still writes). Then apply the D-034 stop rule if the owner has
   taken it.
2. **T-035** (an L4 hour), on whichever student is served:
   `scripts/colab/launch.sh configs/fracture/fa_cls_r18.yaml --cmd shell --session oa-t035 --gpu L4 --train-args "scripts/colab/t035_bf16.sh <lora repo> <tag>"`.
3. **Spine:** once the licence is confirmed, T-051 (adapter for the Kaggle mirror layout:
   `train/*.jpg`, `train_txt/{landmarks,angles,filenames}.csv`; patient-grouped split; check our
   Cobb definition against `angles.csv`). Then T-052 (landmark model).
4. T-048 follow-up (out-of-fold thickness calibration: GPU).

## Unverified / known issues
- Why v3 writes `"region": null` under the combined prompt is a hypothesis (T-038.md).
- Our Cobb definition (`tools/spine.py`) is AASCE-style but not yet checked against AASCE's own
  angles (T-051).
- The strict gate flags an impression that quotes the user's (wrong) number to refute it. Kept
  strict on purpose (T-031).
- The gate checks bone attribution per finding, not inside the impression text (D-028).
- Kaggle T4x2 DDP is still unverified live. Data loading caps the 2-vCPU T4 (IDEAS P-10).
- Hardware shortcut: 97/99 FracAtlas images with metal are fractured (IDEAS A-x6).

## Open questions for the owner
- **AASCE licence (blocks T-051):** open aasce19.grand-challenge.org in a browser (our fetch got
  HTTP 403) and read the data terms, or write to the organisers. A secondary source says PDDL 1.0
  (public domain). Reply with what it says; nothing is downloaded until then (D-035).
- **Stop rule (D-034 item 4):** if rft1 fails, serve SFT v2 with the combined prompt only?
  That drops the X-ray-only prompt from D-025's "every prompt" requirement.
- **T-047:** accept the rules of the Kaggle competition "RSNA Knee Abnormality Detection"
  (kaggle.com/competitions/rsna-knee-abnormality-detection/rules) with the account behind
  `~/.kaggle/access_token`. Read the data-use clause: we assume non-commercial research use.
- **MedGemma 2 weights** (gated, HAI-DEF): now low priority. With reasoning off it is weaker than
  Gemma 4 base (T-031).
