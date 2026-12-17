# HANDOFF: where we are

_Last updated: 2026-12-14 (session 10d: cross-project review)._ Keep this short: current state, next task, what is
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
  (`tools/spine.py`, 13 tests). Prior-art audit done (PRIOR_ART.md, D-035). T-051 is unblocked (D-038).
- **The GitHub repo is PUBLIC.** Lübeck-derived per-image data never goes in git (D-023); AASCE
  images and labels neither (D-035). SKELEX weights never leave the VM (D-024).

## Next tasks, in order
Direction (D-037, `docs/reviews/2026-12-14-product-direction.md`): **two parallel tracks**.
Laptop = Phase 5 "first user"; GPU = the spine. The LLM is frozen after T-039.

1. **When `oa-rft` finishes:** compare
   `uv run python scripts/analysis/llm_table.py gemma4-e4b-base gemma4-e4b-sft gemma4-e4b-sft-v3 gemma4-e4b-rft1 --out <dir> --compare gemma4-e4b-sft-v3 gemma4-e4b-rft1`,
   then `--compare gemma4-e4b-base gemma4-e4b-rft1`, then `--compare gemma4-e4b-sft gemma4-e4b-rft1 --only combined`.
   Write `docs/experiments/T-039.md` (samples kept per scenario; null-region count). **Stop rule
   is decided (D-037 item 4):** if rft1 fails, serve v2 with the combined prompt; no more rounds.
2. **Track 1 (laptop), in order** (design: `docs/DEPLOYMENT.md`, D-039): T-060 `analyze <file>`
   → T-062 overlays → T-067 ONNX + parity → T-068 golden fixtures → T-069 `web/` package →
   T-070 page on zainlabs-site; T-071 MCP `open_image` + MedOS contracts; T-061 input guard and
   T-064 ± bands before any public page. T-073..T-075 from the agy review (D-040; T-076 cleanup
   done on branch `fix/agy-review-cleanup`). T-072 release register any time (the axis model is
   not public until the Lübeck authors agree).
3. **Track 2 (GPU):** T-051 AASCE (unblocked by D-038: Kaggle mirror
   `wahyurahmaniar/aasce-miccai-2019-x-ray-dataset`, private only; patient-grouped split; check
   our Cobb definition against `angles.csv`) → T-052 landmark model → T-053 → T-054/55 on the
   T-060 path.
4. T-035 (Q4 vs bf16, an L4 hour) on whichever student is served; T-048 follow-up (GPU).

## Unverified / known issues
- Why v3 writes `"region": null` under the combined prompt is a hypothesis (T-038.md).
- Our Cobb definition (`tools/spine.py`) is AASCE-style but not yet checked against AASCE's own
  angles (T-051).
- The strict gate flags an impression that quotes the user's (wrong) number to refute it. Kept
  strict on purpose (T-031).
- The gate checks bone attribution per finding, not inside the impression text (D-028).
- Kaggle T4x2 DDP is still unverified live. Data loading caps the 2-vCPU T4 (IDEAS P-10).
- Hardware shortcut: 97/99 FracAtlas images with metal are fractured (IDEAS A-x6).

## Cross-project review (2026-12-14, session 10d)
`docs/reviews/2026-12-14-enterprise-lab-review.md` compares the owner's other repo
`enterprise-agent-lab` (clinical calculators on AWS CPU) with orthoagent, MedOS and the site. The
same file is in the lab's repo.
- **Proposal, not decided:** orthoagent becomes the single home of the clinical calculators
  (IDEAS M-1), and the lab becomes the ops/serving lab that depends on it.
- **Small ideas it gave orthoagent:** P-15 (secret-scan hook) and G-13 (grammar-constrained
  final report against `"region": null`).
- Its §9 questions are for the owner. Nothing changes the Track 1/2 order above until the owner
  answers.

## agy review triage (2026-12-14, session 10e, D-040)
`docs/reviews/2026-12-14-agy-feedback.md` has a triage note on top.
- **Fixed, with tests (T-076):** a 0.5 px axis-endpoint offset, MCP report registration, and a
  memmap copy.
- **Folded into acceptance criteria:** T-060 (letterbox and DICOM), T-061, T-064, T-067.
- **New tasks:** T-073 (draggable receipts, plus a labelling mode for our own CC BY axis labels),
  T-074 (gate checks the impression text), T-075 (grammar-constrained report).
- **Parked:** its spine extras and its displacement feature are not valid on our data (D-040).

## Open questions for the owner
- **enterprise-agent-lab** (review §9): is it a portfolio/AWS-practice repo or part of the
  product? May orthoagent own the clinical calculators? Should the lab run or park its Sprint 3
  QLoRA? (Advice: fix its eval first.)
- AASCE: decided by D-038 (non-commercial research use). If you ever read the official terms
  and they forbid it, say so: we delete the data and derived weights.
- Stop rule: decided by D-037 item 4 (the owner delegated it).
- **T-047:** accept the rules of the Kaggle competition "RSNA Knee Abnormality Detection"
  (kaggle.com/competitions/rsna-knee-abnormality-detection/rules) with the account behind
  `~/.kaggle/access_token`. Read the data-use clause: we assume non-commercial research use.
- ~~Lübeck authors (T-072)~~: decided by the owner (D-040). No request while we are in
  development; send it when a public release is planned. The axis model stays local until then.
- **MedGemma 2 weights** (gated, HAI-DEF): now low priority. With reasoning off it is weaker than
  Gemma 4 base (T-031).
