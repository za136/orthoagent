# HANDOFF: where we are

_Last updated: 2026-12-23 (end of session 14: CI on GitHub, the harness question)._ Keep this short:
current state, next task, what is unverified. History goes in git, DECISIONS.md and
docs/learn/LOGBOOK.md.

## Start here (next session)
1. **Stay on branch `feat/t082-ci`,** the head of the stack: `main` still has an old copy of this page.
   Check with `git branch --show-current` and `gh pr checks 21`. Both jobs were green on 96d89bc; after it
   only this page and one entry in IDEAS changed.
2. **Ask the owner these five questions,** unless their message already answers them. They were first
   asked on 2026-12-23. Do none of it without a yes.

   | | Question | Advice |
   |---|---|---|
   | a | Merge the nine open PRs into `main`? | Yes, before anything else: nothing was merged since 14 December |
   | b | A private GitHub repo for `~/rsi-harness`? | Yes: it exists only on this laptop, in no backup |
   | c | Which licence for this public repo? | Apache 2.0 is the usual choice |
   | d | Turn on branch protection for `main` (both checks required) and secret push protection? | Yes, right after the merge; both are free |
   | e | May G-18 change the frozen red-team runner? | Yes: without it the lies told in words cannot be added |

3. **If (a) is yes,** run this. It has not been run yet. A rehearsal in a throwaway worktree merged all nine
   without a conflict, and the result was identical to the head of the stack.
   ```bash
   for n in 12 13 15 16 17 18 19 20 21; do
     gh api -X PATCH repos/za136/orthoagent/pulls/$n -f base=main --jq .base.ref
     for i in $(seq 10); do [ "$(gh api repos/za136/orthoagent/pulls/$n --jq .mergeable)" = true ] && break; sleep 3; done
     gh api -X PUT repos/za136/orthoagent/pulls/$n/merge -f merge_method=merge --jq .message || { echo "stopped at #$n"; break; }
   done
   ```
   - If it stops, find out why, then start again at that number.
   - Afterwards: `git checkout main && git pull`, GitHub green on `main`, and #14 closed by itself.
   - Do not use `gh pr edit` on this laptop: gh 2.45 fails with "Projects (classic) is being deprecated".
4. **Then build,** on a new branch:
   - **G-18** if (e) is yes: an RSI session, see "Next tasks" 1.
   - **Otherwise T-061, the input guard.** First a failing test in `tests/test_input_guard.py`: two synthetic
     X-rays glued side by side must come back from `analyze` as `UNSUPPORTED_INPUT`, without a
     measurement. For the check on real pictures, glue views from `data/grazpedwri-448` (local only). The two
     web pictures of D-042 are not under `data/` or `runs/` (searched by name).
5. **The full check in 67 s instead of over 2 min** (same tests; P-17): lint first, then five parts side by
   side with `OMP_NUM_THREADS=1`: smoke · `test_onnx`, `test_receipts` · `test_training`, `test_classifier`,
   `test_agent_fracatlas` · `test_dense`, `test_axis_task` · all other tests with `--ignore`.

## State
- `main` = PRs up to #11 (sessions 8-10, the spine start, the product direction), all merged 2026-12-14.
  **Open PRs, a stack; merge in this order, each with a merge commit (the RSI ledger records
  commit SHAs):** #12 `fix/agy-review-cleanup` (T-076, D-040) → #13 `feat/rsi-t074` (T-039
  judged, T-074, T-077, T-078, D-041) → #15 `rsi/session-20261217` (RSI session 2, T-079) →
  #16 `feat/t060-analyze-file` (T-060, D-042) → #17 `feat/t062-receipts` (T-062, D-043) →
  #18 `feat/t067-onnx` (T-067, D-044) → #19 `feat/t068-golden` (T-068, D-045) →
  #20 `feat/t080-face-profile` (T-080, D-046) → #21 `feat/t082-ci` (T-082, D-047; contains #14).
  Before each merge, retarget that PR to `main`.
- **T-082 is done (D-047): GitHub runs all of `scripts/verify.sh` on every pull request,** on two clean
  machines (documented install on Python 3.10; every extra on 3.12, nothing skipped). #21 is the
  head of the stack, so its checks cover the whole stack. The first run found a real bug (a neck angle
  that depended on the CPU), fixed in the same PR.
- **Do we need a harness?** No new one (`docs/reviews/2026-12-23-harness-review.md`). Worth adding: word
  checks in the gate (G-18), then one repair turn for the language model (T-075).
- **Project review, 2026-12-23:** `docs/reviews/2026-12-23-project-review.md`. Main findings: the
  gate reads numbers, not words (G-18); nothing merged since 14 December, no branch protection (the
  missing CI is done: T-082); a public repo without a licence; pictures we never trained on still get confident answers (T-061).
- **T-080 is done (D-046), a side test the owner asked for:** `scripts/face/photo_to_head.py`
  (Google GNM, own environment) → head file → `orthoagent face` → grounded jaw profile.
  - Against 3D scans of 256 people: chin angle from a side photo off by 1.9° (guessing: 4.8°).
    From a front photo only a chin off to one side is reported.
  - The bite is `NOT_VISIBLE`. No class III verdict, no beauty score, no "after surgery" picture.
    Sleep apnea = NoSAS from five answers, never from the face.
  - Results: `docs/experiments/T-080.md`. Module page: `docs/modules/F_face_photo.md`.
  - Photos, scans and per-person numbers are only in `data/face/` (not in git, not in the Drive
    mirror).
- **#14 `fix/fresh-install-deps`** (the documented install lacked scipy and pillow) is merged into #21,
  conflicts resolved. It needs no work of its own: once #21 is on `main`, GitHub closes it as merged.
- **T-060 is done (D-042):** `orthoagent analyze FILE --checkpoint runs/fa-cls-r18-2ce8f816
  --detector runs/fa-det-centernet-r18-b2c1ac65 [--axis-model runs/graz-axis-unet-r18-f0-05842730]`
  takes any PNG/JPG/DICOM (`uv sync --extra dicom`). The file path gives the models the cache
  pixels bit for bit (4,024/4,024 FracAtlas, 400/400 GRAZ), ~6 s on the laptop CPU. On public
  files it was grounded but sometimes wrong: a close-up film photo missed its fracture, and a
  two-view composite got a cross-view angle (IDEAS A-x16). T-061 must refuse both.
- **T-062 is done (D-043):** `analyze ... --overlay out.png` draws each number's box or axes
  on the file, labelled "radius 6.53° [r2]" with the call id the report cites, plus a caution
  footer. The JSON always carries the same `receipts` list (for T-069 and T-071).
- **T-067 is done (D-044):** `orthoagent export-onnx --run runs/<id>` (`uv sync --extra onnx`)
  writes `runs/<id>/onnx/` (float32, fp16-weight and int8-weight files + manifest with sha256);
  `--runtime onnx` runs them without torch (`analyze` 2.4 s instead of 6.1 s);
  `onnx-check` holds them to PyTorch on real cases. fp32 passes everywhere (0 flips on 359
  FracAtlas test cases; angles identical on fold 0). fp16w passes for the axis model only (the
  fracture models flip one case sitting 0.00002 above the threshold); int8w fails both. The
  three served runs are already exported locally.
- **T-068 is done (D-045):** `orthoagent golden` writes `tests/golden/`: 7 families, 124 cases
  that the TypeScript port must reproduce. `tests/test_golden.py` fails when the code moves a
  number without regenerating the files.
  - The post-processing now lives in pure functions: `heads.detector_boxes`, `fuse_fracture`,
    `axis_bones`; `xray_tools.fracture_output`, `bone_output`.
  - The fixtures pin five traps a port would fall into: Python's round, float32 thresholds,
    scipy's edge erosion, the tie rules, and the axis endpoint order. The endpoint order came
    from LAPACK; it is now fixed: upper end first.
- **No GPU job is running** and no Colab session is open (checked 2026-12-16). The `oa-rft`
  round finished; **T-039 is REJECT** against v3, base and v2 (docs/experiments/T-039.md).
  Under D-037 item 4, **SFT v2 with the combined prompt is the served student**, and the LLM
  stays frozen. Cause: rft1 repeats tool calls (160/400 runs); the filter could not see it.
- **RSI (D-041):** the harness is `~/rsi-harness` (a separate local repo, **not pushed**). This
  repo has `.rsi/project.toml` (guards, the target `gate_catch_rate`, frozen and append-only
  evals) and a hash-chained ledger. Session 1 used its budget (3/3), all KEEP:
  T-074 cases → T-074 `ENTITY_MISMATCH` (red-team 152/152) → three new holes pinned (T-079).
  **Session 2 (2026-12-17, branch `rsi/session-20261217`), 3/3, all KEEP:** T-079 closed
  (169/169) → five older holes pinned (hyphenated '37.9-degree' / '6.7-mm' numbers and '37.9º'
  were never scanned) → closed: red-team **231/231**, 0 false rejects (112 honest variants,
  11,264 teacher rows). `rsi report` prints both sessions; `rsi ledger verify` OK.
  A local pre-commit secret scan is installed (`.git/hooks/pre-commit`, P-15 half done).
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

0. **Owner, first:** the five questions under "Start here".
   **Owner decides:** the jaw as a real module? Then on side X-rays (T-081, after T-052), where
   bone and teeth are visible. A face photo cannot get there.
1. **Owner:** review the two RSI sessions (`rsi report`, LOGBOOK); both are in the stack (#13, #15).
   **Next RSI session, after your review:** G-18 first (pin the word lies of the review, then
   close them; the owner must allow a change to the frozen runner), then G-17 (pin the two known
   false rejects, then fix them), then G-16 (numbers as words, slash lists). Merge rsi-harness 0.1.2 (branch
   `fix/report-lists-every-lesson`) before it.
2. **Track 1 (laptop), in order** (design: `docs/DEPLOYMENT.md`, D-039): ~~T-060~~ ✅ →
   ~~T-062~~ ✅ → ~~T-067~~ ✅ → ~~T-068~~ ✅ → **T-069 `web/` package (next)**. The project review
   advises T-061 (input guard) and T-064 (± bands) before it, because `analyze` answers today:
   - TypeScript + Vitest + onnxruntime-web, run against `tests/golden/`;
   - it also measures browser timing (moved from T-067);
   - this laptop has node 26 and npm, but no pnpm; a headless Chromium is in
     `~/.cache/ms-playwright` since session 13;
   - it must settle Pillow's resampler (D-045).

   Then T-070, the page on zainlabs-site; T-071 MCP
   `open_image` + MedOS contracts (on `FileCaseStore`, the receipts list and `--runtime onnx`);
   T-061 input guard (with the A-x16 cases) and T-064 ± bands before any public page. T-073..T-075 from the agy review (D-040; T-076 cleanup
   done on branch `fix/agy-review-cleanup`). T-072 release register any time (the axis model is
   not public until the Lübeck authors agree).
3. **Track 2 (GPU):** T-051 AASCE (unblocked by D-038: Kaggle mirror
   `wahyurahmaniar/aasce-miccai-2019-x-ray-dataset`, private only; patient-grouped split; check
   our Cobb definition against `angles.csv`) → T-052 landmark model → T-053 → T-054/55 on the
   T-060 path.
4. T-035 (Q4 vs bf16, an L4 hour) on SFT v2 (the served student); T-048 follow-up (GPU).

## Unverified / known issues
- **The repair turn (T-075) has never been tried.** "14 of 50 failures would be enough" is what it would
  take to match SFT v2, not a result.
- **GitHub has tested only the head of the stack (#21).** #12 to #20 have no checks of their own, because
  the workflow file arrives with #21.
- **The face tool has never seen a phone photo of a real person** (T-080): the 256 test photos are
  studio pictures, and the only video was a synthetic head. Also untested: children, older people,
  darker skin, people with a known jaw problem. IDEAS F-2 is the cheap first check.
- **The face reference group** is 256 mostly young, lighter-skinned volunteers, and its data is
  CC BY-NC: a commercial product needs its own group.
- **ONNX in a browser is untested:** T-067 ran ONNX Runtime natively (CPU). The graphs use
  only plain operations, but load and run times in ONNX Runtime Web are T-069's to measure.
- **The DICOM reader has seen only synthetic DICOMs** (T-060 tests: windows, VOI LUT, MONOCHROME1,
  spacing tags, compressed syntax). No real hospital DX/CR file was available. The first real
  one is its first real test: check its notes and spacing status by eye.
- Why v3 writes `"region": null` under the combined prompt is a hypothesis (T-038.md).
- Our Cobb definition (`tools/spine.py`) is AASCE-style but not yet checked against AASCE's own
  angles (T-051).
- The strict gate flags an impression that quotes the user's (wrong) number to refute it. Kept
  strict on purpose (T-031).
- `ENTITY_MISMATCH` (T-074) has only been tested by the red-team: no stored LLM run has a
  per-bone or curve output yet. The first LLM eval on a wrist or spine case will be its first
  real test. Three known holes are pinned (T-079).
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

## Skills review (session 14)
- ✅ **Test first:** both new tests were seen red before the fix: the neck fold on the old code, the
  public-repo test on planted files.
- ⚠️ **Git:** the stack is nine PRs deep. Merge before starting more branches.
- ⚠️ **Speed:** `verify.sh` runs in one piece; five parts side by side take about half the time (P-17).
