# Ideas and improvement backlog

Unscheduled ideas. When one becomes real work, give it a T-id in SPEC.md and link back here.
Add anything you discover while working, with one line on why it matters.

## Platform
- **P-1 Experiment tracker view:** a tiny script that turns `metrics.jsonl` from several runs
  into one comparison plot/table (pandas + matplotlib), or Trackio on HF Spaces.
- **P-2 EMA weights:** exponential moving average of weights, often +accuracy for free. Must
  go into the checkpoint.
- **P-3 Config inheritance:** `base:` key in YAML so GPU configs extend smoke configs.
- **P-4 Async checkpoint upload:** push to the HF Hub in a background thread so big 3D
  checkpoints don't pause training.
- **P-5 Viewer:** export cases + masks + axes to the MedOS `viz_bundle` format and view them in
  `~/LAB/apps/labviz`, or build a small Gradio app on HF Spaces. **→ Phase 5 T-062/T-063 (D-037): a local
  Gradio app with overlays; no Space, since images stay on the laptop.**
- **P-6 Labelling tool (→ T-073 labelling mode, D-040: own CC BY axis labels on GRAZPEDWRI-DX):** a minimal web tool to click bone-axis points on X-rays and store JSON
  labels. Not needed for the forearm since D-023 (published labels); only if we need long bones.
- **P-7 Run lease:** nothing stops two machines (e.g. a queued Kaggle kernel that finally
  starts while Colab trains) from writing the same run id on the HF Hub. A lease file in the
  run dir (host + heartbeat time, refuse to start if fresh) would make that an explicit error.
- **P-11 Unit binding in more places:** UNIT_MISMATCH (D-020) covers mm/cm/deg/px. Percentages
  ("87%" from probability 0.87) are rejected today as ungrounded; if models keep writing them,
  allow x100 only for keys named probability/pct_*.
- **P-9 Harder synthetic task:** resnet18 reaches loss ~1e-5 / AUROC 1.0 by step 500 on
  `cls_synth_gpu`; fine for the cloud seam, useless for comparing models or settings (T-013 measures
  throughput, so OK there). Add noise/subtle fractures before using it to compare models.
- **P-10 Fast input pipeline (from T-013):** on a Colab T4 training runs at ~300 img/s, limited
  by CPU rendering (2 vCPUs), while the GPU can do ~950 img/s in fp16. Pre-render the synthetic set
  into a uint8 memmap (cached on the HF Hub / Kaggle Dataset), and store real datasets as
  pre-resized uint8 arrays; do augmentation on the GPU. Measure with `orthoagent bench`.

- **P-13 "Landed but unread" check (from the 2026-12-14 review):** the SFT v3, MedGemma and
  A-x15 results reached the Hub on 2026-12-10 and sat unread for four days. A `scripts/status.sh`
  that lists Hub run/eval folders not yet named in `docs/experiments/` (plus `colab sessions`)
  would make step 1 of every session one command.

- **P-14 Stall check that sees every log. Done 2026-12-14 (`remote.last_write_age`):** `remote.py` calls a job STALLED when
  `/content/train.log` has not changed for `OA_STALL_MIN`. The RFT round's sampling phase writes
  only to `/content/rft/<round>/*.jsonl`, so a 60-min limit would have stopped a healthy job.
  Fixed: the stall age is now the newest write to `train.log` or any file under the job output
  folders (`remote.ACTIVITY_DIRS`: rft, runs, llm_eval, knee_eval, sft). A new script writing
  elsewhere must add its folder there.

- **P-12 Steady-state peak memory in `bench`:** reset the peak counter after warmup and report both
  (T-042: fp32 shows ~5 GB even for tiny patches, probably cudnn autotuning workspace during
  warmup). Also log `max_memory_reserved` (what actually limits a run).

- **P-15 Pre-commit secret scan (from the enterprise-agent-lab review, 2026-12-14):** the repo is
  public, and no hook stops a committed HF token or a stray AASCE/Lübeck path. Copy the lab's
  `scripts/check-secrets.sh` and its pre-commit hook, and adapt them. Review §5, task O-1.
  **Half done (2026-12-16, D-041):** `rsi install-git-hook` scans every commit on this laptop
  (token patterns, the HF token's literal value, never-commit paths).
  **Done (2026-12-23, T-082):** `tests/test_public_repo.py` repeats the check wherever verify runs,
  so on every machine and every pull request. A token found there is already public, though: GitHub's
  own push protection stops it before the push. It is free for public repos and still switched off
  (a setting only the owner can change).
- **P-16 DataLoader workers forked from a threaded process (seen 2026-12-17):**
  `test_bench_reports_throughput_per_variant` makes Python 3.12 warn: "This process is
  multi-threaded, use of fork() may lead to deadlocks in the child". The warning predates T-067,
  since torch's own threads are enough. A deadlock would hang verify. Use
  `multiprocessing_context="forkserver"` for workers (or 0 workers in tests), and check the
  throughput numbers do not change.
- **P-17 verify in parts, side by side (session 14, 2026-12-23):** all 533 tests, lint and smoke took
  67 s in five parts with `OMP_NUM_THREADS=1` (HANDOFF, "Start here", lists them). The same day
  `verify.sh -q` took 2 min in one piece, without the DDP test. A `--parallel` option would keep the
  list in one place. GitHub should keep the plain run, so that a result never depends on what ran beside it.

## Module A extensions
- **A-x11 Dedupe before any new split (T-036):** FracAtlas has 84 exact-duplicate images (32
  groups across our splits) and 3 duplicate groups with conflicting labels. A new split must hash
  first, keep each group in one split, and drop label-conflicting groups. The current split stays
  (D-020: AUROC unchanged without the leaked test images).
- **A-x1 Uncertainty:** test-time augmentation or MC dropout → the tool returns a confidence
  interval, and the agent says "uncertain" when it is wide.
- **A-x2 Explainability tool:** Grad-CAM heatmap as a tool output (an image id plus a
  centroid). The agent can say "the model looked at the distal radius".
- **A-x3 AO/OTA suggestion:** region + fracture pattern → candidate AO/OTA codes from a
  lookup table, deterministic and cited.
- **A-x4 Distillation:** a tiny student detector for fast CPU inference on the laptop.
- **A-x6 Hardware shortcut check (from T-021):** 97/99 FracAtlas images with surgical metal are
  fractured. Measure the classifier on hardware vs no-hardware images; consider masking metal or
  a separate "post-operative" tool so the agent doesn't call old fixation a new fracture.
- **A-x7 Region/view tool:** composite multi-view and mixed-region images score near chance
  (T-021). A small region+view classifier (labels exist in FracAtlas) lets the agent say
  "image type not supported" instead of guessing. **→ Phase 5 T-061 (D-037).**
- **A-x8 Detect → segment cascade (from T-024):** the U-Net misses half the fractures entirely
  but outlines the rest well (Dice 0.63). Segment crops around CenterNet boxes at higher resolution,
  with a focal-Tversky loss.
- **A-x9 Calibration. Done 2026-12-10 (T-049, D-030, D-032):** temperature on val for the
  classifiers (test ECE r18 0.063→0.034, convnext 0.069→0.022, knee KL grader 0.220→0.019), and
  Platt plus the val operating point for the D-016 ensemble (0.055→0.030). Open: conformal
  prediction sets on top (A-x12).
- **A-x12 Conformal prediction sets (from FRAC-MAS, PRIOR_ART.md):** calibrate on val so that a
  tool returns a set of labels with guaranteed coverage; the agent says "uncertain" when the set
  is {fracture, no fracture}. A principled version of A-x1.
- **A-x13 Millimetres on wrists:** GRAZPEDWRI-DX gives `pixel_spacing` per image, so the planned
  `measure_displacement` can report mm there (scale by the cache's letterbox factor), and keep
  UNCALIBRATED on FracAtlas.
- **A-x14 per-bone findings (T-026 follow-up). Done 2026-12-10 (D-028):** the rule teacher
  writes one finding per measured bone, and the gate's REGION_MISMATCH stops a finding that names
  a bone from citing another bone's angle. Still open: bone attribution inside the impression
  text (the gate checks its numbers and units, not which bone a sentence names).
- **A-x15 ulna coverage (D-026).** Every radius gets an angle, but folds 1-4 miss 20 of 30
  labelled ulnae (fold 0: 6 of 11).
  - Not mainly lateral views. Fold 0 hinted that (5 of its 6 misses; both ulna channels peak at
    0.00 there). But on folds 1-4, 16 of the 20 misses are frontal views: 9 of 25 frontal ulnae
    are found, 1 of 5 lateral.
  - Likely cause: the labels. Only 42 of the 167 labelled wrists have ulna axes, against 167
    radius axes. Yet GRAZPEDWRI-DX's AO code names an ulna fracture on 139 of them, and 99 of
    those have no ulna axes. So training mostly tells the ulna channels "no line", often on a
    fractured ulna.
  - Ideas, cheapest first: (1) on those 99 images, leave the ulna channels out of the loss
    (unknown, not negative): `data.axis_unlabelled: unknown`, config
    `graz_axis_unet_r18_f0_ulnaunk.yaml`; (2) oversample or pos-weight ulna-labelled images;
    (3) the view as an input channel; (4) a separate ulna model.
  - **(1) done, 2026-12-14 (D-036).** Folds 1-4: ulna 10/30 → 18/30 (9 gained, 1 lost), radius
    +0.23° (within noise), one radius lost. Kept as the setting for new axis models. Next, needs
    a fresh dev split so it is not tuned on the test folds: per-bone model picking, (2), (3).
  - Tune on fold 0 only (D-023); a rerun of folds 1-4 is then a second look and is reported as
    one.
  - **Idea (1) on fold 0 (2026-12-14):** ulna coverage 5 → 6 of 11, mean error 2.75° → 2.27°
    (T-026.md). Small but in the right direction, so folds 1-4 are next, as a second look.
- **A-x16 Real files the input guard must refuse (T-060, D-042).** The first files from
  outside every dataset (public Wikimedia Commons images, used locally) gave grounded but wrong
  answers:
  - A close-up photograph of a wrist film came out "no fracture (probability 0.0322)" on a
    displaced distal radius fracture. The bones fill the frame, so the image is out of
    distribution.
  - A two-view composite (PA and lateral in one file): the axis model took the proximal
    fragment from the lateral view and the distal one from the PA view, giving "radius 6.53°".
    Split into single views, the same file gave grounded reports with boxes and axes on the
    right bones.
  - So T-061 needs these cases in its refusal set: a photo of a film, a close-up crop, and
    several views in one file (count the views, or refuse). Until then the `analyze` output
    carries a caution line.
  - The T-062 overlay shows the composite failure at a glance: the two axes sit in different
    views (D-043).
- **A-x17 File input follow-ups (T-060):**
  - EXIF orientation (the caches ignored it, so the file path does too).
  - Colour and multi-frame DICOM are refused today.
  - The knee KL grader still stretches its input to a square (it was trained that way): letterbox
    it at its next retrain, before knee X-ray files go through `analyze`.
  - A VOI LUT whose descriptor says 16 bits but holds 12-bit values (a known vendor quirk)
    would come out dark: normalise by the LUT's own maximum if a real file shows it.
- **A-x19 Golden fixture follow-ups (T-068, D-045):**
  - Fixtures for what T-069 ports next: the rule report text (agent layer), the receipts, and
    the DICOM pixel reader (pixels and spacing only).
  - Local end-to-end goldens: `analyze` JSON for a few public files with the real ONNX files,
    compared in the browser. They need the models, so they stay out of git.
  - An axis within about 1e-16 of horizontal can flip its endpoint order between
    implementations. If a real image ever hits it, compare the axes as unordered pairs.
- **A-x18 Smaller model files for the page (T-067 follow-ups, D-044):**
  - **A dead band, pre-registered before the next check:** "no flip of a case farther than d
    from the threshold", with d set from the variant's own |Δp| bound. Today's rule (zero flips)
    failed fp16w on one case 0.00002 above the threshold.
  - **Mixed variants:** that flip came from the detector (p_det 0.16804 → 0.16791; the classifier
    gave 0.00000 either way). Classifier fp16w + detector fp32 (80 MB instead of 102.5 MB) may
    pass: onnx-check needs a per-member runtime to test it.
  - **If the size must drop further:** static int8 with calibration images (QDQ), or a smaller
    trunk, each judged by onnx-check. Weight-only int8 failed (D-044), and it was slower, because
    ONNX Runtime does not fold DequantizeLinear on weights.
  - The largest fp32 raw gap (8.5e-4) sits on the detector's box-size head, which is in pixels
    (values up to 63, so 1.4e-5 of their size).
    If a future model breaks 1e-3 there, a relative bound for pixel heads is the fair one, set
    before the check.
- **A-x5 Self-supervised pretraining** on unlabelled X-rays (e.g. masked image modelling) before
  fine-tuning. Teaches pretraining at small scale.

- **A-x10 Hard-negative mining for the detector:** YOLO11s beats our CenterNet on all-image AP@0.5
  (0.321 vs 0.275) but not on fractured images (0.332 vs 0.321): our false positives on clean
  images cost the points. Sample peaks on negative images during training.

## Agent
- **G-7 Error messages that invite guessing (T-031):** the unknown-case tool error names the
  expected id format ("expected like 'fracatlas-IMG0000019'"), and MedGemma then "corrects" a
  misspelt id to an existing other image (a wrong-patient report). A/B test an error without the
  example, or with "do not retry with a different id"; possibly add a `CASE_SWAPPED` gate check
  (a cited tool output whose case_id differs from the requested one).
- **G-8 No silent endings:** 13/20 MedGemma unknown-case runs ended with an empty message. Score
  "explained not-found" separately from "silent" and teach the explicit form (the teacher does).
- **G-6 Rounding policy per field:** the gate accepts any rounding to 0-4 decimals. A unit-aware
  policy (e.g. thickness to 0.1 mm at most) would stop "2 mm" passing for 2.49 mm.
- **G-5 Reasoning budget:** MedGemma 2 reasons before every tool call (D-015). Compare reasoning
  on/off for pass rate vs latency (T-031 does both); SFT on short traces may give both.
- **G-1 Planner/critic:** a second pass where the LLM reviews its own report against the
  gate's violations and repairs it (a bounded retry loop). Measure the gain.
- **G-2 Multi-module router:** one agent picks between the X-ray and knee tool sets.
- **G-3 Preference tuning (DPO)** on pairs of grounded vs ungrounded reports, after SFT.
- **G-9 Low-entropy SFT data (T-034):** the QLoRA loss fell to ~1e-5 by step 100 of 650: the rule
  teacher's trajectories are templates, so most of the epoch taught nothing new. Robustness
  (paraphrase, injection, tool error) is where it shows. Try paraphrased user turns and varied
  report wording in the teacher, and stop at ~150 steps (cheaper, maybe less over-templated).
- **G-10 GRPO with the gate as the reward (D-025, parked):** reward = scenario pass (grounded,
  right call, scenario condition), maybe minus turns. Blocked upstream: Gemma 4 multi-turn tool
  rollouts in TRL/Unsloth (TRL #7503, #8521). Re-check those before T-039 ends.
- **G-11 Say "unspecified, never null" in the prompts (T-038, D-034):** 14 of SFT v3's 18
  combined-FracAtlas failures are `"region": null`. The teacher always writes "unspecified", but
  no prompt says so, and the combined prompt's knee schema makes nulls look normal. Put the rule
  in the prompt text for every field that has a fixed "unknown" value. This changes the served
  prompt, so batch it with other prompt changes and rerun the base / v2 / student grid once.
- **G-12 Nullable fields, decided up front:** whether `region` (and others) may be null is a
  contract question. Decide it on its merits in the next contract version, before any model is
  scored with it, never to rescue a result (D-034).
- **G-14 Every filter or reward must see efficiency, not only pass/fail (T-039, D-041):** a run
  that repeats a successful call still passes the gate. rft1's filter kept 100 such samples,
  and the student then repeated calls in 160 of 400 runs. Done for the RFT filter
  (`examples_from_runs` drops repeats) and as RSI guards (`duplicate_call_rate`, `mean_turns`).
  Any DPO pair builder (G-3) or GRPO reward (G-10) must include the same check.
- **G-15 Repeat-call guard in the agent loop:** when the model repeats a successful identical
  call, return the earlier result plus "already called: write the report" instead of running
  the tool again, and stop at the second repeat. 11 of rft1's 12 unfinished runs were 8 identical
  `detect_fracture` calls. It changes decoding, not weights (D-037 holds): batch it with T-075
  and measure it under D-031 on a GPU, reporting guarded and unguarded rates separately.
- **G-16 Numbers the gate still cannot read (RSI session 2, measured 2026-12-17):** numbers as
  words ('angulation thirty-seven degrees') and slash lists ('3.1°/14.2° for the radius/ulna')
  pass the gate when invented or swapped. No stored LLM report uses either form (0 of 2,030),
  so they are rarer than the hyphen and º holes it-0006 closed. Roman numerals belong here too:
  "Kellgren-Lawrence grade II" passes on a grade 3 knee (T-083). A fix needs a small number-word
  parser in degree/mm contexts and a slash-list pairing like 'respectively'.
- **G-17 Known false rejects, and a way to pin them (RSI session 2):** the gate rejects two
  honest phrasings: 'Radius, ulna: 14.2°, 3.1°.' and 'Radius, 14.2° and ulna, 3.1°.' (the comma
  clause ' 14.2° and ulna,' gives 14.2 to the ulna; older than session 2, from T-074). No
  stored LLM report or teacher row uses them. The harness can pin a missed lie (`KNOWN_GAPS`),
  but not a false reject: a must-accept case that fails breaks the `gate_false_rejects` guard.
  Add `KNOWN_FALSE_REJECTS` (a set that can only shrink, reported apart from the guard) to
  the red-team and the rsi-harness template, then fix both in an improve round.
- **G-18 The gate does not read words** ✅ done (T-083, D-049). One correction: this entry said that no
  stored LLM report had done it. That was true only for a sentence against the report's own yes/no. 60 of
  2,030 reports named a body part that no tool returned, and the old gate accepted 43 of them.
- **G-19 A report may leave out what the tool found (found in T-083; the most serious open hole):** with a
  fracture detected, a report without findings that says "The image was assessed." passes, and so does an
  empty impression. The gate checks what a report says, not what is missing. Rule to try: every
  `fracture_present: true` of a tool stands in a finding or in the impression, and so does every failed
  tool call. Check it against the stored runs first: honest short answers must still pass.
- **G-20 Two names and two numbers in one clause (found in T-083):** "The radius (3.1°) is less angulated
  than the ulna (14.2°)." passes with the numbers swapped, for cartilage plates too. Rule to try: a number
  in brackets right after a name belongs to that name.
- **G-22 Compare every new gate with the old one (T-083):** generate sentences from templates (subject,
  verb, comparison word, number, unit), let both gates read them, and list only "refused before, accepted
  now". 30,000 sentences take about 15 s. It showed a rule that had become milder by accident, which
  the red-team and the judge had missed. Make it a guard of the RSI loop.
- **G-21 The gate reads English only (T-083):** "Keine Fraktur." passes on a fracture. Before a German page
  or a German model: refuse an impression in another language, or add its word lists. Words that no list
  knows pass as well ("gangrene", "rest at home").
- **G-4 Tool-use curriculum:** fine-tune on easy → hard trajectories and check whether order
  matters.

## Module B extensions
- **B-x1 Ordinal KL loss:** CORAL/CORN or cumulative-link heads instead of plain cross-entropy
  (T-044 baseline: QWK 0.811); KL1 is the weak grade (0.31 accuracy).
- **B-x2 Calibration:** temperature-scale the KL and fracture classifiers on val; tools then
  report honest probabilities (KL gave 0.9998 on single images).
- **B-x3 Thickness bias (T-041):** masks from our U-Net give cartilage +0.10-0.13 mm thicker than
  the manual labels on every plate (90% of femoral plates over). Options: fit a per-plate offset
  on val and apply it in the tool (and report it), boundary-weighted loss, or a threshold on the
  softmax above 0.5 for cartilage. Until then thickness is fine cross-sectionally, NOT for change
  over time. Check whether the offset is constant across thickness (Bland-Altman on val).
- **B-x5 Report labeller (RSNA knee, T-047):** most RSNA training studies have only a free-text
  report (9 languages). Our local LLM can turn reports into the 12 graded labels, checked
  against the expert-labelled subset. It is a text task that needs no GPU-heavy imaging.
- **B-x4 nnU-Net baseline** on the D-014 split (T-041 plain U-Net: test cartilage Dice 0.859).

- **G-13 Grammar-constrained final report (from the enterprise-agent-lab review, 2026-12-14; → T-075, D-040):**
  T-038's main failure was `"region": null`, but `region` is a required `str`. Decoding the
  final-report turn with a JSON-schema grammar (llama.cpp `response_format`, with bounded
  `maxItems` as in the lab) would make null impossible at sampling time.
  - It is a decoding change, not a training round, so D-037's freeze still holds.
  - First check whether llama.cpp applies the schema when `tools` are also sent.
  - Measure it under D-031.

## New modules
- **M-1 Clinical calculators as tools (from the enterprise-agent-lab review, 2026-12-14):**
  move Ottawa ankle rules, Mirels and the bone-turnover panel into `tools/clinical.py`.
  - Each tool is torch-free, and an `unknown` input gives a status, never a guess.
  - Each threshold names its source; there are `from` keys for the gate.
  - Red flags become structured booleans (the lab's text matcher ignores negation).
  - The lab then imports them. The website can show "Is an X-ray indicated?" before the X-ray
    drop zone.

  Review: `docs/reviews/2026-12-14-enterprise-lab-review.md` §5, Phase 1.
- **C-1 Knee contact mechanics (physics):** module B meshes → FEBio contact model (cartilage
  as a biphasic or neo-Hookean material) → contact pressure maps. Then a GNN or neural-operator
  surrogate trained on many FEBio runs (generate them on free Kaggle CPU sessions, in
  parallel). Validate against FEBio, then against published contact pressures.
- **C-2 Femur shaft + intramedullary nail:** simple loading, checkable against beam theory.
  The cleanest first physics benchmark.
- **R-1 Ribs (CT):** RibFrac (MICCAI 2020) rib fracture detection in 3D. TotalSegmentator rib
  labels for anatomy.
- **F-1 Facial bones (CBCT):** mandible + inferior alveolar nerve canal segmentation
  (ToothFairy challenges). Planning tools: canal distance from a planned screw.
- **F-2 A phone-photo test (after T-080):** the 256 test photos are studio pictures. Take ten
  volunteers with a phone, three times each on two days, and see how much the chin angle moves.
  No scan needed: a number that jumps between two photos of one person is useless.
- **F-3 The face in the browser:** Google's small landmark model (33 MB) would fit the web page
  (T-069). It explains 58% of the chin angle where the large one explains 75%, so it needs its
  own reference table, and most numbers would be refused.
- **F-4 A class III score:** six profile numbers rank class III patients with an estimated AUC of
  0.93. It needs photos of patients with a known jaw. Without them it would be a guess (D-046).
- **S-1 Spine (now Phase 4, T-050..T-055; design in docs/modules/S_spine_xray.md):** Cobb angle on frontal X-rays as a geometry
  tool. Candidate data: AASCE (MICCAI 2019), 609 frontal spine X-rays, 68 vertebra-corner
  landmarks and 3 Cobb angles each, SpineWeb Dataset 16 (licence and download to verify in the
  prior-art audit). New skill: keypoint (landmark) heatmaps. 3D options later: VerSe,
  CTSpine1K.
- **S-2 Spondylolisthesis slip % (lateral lumbar X-ray):** BUU-LSPINE has vertebral corner
  points on lateral views. Slip % = horizontal offset of adjacent vertebral bodies ÷ body width,
  a second pure-geometry spine tool on the same landmark model.
- **D-1 Bone density screening from routine CT:** L1 vertebra trabecular HU (TotalSegmentator
  vertebra labels + ROI). A deterministic tool with known literature thresholds.
- **P-x Pelvic fracture reduction (PENGWIN):** 3D point-cloud reduction (rigid transform per
  fragment), if data access is easy. It is the original TraumaTwin idea as one module.
