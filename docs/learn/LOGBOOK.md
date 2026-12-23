# orthoagent logbook 📓

> The diary of every working session, written for a reader who forgets.
> **Newest entry on top.** Each entry has the same shape, so you always know where to look:
>
> 1. **TL;DR** — one or two lines. Read only this if you're tired.
> 2. **What we did** — the actions.
> 3. **Why** — the reason behind each action (links to D-xxx decisions / T-xxx tasks).
> 4. **How** — the mechanics, commands, files.
> 5. **New things** — folders, files, architecture, infra, models.
> 6. **New words** — terms added to the glossary (`STUDY_GUIDE.md` Part 9).
> 7. **Next** — what comes after.
> 8. **🔁 Recall** — 3 questions. Answer them *before* reading the next session's entry.
>
> The map of the whole project is `docs/learn/STUDY_GUIDE.md`. The "where are we right now"
> page is `docs/HANDOFF.md`.

---

## Session 15 — 2026-12-23 — The checker learns to read words

**TL;DR:** Until today the gate checked only numbers. A report could say "No fracture is seen" about a
broken bone and pass. **Now a verdict, a disease or a body part needs a tool behind it, like every number**
(in English, and for the words the gate knows). Also done, with your yes: the pull requests are merged, `main`
is protected, the code has a licence, the harness has a backup.

**What we did**
- **Merged the nine open pull requests** (#12 to #21). `main` now accepts a change only when both GitHub
  computers are green, for your account too.
- **Licence:** Apache 2.0 for our code (D-048, #22). `NOTICE` lists nine files made from other people's
  data that it does not cover.
- **Backup:** `~/rsi-harness` is now also a private GitHub repo.
- **G-18 in three rounds** of the self-improvement loop (T-083, D-049):

  | Round | What | Lies caught |
  |---|---|---|
  | 1. raise the bar | 90 new kinds of lies told in words, 79 new honest sentences | 324 of 1,172 (none of the new ones) |
  | 2. the fields | "region: wrist" needs a tool that named or measured a wrist | 398 |
  | 3. the sentences | "no fracture", "mild arthritis", "dislocated", "left hip" need a tool that said so | 1,172 |

**Why**
- A wrong number looks strange to a doctor. A wrong word ("no fracture") sends the patient home.
- It had already happened: 60 of 2,030 stored reports by language models name a body part that no tool
  returned. The old gate let 43 of them through.

**How**
```
"No fracture is seen, but the left hip is dislocated."      cut into clauses, each word asks: who said so?
   ├─ "no fracture is seen"      a verdict     the detector said YES            CONTRADICTS_TOOL ❌
   ├─ "dislocated"               a finding     no tool looks for this           UNGROUNDED_WORD  ❌
   └─ "hip"                      a body part   no tool named a hip              UNGROUNDED_WORD  ❌

"Dislocation was not assessed."                claims nothing                   ✅
```
- **Analogy:** a witness in court. For every statement the judge asks "who saw that?". "I was not there"
  is always an honest answer, so nobody is forced to make something up.
- **Two different rules, on purpose:**
  - A *field* holds two or three words, so everything not on the list is refused.
  - A *sentence* can say anything, so only words we know are checked, and the rest passes. Otherwise the
    gate would refuse honest reports for every harmless word that is missing on our list.

**What went wrong on the way** (worth remembering)
- **My own tests were too kind to my own rule.** It caught every lie in the red-team. Then I attacked it
  with new sentences: 15 of 105 wrong, then 24 of 71, and after the fixes 0 of 76.
- **The locked exam.** Before writing the rule I wrote 119 sentences and put them away. Scored once at the
  end: 72 of 74 lies caught, 45 of 45 honest ones accepted. I fixed the two misses, but 72 is the honest
  number: once you have seen the exam, a perfect score proves nothing.
- **The judge said "keep", and there was still a mistake in it.** A new exception also excused "the ulna is
  angulated more than 14.2°", which the old gate had refused. I found it by reading my own change once more. Then I
  let the old and the new gate read 30,000 generated sentences and looked only at the differences. That is
  a better net than my eyes, so it is now on the idea list (G-22).
- **An old bug turned up.** The gate removed the case number from the text letter by letter. With case
  "93", an invented "0.93" turned into "0." and passed. Older than today, fixed today.

**New things** (folders, files, architecture, models, infra)
- `src/orthoagent/agent/words.py` (which words need a tool), `tests/test_grounding_words.py`.
- The gate's new code `UNGROUNDED_WORD`; each text field in `report.py` says where its value comes from.
- `LICENSE`, `NOTICE`, D-048, D-049, T-083 ✅.

**New words** (also in STUDY_GUIDE.md Part 9): held-out set, closed world, clause, false reassurance,
omission.

**Next**
- **You:** look at the pull request of this session and merge it. The loop may not merge itself.
- **Then:** the tool learns to refuse pictures it was not built for (T-061).
- **The next hole in the gate:** a report that simply *does not mention* the fracture still passes (G-19).

**🔁 Recall**
<details><summary>1. Why is "no dislocation" refused, although there may really be none?</summary>No tool looked for a dislocation. The gate does not ask "is it true?" but "who said so?". "Dislocation was not assessed" is the honest sentence.</details>
<details><summary>2. Why may the gate refuse unknown words in `region`, but not in a sentence?</summary>In `region` there is always an honest way out: "unspecified". A sentence can say thousands of harmless things, and refusing them all would block honest reports.</details>
<details><summary>3. The rule now gets 119 of 119 on the locked sentences. Why do we still say 72 of 74?</summary>The two misses were fixed after looking at them. From then on the set is practice material, no longer an exam.</details>

---

## Session 14 — 2026-12-23 — A second pair of eyes, and "do we need a harness?"

**TL;DR:** You asked whether we should build a harness. **No: we already have three, and they work.**
What was missing was a second computer to run them on. Now GitHub runs every test on every pull
request, and its very first run found a bug that this laptop could not see.

**What we did**
- **Answered the harness question with numbers** (`docs/reviews/2026-12-23-harness-review.md`).
- **GitHub now checks every pull request** (T-082), on two clean computers at the same time.
- **Fixed the bug it found:** the neck angle of the face tool.
- **Took the install fix (#14) along** and solved its conflicts, so there is one job less for you.
- **A new test guards the public repo:** no datasets, no model files, no passwords in git.

**Why**
- The project review said it: since 7 December, only this laptop has run our tests.
- "Works on my computer" proves little. A stranger starts with an empty one.

**How**
```
laptop: verify.sh ─► git push ─► GitHub ─┬─ computer 1: the README install, oldest Python   "does it work for a stranger?"
                                         └─ computer 2: every extra package                 "is really nothing skipped?"
                                                     └─► green tick or red cross on the pull request
```
- **Analogy:** a recipe that has only ever been cooked in your own kitchen. A guest cook in an empty
  kitchen finds out what you forgot to write down.
- **The bug, step by step:**
  1. The tool asks: is there a fold between chin and neck? No fold, no angle.
  2. One test head has a perfectly straight line there.
  3. Computers round the last digit. The laptop got "exactly straight", GitHub's processor got "a hair
     bent", and so it reported a neck angle of 180°.
  4. Now a fold must be at least a thousandth of a millimetre deep. That is far more than rounding,
     and far less than any fold we measured on real people.
- **The three harnesses** (a harness = everything around the worker that calls it and checks it):

  | Around | What it is | Verdict |
  |---|---|---|
  | the language model | our loop + the gate | keep; give the model **one second try** with the gate's red marks (T-075) |
  | our tests | verify, red-team, golden fixtures | done today: also on GitHub |
  | our own changes | `~/rsi-harness` | keep using, do not extend |

- **Why the second try is interesting:** we have 368 failed X-ray runs on file, and in every one the gate
  had already seen the mistake. Today it throws the exam away; a good teacher hands it back with red marks. If
  that saves 14 of 50 failures, an untrained model is as good as the one we trained ourselves.

**What went wrong on the way** (worth remembering)
- My first idea for the limit was a millionth of a millimetre. Too small: our head files keep only 7
  digits, so the noise alone is bigger. Measure the noise first, then set the limit.
- **A perfect score can hide a hole.** The red-team says 231 of 231 lies caught. It has no lies told in
  words, and of those the gate catches 0 of 38. A harness only checks what somebody put into it.

**New things** (folders, files, architecture, models, infra)
- `.github/workflows/verify.yml` (the GitHub job), `tests/test_public_repo.py`.
- `MIN_FOLD_MM` in `tools/face.py`, with its own tests.
- D-047, T-082 ✅, the harness review. PR #21, on top of the stack; it contains #14.

**New words** (also in STUDY_GUIDE.md Part 9): harness, ceiling, CI, clean machine, skipped test, branch
protection, rounding noise.

**Next**
- **You:** merge the stack (HANDOFF has the order), pick a licence, and say yes or no to a private
  GitHub repo for `~/rsi-harness`: today it exists only on this laptop.
- **Then:** the gate learns to read words (G-18), and the tool learns to refuse wrong images (T-061).

**🔁 Recall**
<details><summary>1. All tests were green on the laptop. How could GitHub still find a bug?</summary>One decision hung on the last rounded digit, and GitHub's processor rounds it differently. The same code gave two answers.</details>
<details><summary>2. Why does the second computer fail when a test is skipped?</summary>A skipped test checked nothing but still looks green. With every package installed there is no excuse for skipping.</details>
<details><summary>3. The red-team score is 100%. Why is the gate still not safe?</summary>The score only covers lies somebody wrote into the red-team, and all of those are about numbers. "No fracture is seen" is a lie in words, and the gate does not read words yet (G-18).</details>

---

## Session 13 — 2026-12-23 — A photo of a face: what it says about the jaw, and what it hides

**TL;DR:** You asked whether new face models can help a jaw surgeon. We built it and tested it on
256 people who also had a 3D scan. **A side photo measures the chin well (1.9° off). A front photo
does not. The bite, the bone and sleep apnea cannot be read from a face photo.** We also reviewed
the project: it is healthy, but eight finished pull requests wait for you, and the checker reads
numbers, not words.

**What we did**
- **Project review** (`docs/reviews/2026-12-23-project-review.md`): 7 findings, each with evidence.
- **Google's face model on the laptop:** photo or video → 3D head you can turn in the browser.
- **A face ruler of our own:** chin angle, lips, nose and neck angles, chin off to one side.
- **Two big tests:** photos against 3D scans (256 people), and face profile against jaw X-rays
  (1,000 patients).
- **Sleep apnea:** a published score from five questions (NoSAS). Not from the face.
- **Looked at Meta too.** "Muse" has no 3D face. "SAM 3D Body" is locked, and its code switches the
  jaw off.

**Why**
- You wanted to test it for underbite, chin and jaw, sleep apnea and looks.
- A model that shows a face in 3D *looks* right for everyone. Only a comparison with the truth
  tells whether the numbers are right (D-046).

**How**
```
photo ─► Google: 3D head + marked points ─► our ruler ─► number + error + "compared with 256 people"
                                                            │
                            fewer than half of the real differences explained?  ─► no number, a reason
```
- **The surprise, with an analogy.** The 3D head is like a police sketch artist: what the witness
  did not see, the artist fills in with an average face. So people with unusual chins got
  average chins. Google's second model works like tracing paper: it marks points on the outline
  that is really in the photo. Tracing won: 75% instead of 58% of the differences.
- **Refusing helps.** The tool now refuses photos that cut off the face or hide the chin behind a
  full beard. Those 38 of 256 photos held 8 of the 13 biggest errors (above 6°). Without them the
  average error drops from 2.3° to 1.9°.
- **An average is not a promise.** 9 in 10 accepted photos are within 3.8°, but the worst one is
  11° off.
- **Why "within the usual range" is no all-clear:** the simple rule would find only about 1 in 5
  patients with a class III jaw.
- **Where it ran:** the laptop is enough for your own photos (6 s for a front, 20 s for a side
  photo). Two short Colab T4 sessions (22 and 21 minutes) did the bulk runs. Kaggle was not needed.
- Try it: put `side.jpg` and `front.jpg` into `data/face/`, then
  `uv run scripts/face/photo_to_head.py data/face/side.jpg data/face/front.jpg` and
  `uv run orthoagent face data/face/side.npz data/face/front.npz`.

**What went wrong on the way** (worth remembering)
- A breakage check once "passed" because it pointed at a test file that does not exist. Always
  see the tests green first, then break the code.
- An iPhone photo (HEIC) crashed our second command. Found by trying one, not by a unit test.
- Our first instructions put the photo into the project folder. That folder is public on GitHub and
  mirrored to Drive. Faces belong in `data/face/`, and git now ignores pictures in the top folder.
- Three sentences in these pages were wrong in the first draft (one Colab session, "about an hour",
  "most of the big errors"). They were written from memory. Checking each number against its source
  found them.
- The chin-neck angle does not exist when the chin runs straight into the neck. The tool would
  have crashed on 5 of 218 people. Now it says `NOT_FOUND`.

**New things** (folders, files, architecture, models, infra)
- `scripts/face/` (Google's model in its own environment, a 3D page, the two tests).
- `tools/face.py` (geometry), `tools/face_tools.py` (what may be reported), `tools/clinical.py`
  (NoSAS), `data/head_file.py` (the file between Google's code and ours).
- `configs/calibration/face-gnm3-gmr-vitl.json`: the reference group.
- `docs/modules/F_face_photo.md`, `docs/experiments/T-080.md`, D-046, T-081 (proposed), IDEAS
  G-18 and F-2 to F-4.
- Outside the repo: Google's weights in `~/.cache/gnm` (3.5 GB). Delete the folder if you are done.

**New words** (also in STUDY_GUIDE.md Part 9): class I/II/III, overjet / underbite, ANB, chin
angle, E-line, share explained, reference group, percentile, sigma of a point, prevalence, AHI,
NoSAS.

**Next**
- **You:** merge the waiting pull requests in order (HANDOFF). Pick a licence.
- **You decide:** the jaw as a real module? Then on side X-rays, where bone and teeth are visible
  (T-081).
- Otherwise Track 1 goes on: T-061 (refuse wrong images) and T-069 (the web page).

**🔁 Recall**
<details><summary>1. Why does the tool measure on points marked on the photo and not on the 3D head?</summary>The 3D head fills in what the photo does not show with an average face, so unusual chins look normal. Marked points follow the real outline: 75% of the real differences instead of 58%.</details>
<details><summary>2. Someone has a normal chin angle in our report. Is their jaw fine?</summary>Not proven. The rule finds only about 1 in 5 class III jaws, and the bite is hidden behind the lips.</details>
<details><summary>3. What is the difference between an underbite and a class III jaw?</summary>Underbite = the lower teeth are in front of the upper teeth. Class III = the lower jaw bone is ahead of the upper. They often come together, but 59 of 92 class III patients had a normal bite.</details>

---

## Session 12, part 3 — 2026-12-17 — Golden fixtures: the rules a browser copy must follow

**TL;DR:** The browser will run a TypeScript copy of our Python maths (T-069). To keep the copy
honest, Python now writes 124 "input → expected output" cases (T-068), and the copy must match
every one. Writing them turned up five places where a careful copy would still go wrong.
One of them was a real gap in our own code: an axis's two ends could swap places from one
machine to another. That is fixed.

**What we did**
- `evals/golden.py` + `orthoagent golden [--check]` → `tests/golden/*.json`. Seven families:
  rounding, letterbox, heads, fracture, axes, geometry, cobb.
- `tests/test_golden.py`: the files must always match the code.
- The maths after the network moved out of the model classes into small pure functions:
  - `heads.detector_boxes`, `heads.fuse_fracture`, `heads.axis_bones`;
  - `xray_tools.fracture_output`, `xray_tools.bone_output`.
- Axis ends are canonical: the upper end comes first. The fix was written test first.
- PR #19, stacked on #18.

**Why**
- **Two copies of the same maths drift apart unless something checks them** (D-039 chose a
  copy plus fixtures over running Python in the browser).
- Python stays the truth. If the Python changes a number, the fixture files must be
  regenerated in the same commit, and the copy follows (D-045).

**How**
```
tools/ + data/ (Python, the truth) ──orthoagent golden──► tests/golden/*.json
                                                            │  input, expected, tol
                     TypeScript copy (T-069) ──must match───┘
```
- **Analogy:** an answer key. The teacher (Python) writes the questions and the answers; the
  student (the TypeScript copy) must get every answer right, within a stated tolerance.
- **The five traps** each have their own cases now:
  1. **Python rounds exact ties to even:** `round(12.25, 1)` = 12.2. JavaScript says 12.3.
  2. **numpy 2 compares float32 numbers in float32:** a pixel exactly on the threshold counts in
     numpy, but not in a copy that compares in float64.
  3. **scipy treats the outside of the image as empty:** cleaning a mask strips pixels on the
     image edge.
  4. **Ties go to the first in reading order** (peaks, blobs) or to the top-most pair (Cobb).
  5. **An axis's direction had a random sign,** so its two ends could swap between machines.
     Now it always points down the image.
- **Safety net:** the generator checks that each trap case still shows its trap. Breaking the
  code on purpose (4-connectivity instead of 8) made the check name the exact case.
- Commands: `uv run orthoagent golden` (write) and `uv run orthoagent golden --check` (compare).

**New things** (folders, files, architecture, models, infra)
- `src/orthoagent/evals/golden.py`; `tests/golden/` (7 JSON files + README); `tests/test_golden.py` (7 tests).
- New tests in `tests/test_heads.py` (3) and `tests/test_fracture_axes.py` (endpoint order).
- D-045; IDEAS A-x19; T-068 ✅.

**New words** (also in STUDY_GUIDE.md Part 9): golden fixtures, tolerance, round half to even,
float32 vs float64, opening / closing, eigenvector sign.

**Next**
- **You:** review #19 after #18 (same merge order).
- Track 1: T-069, the `web/` package. It needs TypeScript tooling and a headless browser; this
  laptop has node and npm.

**🔁 Recall**
<details><summary>1. Why does Python write the fixtures, and not the TypeScript side?</summary>Python is the trusted code: its numbers were checked on real X-rays. The copy must match it, not the other way round. When the Python changes, the fixtures are regenerated in the same commit.</details>
<details><summary>2. What is round(12.25, 1) in Python, and why does it matter here?</summary>12.2: an exact tie goes to the even digit. JavaScript's toFixed gives 12.3, so a browser copy would print box corners 0.1 px different from Python's report.</details>
<details><summary>3. Why did the axis ends sometimes swap places, and how was it fixed?</summary>The direction comes from an eigenvector, and a solver may return it or its opposite. We now always turn it to point down the image, so the first end is always the upper one, on every machine.</details>

---

## Session 12, part 2 — 2026-12-17 — The models as ONNX files: the same decisions without PyTorch

**TL;DR:** Our three served models now also exist as ONNX files (T-067), the format a web
browser can run. On 359 real test X-rays and 167 wrists they make the same decisions as
PyTorch, and angles move by a few thousandths of a degree at most. `analyze` is 2.5 times
faster, because it no longer loads PyTorch. Shrinking the files is harder: the half-size
version flips one borderline decision, so the fracture models ship at full size. The
quarter-size version changes answers, so it is not used.

**What we did**
- `tools/heads.py`: everything after the network in plain numpy: softmax, sigmoid, finding the
  detector's peaks. Both runtimes share it.
- Predictors got `runtime=` (`torch`, `onnx`, `onnx-fp16w`, `onnx-int8w`) and `heads(case)`.
- `train/export.py` and `orthoagent export-onnx`: a run becomes `runs/<id>/onnx/`, three files
  and a manifest.
- `evals/onnx_parity.py` and `orthoagent onnx-check`: the same real cases through both runtimes.
- `analyze --runtime onnx` and `eval-axis --runtime`. PR #18, stacked on #17; #14 learned the
  new `onnx` extra.

**Why**
- **The website runs the models in the visitor's browser** (D-039), and a browser needs ONNX
  files. It also needs proof that they answer exactly like the models we evaluated.
- **A machine without PyTorch can now run our models** (an MCP user, T-071).
- **The bar was set before any file existed** (D-040): the same decisions, angles within 0.25°,
  no blind int8 on the heads. We kept it, even where a result missed by a hair (D-044).

**How**
```
case ─► letterbox ─► network ─► raw heads ─► heads.py ─► probability, box, axes
                     PyTorch     (within      (shared code,
                     or ONNX      1e-3)        one answer)
```
- **Analogy:** one recipe, two kitchens. The kitchen (the runtime) only does the cooking (the
  network); the same people do the shopping (letterbox) and the plating (heads.py) in both.
  If the cooked food matches, the plates match.
- **Shrinking the files:**
  - `fp16w` stores each weight with about 3 significant digits;
  - `int8w` stores it as one of 255 steps per output channel;
  - both are turned back into normal numbers when the model loads, so only the download
    shrinks;
  - the last layers (the heads) are never shrunk.
- **Results** (sizes classifier / detector / axis; D-044 has the full table):

  | | fp32 (full) | fp16w (half) | int8w (quarter) |
  |---|---|---|---|
  | size, MB | 45 / 58 / 57 | 22 / 29 / 29 | 11 / 15 / 15 |
  | fracture decisions changed, of 359 | 0 | 1 | 3 |
  | wrist angles: largest change, any status changed? | 0.0031°, no | 0.036°, no | 1.16°, yes |

- **The one fp16 flip:** its score was 0.08402 against a threshold of 0.08400; fp16 made it
  0.08395. It is a coin toss, but the rule said zero flips.
- Commands: `uv sync --extra onnx`; `uv run orthoagent export-onnx --run runs/<id>`;
  `uv run orthoagent onnx-check --checkpoint runs/<cls> --detector runs/<det> --variants
  fp32,fp16w,int8w`; `uv run orthoagent analyze FILE ... --runtime onnx`.

**New things** (folders, files, architecture, models, infra)
- `src/orthoagent/tools/heads.py`, `src/orthoagent/train/export.py`,
  `src/orthoagent/evals/onnx_parity.py`; `tests/test_heads.py` (8), `tests/test_onnx.py` (20).
- New optional extra `onnx` (onnx, onnxscript, onnxruntime). `runs/<id>/onnx/` for the three
  served runs (local only, like every run).
- D-044; IDEAS A-x18; T-067 ✅; browser timing moved to T-069.

**New words** (also in STUDY_GUIDE.md Part 9): runtime, raw heads, parity test, weight-only
quantisation, per-channel scale, opset, manifest + sha256.

**Next**
- **You:** review #18 after #17 (same merge order, merge commits).
- Track 1: T-068 golden fixtures: the Python heads and geometry write "input → expected
  output" files that the browser code (T-069) must reproduce.

**🔁 Recall**
<details><summary>1. Why does the ONNX file give the same report as PyTorch, word for word?</summary>The runtime only runs the network. The letterbox before it and heads.py after it are the same code for both. The raw outputs differ by less than 1e-3: too little to change a rounded number or a decision (0 flips in 359 cases).</details>
<details><summary>2. Half-size weights changed one decision in 359. Why don't we serve them anyway?</summary>The rule (zero flips) was written down before the check, and changing it after seeing the result is moving the goalposts. A fairer rule (a dead band around the threshold) must be agreed before the next check (IDEAS A-x18).</details>
<details><summary>3. Why did the int8 files make the models slower, not faster?</summary>They are weight-only: ONNX Runtime turns the int8 weights back into float32 on every run, and the arithmetic stays float32. They only save download size, and they changed answers, so they are not used.</details>

---

## Session 12 — 2026-12-17 — Your own X-ray file goes in, with receipts; the referee gets sharper

**TL;DR:** `orthoagent analyze FILE` now takes any PNG, JPG or DICOM and gives a checked
report in about 6 seconds on the laptop (T-060). With `--overlay` it draws the lines and boxes
behind every number on your image (T-062). The models see exactly the pixels they were trained
on. The first public X-rays also showed that a checked answer can still be wrong, and the
drawing made that obvious: the input guard (T-061) must come before any public page. RSI
session 2 closed eight holes in the grounding gate (231/231).

**What we did**
- **Opened the review PRs, a stack:** #12 → #13 → #15 → #16, plus #14 on its own. Nothing is
  merged: you review and merge.
- **Found and fixed an install bug (#14):** a fresh `uv sync --extra torch` lacked scipy, so 11
  tests failed on a clean clone. A new test now checks that every import is installed by the
  documented command or belongs to an optional extra.
- **RSI session 2 (#15, three rounds, all kept):**
  - it-0004 closed T-079's three holes (169/169);
  - it-0005 attacked that fix and found five older holes: "a 37.9-degree angulation", "a
    6.7-mm step" and "37.9º" were never even read as numbers, so invented values passed;
  - it-0006 closed them: 231/231 caught, 0 honest reports rejected.
  - The harness lost lessons written after `rsi keep` from its report: fixed in rsi-harness
    0.1.2 (local branch).
- **T-060 `analyze <file>` (#16):**
  - `data/letterbox.py`: fits any image into a model's canvas and maps points back exactly;
  - `data/image_file.py`: reads one file, or says precisely why it cannot;
  - `FileCaseStore`: a file becomes a case named `file-<hash>`;
  - every model now letterboxes for itself;
  - the `analyze` command prints one JSON answer.
- **Checked it on real files:**
  - all 4,024 readable FracAtlas JPEGs and 400 GRAZ PNGs come out bit-identical to the
    training caches;
  - two public Wikimedia X-rays went through end to end.
- **T-062 visual receipts (#17):** `tools/receipts.py` turns tool outputs into boxes and lines
  (plain data), and `analyze --overlay out.png` draws them with labels like "radius 6.53° [r2]"
  and a caution footer.

**Why**
- **Until today the system only knew dataset ids.** Nobody could bring their own X-ray, so
  every other Phase 5 step (overlays, the web page, MCP) had nothing to stand on (D-037).
- **Same pixels as in training, or the model is guessing.** A model trained on 448-pixel
  letterboxed images must get exactly that. So the file path copies the caches' recipe, and
  we proved it on every FracAtlas image.
- **Never guess (rule 5) starts at the file.** A broken, compressed or multi-view file gets a
  named status (`UNREADABLE`, `UNSUPPORTED_DICOM_COMPRESSION`, ...), never pixels that merely
  look plausible.
- **Privacy by default.** File names often contain patient names, and the case id goes to the
  language model. So the id is a hash of the file's bytes, and patient tags in a DICOM are
  never read.

**How**
```
 your file ──► read_image ──────────────► FileCaseStore ──► agent loop ──► tools ──► gate ──► JSON
              (grey, 8-bit levels,          "file-20942aa57e02"               │
               bone bright, a status)                                         ▼
                                              each model:  letterbox in ──► predict ──► map back out
```
- **The letterbox, as an analogy:** a widescreen film on a square TV. Scale it down until it
  fits, centre it, black bars on the sides. Every point on the TV maps back to exactly one
  point in the film: `original = (screen − bar) / scale`.
- **DICOM in four checks** (the agy review's list):
  - `MONOCHROME1` files store bone dark, so we flip them;
  - the file's own window (the brightness range a radiologist would look at), or else a
    p1–p99 stretch, so one bright lead marker cannot wash out the bone;
  - `ImagerPixelSpacing` measures at the detector, where the anatomy appears 5–15% bigger,
    so mm from it are only "approximate";
  - a compressed file that no installed decoder can read gets a status.
- Command: `uv run orthoagent analyze wrist.png --checkpoint runs/fa-cls-r18-2ce8f816
  --detector runs/fa-det-centernet-r18-b2c1ac65 [--axis-model runs/graz-axis-unet-r18-f0-05842730]`.
- **What the real files taught:**
  - A close-up photo of a wrist film: "no fracture (0.03)", but it has one.
  - PA and lateral views in one file: the angle used one fragment from each view (6.53°),
    which is meaningless.
  - Both reports passed the gate: every number came from a tool. **Grounded is not correct**
    (D-037). Split into single views, the same file gave sensible boxes and axes.
  - **The receipt shows it without any JSON:** on the composite, the magenta distal axis sits
    in the PA view and the cyan proximal axis in the lateral view. Anyone can see that the
    angle compares two different pictures. That is what "measurements with receipts" means.

**New things** (folders, files, architecture, models, infra)
- `src/orthoagent/data/letterbox.py` (`Letterbox`) and `src/orthoagent/data/image_file.py`
  (`read_image`, `ImageRead`, the statuses).
- `FileCaseStore` in `tools/xray_tools.py`; `orthoagent analyze`; `tests/test_analyze.py` (50
  tests).
- `src/orthoagent/tools/receipts.py` (`receipts`, `render_overlay`); `analyze --overlay`;
  `tests/test_receipts.py` (10 tests).
- Contract change: a predictor's boxes and axes are in the case image's pixels (D-042).
- New optional extra `dicom` (pydicom 3).
- D-042, D-043; IDEAS A-x16 (cases the input guard must refuse), A-x17 (file follow-ups);
  T-060 ✅, T-062 ✅, T-079 ✅.

**New words** (also in STUDY_GUIDE.md Part 9): letterbox, DICOM, photometric interpretation
(MONOCHROME1/2), window / VOI LUT, transfer syntax, pixel spacing vs imager pixel spacing,
radiographic magnification, content hash, stacked PRs, receipt (as data).

**Next**
- **You:** review and merge #12 → #13 → #15 → #16 → #17 (each with a merge commit), and #14
  any time.
- Track 1: T-067, the models as ONNX files with a parity test (a step towards the web page).
- T-061 input guard, with today's two wrong answers as test cases.

**🔁 Recall**
<details><summary>1. Why is a file's case id a hash and not its file name?</summary>File names often contain patient names, and the case id is sent to the language model (maybe a remote one) and written into the report. A hash of the bytes identifies the file without revealing anything, and the same file always gets the same id.</details>
<details><summary>2. How do we know the models see a file the way they saw their training images?</summary>The file path uses the caches' exact recipe (8-bit grey, Pillow bilinear, centred on black). We ran every readable FracAtlas JPEG and 400 GRAZ PNGs through it: all bit-identical to their cache rows.</details>
<details><summary>3. The two-view composite got a grounded report of "radius 6.53°". What went wrong, and which task fixes it?</summary>The axis model took one fragment from the lateral view and the other from the PA view, so the angle compares two different pictures. The gate cannot see this, because the number did come from a tool. The input guard (T-061) must count the views and refuse such a file.</details>

---

## Session 11 — 2026-12-16 — The project learns to improve itself, with a referee it cannot bribe

**TL;DR:** We built a reusable self-improvement harness (`~/rsi-harness`) and ran it on
orthoagent. Three rounds, all kept. The gate now catches "ulna 14.2°" when 14.2° is the
radius's angle (T-074), and three new holes are pinned as tests for next time (T-079). T-039
failed: the fine-tuned model learned to repeat tool calls, so we serve SFT v2.

**What we did**
- **Judged T-039 (rft1): REJECT** against v3, base and v2. Why: it repeats tool calls that
  already worked (160 of 400 runs), and 12 runs never finish. We serve SFT v2 with the
  combined prompt (D-037 item 4).
- **Made repeats visible:**
  - every run counts its `duplicate_calls`;
  - scenario summaries report `duplicate_call_rate` and `mean_turns`;
  - the RFT filter now drops samples that repeat a call.
- **Built a gate red-team (T-077):** `orthoagent gate-redteam` writes crafted lies (one per gate
  rule) and honest re-phrasings. The gate must reject every lie and accept every honest text.
- **Built the harness** `~/rsi-harness`:
  - the engine `rsi`;
  - a Claude Code plugin (4 hooks, 6 skills, 2 agents);
  - a project template (`rsi new`) for other "LLM explains, code computes, gate checks" ideas.
- **Ran RSI session 1 on orthoagent (D-041):**
  - it-0001 (eval): 6 new lies the gate missed, so the catch rate fell to 134/152;
  - it-0002 (improve): new gate rule `ENTITY_MISMATCH`, 152/152, still 0 false rejects;
  - it-0003 (eval): we attacked the new rule and found 3 holes, now pinned (152/169, on purpose).
- **Using the harness found two bugs in it**, both fixed test-first:
  - the secret scan would block commits on branches without a manifest;
  - `rsi next` did not say STOP when the budget was used.

**Why**
- **A self-improvement loop amplifies whatever its checker cannot see.** T-039 proved it. The
  filter checked only pass/fail, so it kept samples with wasted calls, and each round of
  training multiplied them: 3 (v2) → 30 (v3) → 160 (rft1) runs.
- **So the referee must be out of the player's reach:**
  - the scoring code is frozen during a round;
  - the cases file can only grow;
  - the judge is code, not an LLM;
  - the hypothesis is committed before the code, so nobody can move the goalposts.
- **"Raise the bar" and "clear the bar" are separate rounds.** An eval round adds harder tests;
  an improve round makes the code pass them. Never both at once, so a fix cannot come with a
  test bent to fit it.

**How**
```
 baseline ──► propose ──────────► own branch ──► code, test first ──► rsi judge
    ▲         (hypothesis                                               │
    │          committed first)                             KEEP ───────┴─────── REVERT
    │                                                         │                     │
    └──────── new baseline ◄── merge + rsi lesson ◄───────────┘             branch dropped

         at most 3 rounds per session; a human starts the next session
```
- Commands: `rsi doctor`, `rsi session --max 3`, `rsi baseline`,
  `rsi propose --kind eval --raises-bar gate_catch_rate ...`, `rsi judge`, `rsi lesson`,
  `rsi keep`, `rsi report`, `rsi ledger verify`.
- **The T-074 rule in one breath:** split the impression into clauses at `.` `;` `,`. If a
  clause names exactly one measured bone or curve, its numbers must be that one's values.
  Unclear clauses ("radius and ulna: 14.2° and 3.1° respectively") are skipped, because
  rejecting honest text is also a failure.
- **Honesty note (rule 1):** T-077's tests were written right after a smoke run, not strictly
  before the code. T-074, the RFT filter fix and both harness fixes were test-first.

**New things** (folders, files, architecture, models, infra)
- `.rsi/`:
  - `project.toml` (what "better" means), `ledger.jsonl`, `baseline.json`, `iterations/`,
    `lessons.md`;
  - `state/` is scratch and is git-ignored.
- `src/orthoagent/evals/gate_redteam.py` (runner, frozen) and `gate_redteam_cases.py` (cases,
  append-only).
- `tests/test_grounding_entities.py`; `docs/experiments/T-039.md`.
- CLI `orthoagent gate-redteam [--teacher GLOB] [--summary F]`; gate code `ENTITY_MISMATCH`.
- Infra:
  - `~/rsi-harness`, a separate local repo, not pushed;
  - a git pre-commit hook here that scans every commit for secrets.
- D-041; T-039, T-074, T-077, T-078 done; T-079 new.

**New words** (also in STUDY_GUIDE.md Part 9): RSI, pre-registration, deterministic judge,
guard metric, target metric, Goodhart's law, red-team (must-reject / must-accept), known
gaps, entity attribution, hash-chained ledger, session budget, duplicate call.

**Next**
- **You:**
  - review `rsi report`;
  - merge `fix/agy-review-cleanup`, then `feat/rsi-t074`;
  - decide whether the harness goes to GitHub (it needs a licence first).
- Next RSI session: T-079, close the three pinned holes.
- Track 1 (laptop): T-060 `analyze <file>`.

**🔁 Recall**
<details><summary>1. Every sample rft1 learned from passed the gate. Why did it still get worse?</summary>The gate only checks that the report is grounded. A run that calls the same tool 8 times and still ends grounded passes. The filter kept 100 such samples, and fine-tuning turned the habit into 160 of 400 runs.</details>
<details><summary>2. Why may an "eval" round never also change the code it tests?</summary>Then the fix and the test could be bent to fit each other, and the score would rise without the gate getting any better. Raising the bar and clearing it are separate, separately judged rounds.</details>
<details><summary>3. Why does the new rule skip "Radius and ulna: 14.2° and 3.1° respectively"?</summary>The clause names two bones, and the rule cannot split it into one-bone parts, so it is unclear. Rejecting honest text is also a failure (a false reject), so the rule stays quiet. The swapped version of this sentence is one of the three pinned holes (T-079).</details>

---

## Session 10e — 2026-12-14 — Checking another agent's review (agy), and three small fixes

**TL;DR:** Another agent (Antigravity, "agy") reviewed orthoagent. We checked each claim in the
code. Most were right; three got fixed with tests. Some of its feature ideas were wrong about
the data, for example a spine measurement that needs a side view while AASCE only has front
views. Decision D-040, new tasks T-073..T-076.

**What we did**
- **Fixed three things (T-076):**
  - half-pixel axis endpoints;
  - MCP would have refused spine reports;
  - torch wrapping a read-only file.
- **Upgraded four tasks:** T-060, T-061, T-064 and T-067 now include the confirmed traps (DICOM
  inversion and windowing, detector mm, int8 damage to thin lines).
- **Added tasks:** T-073 (draggable receipts and a labelling mode), T-074 (gate checks the
  impression text) and T-075 (grammar-locked report).
- **The owner decided:** no permission email to the Lübeck authors during development (D-040).

**Why**
- **Never trust a review you have not checked.** Even a good one mixes true bugs with plausible
  mistakes.
- **Licences are about sharing, not selling.** Using the axis model on our own machines is fine.
  Putting its weights on a public website shares it, even for free. So the plan is to draw our
  own labels with the T-073 canvas.

**How**
- Test first. Each fix got a failing test, then the change, then green (246 tests including DDP).
- One trap: torch prints its "not writable" warning only once per program. So a warnings test
  passed by luck, and we tested memory sharing instead.

```
agy claim ──► open the cited line ──► true? ──► test that fails ──► fix ──► green
                                     └─ false? ──► write down why (D-040 item 3)
```

**New things:** D-040; T-073..T-076; a triage note on top of `docs/reviews/2026-12-14-agy-feedback.md`.

**New words:** letterbox, MONOCHROME1, windowing (VOI LUT), PixelSpacing vs ImagerPixelSpacing,
parity test, repair turn (glossary, Part 9).

**Next:** HANDOFF steps 1-3 continue. T-060 now has a sharper definition of done.

**🔁 Recall**
1. Why did moving the axis endpoints by 0.5 px not change any angle?
2. Why does "we're not selling it" not make public weights OK?
3. Why can't AASCE images give a vertebral wedge (Genant) grade?

---

## Session 10d — 2026-12-14 — Our other bone repo: enterprise-agent-lab

**TL;DR:** We reviewed the owner's second bone project, `enterprise-agent-lab` (clinical
calculators + LLMs served on AWS). It is a good **ops lab**, but its "100%" numbers are
**circular**, and its red-flag check **ignores "no" and "denies"**. Proposal: orthoagent owns
the calculators, and the lab serves and deploys them. Review:
`docs/reviews/2026-12-14-enterprise-lab-review.md` (the same file is in the lab).

**What we did**
- Read the whole lab: docs, code, Terraform, evals, fine-tuning data. Ran its 17 tests (green).
- Probed its red-flag detector: "denies saddle anesthesia" → flagged as cauda equina.
- Re-scored its Sprint 2 outputs. Answers counted as correct contain made-up claims, for example
  an ankle case quoting a Mirels score although no Mirels tool ran.
- Wrote one review into both repos. Added IDEAS P-15 (secret-scan hook), G-13 (grammar-locked
  final report) and M-1 (clinical calculators as orthoagent tools).

**Why**
- Two repos building "ortho agents" side by side waste effort and confuse the brand. Each needs
  one clear job.
- A metric that grades the rules with labels made by the same rules always says 100%. That is
  exactly the trap orthoagent's grounding gate and pre-registered acceptance (D-031) avoid.

**How**
- Analogy: the lab gave the student the answer sheet (the prompt says "recommended urgency =
  X"), then marked the student's urgency against the same sheet.
- Picture of the proposal:

```
exam checklist ─► Ottawa rule ─► "X-ray?" ─► orthoagent measures ─► gate ─► report / MedOS
lab assay (CTX, P1NP) ─► bone-turnover rule ─────────────────────────┘
(orthoagent = tools + gate · lab = AWS serving · MedOS = contracts + ledger · site = browser)
```

**New things:** `docs/reviews/2026-12-14-enterprise-lab-review.md`. Nothing in the code changed.

**New words:** circular evaluation, Goodhart's law, claim check, grammar-constrained decoding
(GBNF), negation detection, IaC / Terraform, secret scan / pre-commit hook, service node
(glossary, Part 9).

**Next:** the owner answers review §9. Track 1/2 (HANDOFF) continue unchanged.

**🔁 Recall**
1. Why can't "15/15 urgency accuracy" prove the LLM triages well in the lab?
2. What does "denies saddle anesthesia" show about matching symptoms by substring?
3. In the proposal, which repo owns the clinical calculators, and which one owns AWS serving?

---

## Session 10c — 2026-12-14 — How people will use it: website, MCP, MedOS

**TL;DR:** We read our other repos (the zainlabs website and MedOS) and designed how orthoagent
plugs into them (D-039, `docs/DEPLOYMENT.md`). The key idea: **the models run inside the
visitor's browser**, so an X-ray never leaves their computer.

**What we did**
- Read `zainlabs-site` (Next.js on Vercel). It already has an MCP endpoint, an AI assistant and a
  3D viewer that measures files *in the browser*.
- Read `medos`: everything is a JSON contract, there is a hash-chained ledger and the labviz
  viewer, and agents may check but never act.
- Designed "one core, three doors" and added tasks T-067..T-072 to SPEC.

**Why**
- **Uploads = health data.** A server receiving strangers' X-rays has to handle GDPR Art. 9:
  consent, deletion, breaches. In-browser inference avoids all of it, and costs nothing to host.
- **"Diagnose your X-ray" for the public = a medical device under EU MDR, even if free.** So
  the page is a research/education demo for professionals and learners.
- **Licences travel with weights.** The angle model learned from labels without a stated
  licence, so it is not published until the authors agree.

**How it fits together**
```
        orthoagent core (Python): models · tools · gate
           │ ONNX + fixtures     │ MCP (local)        │ JSON contracts
           ▼                     ▼                    ▼
   website: runs in browser   Claude / MedOS agents   MedOS ledger + labviz
   (image stays on device)    (your machine)          (lab, self-hosted)
```

**New words:** ONNX / ONNX Runtime Web, WebAssembly (WASM), golden fixtures, intended purpose,
model release register (STUDY_GUIDE Part 9).

**Next:** T-060 (`analyze <file>`), then overlays, then the ONNX export.

**🔁 Recall**
<details><summary>1. Why run the model in the browser instead of on our server?</summary>The image never leaves the visitor's device, so we never hold health data (GDPR Art. 9), and there is no server or GPU to pay for.</details>
<details><summary>2. Why can't we publish the angle model yet?</summary>It learned from the Lübeck labels, whose licence is not stated (D-023). Weights carry their training data's terms; we ask the authors first.</details>
<details><summary>3. How do we stop the browser's TypeScript geometry from drifting away from the Python?</summary>Golden fixtures: Python writes input → expected output files, and the TS tests must reproduce them exactly.</details>

---

## Session 10b — 2026-12-14 — Product review: from a strong engine to a first user

**TL;DR:** The owner asked for a senior product and architecture view. Finding: the engine is
strong, but **nobody can use it**. It only takes dataset case ids, its evidence is invisible,
and it would measure a chest X-ray as if it were a wrist. New direction (D-037): **"measurements
with receipts"**, built in two parallel tracks (laptop: first user; GPU: the spine). The LLM is
frozen after T-039.

**What we did**
- Read the project as a product: what can a person do with it today? (Answer: run it on our
  own dataset ids.)
- Wrote `docs/reviews/2026-12-14-product-direction.md`, with five insights, an options table
  and a plan.
- Decisions: D-037 (the direction, the stop rule "yes", what is parked) and D-038 (AASCE for
  non-commercial research, on the owner's go-ahead).
- Added Phase 5 (T-060..T-066) to SPEC and rewrote the stale README.

**Why**
- **Grounded ≠ correct.** The gate proves a number came from a tool. It cannot prove the tool
  should have run on that image. "Never guess" must start at the input.
- **Trust needs eyes.** A clinician checks an angle by looking at its lines, not at a `call_id`.
- **Debt grows per module.** Adding the file path now is small; after the spine it is bigger.
- **Niche:** detection is crowded; hand-drawn *measurements* (Cobb, angulation, alignment) are not.

**How** — docs only this time: the review, two D-entries, SPEC Phase 5, README, VISION
"Product focus", the ARCHITECTURE known limits, HANDOFF next tasks.

```
Track 1 (laptop): analyze <file> ─► overlays ─► input guard ─► local app ─► ± bands
Track 2 (GPU):    AASCE data ─► landmark model ─► test ─► spine tools on the new path
Later:            compare two studies over time (the LLM's next real job)
```

**New words:** input guard, visual receipt/overlay, out-of-distribution, conformal band,
longitudinal comparison (STUDY_GUIDE Part 9).

**Next:** T-039 verdict when the L4 lands; start T-060 on the laptop and T-051 on the data.

**🔁 Recall**
<details><summary>1. Our gate says every number came from a tool. Why can a report still be wrong?</summary>The tool may have run on the wrong kind of image (a chest X-ray through a wrist model). Provenance is checked; validity for the input is not, until the input guard (T-061).</details>
<details><summary>2. Why build the file path before the spine's tools?</summary>Each module built only on dataset ids adds to the retrofit. Built first, the spine is usable from day one.</details>
<details><summary>3. When does LLM training come back?</summary>For a new capability where an LLM is really needed, first comparing two studies over time (T-066), not for more rounds on the same scenarios.</details>

---

## Session 10 — 2026-12-14 — Reading the results, and choosing a direction

**TL;DR:** Results that had sat unread for 4 days were scored. The newest fine-tuned LLM (SFT
v3) **failed** its pass test, mostly because of one formatting slip. Decision: one more
training round, then a stop rule, then the **spine** as the next bone (not the face).

**What we did**
- Found that the GPU jobs from 2026-12-10 had all finished, with results on the Hub that nobody
  had read.
- Scored them: SFT v3 vs base and vs v2 (T-038), MedGemma 2 with reasoning off (T-031), and the
  ulna fix on fold 0 (A-x15).
- Dug into *why* v3 failed. 14 of its 18 failures under the combined prompt are `"region": null`
  in an otherwise fine report.
- Wrote a direction review with the full reasoning: `docs/reviews/2026-12-14-direction.md`.
- Added decision D-034, ideas G-11, G-12, P-13 and an S-1 update, and the configs for the ulna
  second look on folds 1-4.

**Why**
- The owner asked: "Do we need new models for faces, spines...?" You can't answer that without
  knowing where the system is weakest, and the unread results were exactly that information.
- The pass rule (D-031) was fixed *before* the results, so the verdict is REJECT even though we
  can explain it. We don't change the rules after seeing the score (D-034).

**How**
- `scripts/analysis/llm_table.py ... --compare A B` downloads the stored answers, re-grades them
  with today's gate, and prints the ACCEPT/REJECT verdict.
- The diagnosis: a small script replaced `"region": null` with `"region": "unspecified"` in the
  stored answers and regraded them. v3 then scores 136/140, the same as v2. So the slip, not the
  model's decisions, caused most of the drop. This explains the verdict; it does not change it.
- `orthoagent eval-axis` scored the ulna run against the fold-0 baseline.

```
  why v3 failed under the combined prompt (18 failures)
  ┌──────────────────────────────────────────────┐
  │ 14  "region": null  → report can't be read    │  ← format slip
  │  3  repeated the user's wrong number          │  ← real gap (injection)
  │  1  other                                     │
  └──────────────────────────────────────────────┘
```

**The reasoning in one picture** (details in the review)
```
perception ✅ ── tools ✅ ── LLM ⚠️ ── gate ✅ (catches every LLM mistake = "fails closed")
   │                           │
   bigger models didn't help   each new bone adds more for the LLM to mix up
   → labels are the limit      → settle the LLM first, then add the spine
```
Analogy: before you open a third restaurant, make sure the one waiter who serves both of the
first two doesn't mix up the orders. The kitchen (perception) and the inspector (gate) are fine.

**New things**
- 📁 `docs/reviews/`: dated direction reviews that keep the *reasoning*, not just the plan.
- 📄 `docs/experiments/T-038.md`: the v3 results and the diagnosis.
- 📄 `configs/fracture/graz_axis_unet_r18_f{1..4}_ulnaunk.yaml`: the ulna second-look runs.
- 📜 D-034: the REJECT stands; RFT will fix the slip by filtering; a proposed stop rule.
- 🦴 Phase 4 (spine): `src/orthoagent/tools/spine.py`, `tests/test_spine_geometry.py`,
  `docs/modules/S_spine_xray.md`, tasks T-050..T-055, D-035.

**New words** (added to STUDY_GUIDE Part 9)
- Pre-registration, ACCEPT/REJECT, second look, diagnosis regrade, format vs behaviour failure,
  fail closed, stop rule, scoliosis/Cobb angle, landmark/keypoint, endplate, end vertebrae,
  SMAPE, data licence, mirror.

**Later the same session: jobs launched, and the spine started**
- Merged PR #6 into `main`. Launched T-039 (L4) and the ulna second look (T4), each with an
  auto-stop watcher.
- **Infra catch:** the watcher calls a job "stalled" when its main log is quiet for 60 min, but
  RFT sampling writes elsewhere for about an hour. A healthy job would have been killed.
  Restarted the watcher with a 180-min limit, then fixed the cause test-first: writes to the
  job's output folders now count as activity (IDEAS P-14).
- **Spine prior-art audit:** AASCE fits (4 corners × 17 vertebrae + Cobb angles), but its
  licence is unconfirmed. Spinal-AI2024 is synthetic and unlicensed, so not used (D-035).
- **T-050 (test first):** `tools/spine.py` computes Cobb angles from the corners; 13 tests on
  spines with known tilts. Also tested: squashing an image 2:1 turns 15° into about 28°, which is
  why we always letterbox.

```
corners (4 per vertebra) ─► endplate angles ─► most tilted pair = main curve
                                              └─► above / below it = proximal / distal curves
```

**Later still: the ulna second look landed (D-036)**
- Colab took the T4 back halfway through (fold 3 at step 2000). Relaunching the same command
  resumed fold 3 from its Hub checkpoint: this is why every run saves to the Hub as it goes.
- Result on folds 1-4, same 140 images: **ulnae measured 10 → 18 of 30** (9 gained, 1 lost).
  Radius error +0.23°, which we cannot tell from noise, and one radius missed.
- Decision D-036: new axis models use the "unknown, not negative" setting. The first-look
  numbers stay the headline, because the setting was chosen after seeing fold 0.

```
before: unlabelled broken ulna ─► "draw no line here" ─► model learns to hide ulnae
after:  unlabelled broken ulna ─► "no opinion"         ─► model draws them again (18/30)
```

**Next**
- T-039: judge rft1 when the L4 finishes (command in HANDOFF).
- Spine: T-051 (data adapter) as soon as the owner confirms the AASCE licence; then T-052 (landmark model).
- Owner: decide the stop rule; click the Kaggle rules for T-047.

**🔁 Recall**
<details><summary>1. v3 explains well why it failed. Why is the verdict still REJECT?</summary>Because the pass rule was fixed before the result (pre-registration). Changing the parser after seeing it would flip the result, and that is moving the goalposts (D-034).</details>
<details><summary>2. Why not just use bigger pretrained models to improve perception?</summary>We tried two (wrist pretraining, SKELEX ViT-L); neither beat ImageNet ResNet18. The limit is the labels (e.g. unlabelled ulnae), not model size.</details>
<details><summary>3. Why the spine before the face?</summary>The spine (Cobb angle on X-rays) reuses our 2D "lines → angle" stack and changes one thing at a time, so it fairly tests "a new bone takes days". The face (CBCT) is 3D, dental, with gated data: everything changes at once.</details>
<details><summary>4. The ulna fix found 8 more ulnae but the average error went up. Why keep it?</summary>A missed bone is a silent gap; the extra radius error is within noise (CI crosses zero). Coverage was the bigger cost, so D-036 keeps the setting for new models, while the old numbers stay the headline.</details>

---

## Session 9 — 2026-12-11 — Teaching docs: study guide + this logbook

**TL;DR:** No code changed. We created a slow-paced study guide and this logbook, and made it a
standing rule that every working session ends with a teaching explanation + a logbook entry.

**What we did**
- Read the whole project's docs (README, HANDOFF, ARCHITECTURE, SPEC, VISION, GLOSSARY,
  LEARNING, PRIOR_ART, module docs) and ran the agent on one synthetic case to get a real example.
- Wrote `docs/learn/STUDY_GUIDE.md`: the project explained in 11 short parts with diagrams,
  analogies, a directory map, the four flows, infrastructure, an expanded glossary, and a
  day-by-day learning plan.
- Wrote this logbook, including a backfill of sessions 1–8 (below) so history isn't lost.
- Added rule 11 to `AGENTS.md` so every coding agent (not just Claude) keeps these two docs alive.
- Linked the new docs from `README.md`.

**Why**
- The project owner asked for it: they want to understand every session (what, why, how),
  and to have a place to come back to when they forget.
- The project's own goal #2 is *deep understanding* (`docs/VISION.md`). The existing docs are
  written for experts and agents; these two are written for a learner.

**How**
- Teaching techniques baked in: retrieval practice (✅ questions with hidden answers),
  spacing (a day-1/3/7/14 plan), chunking (one Part per sitting), dual coding (diagram + words),
  concrete examples (a real command and its real output), analogies (hospital team, game saves).
- Diagrams are written in **Mermaid** (text that GitHub draws as pictures) with plain-text
  fallbacks for the terminal.

**New things**
- 📁 New folder: `docs/learn/` — the learner's corner.
  - `docs/learn/STUDY_GUIDE.md` — the map.
  - `docs/learn/LOGBOOK.md` — the diary (this file).
- 📜 New house rule: `AGENTS.md` rule 11 ("Teach and log").

**New words**
- **Mermaid** — a way to write diagrams as text; GitHub turns it into a picture (added to the glossary).
- **Retrieval practice / spacing** — remembering by testing yourself, and revisiting after growing gaps (guide Part 10).

**Next**
- Back to project work (from HANDOFF): close T-026/T-022/T-031/T-038 from their results, then the
  A-x15 ulna fix check, then T-035 (quantization check).

**🔁 Recall**
<details><summary>1. What is the difference between STUDY_GUIDE.md and LOGBOOK.md?</summary>The guide is the map of the whole project (stable, updated when things change). The logbook is the diary: one entry per session, newest on top.</details>
<details><summary>2. Which file says "where are we right now"?</summary><code>docs/HANDOFF.md</code>.</details>
<details><summary>3. What are the 4 boxes of the project?</summary>Eyes (our models) → Ruler (geometry tools) → Writer (LLM agent) → Checker (grounding gate).</details>

---

## Sessions 1–8 — 2026-12-06 → 2026-12-10 — Backfill (the story so far)

> Written after the fact from git history, SPEC and HANDOFF. Shorter than live entries.

### Session 1 — 2026-12-06 — The walking skeleton (Phase 0)
- **TL;DR:** built every layer end to end on fake data, on a CPU, before touching real data or GPUs.
- **What/how:** repo + tests + `verify.sh` (T-001); typed YAML configs whose hash names the run
  (T-002); a synthetic X-ray generator with perfect answers (T-003); a trainer with mixed precision,
  multi-GPU and bit-exact resume (T-004/T-005); geometry tools (T-006); the tool registry, agent
  loop and backends (T-007); the grounding gate (T-008); the agent eval (T-009).
- **Why:** D-004 "agent first, models later". Build the whole pipeline with an *oracle* so every
  later model drops into a tested slot.
- 🔁 *Why build with fake data first?* → so the plumbing is proven before expensive GPU work.

### Sessions 2–4 — 2026-12-07 — First cloud runs + real fracture data
- **TL;DR:** moved to the 16 GB laptop, ran on cloud GPUs, trained the first real models.
- **What:** first cloud run that survived being stopped and resumed on another machine (T-012);
  GPU speed lab (T-013); FracAtlas dataset adapter (T-020); classifier, CenterNet detector and
  U-Net segmenter (T-021/T-023/T-024); our models plugged into the agent's tools (T-025); started
  the knee module: MRI adapter, 3D U-Net, cartilage thickness tool (T-040/T-041/T-043).
- **Why:** Colab via its CLI became the main GPU path because Kaggle's queue was slow (D-011).
- **New infra:** Hugging Face Hub as the shared checkpoint store (D-007), `scripts/colab/`.
- 🔁 *What does a checkpoint need to contain for bit-exact resume?* → weights, optimizer,
  scheduler, scaler, step, **and RNG states**.

### Session 5 — 2026-12-08 — Knee agent + one agent for both modules + first LLM fine-tune
- **TL;DR:** the knee became a full agent; both modules share one agent; the first fine-tuned LLM.
- **What:** knee eval and GPU memory lessons (T-041/T-042); YOLO baseline (T-023); ensemble
  fracture tool = average of classifier and detector (D-016); knee agent with its own report and
  gate (T-045); KL arthritis grader (T-044); combined X-ray + knee agent (T-046); SFT data v1/v2
  and the first QLoRA fine-tune of Gemma 4 E4B (T-033/T-034, D-019).
- **Why:** prove the platform claim: a new module re-uses trainer, loop, gate and evals.
- 🔁 *What does "teacher" mean here?* → the rule backend whose good conversations become the
  LLM's training examples.

### Sessions 6–7 — 2026-12-09 — Hardening + wrist pretraining
- **TL;DR:** fixed weaknesses found by an external review; tried pretraining on 20k wrist X-rays.
- **What:** stricter gate (`NO_EVIDENCE`, `UNIT_MISMATCH`), more robust parsing and retries,
  FracAtlas duplicate audit (T-036, D-020); GRAZPEDWRI-DX adapter (T-022); GGUF export of the
  fine-tuned LLM (T-035, D-022); licence boundary written down (D-021).
- **Why:** a medical tool must fail loudly, not quietly. Reviews find what you can't see yourself.

### Session 8 — 2026-12-10 — Re-plan after looking at prior art
- **TL;DR:** checked what others already published; adopted their labels; our angle model
  beat the published paper.
- **What:** prior-art audit (`docs/PRIOR_ART.md`, D-023..D-025); MCP server so any AI app can use
  our tools (T-037); knee thickness bias correction (T-048); probability calibration (T-049);
  real-image fracture angle with the Lübeck labels: **3.28° vs the paper's 4.10°, p = 0.004**
  (T-026); wrist pretraining and the big SKELEX model gave no gain (T-022, D-029); SFT v3 trained,
  evaluation running (T-038); rejection-sampling tools ready (T-039).
- **Why:** D-024 "reuse data, labels, protocols; build what teaches". Re-labelling what experts
  already labelled teaches nothing.
- **Infra lesson:** all four Colab VMs were lost when a login token expired; fixed in `ctl.sh`.
- 🔁 *What is ulna coverage and why is it low?* → we found an angle for only 10 of 30 ulnae,
  probably because many fractured ulnae were never labelled (idea A-x15).

---

<!--
TEMPLATE for the next entry (copy above the newest entry):

## Session N — YYYY-MM-DD — <short title>

**TL;DR:**

**What we did**
-

**Why**
-

**How**
-

**New things** (folders, files, architecture, models, infra)
-

**New words** (also add them to STUDY_GUIDE.md Part 9)
-

**Next**
-

**🔁 Recall**
<details><summary>1. ?</summary>answer</details>
<details><summary>2. ?</summary>answer</details>
<details><summary>3. ?</summary>answer</details>
-->
