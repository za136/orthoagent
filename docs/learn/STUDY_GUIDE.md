# orthoagent study guide 📘

> **For:** someone who forgets things, gets lost easily, or needs things explained twice.
> That is fine. This guide is built for it.
>
> **How to use it:** you do **not** read this top to bottom in one go.
> Read **Part 0** (2 minutes). Then pick **one** part. Stop when you are tired.
> Come back tomorrow and do the "✅ Check yourself" questions *before* rereading.
>
> **Companion:** `docs/learn/LOGBOOK.md` is the diary of every work session (what we did, and why).
> This guide is the *map*. The logbook is the *diary*.

_Last updated: 2026-12-23 (session 13)._

---

## 🗺️ Table of contents

| Part | What it answers | Time |
|---|---|---|
| [0. The 2-minute version](#part-0--the-2-minute-version) | What is this project, in one breath? | 2 min |
| [1. The story (business logic)](#part-1--the-story-business-logic) | Why does it exist? Who is it for? | 5 min |
| [2. The big picture (architecture)](#part-2--the-big-picture-architecture) | What are the pieces and how do they talk? | 10 min |
| [3. Walk through one real case](#part-3--walk-through-one-real-case) | What actually happens when I run it? | 5 min |
| [4. The folders (directory map)](#part-4--the-folders-directory-map) | Where is everything? | 10 min |
| [5. The four flows (technical logic)](#part-5--the-four-flows-technical-logic) | How does training / agent / eval / fine-tuning work? | 20 min |
| [6. Infrastructure (where things run)](#part-6--infrastructure-where-things-run) | Laptop, Colab, Kaggle, Hugging Face: who does what? | 10 min |
| [7. The rules of the house](#part-7--the-rules-of-the-house) | What must I never break? | 5 min |
| [8. Where we are now](#part-8--where-we-are-now) | What is done, what is next? | 5 min |
| [9. Glossary](#part-9--glossary) | What does this word mean? | look up |
| [10. Learning plan](#part-10--learning-plan) | How do I make this stick? | 3 min |

**Legend used everywhere:**
🎯 = why you should care · 🧠 = the one big idea · 🔍 = details (skip if tired) ·
✅ = check yourself · 🧩 = analogy · ⚠️ = common trap

---

## Part 0 — The 2-minute version

🧠 **One sentence:** orthoagent is an AI helper that looks at bone images (X-rays, MRIs),
**measures** things with real code, and writes a report where **every number is proven**.

The whole project is these 4 boxes. If you remember nothing else, remember this:

```
  ┌────────────┐     ┌────────────┐     ┌────────────┐     ┌────────────┐
  │ 1. EYES    │ ──► │ 2. RULER   │ ──► │ 3. WRITER  │ ──► │ 4. CHECKER │
  │ our trained│     │ geometry   │     │ the LLM    │     │ grounding  │
  │ models see │     │ code       │     │ (language  │     │ gate: is   │
  │ the bone   │     │ measures   │     │ model)     │     │ every num- │
  │            │     │ angles, mm │     │ writes the │     │ ber from a │
  │            │     │            │     │ report     │     │ tool?      │
  └────────────┘     └────────────┘     └────────────┘     └────────────┘
     models/            tools/              agent/          agent/grounding.py
```

🧩 **Analogy — a hospital team:**
- **Eyes** = a junior doctor who spots "there's a break here" (our neural networks).
- **Ruler** = a protractor. It never guesses. It measures (pure math code).
- **Writer** = the doctor who writes the letter to the patient (the LLM).
- **Checker** = a strict editor who rejects the letter if it contains a number that
  nobody measured. (The *grounding gate*.)

**Why the checker matters:** LLMs (like ChatGPT) are great at writing but they *make up
numbers* that look believable. In medicine that is dangerous. So here, the LLM is **not
allowed** to produce a number. It can only copy numbers that a tool returned. The checker
enforces it.

✅ **Check yourself** (answer out loud, then open):
<details><summary>1. What are the 4 boxes?</summary>Eyes (models) → Ruler (tools) → Writer (LLM agent) → Checker (grounding gate).</details>
<details><summary>2. Why can't the LLM compute numbers itself?</summary>LLMs invent plausible-looking numbers ("hallucinate"). In medicine that is unsafe, so numbers must come from deterministic tools and the gate checks it.</details>

---

## Part 1 — The story (business logic)

🎯 *Business logic* = "what problem are we solving, for whom, and what counts as success".
Code makes sense only once you know this.

### 1.1 The problem
A doctor looking at a broken arm needs answers like:
- Is it broken? (**detection**)
- Where? (**localisation**)
- How crooked are the pieces? (**angulation**, in degrees)

A doctor looking at a knee MRI wants:
- How thick is the cartilage? Is it thinning? (**cartilage thickness**, in mm)
- How bad is the arthritis? (**KL grade**, 0 to 4)

### 1.2 Our answer
An **agent** (a program where an LLM decides which tools to use) that:
1. calls **our own trained models** (we train them ourselves, not download a black box),
2. turns model outputs into numbers with **deterministic tools** (same input → same output, always),
3. writes a **structured report**,
4. passes a **grounding gate** that rejects any made-up number.

### 1.3 Two goals, equal weight
1. **A useful system** — something a clinician-engineer would want.
2. **Deep learning (for you!)** — every layer is built by hand so you understand it:
   training loops, GPUs, checkpoints, models, agents, fine-tuning.

So this project is half product, half school. That's why we write so many docs.

### 1.4 The modules (one per body part)

| Module | Body part | Image type | Status |
|---|---|---|---|
| **A** | Fractures (wrist, hand, leg, hip, shoulder) | 2D X-ray | Working on real data ✅ |
| **B** | Knee bone + cartilage | 3D MRI (+ knee X-ray) | Working on real data ✅ |
| **S** | Spine (how crooked is the curve) | 2D X-ray | Started: the angle maths is done |
| **F** | Face (how far the chin sits forward or back) | photo or video | Side test, done ✅ (T-080). Skin, not bone |
| C | Physics of the knee/femur (stress) | meshes from B | idea |
| later | ribs, jaw bones | CT, side X-ray | idea |

🧠 **The platform idea:** each new body part re-uses the *same* trainer, agent loop, gate and
evals. A new module = new data adapter + new model task + new tools + new report shape. Nothing else.

### 1.5 Constraints (the "rules of the game")
- **Free compute only**: free/cheap GPUs on Google Colab and Kaggle. The laptop has no big GPU.
- **Offline goal**: the final small LLM should run on a 16 GB laptop with no internet.
- **Honesty**: if we can't measure something, say so (`UNCALIBRATED`, `NO_FRAGMENTS`), never guess.

✅ **Check yourself:**
<details><summary>1. What does Module A do, and Module B?</summary>A: fractures on 2D X-rays (detect, measure angle). B: knee MRI (segment bone and cartilage, measure thickness) + knee X-ray arthritis grade.</details>
<details><summary>2. What should a tool return when it can't measure in mm?</summary>An explicit status like <code>UNCALIBRATED</code>, never a guessed number.</details>

---

## Part 2 — The big picture (architecture)

🎯 *Architecture* = the shape of the code: which pieces exist, and who is allowed to talk to whom.

### 2.1 The layers (like floors of a building)

Code lives in `src/orthoagent/`, split into packages. Lower floors **never** import from
upper floors. A test (`tests/test_architecture.py`) fails if anyone breaks this.

```mermaid
flowchart TB
    cli["cli.py<br/>(the front door: `orthoagent ...` commands)"]
    evals["evals/<br/>score agents & models"]
    agent["agent/<br/>loop, LLM backends, report, gate"]
    tools["tools/<br/>geometry + tool registry + model wrappers"]
    train["train/<br/>trainer, sampler, tasks"]
    models["models/<br/>neural network shapes"]
    data["data/<br/>datasets & synthetic images"]
    core["core/<br/>config, checkpoints, files, RNG"]

    cli --> evals & agent & train
    evals --> agent --> tools
    tools --> models & data
    train --> models & data
    models --> core
    data --> core
    tools --> core
    agent --> core
```

(If the diagram doesn't render in your terminal: open the file on GitHub, or read this.)
```
cli ─► evals ─► agent ─► tools ─► models ─► core
                          └────► data   ─► core
       train ─────────────────► models, data, core
```

| Floor | Job in one line | 🧩 Analogy |
|---|---|---|
| `core/` | settings, saving files safely, checkpoints, randomness | the building's plumbing |
| `data/` | loads images and labels in one standard shape | the pantry |
| `models/` | neural network definitions (shapes only) | the recipe |
| `train/` | teaches a model using data | the cooking class |
| `tools/` | measure things; wrap trained models as callable tools | the measuring instruments |
| `agent/` | the LLM conversation loop + report + gate | the doctor + editor |
| `evals/` | grade how good the agent/model is | the exam |
| `cli.py` | glue: turns commands into calls | the reception desk |

⚠️ **Trap:** `tools/`, `agent/`, `evals/` must **not** import `torch` (PyTorch) at the top of
the file. Why? So the agent can run on a machine with no heavy ML install. Tools load torch
only *inside* functions, when they actually need a model ("lazy import").

### 2.2 The three ideas that make the design special

1. **Agents propose, tools compute, the gate checks** (decision D-003).
2. **Oracle first** (D-004): before we had trained models, tools returned the *true answer*
   from labels ("oracle"). So the agent, gate and evals were built and tested first.
   Later we swapped the oracle for our real models — same tool name, same output shape.
3. **One config = one experiment** (D-006): a YAML file describes a training run. Its hash
   becomes the run's name, e.g. `fa-cls-r18-2ce8f816`. Same file → same name on every machine.

✅ **Check yourself:**
<details><summary>1. Which folder may NOT import torch at the top?</summary><code>tools/</code>, <code>agent/</code>, <code>evals/</code> (and the light parts of <code>core/</code>).</details>
<details><summary>2. What is an "oracle" here?</summary>A fake tool that returns the ground-truth answer, so we can build and test everything around a model before the model exists.</details>
<details><summary>3. Where does a run's name like <code>fa-cls-r18-2ce8f816</code> come from?</summary>Config name + first 8 characters of a hash of the config. Same config → same name everywhere.</details>

---

## Part 3 — Walk through one real case

🎯 Seeing it run once is worth 10 pages of explanation. Try it yourself:

```bash
uv run orthoagent agent --case synth-test-0002
```

This is what it printed on 2026-12-11 (synthetic X-ray, rule backend, oracle tools):

```
tool r1 detect_fracture({'case_id': 'synth-test-0002'})
     -> {"fracture_present": true, "probability": 1.0, "box_xyxy": [37.3, 33.3, 84.8, 80.9], "source": "oracle"}
tool r2 measure_angulation({'case_id': 'synth-test-0002'})
     -> {"status": "OK", "angulation_deg": 23.07, ... , "source": "oracle"}

{ "case_id": "synth-test-0002",
  "findings": [ { "fracture_present": true, "probability": 1.0,
                  "angulation_deg": 23.07, "evidence": ["r1", "r2"] } ],
  "impression": "Fracture detected (probability 1.0). Angulation between fragments 23.07 degrees." }
GROUNDED
```

Step by step:

```mermaid
sequenceDiagram
    participant U as You
    participant B as Backend (rule or LLM)
    participant T as Tools
    participant G as Grounding gate
    U->>B: "Assess case synth-test-0002"
    B->>T: detect_fracture(case) [call r1]
    T-->>B: fracture_present=true, probability=1.0
    B->>T: measure_angulation(case) [call r2]
    T-->>B: angulation_deg=23.07
    B->>G: report: 23.07°, evidence = [r1, r2]
    G-->>U: GROUNDED ✅ (23.07 really appears in r2)
```

🔍 **What the gate checked:** the number `23.07` is in the report → it cites `r2` → `r2` really
returned `23.07` under a `_deg` key → ✅. If the writer had said "about 25 degrees", the gate
would answer `UNGROUNDED_NUMBER` ❌.

🧪 **Try breaking it (learning by doing):** in `tests/test_agent.py`, look at how a
`ScriptedBackend` feeds a fake report. Change a number and see which violation fires.

✅ **Check yourself:**
<details><summary>What does "evidence": ["r1","r2"] mean?</summary>The finding cites tool calls r1 and r2 as its source. The gate checks the numbers really appear in those calls' outputs.</details>

---

## Part 4 — The folders (directory map)

🎯 When you're lost, come here. Each line = what it is + when you'd open it.

```
orthoagent/
├── AGENTS.md / CLAUDE.md / GEMINI.md   ← instructions for AI coding agents (CLAUDE/GEMINI just point to AGENTS)
├── README.md                           ← front page
├── pyproject.toml, uv.lock             ← Python project + exact dependency versions (managed by `uv`)
├── .github/workflows/verify.yml        ← GitHub runs verify.sh on two clean computers for every pull request (T-082)
├── .rsi/                               ← self-improvement records (D-041): project.toml (what "better" means)
│                                         ledger.jsonl (every round) · lessons.md · state/ (scratch, not in git)
│
├── src/orthoagent/                     ← ALL the real code (see Part 2 for the layers)
│   ├── cli.py                          ← every `orthoagent <command>` lives here (~30 commands)
│   ├── core/       config.py (YAML → typed settings, run id) · checkpoint.py · fsutil.py (safe writes)
│   │               rng.py (randomness) · metrics.py (JSONL logs) · store.py (Hugging Face Hub sync)
│   ├── data/       synthetic.py (fake X-rays with perfect answers) · fracatlas.py · grazpedwri.py
│   │               image_file.py (read YOUR file: PNG/JPG/DICOM, or say why not) · letterbox.py (fit, map back)
│   │               head_file.py (a 3D head from a face photo, module F)
│   │               fracture_axes.py (Lübeck angle labels) · oaizib.py (knee MRI) · kneekl.py (knee X-ray)
│   │               datasets.py (the "batch contract": what every sample looks like) · augment.py
│   ├── models/     classifier.py (ResNet/ConvNeXt) · dense.py (U-Net, CenterNet) · unet3d.py (3D knee)
│   ├── train/      trainer.py (THE training loop) · sampler.py (resumable data order)
│   │               tasks*.py (what to train: classify / detect / segment / axis / 3D)
│   │               export.py (a finished run → ONNX files that run without PyTorch)
│   │               evaluate*.py, bench.py (speed tests), metrics_ordinal.py (kappa for grades)
│   ├── tools/      geometry.py (pure math: angles, axes) · cartilage.py (thickness math) · spine.py (Cobb angles)
│   │               registry.py (tools → JSON schemas the LLM sees) · xray_tools.py · knee_tools.py
│   │               predictors.py (our trained models dressed up as tools; each letterboxes for itself)
│   │               receipts.py (the lines/boxes behind each number, drawn on your image)
│   │               heads.py (raw network outputs → probabilities, boxes, axes; shared by both runtimes)
│   │               face.py (face profile maths) · face_tools.py (what a photo may say, and when to refuse)
│   │               clinical.py (published scores from answers: NoSAS for sleep apnea)
│   ├── agent/      loop.py (the conversation loop) · backends.py (rule / scripted / real LLM)
│   │               report.py (report shapes) · grounding.py (THE gate) · words.py (which words need a tool)
│   │               mcp_server.py (tools over MCP)
│   └── evals/      agent_eval.py · scenarios.py (hard tests: injection, errors...) · knee_eval.py
│                   calibration.py · compare.py (DeLong test) · axis_eval.py · sft.py (training data for the LLM)
│                   gate_redteam.py + gate_redteam_cases.py (lies the gate must catch, honest text it must pass)
│                   onnx_parity.py (the same cases through PyTorch and ONNX: did any answer change?)
│                   golden.py (writes tests/golden/: input → expected output for the browser port)
│
├── configs/                            ← one YAML = one experiment (never edit one that has runs; copy it)
│   ├── fracture/   e.g. fa_cls_r18.yaml (FracAtlas classifier, ResNet18), graz_axis_unet_r18_f0..f4.yaml
│   ├── knee/       kl_r18.yaml, seg3d_unet.yaml
│   ├── splits/     fixed train/val/test lists (NEVER regenerate)
│   └── calibration/ fitted calibration numbers per trained run
│
├── scripts/
│   ├── verify.sh   ← THE done-check (lint + tests + smoke). Green before every commit.
│   ├── smoke.sh    ← tiny train → fake crash → resume test
│   ├── colab/      ← launch & control jobs on Google Colab GPUs from the laptop
│   ├── kaggle/     ← same for Kaggle
│   ├── sft/        ← fine-tune the LLM (QLoRA) and export to GGUF
│   ├── baselines/  ← off-the-shelf comparisons (YOLO, SKELEX)
│   ├── face/       ← Google's face model (photo → 3D head) + the two tests behind T-080
│   └── analysis/   ← one-off number crunching for experiment pages
│
├── tests/          ← one file per area; test_architecture.py guards the layers, test_public_repo.py keeps data and tokens out
├── docs/           ← all knowledge (see below)
├── data/           ← datasets on disk (NOT in git; too big)
└── runs/           ← trained models + logs (NOT in git; mirrored to Hugging Face Hub)
```

### The docs folder (which file answers which question)

| Question in your head | Open |
|---|---|
| "Where were we? What's next?" | `docs/HANDOFF.md` |
| "What happened in each session, explained?" | `docs/learn/LOGBOOK.md` |
| "Explain it to me slowly" | `docs/learn/STUDY_GUIDE.md` (this file) |
| "What tasks exist, which are done?" | `docs/SPEC.md` (T-xxx ids) |
| "Why did we decide X?" | `docs/DECISIONS.md` (D-xxx ids) |
| "How is the code structured?" | `docs/ARCHITECTURE.md` |
| "What did experiment T-021 find?" | `docs/experiments/T-021.md` |
| "How do I run on a cloud GPU?" | `docs/RUNBOOK_CLOUD.md` |
| "What does this term mean?" (short) | `docs/GLOSSARY.md`, or Part 9 below |
| "What did others already build?" | `docs/PRIOR_ART.md` |
| "Ideas for later?" | `docs/IDEAS.md` |
| "What did the self-improvement loop try, and keep?" | `rsi report` (or `.rsi/ledger.jsonl`, `.rsi/lessons.md`); the harness itself lives in `~/rsi-harness` |
| "Which way next, and why?" | `docs/reviews/` (dated direction reviews with the reasoning) |
| "How do people and agents use it?" | `docs/DEPLOYMENT.md` (website in-browser, local MCP, MedOS contracts) |
| "Why does the project exist?" | `docs/VISION.md` |
| "Module details?" | `docs/modules/A_fracture_xray.md`, `docs/modules/B_knee_mri.md`, `docs/modules/S_spine_xray.md`, `docs/modules/F_face_photo.md` |

🧠 **Three kinds of IDs** you'll see everywhere:
- **T-0xx** = a *task* (SPEC.md). Example: T-026 = "measure real fracture angles".
- **D-0xx** = a *decision* (DECISIONS.md). Example: D-003 = "numbers only from tools".
- **A-x15, B-x3, P-10** = an *idea* (IDEAS.md).

---

## Part 5 — The four flows (technical logic)

🎯 Everything in the repo belongs to one of four flows. Learn the flow, and the files make sense.

```mermaid
flowchart LR
    F1["Flow 1<br/>TRAIN a model<br/>(images → weights)"] --> F2["Flow 2<br/>AGENT uses it<br/>(case → report)"]
    F2 --> F3["Flow 3<br/>EVAL scores it<br/>(reports → numbers)"]
    F3 --> F4["Flow 4<br/>FINE-TUNE the LLM<br/>(good runs → better LLM)"]
    F4 --> F2
```

### Flow 1 — Training a model 🏋️

🧠 Show the model many labelled images; nudge its weights to reduce mistakes; save often.

```
YAML config ─► Trainer ─► loop: [batch → forward → loss → backward → optimizer step]
                             │
                             ├─ every N steps / minutes: save checkpoint (atomic)
                             └─ on crash/SIGTERM: save, exit; relaunch resumes exactly
```

🔍 Key files: `train/trainer.py`, `train/tasks.py`, `core/checkpoint.py`, `train/sampler.py`.

🔍 **Why so obsessed with resuming?** Free cloud GPUs get taken away without warning
("preemption"). So a checkpoint stores *everything*: weights, optimizer, learning-rate schedule,
random number states, position in the data. The test `test_resume_is_bit_exact` proves that
"stop + resume" gives the *identical* result to "never stopped".

🧩 **Analogy:** a video game save that also saves the dice. If you reload, the next dice roll
is the same as it would have been.

**Models we trained (real results):**

| Model | Job | Data | Result (plain words) |
|---|---|---|---|
| ResNet18 / ConvNeXt classifier | broken or not? | FracAtlas (4,083 X-rays) | AUROC 0.889 / 0.899 (good; 1.0 = perfect) |
| CenterNet detector (ours) | box around the break | FracAtlas | AP50 0.275 (YOLO baseline 0.321) |
| U-Net segmenter | outline the break | FracAtlas | Dice 0.31 (hard task) |
| Line U-Net | fragment axes → angle | Lübeck/GRAZ wrist (231) | 3.28° mean error vs the paper's 4.10° — **we beat the paper** |
| 3D U-Net | knee bone + cartilage | OAI-ZIB MRI (507) | cartilage Dice 0.86, bone 0.98 |
| KL grader | arthritis grade 0–4 | knee X-rays (8,260) | kappa 0.81 |

### Flow 2 — The agent 🤖

🧠 A loop: ask the LLM → it requests tools → we run them → feed results back → repeat until it writes a report → gate checks.

```mermaid
flowchart LR
    Q["user request"] --> LLM["backend.chat()"]
    LLM -- "tool call" --> REG["ToolRegistry.call()"]
    REG -- "JSON result + call_id" --> LLM
    LLM -- "final text" --> P["parse_report()"]
    P --> GATE{"grounding gate"}
    GATE -- ok --> OK["GROUNDED ✅"]
    GATE -- violation --> BAD["e.g. UNGROUNDED_NUMBER ❌"]
```

**Backends** (who plays "the writer") in `agent/backends.py`:
- `RuleBackend` / `KneeRuleBackend` — no AI, fixed rules. The **baseline** any LLM must beat,
  and the **teacher** whose conversations train the LLM.
- `ScriptedBackend` — replays fixed answers, for tests.
- `OpenAICompatBackend` — a real LLM served locally (llama.cpp / Ollama), e.g. Gemma 4 or MedGemma 2.

**Tools** the agent can call:

| Tool | Module | Returns |
|---|---|---|
| `detect_fracture` | A | yes/no, probability, box |
| `measure_angulation` | A | angle in degrees (or a status like `NO_FRAGMENTS`) |
| `segment_knee` | B | volume of each structure (ml) |
| `cartilage_thickness` | B | mean/min thickness in mm |
| `kl_grade` | B | arthritis grade 0–4 + probabilities |

**Gate violation codes** (in `agent/grounding.py`) — the ones worth remembering:
`UNGROUNDED_NUMBER` (made-up number), `UNIT_MISMATCH` (says "mm" when the tool gave pixels),
`CONTRADICTS_TOOL` (says "no fracture" when the detector said yes), `CASE_MISMATCH` (wrong patient),
`REGION_MISMATCH` (gives the radius's angle to the ulna), `UNGROUNDED_WORD` (names a disease, a treatment
or a body part that no tool returned).

**The gate also reads words** (`agent/words.py`, T-083). It cuts the text into clauses and asks of each
clinical word: *which tool said so?*

| The report says | The tools said | Verdict |
|---|---|---|
| "No fracture is seen." | detector: fracture | `CONTRADICTS_TOOL` ❌ |
| "The left hip is dislocated." | nothing about a hip or a dislocation | `UNGROUNDED_WORD` ❌ |
| "Dislocation was not assessed." | nothing | ✅ it claims nothing |

**MCP server** (`agent/mcp_server.py`, T-037): the same tools + gate offered over the
*Model Context Protocol*, so any MCP client (Claude Desktop, Claude Code...) can use them.

### Flow 3 — Evaluation 📏

🧠 You can't improve what you don't measure. Evals turn "seems good" into a number.

- `eval-agent`: run the agent on N cases → grounded rate, sensitivity/specificity, angle error.
- `eval-scenarios` (T-032): nasty tests — prompt injection, tool errors, unknown cases,
  distractor tools, paraphrases.
- `regrade`: re-score old conversations with a newer gate, without needing a GPU again.
- `gate-redteam` (T-077): tests the **gate itself**. It writes crafted lies, one per gate rule,
  that the gate must reject, and honest re-phrasings it must accept.

**The decision grid** — which cell is weak tells us what to work on:

| Writer \ Eyes | Oracle (perfect) tools | Our trained models |
|---|---|---|
| Rule baseline | sanity check (should be ~perfect) | cost of our models' mistakes |
| Base LLM | cost of the LLM's reasoning | full system |
| Fine-tuned LLM | gain from fine-tuning | full system (the target) |

### Flow 4 — Fine-tuning the LLM 🎓

🧠 Teach a small LLM (Gemma 4 E4B, ~4B parameters) to use our tools by copying the rule
teacher's good conversations, then compress it so it runs on a laptop.

```
rule teacher conversations ──► SFT data (v1, v2, v3 on HF Hub)
      ──► QLoRA fine-tune on Colab GPU ──► merge ──► GGUF 4-bit file ──► llama.cpp on laptop
      ──► eval under every prompt ──► accept only if no cell gets worse (D-031)
optional next: RFT = let the student try many times, keep runs the gate passes, retrain (T-039)
```

✅ **Check yourself:**
<details><summary>1. Why must the RNG state be saved in a checkpoint?</summary>Otherwise a resumed run draws different random numbers (dropout, augmentation, data order) and is no longer identical to an uninterrupted run.</details>
<details><summary>2. What are the 3 kinds of backend?</summary>Rule (no AI baseline/teacher), Scripted (tests), OpenAI-compatible (a real LLM).</details>
<details><summary>3. In the grid, what does "base LLM + oracle tools" measure?</summary>How much the LLM's own reasoning costs us, with perfect tools — if it's clearly worse than the rule baseline, fine-tuning is justified (D-005).</details>
<details><summary>4. What is GGUF and why do we want it?</summary>A file format for compressed (quantized) LLMs that llama.cpp runs. It lets the fine-tuned model run offline on the 16 GB laptop.</details>

### The loop around the flows: self-improvement (RSI) 🔁

🧠 **Analogy:** a student who grades their own exam will be tempted to cheat. So the exam is
locked in a drawer (frozen evals), a machine does the grading (the deterministic judge), and
the student writes down the plan before studying (pre-registration). The harness
(`~/rsi-harness`, D-041) does exactly this for code changes.

```
 measure ─► write the hypothesis down ─► change the code (test first) ─► judge ─► KEEP or REVERT
    ▲                                                                              │
    └──────────────────────────── new baseline + a lesson ◄────────────────────────┘
```

- **Two kinds of round.** An *eval* round raises the bar: it adds tests the code fails today.
  An *improve* round clears the bar. One round never does both.
- **Guards** must not get worse (tests, pass rates, repeated calls...). **Targets** must rise.
- **Budget:** 3 rounds per session, and then a human looks.
- **Why so strict?** T-039 showed it: a loop amplifies whatever its checker cannot see. The
  filter only checked pass/fail, so wasted tool calls grew from 3 to 160 of 400 runs.

---

## Part 6 — Infrastructure (where things run)

🎯 The project uses several machines and services. Here's who does what.

```mermaid
flowchart LR
    L["💻 Laptop (16 GB)<br/>write code, run tests,<br/>run agent locally"]
    GH["🐙 GitHub (public repo)<br/>code + docs only"]
    C["☁️ Colab Pro GPUs<br/>T4 / L4 / A100<br/>(main GPU runner)"]
    K["☁️ Kaggle T4x2<br/>(secondary)"]
    HF["🤗 Hugging Face Hub (private)<br/>checkpoints, datasets,<br/>LLM files"]

    L -- "git push" --> GH
    L -- "colab CLI / launch.sh" --> C
    GH -- "clone exact commit" --> C & K
    C & K -- "push runs" --> HF
    HF -- "pull runs" --> L
```

| Place | What lives/runs there | ⚠️ Trap |
|---|---|---|
| Laptop | code, `scripts/verify.sh`, local agent runs | no big GPU; training happens elsewhere |
| GitHub | code + docs (**public!**); also runs `verify.sh` on every pull request, on two clean computers (T-082) | never commit private data (Lübeck per-image labels) or big files. Red there but green here = a real bug |
| Colab | training and LLM evals on GPU, controlled from the laptop by `scripts/colab/*.sh` | a VM nobody talks to is reclaimed in ~20 min; always `ctl.sh stop` idle ones |
| Kaggle | backup GPU runner | launcher not yet proven live |
| Laptop, `~/.cache/gnm` | Google's face models (3.5 GB), used by `scripts/face/` | your own photos stay in `data/face/`; never put a face in git |
| HF Hub | `Zainul123/orthoagent-runs` (checkpoints), datasets, SFT data, GGUF models | private repos; `core/store.py` syncs |

**GPU types in one line each:** T4 = old/cheap, use fp16 · L4 = newer, use bf16 · A100 = big & fast.

---

## Part 7 — The rules of the house

🧠 Ten rules from `AGENTS.md`, squeezed:

1. **Test first.** New behaviour → failing test → code → green.
2. **`scripts/verify.sh` green before every commit.** Never weaken a test. GitHub repeats it on every pull request.
3. **Respect the layers** (Part 2).
4. **Numbers only from tools.** New number = new tool + tests + gate coverage.
5. **Never guess.** Missing info → explicit status, not a fake number.
6. **One config = one experiment.** Copy a config to change it.
7. **Training must survive disconnects.** New state goes in the checkpoint.
8. **Keep docs alive** — HANDOFF, SPEC, DECISIONS, IDEAS, and now LOGBOOK + this guide.
9. **Small commits on a branch**: `feat(T-0xx): ...`. `main` stays green.
10. **No big files in git.** Data → `data/` / HF; checkpoints → `runs/` / HF.

---

## Part 8 — Where we are now

_(Snapshot 2026-12-23. The live version is always `docs/HANDOFF.md`.)_

**Done ✅:** Phase 0 skeleton · real fracture classifier, detector, segmenter · real angle
measurement that beats the published paper · knee 3D segmentation, thickness tool, KL grader ·
knee agent · MCP server · calibration of probabilities · base-LLM comparison (T-031) · SFT v3
scored (T-038: it **failed** its pass test; v2 is still the best fine-tuned model) · the ulna
fix (A-x15: ulnae measured 10 → 18 of 30, D-036).

**Judged ⚖️:** the rejection-sampling round (T-039) **failed**: the model learned to repeat
tool calls. SFT v2 is served, and the LLM is now frozen (D-037).

**New 🆕 (session 11):** the self-improvement harness (D-041). Its first session taught the
gate to check *which bone or curve* a number belongs to inside the impression (T-074), and
pinned three new holes for the next session (T-079).

**New 🆕 (session 12):** **your own file goes in** (T-060): `orthoagent analyze FILE` reads a
PNG, JPG or DICOM, and our models see exactly the pixels they were trained on. **Receipts**
(T-062): `--overlay` draws the lines and boxes behind every number. RSI session 2 closed
T-079 and five older gate holes (231/231). Real public X-rays showed grounded but wrong
answers, and the receipts made one visible at a glance, so the input guard (T-061) matters
now (IDEAS A-x16). **ONNX** (T-067): the three served models also run as ONNX files, without
PyTorch, with the same decisions on 359 + 167 real cases. That is the step towards the browser
page. **Golden fixtures** (T-068): 124 "input → expected output" cases, written by the Python
code, that the browser's TypeScript copy must reproduce. They pin five traps a copy would fall
into, such as Python rounding 12.25 to 12.2 where JavaScript says 12.3.

**New 🆕 (session 13):** **the face** (T-080, D-046), a side test you asked for. A side photo gives
the chin angle within 1.9° (tested on 256 people with 3D scans). A front photo does not, and the
bite and the bone stay invisible. The **project review** of the same day found the checker's
biggest gap: it read numbers, not words (closed in session 15).

**New 🆕 (session 14):** **a second pair of eyes** (T-082, D-047). GitHub runs all our tests on every
pull request. The first run found a bug this laptop could not see. And the answer to "do we need a
harness?": we have three already, so no new one (`docs/reviews/2026-12-23-harness-review.md`).

**New 🆕 (session 15):** **the checker reads words** (T-083, D-049). "No fracture", "mild arthritis" or "left
hip" now need a tool that said so, like every number. All 1,172 crafted lies are caught, and none of the 749
honest test reports is refused. Also: every pull request up to #22 is merged, `main` only takes changes that pass on GitHub, and
the code is under Apache 2.0 (D-048). Still open: a report that does not *mention* the fracture passes (G-19).

**Started 🆕:** the **spine** module (Phase 4): the Cobb-angle math tool is done and tested
(T-050). The AASCE data is cleared for non-commercial research use (D-038), so T-051 is next.

**Next 🔜:** two tracks in parallel (D-037).
- Laptop, **Phase 5 "first user"**: ~~analyse your own image file (T-060)~~ ✅ → ~~draw the
  lines behind each number (T-062)~~ ✅ → ~~the models as ONNX files (T-067)~~ ✅ →
  ~~golden fixtures for the browser code (T-068)~~ ✅ → the `web/` package (T-069) → the page
  (T-070).
  Before any public page: refuse images we were not built for (T-061) and ± bands (T-064).
- GPU: the spine (T-051 → T-055).

**Blocked ⛔:** T-047 knee MRI findings — the owner must accept the Kaggle competition rules.

🗺️ **You are here:** the engine works (models, tools, gate), and since T-060 it takes your own
image file. Nothing yet refuses a file it was not built for. The direction is
**"measurements with receipts"**: measure what
clinicians draw by hand, show the lines, refuse wrong input. The LLM is frozen after T-039
(`docs/reviews/2026-12-14-product-direction.md` explains why).

How people will use it (D-039, `docs/DEPLOYMENT.md`): our website runs the models **in the
visitor's browser** (the X-ray never leaves their computer); agents use the local MCP server;
MedOS gets JSON contracts.

```
today:   your file ─► read + letterbox ─► tools ─► report + overlay with the lines   (T-060, T-062 ✅)
         the same models as ONNX files: same answers, no PyTorch needed              (T-067 ✅)
         golden fixtures: the rules the browser copy must match, case by case          (T-068 ✅)
next:    your file ─► input guard ─► tools ─► report + overlay, in your browser (T-068 → T-070)
                        └─► "unsupported input" (never guess)
```

---

## Part 9 — Glossary

🎯 Plain words first, then "where you'll see it". Grouped so you can scan one group at a time.
(When a new term shows up in a session, it is added here and noted in the LOGBOOK.)

### 🦴 Bones & imaging
| Term | Plain meaning | Where |
|---|---|---|
| X-ray / radiograph | 2D shadow picture; bone = bright | Module A |
| MRI | 3D scan with magnets; shows cartilage well | Module B |
| CT | 3D X-ray | future modules |
| DESS | the specific knee MRI "recipe" used by OAI | OAI-ZIB data |
| Fracture | a break in a bone | everywhere |
| Fragment | one piece of a broken bone | `measure_angulation` |
| Proximal / distal | nearer / farther from the body's centre | fragment names |
| Angulation | angle between the fragments' axes; 0° = straight | `geometry.py` |
| Displacement | how far fragments slid apart | planned tool |
| Radius / ulna | the two forearm bones (wrist end) | T-026, GRAZ data |
| Cartilage | smooth cushion on joint ends | knee tools |
| Osteoarthritis (OA) | "wear and tear" joint disease; cartilage thins | Module B |
| KL grade (0–4) | Kellgren–Lawrence arthritis severity score on X-ray | `kl_grade` |
| FC / TC / FB / TB | femoral cartilage / tibial cartilage / femoral bone / tibial bone | OAI-ZIB labels |
| Calibration (mm) | knowing how many mm one pixel is; without it → `UNCALIBRATED` | xray_tools |
| Scoliosis / Cobb angle | sideways curve of the spine / the standard angle measuring it, between the most tilted vertebrae | next module (S-1) |
| Landmark / keypoint | one exact point on an image (e.g. a vertebra corner) that a model learns to find | S-1 plan |
| Endplate | the flat top or bottom surface of a vertebra; Cobb angles are measured between endplates | `tools/spine.py` |
| End vertebrae | the two most tilted vertebrae at the ends of a curve | `measure_cobb` |
| Class I / II / III (jaw) | how the jaw bones sit: I = they fit, II = the lower jaw sits back, III = the lower jaw sits forward | T-080 |
| Overjet / underbite | how far the upper front teeth stand in front of the lower ones / the lower ones are in front. Teeth, not bone | T-080; never visible on a face photo |
| ANB | the angle on a side X-ray that says class I, II or III (upper jaw – nose bridge – lower jaw) | T-080, T-081 |
| Cephalogram | the standard side X-ray of the head that jaw surgeons and orthodontists measure on | T-081 |
| Soft-tissue profile | the outline of the skin from the side. It follows the bone, but not exactly | `tools/face.py` |
| Chin angle (facial convexity) | the bend nose bridge → base of the nose → chin; 0° = straight, larger = the chin sits further back | `convexity_deg` |
| E-line | the line from nose tip to chin; surgeons look at how far the lips are from it | `measure_face_profile` |
| Genioplasty / BSSO / Le Fort I | operations: move the chin bone / the lower jaw / the upper jaw | module F page |
| Sleep apnea / AHI | breathing stops during sleep / how many stops per hour. Only a sleep study can tell | `sleep_apnea_score` |
| NoSAS | a published risk score for sleep apnea: neck size, weight for height, snoring, age, sex; 8 points or more = at risk | `tools/clinical.py` |

### 📦 Datasets
| Name | What |
|---|---|
| Synthetic | fake X-rays (bars on noise) with perfect answers; for plumbing tests |
| FracAtlas | 4,083 real X-rays, 717 fractured, with boxes and masks |
| GRAZPEDWRI-DX | 20,327 children's wrist X-rays |
| Lübeck fragment axes | expert-drawn fragment axes on 231 GRAZ images (from the Keuth et al. 2026 paper) |
| OAI-ZIB / OAIZIB-CM | 507 knee MRIs with manual bone/cartilage outlines |
| Chen 2018 KL | 8,260 knee X-ray crops with arthritis grades |
| Ava-256 | 256 volunteers with photos and 3D scans of the same moment (Meta); our truth for the face test |
| Aariz | 1,000 side X-rays of jaws with 29 expert points each (open licence, CC BY) |
| Split | fixed lists of which images are train / val / test; kept in `configs/splits/` |
| Train / val / test | learn on train, tune on val, report final numbers on test (touched once) |

### 🧠 Machine learning
| Term | Plain meaning | 🧩 Analogy |
|---|---|---|
| Model / network | a big function with adjustable numbers (weights) | a mixing desk with many knobs |
| Training | adjusting weights to reduce errors on examples | practising with an answer key |
| Loss | a number saying "how wrong" | the score of mistakes |
| Forward / backward pass | compute prediction / compute how to fix each weight | try, then get feedback |
| Optimizer | the rule that turns feedback into weight changes | the coach |
| Learning rate (LR) | how big each change is | step size |
| Epoch / step / batch | one pass over data / one weight update / images per update | |
| Classification | one label per image (broken: yes/no) | |
| Detection | draw boxes around things | |
| Segmentation | label every pixel/voxel | colouring in |
| Backbone / head | pretrained feature extractor / small task-specific top layer | eyes / the decision |
| ResNet, ConvNeXt | popular image backbones | |
| U-Net | encoder-decoder network for segmentation (U-shaped) | |
| CenterNet | detector that predicts a heatmap of object centres + box sizes | |
| Pretrained / ImageNet init | start from weights learned on everyday photos | not starting from zero |
| Augmentation | randomly rotate/brighten images so the model generalises | practice with variations |
| Overfitting | memorising training images instead of learning | cramming |
| Voxel | a 3D pixel | |
| Patch | a small 3D crop (whole MRI won't fit in GPU memory) | |
| Checkpoint | full saved state to resume training exactly | a game save |
| Preemption / SIGTERM | cloud takes your GPU / the "you're about to be stopped" signal | |
| Mixed precision (fp16/bf16) | use 16-bit numbers for speed; GradScaler protects fp16 | |
| Gradient accumulation | add up several small batches before one update | |
| DDP | one process per GPU, averaging gradients | team rowing |
| Gradient checkpointing | recompute instead of store, to save memory | |
| Calibration (probability) | making "80%" actually mean right 80% of the time | |
| Temperature / Platt scaling | simple ways to calibrate probabilities | |

### 📊 Metrics
| Term | Plain meaning |
|---|---|
| AUROC | chance a random broken image scores higher than a random healthy one. 0.5 = coin flip, 1.0 = perfect |
| Sensitivity / specificity | % of broken caught / % of healthy correctly cleared |
| AP50 / mAP@0.5 | detection quality; a box counts if it overlaps the truth ≥ 50% |
| Dice | overlap of predicted vs true outline, 0–1 |
| Kappa (QWK) | agreement for ordered grades; big mistakes cost more |
| MAE | mean absolute error, e.g. average degrees off |
| Share explained (leave-one-out) | how much of the real difference between people a measurement reproduces: 0% = no better than guessing the average, 100% = perfect. Each person is predicted from the others only | T-080 |
| Slope (flattening) | a slope of 0.8 means: if two chins really differ by 10°, the photos show 8° | T-080 |
| Reference group / percentile | the people you are compared with / your place among 100 of them. A percentile says "unusual", never "ill" | T-080 |
| Sigma (of a point) | how unsure a model is of where a point lies, in pixels; a beard makes the chin's sigma large | T-080 |
| Prevalence | how common something is. The rarer it is, the more alarms are false: a test that is right 9 times out of 10 still gives mostly false alarms for something only 1 in 100 people have | T-080 |
| ECE / NLL | how badly calibrated probabilities are (lower = better) |
| DeLong test | statistical test: are two AUROCs really different? (p-value) |
| Wilcoxon test | paired test: is one method's error really lower? |
| p-value | how likely a difference this big is by luck. p < 0.05 = "probably real" |
| Fold / cross-validation | split data into 5 parts; train on 4, test on 1, rotate |
| Bland-Altman | plot to check bias between two measurement methods |
| SMAPE | symmetric mean absolute percentage error: error as a % of the size of the angles; the AASCE challenge metric |
| Pre-registration | writing the pass rule down *before* seeing the result, so you can't move the goalposts (D-031, D-033) |
| ACCEPT / REJECT (D-031) | our LLM pass rule: no scenario cell more than 10 points worse, and overall at least as good |
| Second look | rerunning the test folds with a setting chosen after seeing them once; reported *next to* the first look, never instead |
| Sign test | the simplest paired test: count how many cases got better vs worse (9 vs 1 ulnae), and ask how likely that split is by coin flips |
| Input guard | a first tool that checks the image is the kind a module was built for (modality, body region, view) and refuses otherwise | T-061, D-037 |
| Visual receipt / overlay | the lines, points or boxes a number was computed from, drawn on the image, so a person can check it by eye; kept as data first (`receipts()`), drawn second (`render_overlay`) | T-062 |
| Out-of-distribution (OOD) | input unlike the training data (a chest X-ray given to a wrist model); models still output confident numbers on it | T-061 |
| Conformal band | an error range per number taken from validation errors, so "12° ± 3°" really holds about 90% of the time | T-064 |
| Longitudinal comparison | measuring the same patient at two times and reporting the change against a threshold | T-066 |
| ONNX / ONNX Runtime Web | a portable file format for trained models, and the engine that runs it inside a web browser | T-067, T-069 |
| Runtime | the engine that executes the network: PyTorch (the checkpoint) or ONNX Runtime (the exported file). Everything before (letterbox) and after (heads.py) is the same code | T-067, D-044 |
| Raw heads | the network's direct outputs before any post-processing: logits, heatmaps, box sizes | T-067 |
| Parity test | the same inputs through two implementations, with a bound on how far they may differ (raw outputs within 1e-3, no decision flips) | T-067 |
| Weight-only quantisation (fp16w, int8w) | storing the weights in fewer bits (half or a quarter of the bytes) and turning them back into float32 when the model loads: smaller download, same arithmetic | T-067, D-044 |
| Per-channel scale | each output channel of a layer gets its own int8 step size, so small weights are not crushed by a neighbour's large ones | T-067 |
| Opset | the version of ONNX's list of operations a file uses (ours: 18, which ONNX Runtime Web supports) | T-067 |
| Manifest + sha256 | a small JSON next to the model files saying what each file is, with its fingerprint; a file whose fingerprint differs is refused | T-067 |
| WebAssembly (WASM) | fast compiled code that browsers run; ONNX Runtime Web uses it so models run without a server | T-069 |
| Golden fixtures | saved "input → expected output" files from the trusted code; a second implementation must reproduce them | T-068 |
| Tolerance (`tol`) | how far a number may differ and still count as the same (0 for a rounded field, 1e-4 px for float32 boxes) | T-068 |
| Round half to even | an exact tie goes to the even digit: round(2.5) = 2, round(12.25, 1) = 12.2. Python does this; JavaScript rounds ties up | T-068, D-045 |
| float32 vs float64 | 32- vs 64-bit numbers (about 7 vs 16 digits). numpy 2 rounds a Python number to float32 before comparing it with a float32 array | T-068 |
| Opening / closing | shrink-then-grow removes specks; grow-then-shrink fills holes. scipy treats outside the image as empty, so closing strips edge pixels | T-068 |
| Eigenvector sign | a direction and its opposite are the same line; solvers pick either, so we always point it down the image (upper endpoint first) | T-068 |
| Intended purpose | the written statement of what software is for; under EU MDR it decides whether software is a medical device | D-039 |
| Model release register | the list of each model, its training data, that data's licence, and whether the weights may be published | T-072 |
| Diagnosis regrade | re-scoring stored answers with one thing changed to see *why* something failed; explains a verdict, never changes it |

### 🤖 Agents & LLMs
| Term | Plain meaning |
|---|---|
| LLM | large language model (text in, text out) |
| Agent | an LLM in a loop that can call tools |
| Tool calling | LLM outputs "call X with Y"; program runs it, returns JSON |
| Tool registry | the list of tools + their JSON schemas (`orthoagent tools`) |
| JSON schema | a description of what arguments a tool accepts |
| call_id | label of one tool call (r1, r2...), cited as evidence |
| Backend | whoever plays the LLM (rule, scripted, real model) |
| Report contract | the fixed shape of the final report (`FractureReport`, `KneeReport`) |
| Grounding / grounding gate | proof every number came from a tool / the code that checks it |
| Hallucination | an LLM confidently inventing something false |
| Prompt / system prompt | instructions given to the LLM |
| Prompt injection | a sneaky instruction hidden in input, trying to hijack the agent |
| Oracle | fake tool returning the true answer |
| Gemma 4 E4B / MedGemma 2 | small Google LLMs (~4B); MedGemma = medical version |
| SFT | supervised fine-tuning: train on example conversations |
| LoRA / QLoRA | fine-tune small add-on matrices only / same with the base model in 4-bit |
| RFT | rejection-sampling fine-tuning: keep the student's own good attempts, retrain |
| GRPO | a reinforcement-learning method (parked for now) |
| Quantization | shrinking weights to fewer bits (e.g. 4-bit) to fit small machines |
| GGUF / llama.cpp / Ollama | quantized model file / programs that run it locally |
| MCP | Model Context Protocol: a standard socket for giving tools to any AI app |
| Teacher / student | the rule backend produces examples / the LLM learns from them |
| Format failure vs behaviour failure | the model decided right but wrote the answer in a broken shape (e.g. `"region": null`) / the model decided wrong |
| Fail closed | when something goes wrong, the system refuses instead of passing a wrong answer on (our gate does this) |
| Stop rule | a limit decided up front on when to stop trying to improve something |
| Repair turn | after the gate rejects a report, the LLM gets one more try with the exact error codes; scored separately from first tries |
| Circular evaluation | grading a system with labels made by the same rules it uses: it always scores 100% |
| Goodhart's law | once a measure becomes a target, people optimise the measure, not the goal |
| Claim check | a test that every number or fact in a text matches a tool output (our gate is one) |
| Grammar-constrained decoding (GBNF) | the model may only pick tokens that keep the output valid against a schema |
| Negation detection | noticing "no" or "denies" before a symptom, so "denies X" is not read as X (NegEx is the classic method) |
| Red-team (must-reject / must-accept) | attack your own checker: crafted lies it must reject, and honest texts it must still accept |
| False reject | the gate refuses an honest report; as bad as letting a lie through, just in the other direction |
| Clause | a part of a sentence that says one thing; the gate cuts at commas and at words like "and" or "but" and judges each part (`agent/words.py`) |
| Closed world / open world | closed: only what is on the list is allowed (the `region` field); open: only what is on the list is checked, the rest passes (free sentences) |
| Held-out set | examples put away before building something and used once at the end; after you have looked, they are practice, no longer an exam |
| False reassurance | "everything is fine" when it is not: the most dangerous wrong answer for a patient |
| Omission | a report is not wrong but leaves out something important; the gate cannot see that yet (G-19) |
| Entity attribution | which thing a number belongs to: "ulna 14.2°" claims the ulna has 14.2° (`ENTITY_MISMATCH`, T-074) |
| Duplicate call | calling the same tool with the same arguments again after it already worked: a wasted turn (T-039) |
| Harness | everything around the thing that does the work: it calls it, checks it and decides what happens next. We have three: around the LLM (loop + gate), around our tests, around our own changes (`rsi-harness`) |
| Ceiling (of an improvement) | the most it could ever gain, known before building it: if only 4 of 140 runs fail, no fix can win more than 4 |

### 🛠️ Engineering & infra
| Term | Plain meaning |
|---|---|
| `uv` | fast Python package/environment manager (`uv sync`, `uv run`) |
| ruff | code linter + formatter |
| pytest | test runner |
| `verify.sh` | the "is everything OK?" script |
| CI (continuous integration) | a server that runs all tests by itself for every pull request; ours is a GitHub Action |
| Clean machine | a computer with nothing of ours on it: it shows what the instructions forgot to say |
| Skipped test | a test that did not run, e.g. because a package is missing; it looks harmless, but it checked nothing |
| Branch protection | a GitHub switch: nobody can merge into `main` while a check is red |
| Rounding noise | computers keep about 16 digits (7 in small files), and different processors round the last one differently; a yes/no decision must never hang on it |
| Smoke test | a tiny end-to-end run to see nothing is on fire |
| Atomic write | write to a temp file then rename, so a crash never leaves half a file |
| Config hash / run id | fingerprint of a YAML config → the run's name |
| Branch / PR | a separate line of work / a request to merge it into `main` |
| Colab / Kaggle | free/cheap cloud notebooks with GPUs |
| HF Hub | Hugging Face's storage for models and datasets |
| VM | virtual machine (the cloud computer you borrow) |
| T4 / L4 / A100 | GPU models, from cheapest to strongest |
| Mermaid | diagrams written as text; GitHub draws them as pictures |
| Licence (data) | the rules for what you may do with a dataset; "unknown" means: don't use it until someone checks |
| Mirror | a copy of a dataset uploaded somewhere else (e.g. Kaggle); it does not change the original licence |
| IaC / Terraform | infrastructure as code: cloud servers described in files, created and destroyed by one command (the enterprise-agent-lab uses it on AWS) |
| Secret scan / pre-commit hook | a script git runs before each commit that blocks tokens and keys from entering a public repo |
| Service node | a server a lab runs on its own hardware, inside its own network |
| Letterbox | shrink an image to fit a model's input and pad the rest, so nothing is stretched; the same numbers map points back to the original |
| MONOCHROME1 | a DICOM image stored inverted (bone dark); we flip it so bone is bright, as in training |
| Windowing (VOI LUT) | which grey range of a 12/16-bit X-ray is shown as black to white; a bad window hides the bone |
| PixelSpacing vs ImagerPixelSpacing | mm per pixel at the patient vs at the detector; the detector value overstates bone size by roughly 5–15% |
| DICOM | the hospital file format for medical images: pixels plus tags (who, how, pixel size); we read only pixels and technical tags (`data/image_file.py`) |
| Transfer syntax | how a DICOM's pixels are packed (raw, or compressed like JPEG 2000); a compressed one needs a decoder, else `UNSUPPORTED_DICOM_COMPRESSION` |
| p1–p99 window | when a file has no window: map the 1st percentile to black and the 99th to white, so a few very bright pixels (a lead marker) cannot wash out the bone |
| Radiographic magnification | X-rays fan out from a point, so anatomy far from the detector looks 5–15% bigger on the image; why detector mm are only "approximate" |
| Content hash (case id) | a fingerprint of a file's bytes (sha256); `file-20942aa57e02` names the case without the file name, which may hold a patient's name |
| Stacked PRs | pull requests built on each other (#12 → #13 → #15 → #16); merge them in order, each into the one below it |
| Parity test | a test that two implementations (Python vs TypeScript, PyTorch vs ONNX) give the same answer |
| RSI (recursive self-improvement) | a loop where the system improves itself: measure, change, judge, keep or revert, repeat |
| Pre-registration | writing the hypothesis and the success metric down (in a commit) BEFORE doing the work |
| Deterministic judge | code, not a person or an LLM, that decides KEEP / REVERT from the numbers, the same way every time |
| Guard metric / target metric | guard = must not get worse; target = what the round tries to improve |
| Goodhart's law | "when a measure becomes a target, it stops being a good measure": the reason for guards and frozen evals |
| Frozen / append-only file | frozen = may not change during a round; append-only = may only grow (the bar only rises) |
| Known gaps | tests the code is known to fail, listed by name; the list may only shrink (`KNOWN_GAPS`) |
| Hash-chained ledger | a log where each entry contains the fingerprint of the previous one, so a silent edit breaks the chain |
| Session budget | the most rounds a self-improvement session may run before a human looks (3 here) |

---

## Part 10 — Learning plan

🧠 Science-backed tricks used in this guide (and how you should use them):

1. **Retrieval practice** — answering the ✅ questions *from memory* beats rereading. Try first, then peek.
2. **Spacing** — revisit after 1 day, 3 days, 1 week. Short visits beat one long one.
3. **Chunking** — one Part per sitting. Small wins keep focus.
4. **Dual coding** — every idea has words *and* a picture. Redraw the 4-box diagram from memory.
5. **Concrete examples** — run the commands in Part 3. Your hands remember what your eyes forget.
6. **Explain it back** — after a session, try to explain the logbook entry in 3 sentences.

**Suggested path (≈15 min/day):**

| Day | Do | Done? |
|---|---|---|
| 1 | Part 0 + Part 1. Redraw the 4 boxes on paper. | ☐ |
| 2 | ✅ questions from Parts 0–1, then Part 2 | ☐ |
| 3 | Part 3: run the agent command yourself | ☐ |
| 4 | Part 4: open 3 folders and find one file from the map | ☐ |
| 5 | Part 5, Flows 1–2 only | ☐ |
| 6 | Part 5, Flows 3–4 | ☐ |
| 7 | Part 6 + Part 7. Then all ✅ questions, no peeking | ☐ |
| 10 | Read the last 3 LOGBOOK entries; answer their recall questions | ☐ |
| 14 | Explain the whole project to someone (or a rubber duck) in 2 minutes | ☐ |

**If you are lost right now:** go back to Part 0. Then read the newest LOGBOOK entry. That's enough.
