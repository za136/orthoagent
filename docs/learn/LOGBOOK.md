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
