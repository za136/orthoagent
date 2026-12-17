# Cross-project review, 2026-12-14: enterprise-agent-lab × orthoagent × MedOS × the website

_Written by Claude (Opus 5.5) from the orthoagent session, at the owner's request: "look at
enterprise-agent-lab, think like a senior product developer, engineer and researcher, compare it
with orthoagent, and say how to consolidate it and involve the website and MedOS."_

_The same file is in both repos (identical text):_
- _`enterprise-agent-lab/docs/reviews/2026-12-14-cross-project-review.md`_
- _`orthoagent/docs/reviews/2026-12-14-enterprise-lab-review.md`_

_It is a dated snapshot, not a plan of record. Decisions taken from it go into each repo's own
decision log (lab: `docs/INFRA_DECISIONS.md` ADRs; orthoagent: `docs/DECISIONS.md` D-entries)._

**How I checked:** I read every doc, all of `src/ortho_agent/`, the Terraform, the eval
scripts, the 15 golden cases, `evals/sprint{1,2}_*.json` and the SFT builder. I ran
`uv run pytest` (17/17 pass), probed the red-flag detector with negated sentences, and
re-scored the Sprint 2 outputs for numbers and claims that no tool returned. On the orthoagent
side I read HANDOFF, DEPLOYMENT (D-039), the product review (D-037) and the MedOS contract list.
Every claim below names its file, so you can check it.

---

## TL;DR (read this if nothing else)

1. **Same idea, different layers.** Both repos build "the LLM explains, code computes" bone
   agents.
   - **orthoagent** turns **pixels into measurements**: its own perception models, geometry
     tools and a grounding gate.
   - **The lab** turns **clinical findings and labs into scores and triage** (Ottawa, Mirels,
     bone-turnover panel), and serves the LLMs on **AWS CPU** with real IaC discipline.

   They are complementary, not duplicates. The duplication is in the LLM / fine-tuning layer
   and in two parallel "ortho agent" brands.
2. **The lab's headline numbers do not measure what they claim.** "15/15 urgency accuracy" and
   "100% schema validity" passed outputs that invent diagnoses and contradict the tool. For
   example, an **ankle case cites a Mirels score ≥ 9** although no Mirels tool ran. The cause:
   - the prompt hands the LLM the answer;
   - the urgency rule was graded on the same 15 cases it was written for;
   - keyword recall rewards the words the prompt asks for.

   Details in §3.
3. **There is a verified safety bug.** The red-flag detector ignores negation. *"Patient denies
   saddle anesthesia or urinary retention"* is flagged as **cauda equina**. *"No open fracture …
   compartments soft"* is flagged as **compartment syndrome and an open fracture**. See §3.4.
4. **Recommendation: keep two repos, give each one job, and share one core.**
   - **orthoagent = the product core.** Port the lab's 3 calculators into it as torch-free tools
     behind the same registry and grounding gate.
   - **The lab = the ops and serving lab.** It deploys orthoagent's artifacts under enterprise
     constraints, and it becomes the reference for a self-hosted MedOS service node.
   - **MedOS = the system of record.** Labs (CTX/P1NP from the ELISA workcell) and image
     measurements flow in as contracts.
   - **The website = in-browser only**, with an "Is an X-ray indicated?" Ottawa step in front of
     the X-ray drop zone.
5. **Before the lab's Sprint 3 Phase B (QLoRA), fix the eval first.** A fine-tune that raises
   keyword recall on 8 cases against a leaky prompt will look like a win and mean nothing.
   Pre-register a noise-aware acceptance (orthoagent D-031 style). Otherwise park Sprint 3.

```
                 ONE PATIENT PATHWAY, FOUR REPOS, EACH NUMBER WITH A RECEIPT

 exam findings ──► Ottawa rule ──► "X-ray indicated?" ──► X-ray ──► orthoagent ──► angle + lines
  (structured)     (lab → core)        (rule line)                  (in browser)    (image receipt)
                                                                                         │
 ELISA plate ──► MedOS assay_result ──► bone-turnover tool ──► "high resorption"         │
 (CTX, P1NP)      (QC verdict)            (lab → core)           (rule receipt)          │
                                                                    └───────┬────────────┘
                                                                            ▼
                                              grounding gate ─► msk plan ─► MedOS ledger
                                              (every number has a source; LLM only explains)
```

---

## 1. What each project is (one screen)

| | **enterprise-agent-lab** | **orthoagent** |
|---|---|---|
| One-line purpose | Learn enterprise AWS AI platform engineering on a bone/biochem agent | Bone agents that measure from images, with receipts |
| Input | A hand-written case JSON: vignette + **tool name + tool args already filled in** | An image (today a dataset case id; T-060 adds own files) |
| "Perception" | none (exam findings and labs are given) | own-trained classifier, detector, segmenter, axis U-Net, knee 3D U-Net, spine (started) |
| Deterministic layer | `tools.py`: Mirels, Ottawa, bone-turnover panel; `router.py`: red flags → urgency | `tools/`: angulation, cartilage thickness, KL, Cobb; never-guess statuses |
| LLM role | writes 6 free-text JSON fields; urgency is overwritten by rules | picks tools, writes a report; **the gate rejects any number not copied from a tool** |
| Output check | Pydantic schema + GBNF grammar (format only) | Pydantic + grounding gate (provenance per field, `from` keys) |
| Serving | llama.cpp server on AWS `m5.large` CPU, Terraform, 4-hour sandbox | local llama.cpp; website = ONNX in the browser (D-039); local MCP |
| Models | Qwen2.5-1.5B, MedGemma 4B (GGUF); Sprint 3 QLoRA on 34 rows | Gemma 4 E4B student (SFT v2; frozen after T-039, D-037) |
| Evals | 15 golden cases: schema, urgency, keyword recall | per-module ground truth, pre-registered noise-aware acceptance (D-031) |
| Tests / CI | 17 pytest, no lint, no CI | ~250 tests, ruff, layer test, DDP test, `verify.sh` |
| Ops strength | **IaC, teardown audit, secret hook, IMDSv2, no SSH, /32** | resumable training on free GPUs, HF Hub mirror |
| Public? | yes (`za136/enterprise-agent-lab`) | yes (`za136/orthoagent`) |

---

## 2. What the lab does well (keep these, and copy some into orthoagent)

1. **Cloud hygiene is genuinely good.**
   - Terraform `validation` blocks encode the sandbox rules (instance allowlist, `/32` only,
     EBS ≤ 100 GB, region), so a wrong plan fails before it costs anything.
   - IMDSv2 is required, there is no SSH and no `.pem`, and the role is SSM-only.
   - `audit-aws-clean.sh` proves the teardown left nothing behind.
   - The secret scanner runs as a pre-commit hook. **orthoagent has no such hook and is also
     public: copy it.**
2. **Bounded grammar decoding.** `maxItems` in the JSON schema (`schemas.py`) makes llama.cpp's
   GBNF grammar unable to loop. That is a real lesson, learned from a real failure. It also
   suggests a cheap fix in orthoagent (§6.2).
3. **The three-plane MLOps story** (train on Colab, registry on HF Hub, serve from a URL
   variable) is clean. Promoting a model with zero Terraform edits is the right pattern.
4. **Measured CPU serving numbers**: cold boot 144 s; 7.7 tok/s (1.5B) vs 3.5 tok/s (4B) on 2
   vCPUs. Little's-law sizing of the replica pool. These are honest, reusable numbers.
5. **Rules beat the LLM on triage, and the lab found it by measuring** (Sprint 1: the 1.5B
   model called 3/3 cases "emergent"). Moving urgency into code was the right call.
6. **Redacted audit records** (`audit.py`): the prompt is hashed, and route, model and
   timings are recorded. Good instinct, but see §3.6 for what "redacted" does not cover.
7. **ADRs with rejected alternatives** and a first-principles lessons doc. Good for learning.

---

## 3. Critique: technical and method (most important first)

### 3.1 It is a pipeline, not an agent, and the hard part is skipped
`agent.py::run_case_assessment` reads `case["tool_name"]` and `case["tool_args"]` from the case
JSON. A human already decided which rule applies and filled in every field
(`posterior_lateral_malleolus_tenderness: true`, `size_ratio: "over_two_thirds"`, …).
- In real use the input is a note or a conversation. **Choosing the rule and extracting its
  inputs (with "unknown" allowed) is the hard part, and the part where small LLMs hallucinate.**
  The lab evaluates none of it.
- The `topics` that drive routing and grounding are hand labels too. No user will supply
  `"topics": ["rank_rankl_opg"]`.

**Fix.** Make extraction an explicit, evaluated step:
- vignette → structured exam form, where every field is `true | false | unknown`;
- a human confirms the form;
- the tool runs on the confirmed form, and `unknown` gives a status, not a guess (orthoagent
  rule 5);
- score extraction per field, including negation and paraphrase.

That is also where model size really matters, which gives a real reason to compare 1.5B vs 4B.

### 3.2 The headline metrics are circular
| Metric | Why it does not measure the LLM |
|---|---|
| "Urgency accuracy 15/15" | `derive_deterministic_urgency` computes it, and the expected labels were written with the same rules on the same 15 cases. No held-out set. It tests the rule against its own spec. |
| "Raw LLM urgency 15/15" | The user prompt says `Recommended urgency_tier='X'` (`agent.py`, user prompt). In all 15 Sprint 2 cases the raw LLM urgency equals the rule's, and the calibration never fired. The model copied the answer. |
| "Keyword recall 0.50 → 0.95" | The prompt lists the words to use ("fasciotomy, prophylactic fixation, MRI/radiograph …"). Recall over 2–3 words per case, on 7–8 cases, measures prompt-following and vocabulary, not correctness. |
| "Schema validity 100%" | Guaranteed by the grammar by construction. It says nothing about content. |

**Concrete failures that passed all four metrics** (`evals/sprint2_results.json`):
- **CASE-ORTHO-004** (an Ottawa tool run, compartment syndrome):
  - *bone_biology_mechanism* says "Mirels' classification score >=9 indicates high risk …
    prophylactic internal fixation prior to irradiation". No Mirels tool ran, and there is no
    tumour.
  - The workup plan lists `foot_xray_indicated`, which the tool returned as **false**.
- **CASE-ORTHO-006** (ankle trauma, Ottawa): the impression is "Pathologic fracture risk", and
  Mirels ≥ 9 is quoted again.
- **CASE-ORTHO-008** (Ottawa negative, `triggered_criteria: []`): *red_flags_detected* lists two
  malleolar tenderness findings that the tool says were **not** triggered. The impression is
  the tool's note copied verbatim.
- **Sprint 1, CASE-ORTHO-001:** the impression is "Acute compartment syndrome and **potential
  open fracture**". Nothing in the vignette suggests an open fracture.

So the 1.5B outputs are often incoherent, and the dashboard says 100%. **This is the single
most important finding.** A portfolio reviewer who opens the JSON will see it in five minutes.

**Fix (cheap, laptop):**
1. Take the recommended tier out of the prompt in one eval arm. Report the LLM's own urgency
   separately from the rule's.
2. Add a **claim check** that rejects any number in prose that no tool returned. Port
   orthoagent's gate (`orthoagent.agent.grounding`; torch-free by layer rule).
3. Make boolean claims structured and copied from the tool: `xray_indicated` comes from
   `ankle_xray_indicated`, so it cannot be contradicted.
4. Grade **contradictions** (prose urgency words vs the final tier; workup items vs tool
   booleans) and **off-topic tool mentions** (Mirels named when no Mirels tool ran).
5. Write 15+ **new** cases by a different hand (or a different model, reviewed), *after*
   freezing the rules, as a held-out set.

### 3.3 Sprint 3 (QLoRA) is aimed at the leaky metric
- 34 train / 9 val rows, generated by `training/build_sft_dataset.py`. The target text is
  written to contain the keywords the eval counts. That is Goodhart's law: once a measure
  becomes the target, it stops being a good measure.
- With 8 trauma cases and recall in steps of ⅓, the standard error is around 0.15. A "+0.35"
  could be noise.
- The leakage guard is lexical (word Jaccard < 0.45). It catches copies, not the same clinical
  pattern reworded. That pattern overlap is fine for teaching a skill, but then do not call the
  eval "out of sample" in the strong sense.

**Recommendation.** Do not run Phase B until §3.2 items 1–4 exist. Then pre-register:

> fine-tuned 1.5B vs base 1.5B on the held-out set: claim-check pass rate up by ≥ X with no
> contradiction regression, latency within 10%.

Write X down *before* the run (orthoagent D-031 is the template). If the lab's time is better
spent elsewhere, park Sprint 3. orthoagent already learned that more SFT rounds plateau
(D-034, D-037).

### 3.4 The red-flag detector ignores negation (safety bug, verified)
`router.py::detect_emergent_red_flags` does substring matching. Run on 2026-12-14:

| Input sentence | Flags returned |
|---|---|
| "Patient denies saddle anesthesia or urinary retention." | `cauda_equina_syndrome_signs` |
| "No open fracture. Skin intact. Calf is not tense; … compartments soft." | `acute_compartment_syndrome_signs`, `open_fracture_or_vascular_compromise` |
| "Mild ankle sprain; she is tense and anxious; …" | `acute_compartment_syndrome_signs` |

There are also likely false negatives ("numb between the legs", "can't pass urine", "bone
visible in the wound"), and those are the dangerous direction. The bare word `"compartment"`
counts as "tense compartment" evidence.

**Fix.**
- Red flags become **structured checklist inputs** (booleans, like the Ottawa fields), confirmed
  by a human.
- Text matching only *suggests* ticks. If you keep it, add a negation scope (the classic
  approach is NegEx, Chapman et al. 2001).
- Add regression tests for negation and paraphrase first (test-first).

Over-triage looks "safe", but a gate that fires on negated text trains people to ignore it.

### 3.5 Clinical-rule hygiene
- The thresholds (CTX > 600 pg/mL, P1NP > 75 ng/mL, PTH > 65 pg/mL, 25-OH-D < 20 ng/mL) carry
  no source in the tool output. They vary with assay, sex, age and menopause. Each
  threshold should name its source and population, the way MedOS `evidence_card`s do. That
  makes the rule line a citable receipt.
- `derive_deterministic_urgency` adds local policy on top of the published rules (for example,
  "Ottawa-positive and unable to bear weight → urgent"). Label it as local policy, not as part
  of Ottawa.
- Mirels' `size_ratio` is a radiographic measurement, the fraction of the cortex the lesion
  involves. Today a human types it. Later an image tool could supply it with an overlay
  (§5, Phase 3). This is the natural seam with orthoagent.

### 3.6 "Redacted" audit is weaker than it sounds
- `prompt_sha256` hides the prompt text. But `tool_output` and `assessment` are stored in clear,
  and they *are* clinical content. With real data this is **pseudonymised health data**
  (GDPR Art. 9), not anonymous.
- A hash of a low-entropy structured prompt can be brute-forced.

Keep "synthetic only" as a hard rule, and rename the claim to "prompt-hashed audit".

### 3.7 Serving security and cost
- The llama-server API key travels over **plain HTTP** on port 8080 from a public IP. The /32
  rule limits who can connect, but the key and the case text are unencrypted in transit. SSM
  port forwarding (already Sprint 4) should come before any more model work. It also removes
  the public IP.
- 33–129 s per case on CPU is fine for learning, but it is not a product path. orthoagent's
  public path is in-browser with no LLM (D-039). Say plainly that AWS serving is a training
  ground.

### 3.8 Repo and docs hygiene
- **Package name clash:** the lab's `ortho_agent` vs `orthoagent`. If both are ever installed
  in one env (they will be, see §5), imports become confusing. Rename to `orthobio_lab`.
- **Tone:** the docs say "mathematically impossible", "enterprise-grade" and "100%", with bold
  and exclamation marks. Agents read these docs and repeat the claims. Prefer plain statements
  with the limitation next to the number (orthoagent's docs show the pattern).
- No lint, no `verify.sh`, no CI. Copy orthoagent's `scripts/verify.sh` shape (ruff check +
  format check + pytest).
- `.runtime/account_id` exists on disk (gitignored, correct). Keep `check-secrets.sh --all` in
  the pre-push path too, not only pre-commit.

---

## 4. Business and product view

**Who each project is for, honestly:**
- **orthoagent:** professionals and learners who want measurements they can check (D-037
  niche: angles drawn by hand today). Non-commercial, public, local-first.
- **The lab:** mainly a **career and portfolio asset**. It shows AWS/IaC/MLOps skill, and that
  is a legitimate goal. But portfolio value depends on the claims holding up when someone
  opens the JSON. Today §3.2 is a liability, and after the fixes it becomes a strength ("I
  found my own metric was circular and fixed it" is a strong interview story).
- **MedOS:** a contracts-and-ledger OS for DACH labs. It needs analysis providers that emit
  checkable contracts.
- **The website:** the public face. Static, no uploads, no third-party requests.

**One story across all four:** *"Every number has a receipt."*
- orthoagent: the receipt is **a line on the image**.
- The lab's calculators: the receipt is **a rule line with its source**.
- MedOS assays: the receipt is **an assay with its QC verdict and a ledger entry**.

One brand, one gate, one contract style. That is more distinctive than two "ortho agent"
repos with different names (OrthoBio vs orthoagent).

**Regulatory reality (DACH):**
- Clinical calculators applied to an individual patient are software that informs a diagnosis
  or treatment decision, so under EU MDR (Rule 11) they can be medical devices, paid or free.
  The website's calculators must stay framed as **education for professionals and learners**,
  like orthoagent's page (D-039 §6). No patient-facing "should I go to A&E?" wording. Get a
  legal check before any clinical promotion.
- No uploads, so no GDPR Art. 9 processing. Calculators that run in the browser keep this true.

**Cost:** the Pluralsight sandbox is free but wipes every 4 hours. Good for drills, useless for
hosting. Production stays static on Vercel. The only server-shaped future is a lab's own node
(MedOS), on their hardware.

---

## 5. Consolidation plan

### Options considered
| Option | Pros | Cons | Verdict |
|---|---|---|---|
| A. Merge the lab into orthoagent | one repo | AWS sandbox infra contradicts D-039; mixed rules and doc styles; package clash | no |
| B. Keep both, no link | zero work | two LLM lines, two brands, two copies of "rules + gate" | no |
| **C. One core, two jobs** | single source of truth for tools and gate; the lab keeps its ops identity | needs a dependency and a small port | **yes** |
| D. Archive the lab | less to maintain | loses the ops learning track and the self-hosted-node reference | not now |

### C in detail: who owns what
```
orthoagent (product core, public)          enterprise-agent-lab (ops lab, public)
├─ tools/geometry, spine, …  (images)      ├─ infra/terraform  (CPU serving, SSM, audit store)
├─ tools/clinical.py  ◄── ported from lab  ├─ evals/  (serving latency, cold boot, DR drill)
│    ottawa, mirels, bone_turnover,         ├─ depends on: orthoagent (torch-free core)
│    red_flags (structured, never-guess)    └─ deploys: orthoagent GGUF / ONNX / MCP
├─ agent/grounding.py  (one gate for both)
├─ analyze --format medos  (contracts)     MedOS (system of record, private)
└─ web/  (browser: ONNX + TS tools)        ├─ assay_result (CTX/P1NP, ELISA, QC)
                                            ├─ bone_measurement (from orthoagent, T-071)
zainlabs-site: imports @orthoagent/web      ├─ msk_consult / msk_plan (new vertical)
                                            └─ deploy/: the lab's Terraform as a service-node ref
```

### Phases (each item: repo, task, acceptance)

**Phase 0: make the lab's claims true (laptop, about a day)**
| # | Repo | Task | Done when |
|---|---|---|---|
| L-1 | lab | Regression tests for negation and paraphrase in red flags, then the fix (structured checklist inputs; NegEx-style scope if text matching stays) | the 3 sentences in §3.4 give no flags; ≥ 10 paraphrase positives still flag |
| L-2 | lab | Claim check on prose: numbers ∈ tool outputs; booleans copied from the tool; off-topic tool mentions flagged | re-scoring `sprint2_results.json` flags CASE-ORTHO-004/006/008 |
| L-3 | lab | Eval arm without `Recommended urgency_tier` in the prompt; report rule agreement and LLM urgency separately | both numbers in the results JSON, with plain labels |
| L-4 | lab | Held-out set of ≥ 15 new cases, written after freezing the rules | committed; rule agreement reported on it separately |
| L-5 | lab | Pre-register Sprint 3 acceptance (or park Sprint 3) | an ADR with the numbers, dated before any Phase B run |
| L-6 | lab | `verify.sh` (ruff + format + pytest); rename the package to `orthobio_lab` | green |
| O-1 | orthoagent | Copy the lab's `check-secrets.sh` + pre-commit hook (adapted: HF tokens, Lübeck/AASCE paths) | the hook blocks a planted fake token |

**Phase 1: one core (laptop, a few days)**
| # | Repo | Task | Done when |
|---|---|---|---|
| C-1 | orthoagent | `tools/clinical.py`: Ottawa, Mirels, bone turnover, and red flags as structured booleans. Each input allows `unknown` and gives a status, never a guess. Each threshold carries its source. Registered tools with JSON schemas, so the LLM *chooses* them. | tests ported from the lab pass; layer test green; `orthoagent tools` lists them |
| C-2 | orthoagent | Grounding coverage for clinical tools (`from` keys for score, tier, xray_indicated) | a report contradicting `ankle_xray_indicated` is rejected |
| C-3 | lab | Depend on orthoagent's torch-free core and delete the local copies of the tools; the lab keeps routing, serving, audit, infra | lab tests green against the imported tools |
| C-4 | orthoagent | IDEAS → task: grammar-constrained final report (see §6.2) | experiment result written in `docs/experiments/` |

**Phase 2: the pathway on the website (rides on orthoagent T-068/T-069)**
- Add the clinical tools to the **golden fixtures** (T-068). The TS port is trivial (pure
  booleans and thresholds), and Python stays the truth.
- The page flow: **"Is an X-ray indicated?"** (Ottawa checklist, education framing) → drop the
  X-ray → in-browser detection and measurement → receipts. A Mirels calculator page for
  learners, with its sources shown.
- No LLM, no AWS, no uploads (D-039 unchanged).

**Phase 3: MedOS (contracts first; MedOS's own D-entries)**
1. `bone_measurement` + `imaging_study` DX/CR + `radiograph` viz scene: already planned
   (orthoagent T-071).
2. **Bone-turnover from real assay contracts.** CTX and P1NP are typically measured by
   immunoassay, and MedOS's workcell already produces ELISA `assay_result`s in pg/mL with a QC
   verdict.
   - The bone-turnover tool reads an `assay_result`.
   - A sample that is not QUANTIFIED gives a status, not a number.

   End-to-end demo, all synthetic: simulated plate → assay → interpretation → plan → ledger.
3. **An `msk_consult` / `msk_plan` vertical**, following MedOS's existing consult pattern:
   - pseudonymous intake: exam checklist booleans, labs as integers with the unit in the
     analyte id;
   - deterministic gate: the lab's urgency rules, negation-safe;
   - knowledge cards → `evidence_card`s (sourced, reviewed before a plan may cite them);
   - plan → ledger.
4. **Self-hosted node:** the lab's Terraform becomes the reference for a MedOS service node
   (private subnet, SSM, no public port), serving orthoagent's MCP for a lab that wants a server.
   That is exactly D-039's "revisit if a lab wants a self-hosted server" case.
5. Later, Mirels' `size_ratio` from an image tool (lesion width / cortical width, with overlay)
   instead of typed in. It needs a lesion model, so not before a clinician asks (D-037
   "revisit").

**Phase 4: the lab as an ongoing ops track (whenever there is a sandbox)**
- Serve orthoagent's frozen GGUF student (SFT v2 or rft1) and its ONNX models on CPU. Measure
  latency and cost per analysis, and run the cold-DR drill.
- Every measurement goes into the lab's ADR log and feeds orthoagent's "revisit if browser
  inference > 10 s" check (D-039).

---

## 6. Cross-pollination (specific, small)

### 6.1 orthoagent → lab
- The grounding gate (provenance per field) instead of format-only checks.
- Never-guess statuses (`UNKNOWN`, `UNSUPPORTED_INPUT`) instead of a filled-in default.
- Pre-registered, noise-aware acceptance (D-031).
- `verify.sh`, the layer test, plain docs, the LOGBOOK format.

### 6.2 lab → orthoagent
- **Grammar-constrained final report.** orthoagent's SFT v3 was rejected mostly because of
  `"region": null` (T-038: 14/18 combined failures). In `agent/report.py`, `region` is a
  required `str`. If the final-report turn is decoded with a JSON-schema grammar (llama.cpp
  `response_format`, with `maxItems` bounds as in the lab), a null region becomes impossible at
  sampling time.
  - This is a decoding change, not a training round, so it does not break D-037's freeze.
  - Check first whether llama.cpp applies a schema to the final turn when `tools` are also sent.
  - Measure it as an experiment under D-031.
- **Pre-commit secret scanning** (both repos are public).
- **Audit record per analysis** for `analyze --format medos`: input sha256, weights sha256,
  tool versions, gate verdict, and no pixels or free text. It maps onto a MedOS ledger event.
- **Terraform validation blocks** as the model for config validation: orthoagent's pydantic
  configs already do this. Keep it that way.

---

## 7. Research angle (worth doing, small)

**Question:** with rules and a gate fixed, where does model size still matter?

The lab's data already hints at the answer: the rules did all the triage, and the LLM added
mostly text, some of it wrong. A clean experiment on synthetic vignettes:

1. **Extraction:** vignette → checklist fields, with negation and paraphrase. Per-field F1,
   1.5B vs 4B vs orthoagent's student.
2. **Faithfulness:** with tool outputs fixed, count claim-check failures (numbers,
   contradictions, off-topic tools) per model.
3. **Cost:** latency on `m5.large` CPU (the lab measures this well).

This turns the lab's serving numbers into a "quality per CPU-second" curve, and it tells
orthoagent whether a small student is enough for longitudinal comparison (T-066, the LLM's next
real job). It is synthetic only, so there are no data-licence issues.

---

## 8. What would change this plan
- **A clinician asks for a specific calculator or measurement:** that request outranks
  everything here (orthoagent D-037).
- **The lab's purpose is purely AWS certification practice:** then skip Phase 1 C-3 and keep
  the lab self-contained, but still do Phase 0. Wrong numbers in a public repo cost more than
  they teach.
- **MedOS decides not to host clinical verticals:** drop Phase 3.3 and keep 3.1–3.2 (contracts
  and assays).
- **Legal advice says the calculators cannot be public, even as education:** keep them in
  MedOS and MCP only.

## 9. Open questions for the owner
1. Is the lab's main goal **portfolio / AWS practice** or **part of the product**? (It changes
   Phase 1.)
2. OK to make orthoagent the single home of the clinical calculators, with the lab depending on
   it?
3. Run or park the lab's Sprint 3 Phase B? (My advice: Phase 0 first, then decide.)
4. MedOS: is an `msk_consult` vertical wanted, or only the analysis contracts?

## Glossary (new words in this review)
| Term | Plain meaning |
|---|---|
| Circular evaluation | grading a system with labels made by the same rules it uses: it always scores 100% |
| Goodhart's law | once a measure becomes a target, people optimise the measure, not the goal |
| Negation detection | noticing "no", "denies" or "without" before a symptom, so "denies X" is not read as X (NegEx is the classic method) |
| Claim check | a test that every number or fact in the text matches a tool output |
| Grammar-constrained decoding (GBNF) | the model may only sample tokens that keep the output valid against a schema |
| Pseudonymised vs anonymous | pseudonymised data can still be linked to a person, so GDPR still applies; anonymous data cannot |
| Pre-registration | writing the pass/fail rule down before seeing the result |
| Service node | a server a lab runs on its own hardware, inside its own network |
