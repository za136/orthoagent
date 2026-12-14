# Product and architecture review, 2026-12-14: from a strong engine to a first user

_Session 10, second review of the day. The owner asked me to "think like a senior product builder
and architect" and decide the direction, without assuming it must be the spine. Use is
non-commercial, so free research resources are fine. The morning review
(`2026-12-14-direction.md`) asked "which model next?". This one asks a different question:
**"what is this for, and who can use it today?"**_

## TL;DR
- **The engine is strong, but nobody can use it.** Every entry point takes a dataset case id
  (`fracatlas-...`, `graz-...`). You cannot give it your own X-ray. Its numbers are checkable in
  JSON, but nobody can *see* them. And nothing stops it from measuring a chest X-ray as if it were
  a wrist.
- **Direction: "measurements with receipts" for bone X-rays.** It measures the angles that
  clinicians now measure by hand, shows the line each number came from, and refuses input it
  was not built for.
- **Next, in two parallel tracks:**
  1. **Laptop, Phase 5 "first user":** analyse your own image file, an input guard, visual
     receipts (overlays), a local app.
  2. **GPU: the spine (Cobb angle).** It is the best *measurement* product among the bones,
     and it is built straight into the new path.
- **Stop:** LLM fine-tuning after T-039, unless it opens a new capability. Also parked: bigger
  encoders, the face (CBCT), the physics track, and growing the knee MRI work.

## 1. What a senior reviewer sees

| Area | Verdict | Evidence |
|---|---|---|
| Perception | **strong** | fracture classifier AUROC ~0.89; fragment angles beat the published paper (T-026); cartilage Dice 0.86; KL QWK 0.81 |
| Engineering platform | **strong** | resumable training, cloud seam, typed tools, grounding gate, 242 tests, MCP server |
| Honesty / method | **strong** | pre-registered acceptance (D-031), test folds touched once, "never guess" statuses |
| LLM agent | adequate, plateaued | v2 good under one prompt; v3 rejected; failures are caught by the gate (fail-closed) |
| **Usable by a person** | **missing** | `agent`/`ask` need a dataset case id; no file input, no DICOM, no UI |
| **Visible evidence** | **missing** | a number cites a `call_id`; nobody can see the axis line or box it came from |
| **Input validity** | **missing** | the gate checks *where a number came from*, not *whether the tool should have run on this image* |
| Public face | stale | README says "Phase 0, synthetic data; knee not started" |

## 2. Five insights

### Insight 1: "grounded" is not "correct", and the gap is the input
The grounding gate proves a number came from a tool. It cannot prove the tool was valid for the
image. A wrist angle model will happily return 12.3° on a chest X-ray, a lateral spine or a
photo. The gate then passes that report, because the number really did come from a tool. Our
own data already shows the problem: composite and mixed-region FracAtlas images score near
chance (T-021, IDEAS A-x7). **The "never guess" rule has to start at the input.** A guard tool
(modality, body region, view) must say `UNSUPPORTED_INPUT` before any measurement runs. Routing
should come from that guard too, not from the case-id prefix as now (T-046).

### Insight 2: a measurement nobody can see is a measurement nobody will trust
Our differentiator is "every number is traceable". Today the trace is a JSON `call_id`. A
clinician checks a measurement by looking at the lines it was drawn from: two axis lines and the
angle between them, or the two endplates of a Cobb angle. So **every measurement tool should
return its geometry in image coordinates**, and an overlay should draw it. A wrong number is then
visibly wrong. That turns the gate's machine-checkable provenance into human-checkable evidence.

### Insight 3: case ids are technical debt that grows with every module
`CaseStore` is already a protocol (`tools/xray_tools.py`), so an image-file store is a small
change today. But each new module built on dataset ids alone (the spine is next) makes the
retrofit bigger. **Build the file path before the third module**, so the spine is born usable.

### Insight 4: we compete where measurements matter, not on detection
Fracture *detection* on X-rays is a crowded field, with commercial products already cleared for
clinical use. *Measurement* is different: Cobb angles, fracture angulation and limb alignment are
still often drawn by hand. They vary between readers by several degrees, and treatment decisions
hang on thresholds (for scoliosis, a change of about 5° is the usual sign of progression). A
small, local, auditable tool that measures and shows its lines is a niche where a free,
non-commercial project can be genuinely useful and different. We already have the best piece of
evidence for it: our angles beat a published method under a stricter protocol (T-026).

### Insight 5: the LLM earns its place with capabilities, not with more fine-tuning rounds
For one image, the rule backend already writes a grounded report. The LLM adds natural language
and follow-up questions, which is nice but not essential. The LLM becomes essential where the
task has several steps: **comparing two studies over time** ("the curve went from 24° to 31°,
above the 5° progression threshold"), multi-view cases, and questions about a report. So
the LLM is frozen after T-039. It is revisited when such a capability exists to train for.

## 3. Options considered

| Option | Product value | Architecture value | Learning value | Cost | Verdict |
|---|---|---|---|---|---|
| **A. Phase 5 "first user"** (file input, input guard, overlays, local app) | **high**: the first time anyone can use it | **high**: closes the input gap; content-based routing | new: inference engineering, OOD rejection, UI | laptop days, a small GPU job for the guard | **do now** |
| **B. Spine (Cobb)** | **high**: the best measurement niche | tests the "new bone in days" claim | keypoints, multi-angle geometry | T4 hours | **do now, in parallel**, on A's path |
| C. More LLM fine-tuning (beyond T-039) | low: already fail-closed | none | diminishing | L4 hours per round | **stop**, until a new capability (longitudinal) needs it |
| D. Bigger / pretrained encoders | low | none | done (T-022: no gain) | GPU | **no** |
| E. Face / mandible CBCT | low for this niche | low reuse | high, but everything changes at once | heavy | **park** |
| F. Physics (FEA) | research, not product | separate track | high | CPU | **park** |
| G. Knee MRI findings (T-047) | medium | reuses module B | 2.5D MIL | L4 | only if the owner clicks the Kaggle rules |
| H. Measurement uncertainty (± band per number) | high for trust | small: a tool output field | conformal prediction | laptop | **after A**, before showing results to anyone |
| I. Longitudinal comparison (two studies) | high: the real clinical decision | new agent capability | where the LLM is needed | laptop + LLM | **after the spine** |

## 4. The plan

```
NOW ──────────────────────────────────────────────────────────────────────────► LATER
Track 1 (laptop):  README ─► T-060 analyze <file> ─► T-062 receipts ─► T-061 input guard ─► T-063 local app ─► T-064 ± bands
Track 2 (GPU):     T-039 lands → stop rule ─► T-051 AASCE ─► T-052 landmark model ─► T-053 test ─► T-054/55 spine tools on the T-060 path
Then:              T-066 longitudinal comparison (the LLM's next real job) ─► next measurement module (limb alignment / hip), prior-art audit first
```

**Why this order inside track 1:**
1. **The file path (T-060) comes first.** It is the smallest step that makes the system usable.
   Everything else hangs on it.
2. **Then receipts (T-062).** They are cheap, because the angle tool already computes the axes.
   They also make every later bug visible.
3. **Then the guard (T-061).** It needs a small training run on images we already have. Negatives
   come from the other modules' datasets: knee X-rays, spine X-rays, and the FracAtlas regions a
   tool does not support.
4. **Then the app (T-063).** It is just a view over the first three.

**Product success measures** (write each number down when its task lands):
- From a PNG/DICOM file on disk to a checked report with an overlay: < 30 s on the laptop CPU, offline.
- Unsupported input (other body part, other modality, other view): refused on ≥ 95% of an
  out-of-distribution set, with < 5% false refusals on our test images.
- Every number in the app can be traced to a drawn line or box.
- The spine: Cobb MAE clearly below the ~5° that counts as progression (T-053). The platform
  claim is the time from the first spine data commit to a grounded agent eval row.

## 5. Guardrails (non-commercial still has rules)
- **A research prototype, not a medical device.** The app says so on every screen, and reports say
  "research use only".
- **Local-first.** Images opened in the app never leave the laptop. DICOM is read locally and
  only pixel data and spacing are kept. No upload to the Hub, no telemetry.
- **Data licences still bind us.** "Non-commercial" covers datasets whose terms allow
  research use (AASCE, D-038). It does not cover redistribution: images and labels stay out of git
  and out of public Hub repos (D-023, D-035).

## 6. What would change this plan
- **rft1 passes D-031 with room to spare:** serve it, still freeze further rounds (insight 5).
- **The input guard cannot reach ≥ 95% refusal with the data we have:** add public chest and
  other-region X-rays as negatives (prior-art audit first), and narrow the app's promise ("wrist
  and spine frontal views only").
- **The spine takes weeks, not days:** the platform claim is wrong. Write down where the time
  went before starting a fourth module.
- **Someone (a clinician) wants a specific measurement:** that request beats this ranking.
