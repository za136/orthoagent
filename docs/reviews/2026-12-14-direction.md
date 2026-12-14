# Direction review, 2026-12-14: new bones, or something else first?

_Session 10. The owner asked: "What are the next steps? Do we need new models for faces, bones,
spines, or does something else need doing?" This page records the answer and, more
importantly, the reasoning, so a later reader can check the logic and see when it stops
holding._

## TL;DR
- **Not a new bone yet.** First, close what is in flight. Then make one firm call on the LLM,
  which is now the weakest part of the system and has stopped improving.
- **Then the spine (Cobb angle on frontal X-rays)** as the third module. It reuses the most of
  what we built, and it is the real test of the platform's promise that a new bone takes days.
- **The face (CBCT) comes last** among the candidates: it is 3D and dental, its data needs
  registration, and it reuses the least.

## 1. What we know (evidence as of 2026-12-14)

| Part | Status | Evidence |
|---|---|---|
| Perception, X-ray | good | classifier AUROC 0.889-0.899 (T-021); fragment angle 3.28° vs the paper's 4.10°, p = 0.004 (T-026) |
| Perception, knee | good | cartilage Dice 0.859, thickness bias corrected to ±0.04 mm (T-041, T-048); KL QWK 0.811 (T-044) |
| Tools + grounding gate | strong | the rule agent with our own models is grounded 1.0 (T-025, T-045); the gate catches every LLM failure below |
| **LLM agent** | **weakest** | SFT v3 **REJECT** vs base and vs v2 (T-038); v2 passes only under the combined prompt (T-034); MedGemma nothink grounded ~0.5 (T-031) |
| Bigger pretrained encoders | no gain | GRAZ wrist pretraining 0.882 vs 0.889 (p = 0.69); SKELEX ViT-L 0.863 vs 0.889 (p = 0.23) (T-022) |
| Labels | the perception bottleneck | ulna: 42 of 167 wrists labelled, 10/30 found (A-x15); FracAtlas masks give bimodal Dice (T-024) |

## 2. Five insights and the logic behind them

### Insight 1: perception is limited by labels, not by model size
We tried two bigger or better-pretrained encoders (GRAZ pretraining, the SKELEX ViT-L). Neither
beat a plain ImageNet ResNet18. The failures we can explain come from labels: unlabelled ulnae
are trained as "no line" (A-x15), and FracAtlas masks are sparse. **So "bring in new, bigger
models" is the wrong lever.** Better labels or smarter use of the labels we have is the right
one. The A-x15 fold-0 result points the same way: just not punishing the model on unlabelled
ulnae found one more ulna and cut the error (T-026.md).

### Insight 2: the LLM is the weak link, and its tuning shows diminishing returns
v1 → v2 was a big gain under its training prompt (grounded 0.79 → 0.97). v2 → v3 traded one fix
(synthetic unknown_case 7 → 20/20) for several regressions, and failed both pre-registered tests.
Three rounds of data engineering have each fixed something and broken something else.

### Insight 3: the system fails closed, which is the design working
Every LLM failure above was **caught by the gate**: an unreadable report, a number no tool
returned, a citation of a failed call. None reached a user as a confident wrong number. So the
LLM's weakness costs **availability** (more rejected reports), not **safety**. That is why it is
fine to stop tuning at "good enough" and move on. It is also why the gate, not the LLM, is the
part to keep strict.

### Insight 4: every new module makes the LLM's job harder, so measurably
v3's biggest failure is a **cross-module leak**. Under the combined prompt, which also lists the
knee schema (where null fields are normal), v3 started writing `"region": null` in X-ray reports
(16 of 140; v2 did it once). Read as "unspecified", v3's combined score goes from 122 to 136/140,
equal to v2 (T-038.md, D-034). A third module adds more tools, more schemas and more chances of
this kind of interference. **So settle how the LLM is served before adding a module**, or every
module will reopen the LLM question.

### Insight 5: the platform promise is still untested, and only a new module tests it
VISION.md says a new bone should take "days, not weeks" because the trainer, cloud seam,
registry, agent loop, gate and evals are shared. Modules A and B were built *together with* that
platform, so they do not prove it. **The third module is the experiment.** That is the real
argument for a new bone, and it argues for a bone that reuses the most, so we measure the
platform rather than a brand-new kind of problem.

_Process note:_ the v3, MedGemma and A-x15 results landed on 2026-12-10 and sat unread for
four days, because scoring needs an open session. IDEAS P-13 proposes a one-command
"results on the Hub but not in the docs" check for the start of each session.

## 3. Options considered

| Option | For | Against | Verdict |
|---|---|---|---|
| A. New bone now | the platform test (insight 5); new lessons | adds LLM surface before the LLM is settled (insight 4); PR #6 and the results are not closed | **later**, after step 3 below |
| B. Keep tuning the LLM until it passes everywhere | the vision wants a fine-tuned LLM that beats base | diminishing returns (insight 2); the system is already safe (insight 3) | **one more round (pre-registered RFT), then stop** |
| C. Bigger / pretrained perception models | easy to try | two tries, no gain (insight 1) | **no** |
| D. Better labels / label use (A-x15) | the real bottleneck (insight 1); cheap | small gains | **yes, small and cheap** (folds 1-4 second look) |
| E. Demo / viewer (IDEAS P-5) | makes the work tangible | no new lesson; nothing blocked on it | optional, any time |

## 4. Recommended sequence, with stop rules

1. **Close out** (done in session 10): T-038, T-031 and A-x15 fold 0 scored into the docs; merge PR #6.
2. **T-039, one RFT round** (about 4 h on an L4). Scenarios per D-033:
   `injection,unknown_case,paraphrase,unavailable,tool_error`. **Stop rule (owner decides):**
   if rft1 fails D-031, stop LLM tuning and serve SFT v2 with the combined prompt (D-034 item 4).
3. **A-x15 second look:** folds 1-4 with `axis_unlabelled: unknown` (4 T4 runs). Report it next
   to the first look, never instead of it.
4. **T-035** (an L4 hour): Q4 vs bf16 on the served student. Fold it into step 2's eval if convenient.
5. **Third module: spine, Cobb angle on frontal X-rays (S-1).** Start with the prior-art audit
   (PRIOR_ART.md rule), then data adapter → landmark model → `measure_cobb` tool → agent eval.
   **Success measure for the platform claim:** time from first commit to a grounded agent
   eval row. Write it down at the start.
6. **In parallel, whenever unblocked:** T-047 knee findings (needs the owner's Kaggle click).

## 5. Which bone next, and why the spine

Criteria: how much of our stack it reuses, data access, the new lesson, how clinically useful
the number is, and compute.

| Candidate | Reuse | Data | New lesson | Number for a tool | Compute | Rank |
|---|---|---|---|---|---|---|
| **Spine, X-ray Cobb (S-1)** | **high**: 2D, lines/landmarks → angle, like T-026 | AASCE (MICCAI 2019): 609 frontal X-rays, 68 vertebra-corner landmarks, 3 Cobb angles each, SpineWeb Dataset 16. **Licence and download not yet verified** | landmark (keypoint) detection; multi-angle geometry | Cobb angle, a standard scoliosis measure | T4 hours | **1** |
| Knee findings (T-047) | high: knee module exists | Kaggle RSNA 2026, **blocked on the owner's click** | 2.5D MIL | 12 probabilities | T4/L4 | parallel |
| Bone density from CT (D-1) | medium: 3D, simple tool | CT with HU values + TotalSegmentator labels; a reference standard (DXA) is rarely public | HU-based measurement | L1 HU, with literature thresholds | moderate | 3 |
| Spine MRI / CT (RSNA 2024 lumbar, 2022 cervical) | medium | Kaggle, public solutions exist | 3D/2.5D classification | grades and probabilities more than geometry | L4 | 4 |
| Ribs CT (RibFrac) | low-medium | public challenge | 3D detection | counts and locations | heavy | 5 |
| Face / mandible CBCT (ToothFairy) | **low**: 3D, dental | registration needed | thin-structure 3D segmentation | canal distance | heavy | 6 |
| Physics (femur beam, C-2) | different track | none needed | FEA, surrogates | stress, strain | CPU | separate goal |

**Why the spine wins:** it changes only one thing at a time. It is the same image type (2D
X-ray) and the same kind of tool (geometry on a model's output), but a new model skill
(keypoints) and a new clinical number. If it still takes weeks, the platform claim is wrong and
we learn exactly where.

**Why the face is last:** it changes everything at once: 3D volumes, a dental domain, registered
data, and planning-type tools. That is a fine later goal, but a bad test of the platform.

## 6. What would change this plan
- **rft1 passes D-031 with room to spare** → keep the fine-tuned student, and still move on.
- **The AASCE licence forbids our use** → spine MRI from the RSNA 2024 Kaggle set, or bone
  density, takes the slot.
- **The owner accepts the Kaggle rules** → T-047 runs alongside, since it reuses the knee module.
- **The owner wants the X-ray-only prompt served** → the stop rule cannot pick v2. Then a
  prompt-fix round (G-11) plus RFT is the path, with a hard cap of one more round.

## 7. Decisions for the owner
1. **Stop rule:** if rft1 fails, serve SFT v2 with the combined prompt only? (narrows D-025)
2. **Kaggle:** accept the RSNA Knee Abnormality Detection rules (unblocks T-047).
3. **MedGemma weights:** low priority now (T-031: weak with reasoning off). Accept only if you
   want that comparison.
