# Module B: Knee bone + cartilage agent

## Job
Given a knee MRI (and optionally a knee X-ray), the agent reports cartilage thickness by
region (medial/lateral femoral and tibial cartilage), flags thinning, and gives the X-ray OA
grade. Every number comes from our 3D segmentation, deterministic thickness computation, or
our KL-grade classifier.

## Pipeline

```
knee MRI (3D DESS) ──► segment_knee (our 3D U-Net) ──► labels: FB, FC, TB, TC (+ medial/lateral TC)
                                                     └─► cartilage_thickness ──► regional mean/min mm
knee X-ray ──────────► kl_grade (our classifier) ───► KL 0–4 + probability
agent: segment → thickness → (grade) → report → grounding gate
```

## Data

| Dataset | What | Labels |
|---|---|---|
| **OAI-ZIB** | 507 knee MRIs (3D DESS, 0.36×0.36×0.7 mm), all OA grades KL 0–4 | manual segmentation of femoral bone (1), femoral cartilage (2), tibial bone (3), tibial cartilage (4) |
| **OAIZIB-CM** (HF `YongchengYAO/OAIZIB-CM`, Zenodo 10.5281/zenodo.14934086) | same images, tibial cartilage split into medial/lateral; 404 train / 103 test | 5 structures, NIfTI |
| Knee X-ray KL dataset (Chen 2018, OAI-derived; D-018) | 8260 knee crops 224 px, patient-level split; `auto_test` = the test patients with automatic crops | KL grade 0–4 |

Use OAIZIB-CM: it is already in NIfTI and split, and the HF download works from Colab and
Kaggle.

## Model: 3D U-Net written by us (T-041)
- Input: patches (e.g. 128×128×64 voxels) sampled with a bias towards cartilage, because
  cartilage is <2% of voxels. Uniform sampling learns "background".
- Loss: Dice + cross-entropy. Metric: per-structure Dice; cartilage Dice is the one that matters.
- Inference: sliding window with overlap + Gaussian weighting.
- GPU lessons (T-042): patch size × batch × channels vs memory; AMP; gradient checkpointing
  on encoder blocks; measure `torch.cuda.max_memory_allocated()`. T4 16 GB vs L4 24 GB vs A100.
- Baseline: nnU-Net on the same split, if compute allows (it is the strong default for this
  kind of data).

## Tools (built: `tools/knee_tools.py`, T-045)
| Tool | Output |
|---|---|
| `segment_knee(case_id)` | status, `volumes_ml` per structure, source (oracle or `model:<run>@step`) |
| `cartilage_thickness(case_id, structure)` | status, mean/median/p5/max mm, `pct_below_thin` (< 1.5 mm), n_points; femoral also medial/lateral regions. `structure` is a schema enum |
| `kl_grade(case_id)` | knee X-ray (`kneexr-<split>-<stem>`): grade 0–4, grade_name, probability of that grade, all 5 probabilities, source (`oracle:reference-grade` or `model:<run>`). Built by `build_kl_registry(KneeXrayStore, grader)`; the CLI merges it in when the KL cache is available (`--kl-grader runs/<kl run>`) |

Agent: `orthoagent knee-agent --case oaizib_401 [--segmenter runs/<knee run>]`, teacher
`KneeRuleBackend`, contract `KneeReport`, prompt `KNEE_SYSTEM_PROMPT`. Example (manual labels,
oaizib_401): femoral 2.31 mm, medial tibial 1.47 mm, lateral tibial 1.58 mm, grounded.

### Cartilage thickness (deterministic, T-043)
Built (`tools/cartilage.py`): for every cartilage voxel on the bone–cartilage interface, the
Euclidean distance (real anisotropic spacing, scipy EDT with `sampling`) to the nearest outer
cartilage surface voxel, plus one voxel step. Femoral cartilage is split medial/lateral at the
mid-plane between the tibial plates. Tested on synthetic shells of known thickness and against a
brute-force numpy reference. Caveat: plate edges are thin by construction, so `p5_mm` and
`pct_below_thin` include an edge effect; compare them between knees, not to clinical cut-offs.

## Eval
`orthoagent eval-knee --run R --split test` (Dice + thickness error per volume) and
`orthoagent eval-knee-agent --segmenter R` (agent reports vs manual-label thickness). Planned:
Dice per structure; thickness error vs thickness computed from the manual labels (ground
truth); KL kappa; agent grounded_rate and report accuracy against label-derived truth.

## Bridge to physics (module C)
Femur/tibia/cartilage meshes from these labels (marching cubes) are the input for
knee contact mechanics in FEBio, FEBio's home ground. See IDEAS.md C-1.
