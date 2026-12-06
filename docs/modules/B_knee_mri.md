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
| Knee X-ray KL datasets (OAI-derived, on Kaggle) | knee radiographs | KL grade 0–4 |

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

## Tools
| Tool | Output |
|---|---|
| `segment_knee(case_id)` | status, label volume id, per-structure volume (mm³), source |
| `cartilage_thickness(case_id, structure)` | mean/median/min thickness (mm) per region, % area below a threshold |
| `kl_grade(xray_id)` | grade 0–4, probabilities |

### Cartilage thickness (deterministic, T-043)
For each cartilage voxel on the bone–cartilage interface, measure the distance to the
outer cartilage surface along the surface normal, or as a robust first version, 2× the
Euclidean distance transform of the cartilage mask at its medial axis. Convert with the real
voxel spacing (anisotropic: 0.36×0.36×0.7 mm). Tests use synthetic shells of known thickness.
A pure-Python reference stays even if a faster version comes later.

## Eval
Dice per structure; thickness error vs thickness computed from the manual labels (ground
truth); KL kappa; agent grounded_rate and report accuracy against label-derived truth.

## Bridge to physics (module C)
Femur/tibia/cartilage meshes from these labels (marching cubes) are the input for
knee contact mechanics in FEBio, FEBio's home ground. See IDEAS.md C-1.
