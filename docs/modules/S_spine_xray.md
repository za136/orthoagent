# Module S: spine X-ray agent (Cobb angle)

_Design, 2026-12-14 (session 10). The direction review (docs/reviews/2026-12-14-direction.md)
picked this as the third module, because it reuses the most of what we built. It also
tests the platform claim that a new bone takes days, not weeks. **Clock:** the module
started on 2026-12-14 with T-050. Record the date of its first grounded agent eval row (T-055)._

## Job
Given a frontal (AP/PA) spine radiograph, the agent reports the scoliosis curves: the Cobb angle
of the main curve and of the curves above and below it, with their end vertebrae. Every number
comes from our landmark model plus a deterministic geometry tool (`tools/spine.py`).

## Pipeline

```
frontal spine X-ray ──► detect_vertebrae (our landmark model: 4 corners × 17 vertebrae)
                                │
                                └─► measure_cobb (tools/spine.py, pure math)
                                        ──► main / proximal / distal angle + end vertebrae
agent: detect → measure → report → grounding gate
```

This is the same shape as module A's angulation: the model finds lines, and geometry turns them
into an angle (T-026). The new part is that the model predicts **points (keypoints)**
instead of line masks.

## Data (prior-art audit 2026-12-14; PRIOR_ART.md "Spine")

| Dataset | What | Licence / access | Use |
|---|---|---|---|
| **AASCE 2019** (MICCAI challenge; London Health Sciences Centre) | 609 frontal spine X-rays (481 train + 128 test). Each image has 68 landmarks (4 corners × 17 vertebrae, T1-L5) and 3 Cobb angles (PT, MT, TL). The official test labels were not released. | Official site (aasce19.grand-challenge.org) refused our automated fetch, and the old SpineWeb host is reported down. A TFDS maintainer (2019) gives **PDDL 1.0**: secondary, **unverified**. The Kaggle mirror `wahyurahmaniar/aasce-miccai-2019-x-ray-dataset` (481 train images + `landmarks.csv`, `angles.csv`, `filenames.csv`) says "unknown". | **Primary, once the owner confirms the licence** in a browser. Research use; never redistribute images or labels (D-035). |
| "Vertebrae for Scoliosis" (Mendeley Data 4kby36n3ng) | curated PA spine radiographs (PNG), via Roboflow | **CC BY 4.0** | Candidate external test set. Check whether it has corner landmarks or only boxes or masks. |
| BUU-LSPINE (Burapha University) | lumbar AP + lateral X-rays (400-pair public sample; 3,600 patients in full) with vertebral corner points; spondylolisthesis labels | Full set via a request form, with data-use terms (acknowledge the source) | Later: a second spine tool (slip percentage on the lateral view) and lumbar-only checks. |
| Spinal-AI2024 (CurvNet) | 20,000 images, landmarks + Cobb angles | **Synthetic** (made by a generator trained on a private set), **no licence** | **Not used** for training or evaluation (D-035). |

**Split.** AASCE file names carry a patient number and a letter per visit (e.g.
`sunhl-1th-02-Jan-2017-162 A AP`, `... 162 B AP`). The split is **grouped by patient**, so one
patient's visits never cross splits (the A-x11 lesson). The split is fixed in `configs/splits/`
before any training. Proposed: 80/10/10 patient-grouped on the 481 images, with the test split
touched once (T-053).

## Model (T-052)
- **Keypoint heatmaps on our ResNet18 U-Net** (T-024/T-026 encoder-decoder): 4 output channels
  (the corner types TL, TR, BL, BR), one Gaussian peak per vertebra per channel. Peaks are then
  grouped into vertebrae top to bottom. Alternative: 68 channels, one per landmark, which is
  simpler but brittle when a vertebra is cropped.
- **Input:** letterboxed to keep the aspect ratio. A non-uniform resize changes the Cobb angle
  (tested in `test_spine_geometry.py`; the T-026 lesson). Spine images are tall: about 1024 × 512
  letterboxed.
- **Baseline to beat:** the published AASCE results are reported as SMAPE on the 3 angles (the
  challenge metric). Vertebra-focused landmark detection (Yi et al. 2020, arXiv 2001.03187) is
  a common baseline (its code release is to be checked in T-052). Compare on our split, run by us; never against numbers
  from another split.

## Tools
| Tool | Returns | Never guesses |
|---|---|---|
| `detect_vertebrae` (T-054) | 17 × 4 corner points + a confidence per vertebra | `TOO_FEW_VERTEBRAE` when the model finds fewer than it can order |
| `measure_cobb` (T-050 ✅ math, T-054 tool) | `main_deg`, `proximal_deg`, `distal_deg` + end vertebrae | `INVALID_LANDMARKS`, `NOT_ORDERED`, `TOO_FEW_VERTEBRAE`; a curve with nothing beyond it is `None`, not 0 |

**The angle definition** (`tools/spine.py` docstring): the main curve is the largest angle
between the superior endplate of vertebra i and the inferior endplate of a vertebra j below it.
The proximal and distal curves are the largest tilt change above i and below j. **T-051 checks
this against AASCE's own angles from the ground-truth landmarks** (like T-006 for angulation).
If the definition disagrees, it is changed with a D-entry before any model is trained.

## Report contract (T-055)
`SpineReport`: `case_id`, `curves` (list of `{curve: main|proximal|distal, cobb_deg,
end_vertebrae, evidence}`), `impression`. The grounding gate checks every `cobb_deg` against a
`measure_cobb` output (the same mechanism as `angulation_deg`). Severity words in the impression
("mild", "moderate", "severe" scoliosis) come from fixed cut-offs in a tool, not from the LLM,
because they are clinical thresholds.

## Evaluation
- Geometry (T-051): our `measure_cobb` on the ground-truth landmarks vs the dataset's angles: MAE
  per angle.
- Model (T-053): landmark error (px, and mm where spacing exists), Cobb MAE and SMAPE per angle,
  patient-grouped test split, plus a Bland-Altman plot vs the labels.
- Agent (T-055): rule backend + our model, grounded rate, and Cobb MAE in the report vs the label.
  Later, an LLM row with the served student.
