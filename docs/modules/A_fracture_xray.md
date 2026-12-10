# Module A: Fracture X-ray agent

## Job
Given a radiograph, the agent answers: is there a fracture, where is it, and how far are the
fragments out of line (angulation, later displacement)? Every number comes from our models
plus deterministic geometry, and the grounding gate checks the report.

## Pipeline

```
image ──► detect_fracture ──────────────► {fracture_present, probability, box}
      └─► measure_angulation ──► fragment masks ──► PCA axes ──► angle between lines
                                 (oracle now; our model T-026)
agent: detect → (if fracture) measure → report{findings[evidence], impression} → grounding gate
```

## Data

| Dataset | What | Labels | Use |
|---|---|---|---|
| **Synthetic** (`data/synthetic.py`) | bar-shaped "bone" on noisy tissue, 0 or 1 fracture | exact: label, crack box, fragment masks/axes, angulation | plumbing, geometry, agent and eval development; pretraining for fragment segmentation |
| **FracAtlas** | 4,083 radiographs (hand, leg, hip, shoulder); 717 with fractures, 922 fracture instances | image label, per-fracture box + polygon mask (COCO/YOLO/VOC formats) | main real-data benchmark (T-020/21/23/24) |
| **GRAZPEDWRI-DX** | 20,327 paediatric wrist radiographs (AP + lateral), 6,091 patients, `pixel_spacing` in mm per image | boxes for fracture and other findings | pretraining (T-022) |
| **Lübeck fragment axes** (D-023) | 231 GRAZPEDWRI-DX radiographs | oriented boxes on proximal/distal radius + ulna fragments (1 radiologist, 3 paediatric surgeons), patient-grouped 5-fold split | real-image angulation (T-026) |

Sources: FracAtlas (Scientific Data 2023, figshare 10.6084/m9.figshare.22363012).
GRAZPEDWRI-DX (Scientific Data 2022, figshare 14825193; dataset CC BY 4.0 per the paper; layout
verified 2026-12-09, see `data/grazpedwri.py`: 20,327 images, 6,091 patients aged 0.2-19, 67%
fractured, YOLO class 3 = fracture). Verify the real folder layout before writing adapters.
Never trust memory for layouts.

### Split discipline
- A fixed split file per dataset goes in `configs/splits/<dataset>.json` and is never
  regenerated.
- Split by **patient** when patient ids exist (GRAZPEDWRI-DX has them). Images of the same
  patient in train and test inflate results.
- Keep a small "never touch" test split for final numbers only.

## Models (in order)

1. **Classifier** (T-021): resnet18 → convnext_tiny, ImageNet-pretrained, 384–512 px
   grayscale. Metric: AUROC, plus sensitivity at a fixed specificity. Per-region error analysis.
2. **Detector** (T-023): our CenterNet-style head. Backbone features → heatmap of fracture
   centres + box size regression. It is small, clear, and the same heatmap idea transfers to
   landmark detection later. Baseline: an off-the-shelf YOLO on the same split. Metric:
   mAP@0.5.
3. **Fracture-region segmentation** (T-024): U-Net decoder on the same backbone, Dice + BCE.
4. **Fragment segmentation for angulation** (T-026): see open problem A-1.

### Training settings that matter on T4
- fp16 + GradScaler; batch 32–64 at 384 px for resnet18 (measure in T-013).
- Pre-resize images once into the Kaggle Dataset. Decoding full-size X-rays every epoch starves
  the GPU.
- Augmentations: small rotation and scale, horizontal flip only when anatomy allows it,
  brightness/contrast. No vertical flips. Augmentation RNG must go through the checkpointed
  RNG streams.

## Tools (agent-facing)

| Tool | Output | Backed by |
|---|---|---|
| `detect_fracture(case_id)` | fracture_present, probability, box_xyxy, source | oracle → `ModelFracturePredictor` (classifier) → detector |
| `measure_angulation(case_id)` | status, angulation_deg, proximal/distal axis, source | oracle masks → our fragment segmenter |
| planned `measure_displacement` | distance_px, distance_mm or `UNCALIBRATED` | geometry.displacement + calibration input |
| planned `locate_region` | body region / bone name | region classifier (FracAtlas has region tags) |

## Eval
`orthoagent eval-agent` reports grounded_rate, detection_accuracy, angulation_mae_deg,
angulation_coverage, mean_turns and violation_counts. The grid in ARCHITECTURE.md §4 decides
what to work on next. On real data, add per-region detection AUROC and angulation MAE on the
labelled subset (A-1).

## Open problems
- **A-1: Real-image angulation labels (answered by D-023 for the forearm).** FracAtlas masks
  outline the fracture, not each fragment. Keuth et al. 2026 published fragment-axis labels for
  231 GRAZPEDWRI-DX radiographs: oriented boxes on the proximal and distal radius and ulna, from
  which axis = midpoints of each box's top and bottom edges. T-026 trains our line-segmentation
  U-Net on them and extracts axes with PCA, the paper's best method (4.10°). A landmark model
  (option c) scored worse there (10.02°), so it is not our first choice. Long bones outside the
  forearm still have no labels: hand-labelling (P-6) comes back only if we need them.
- **A-2: Multi-view reasoning.** Real studies have 2+ views. A fracture visible in one view
  only is still a fracture. Later the agent should aggregate across views of one study.
- **A-3: Calibration.** mm needs a marker or a known implant size. Until then, report pixels
  or % of shaft width.
