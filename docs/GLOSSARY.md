# Glossary (plain language)

## Bones and imaging
- **Radiograph / X-ray**: 2D projection image. Bone is bright, soft tissue grey, air dark.
  Standard practice is two views (e.g. AP = front-to-back, lateral = side).
- **CT**: 3D X-ray volume. Voxel values are in **Hounsfield Units (HU)**: air −1000,
  water 0, cortical bone roughly +1000 or more.
- **MRI**: 3D imaging without radiation. Shows cartilage and soft tissue well. **DESS** is the
  knee MRI sequence used by the Osteoarthritis Initiative (OAI).
- **CBCT**: cone-beam CT, common in dental and facial imaging.
- **Cortex / cortical bone**: dense outer shell of a bone. **Medullary canal**: hollow inner
  part of a long bone shaft. **Trabecular bone**: spongy inner bone near joints.
- **Long bones**: femur (thigh), tibia and fibula (lower leg), humerus (upper arm), radius and
  ulna (forearm).
- **Proximal / distal**: closer to / further from the body's centre. In a fracture, the
  proximal fragment is the piece nearer the trunk.
- **Fracture fragment**: a piece of bone separated by the fracture line.
- **Angulation**: angle between the axes of the fragments; 0° means perfectly aligned.
- **Displacement / translation**: shift between fragments, in mm (needs calibration) or as a
  % of shaft width.
- **AO/OTA classification**: standard alphanumeric code for fracture type by bone and segment.
- **Reduction**: putting fragments back into alignment. **Fixation**: holding them there
  (plate, screws, intramedullary nail).
- **Cartilage**: smooth tissue covering joint surfaces. Thinning cartilage is the hallmark of
  osteoarthritis.
- **Osteoarthritis (OA)**: degenerative joint disease. **Kellgren–Lawrence (KL) grade 0–4**:
  X-ray severity score for OA.
- **FC / TC / FB / TB**: femoral cartilage, tibial cartilage, femoral bone, tibial bone (the
  OAI-ZIB labels).

- **DICOM**: the hospital file format: pixels plus tags. **MONOCHROME1** stores bone dark (we
  invert it). A **window** (VOI) picks which grey range shows as black to white. The **transfer
  syntax** says how the pixels are packed; a compressed one needs a decoder.
- **PixelSpacing vs ImagerPixelSpacing**: mm per pixel at the patient vs at the detector. An
  X-ray magnifies the anatomy 5–15% at the detector, so only a calibrated spacing gives true mm.
- **Letterbox**: scale an image to fit a model's input without stretching it, centre it, pad the
  rest; the same numbers map points back to the original exactly (`data/letterbox.py`).

- **Class I / II / III**: how the jaw bones sit. II = the lower jaw sits back, III = it sits
  forward. **ANB** is the angle on a side X-ray (**cephalogram**) that measures it.
- **Overjet**: how far the upper front teeth stand in front of the lower ones, in mm. Below 0 =
  **underbite**. Teeth and bones are two findings: many class III patients have a normal bite.
- **Facial convexity** (we say "chin angle"): the bend nose bridge → base of the nose → chin on the
  skin. 0° = straight, larger = the chin sits further back.
- **E-line**: the line from nose tip to chin; the lips are measured against it.
- **Sleep apnea**: breathing stops during sleep. **AHI** = stops per hour, from a sleep study.
  **NoSAS** = a published 0-17 point risk score from five answers, at risk from 8.

## ML
- **Classification**: one label per image (fracture yes/no). **Detection**: boxes around
  things. **Segmentation**: a label per pixel or voxel. **Landmarks**: specific points.
- **Backbone**: a pretrained feature extractor (ResNet, ConvNeXt). **Head**: the small
  task-specific layer on top.
- **AUROC**: probability that a random positive scores higher than a random negative. 0.5 is
  chance, 1.0 is perfect. Not fooled by class imbalance.
- **mAP@0.5**: detection quality. A box counts as correct if it overlaps the truth by ≥50%
  (IoU).
- **Dice**: overlap score for segmentation, 0–1.
- **Quadratic-weighted kappa**: agreement score for ordered grades (KL 0–4). Penalises big
  mistakes more.
- **Mixed precision (fp16/bf16)**: compute in 16-bit for speed and memory. **GradScaler**
  prevents fp16 gradients from underflowing to zero.
- **Gradient accumulation**: add up gradients over several small batches before one optimizer
  step, to simulate a big batch.
- **DDP (DistributedDataParallel)**: one process per GPU. Each sees different data, and
  gradients are averaged (all-reduce) every step.
- **Checkpoint**: everything needed to continue training exactly where it stopped.
- **Share explained** (T-080): how much of the real difference between people a measurement
  reproduces, each person predicted from the others only. 0% = guessing the average.
- **Reference group / percentile**: the people a value is compared with, and its place among 100
  of them. It says "unusual", never "ill".
- **3D head model (parametric)**: a head described by a few hundred numbers. From a photo it fills
  in what is hidden with the average face. A **landmark model** marks points on the photo itself.
- **Preemption**: the cloud stops your session. **SIGTERM** is the polite warning signal.
- **SFT**: supervised fine-tuning on example conversations. **LoRA / QLoRA**: fine-tune small
  added matrices instead of all weights (QLoRA: the base model is loaded in 4-bit).
- **GGUF**: file format for quantized LLMs used by llama.cpp and Ollama.
- **Tool calling**: the LLM emits a structured request ("call detect_fracture with case_id=X"),
  and the program runs it and returns the result.
- **Grounding**: every factual claim (here: every number) is traceable to a source (here: a
  tool output).
- **Oracle**: a stand-in that returns the ground-truth answer. Used to test everything around
  a model before the model exists.
- **ONNX**: an open file format for a trained network: the layers and the weights, without the
  framework that trained it. **ONNX Runtime** runs such files on a CPU, a GPU or in a browser
  (ONNX Runtime Web). **Opset**: the version of ONNX's list of operations a file uses (we use 18).
- **Runtime** (T-067): what executes the network. Ours: PyTorch (the checkpoint) or ONNX Runtime
  (the exported file); everything before and after the network is shared code.
- **Raw heads**: a network's direct outputs, before any post-processing (classifier logits,
  CenterNet heatmap and box sizes, axis-line logits).
- **Parity test**: the same inputs through two implementations, and a bound on how far their
  outputs may differ (T-067: raw outputs within 1e-3; no decision flips).
- **Weight-only quantisation** (fp16w, int8w): store the weights in fewer bits (float16 = half
  the bytes; int8 with one scale per output channel = a quarter) and turn them back into
  float32 when the model loads. The arithmetic stays float32; only the download shrinks.
  **Per-channel scale**: each output channel's weights get their own step size, so a channel
  of small weights is not crushed by a neighbour with large ones.
- **Golden fixtures** (T-068): saved "input → expected output" cases written by the trusted
  code (Python), which a second implementation (the browser's TypeScript) must reproduce, each
  within a stated tolerance. If the two drift apart, a test fails.
- **Round half to even** ("banker's rounding"): an exact tie goes to the even digit, so
  `round(2.5)` is 2 and `round(12.25, 1)` is 12.2. Python rounds this way; JavaScript's
  `Math.round` and `toFixed` round ties up (3 and 12.3).
- **float32 / float64**: numbers stored in 32 or 64 bits (about 7 or 16 significant digits).
  Networks compute in float32. Since numpy 2, comparing a float32 array with a Python number
  first rounds that number to float32 (NEP 50), which can include one more pixel than a float64
  comparison would.
- **Opening / closing** (morphology): an opening (shrink, then grow) removes specks thinner than
  the shape used, and a closing (grow, then shrink) fills small holes. scipy counts the
  outside of the image as empty, so a closing also strips pixels on the image edge.
- **Harness**: the code around the thing that does the work: it calls it, checks it and decides what
  happens next. Ours: the agent loop with its gate, the test and eval suites, and `~/rsi-harness`
  around our own changes (`docs/reviews/2026-12-23-harness-review.md`).
- **CI (continuous integration)**: a server that runs the done-check for every pull request
  (`.github/workflows/verify.yml`, T-082). It starts from a clean machine, so it also tests the
  install instructions.
- **Eigenvector sign**: a principal direction is only defined up to its sign (v and -v are the
  same line). Which sign a solver returns is arbitrary, so we turn the direction to point down
  the image, and an axis's first endpoint is always its upper end.
