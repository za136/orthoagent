# Vision

## The problem statement

How might we build bone-specific AI agents that reason over real measurements of a patient's
anatomy (fracture angulation, cartilage thickness, later bone density and stress) instead of
over text, using only free compute, while learning model training, GPU optimization,
fine-tuning and agent engineering from first principles along the way?

## Two goals, equally weighted

1. **A useful system.** Agents a clinician-engineer would actually want: they take an image,
   measure what matters, and explain it. Every number is traceable to a model output plus a
   deterministic computation.
2. **Deep understanding.** Every layer is built by us, not hidden in a black box: the training
   loop, mixed precision, multi-GPU training, checkpoint/resume, own detectors and
   segmenters, tool schemas, the agent loop, evals, and fine-tuning a small medical LLM.
   `docs/LEARNING.md` maps each task to the concepts it teaches.

## Core principle: agents propose, tools compute, the gate checks

LLMs are good at choosing steps and explaining. They are bad at measuring and they invent
plausible numbers. So the architecture splits the work:

| Who | Does | Never does |
|---|---|---|
| Perception models (ours) | pixels → masks, boxes, landmarks, probabilities | clinical interpretation |
| Geometry tools (pure code) | masks/landmarks → angles, distances, thickness | guess when input is missing |
| Agent (LLM) | picks tools, sequences them, explains results | compute or estimate a number |
| Grounding gate (pure code) | rejects reports with numbers no tool returned | trust the LLM |

This makes agents testable: evals compare tool outputs and reports against ground truth, and
every improvement (better model, better prompt, fine-tuned LLM) shows up as a number.

## Why this order of modules

1. **Module A: fracture X-rays (2D).** X-ray is the first image taken in almost every bone
   injury. There are good open datasets (FracAtlas, GRAZPEDWRI-DX). 2D models train in hours on a
   T4, so we learn the whole loop (data → train → tool → agent → eval → fine-tune) quickly.
2. **Module B: knee bone + cartilage (3D MRI).** Covers femur, tibia and cartilage together.
   3D volumes force real GPU work (patches, memory, mixed precision, gradient
   checkpointing). It leads naturally into physics: knee contact mechanics is the classic FEA
   use case.
3. **Later:** physics (femur/knee FEA + neural surrogate), ribs (CT), facial bones
   (mandible/CBCT), spine, bone-density screening. Each is one more module on the same
   platform: dataset adapter + task + tools + eval. No new infrastructure.

## Product focus (D-037, 2026-12-14)

Measurement, not detection: angles and distances that clinicians now draw by hand (fracture
angulation, Cobb angle, later limb alignment and hip indices), shown with the lines they came
from, on the user's own image, locally, with unsupported input refused.
Review: `docs/reviews/2026-12-14-product-direction.md`.

## What "done" looks like for the platform

- A new bone module takes days, not weeks, because the trainer, cloud seam, tool registry,
  agent loop, grounding gate and eval harness are shared.
- A small fine-tuned medical LLM (MedGemma 2 E4B class) runs offline on a 16 GB laptop,
  drives the tools of every module, and beats both the rule baseline and the un-fine-tuned
  model on our evals.
