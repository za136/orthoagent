# orthoagent

[![verify](https://github.com/za136/orthoagent/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/za136/orthoagent/actions/workflows/verify.yml)

Domain-specific AI agents for human bones that **measure, show their work, and refuse to
guess**. We train the perception models ourselves on free cloud GPUs. Deterministic geometry
tools turn model outputs into clinical numbers. An LLM agent calls those tools and writes a
report, and a grounding gate rejects numbers, findings and body parts that no tool produced.

**Research prototype, non-commercial, not a medical device.**

```
radiograph / MRI ──► our models (detect, segment, landmarks) ──► geometry tools (angles, thickness) ──► agent report
                                                                                                         │
                                                              grounding gate: every number cites a tool ┘
```

| Module | Bone / tissue | Input | Status |
|---|---|---|---|
| **A** Fracture X-ray | wrist, hand, hip, shoulder, long bones | 2D radiographs | ✅ classifier AUROC ~0.89; fragment angulation beats a published method (3.28° vs 4.10°, T-026) |
| **B** Knee | femur, tibia, cartilage | 3D knee MRI + knee X-ray | ✅ cartilage Dice 0.86, thickness tool, KL grade QWK 0.81 |
| **S** Spine | vertebrae | frontal spine X-ray | 🔄 Cobb geometry done; landmark model next |
| **F** Face (side test) | jaw profile, seen as skin | side / front photo or video | 🧪 Google's GNM + our geometry, tested on 256 people with 3D scans: chin angle off by 1.9° from a side photo; the bite stays invisible (T-080). Not a diagnosis |
| Agent | all modules | — | ✅ rule agent grounded 1.0 with our models; fine-tuned Gemma 4 E4B served locally via llama.cpp |
| First user (Phase 5) | any module | your own image file | 🔄 `analyze <file>` (PNG/JPG/DICOM, T-060) with visual receipts (T-062), ONNX files that need no PyTorch (T-067) and golden fixtures for the browser copy (T-068) done; next: the page in your browser (T-069, T-070, D-039), after an input guard (T-061) |

## Quickstart (CPU laptop, about 2 minutes)

```bash
uv sync --extra torch                       # CPU PyTorch; core deps are light
scripts/verify.sh                           # lint + format + ~530 tests (incl. 2-rank DDP on CPU) + smoke
uv run orthoagent synth --out synth.png     # look at the synthetic X-rays
uv run orthoagent agent --case synth-test-0002
uv run orthoagent eval-agent --n 50
# your own X-ray (PNG/JPG; DICOM with --extra dicom), once you have trained runs:
uv run orthoagent analyze wrist.png --checkpoint runs/<classifier> --detector runs/<detector> --overlay receipts.png
# the same models as ONNX files (uv sync --extra onnx), checked against PyTorch, then run without it:
uv run orthoagent export-onnx --run runs/<classifier>   # and the detector
uv run orthoagent analyze wrist.png --checkpoint runs/<classifier> --detector runs/<detector> --runtime onnx
```

Your own face, on your own computer (no GPU; the first run downloads 3.5 GB, after that it works
with the network off). Put the photos into `data/face/`: that folder is never committed.

```bash
uv run scripts/face/photo_to_head.py data/face/side.jpg data/face/front.jpg   # or a video; side.html = your head in 3D
uv run orthoagent face data/face/side.npz data/face/front.npz --photo data/face/side.jpg --overlay data/face/lines.png
```

Train for real on Kaggle/Colab: `docs/RUNBOOK_CLOUD.md`.

## Where to read next

- **Learning the project, slowly:** `docs/learn/STUDY_GUIDE.md` (the map) · `docs/learn/LOGBOOK.md` (session diary)
- **New here (human or agent):** `AGENTS.md`, then `docs/HANDOFF.md`
- **Where it is heading and why:** `docs/reviews/2026-12-14-product-direction.md`
- **The why:** `docs/VISION.md` · **The how:** `docs/ARCHITECTURE.md` · **The what/when:** `docs/SPEC.md`
- **Learning path:** `docs/LEARNING.md` · **Terms:** `docs/GLOSSARY.md` · **Ideas:** `docs/IDEAS.md`

## Licence

The code is under the [Apache License 2.0](LICENSE): use it, change it, share it, and keep the notices.
Two things are not covered by it:

- **Datasets and trained models.** None of them are in this repo (D-023, D-035). Each has its own terms,
  and some forbid commercial use (D-021).
- **Nine small files** with numbers or image ids from those datasets. [NOTICE](NOTICE) lists them with
  their terms.

The project itself is non-commercial research.
