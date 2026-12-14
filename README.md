# orthoagent

Domain-specific AI agents for human bones. We train the perception models ourselves on free
cloud GPUs. Deterministic geometry tools turn model outputs into clinical numbers. An LLM agent
calls those tools and writes a report, and a grounding gate rejects any number the tools did
not produce.

```
radiograph / MRI ──► our models (detect, segment) ──► geometry tools (angles, thickness) ──► agent report
                                                                                              │
                                                    grounding gate: every number cites a tool ┘
```

| Module | Bone / tissue | Input | Status |
|---|---|---|---|
| **A** Fracture X-ray | any long bone, wrist, hand, hip, shoulder | 2D radiographs | Phase 0 working on synthetic data |
| **B** Knee | femur, tibia, cartilage | 3D knee MRI (+ knee X-ray OA grade) | designed, not started |
| C Physics | femur / knee | meshes from B | idea backlog |
| later | ribs, facial bones (mandible), spine | CT / CBCT | idea backlog |

## Quickstart (CPU laptop, about 2 minutes)

```bash
uv sync --extra torch                       # CPU PyTorch; core deps are light
scripts/verify.sh                           # lint + 33 tests (incl. 2-rank DDP on CPU) + smoke
uv run orthoagent synth --out synth.png     # look at the synthetic X-rays
uv run orthoagent agent --case synth-test-0002
uv run orthoagent eval-agent --n 50
```

Train for real on Kaggle/Colab: `docs/RUNBOOK_CLOUD.md`.

## Where to read next

- **Learning the project, slowly:** `docs/learn/STUDY_GUIDE.md` (the map) · `docs/learn/LOGBOOK.md` (session diary)
- **New here (human or agent):** `AGENTS.md`, then `docs/HANDOFF.md`
- **The why:** `docs/VISION.md` · **The how:** `docs/ARCHITECTURE.md` · **The what/when:** `docs/SPEC.md`
- **Learning path:** `docs/LEARNING.md` · **Terms:** `docs/GLOSSARY.md` · **Ideas:** `docs/IDEAS.md`
