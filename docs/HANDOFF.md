# HANDOFF: where we are

_Last updated: 2026-12-06 (session 1)._ Keep this short: current state, next task,
what is unverified. History goes in git and DECISIONS.md.

## State
- **Phase 0 complete** (SPEC T-001…T-009). `scripts/verify.sh` is green: 33 tests in about
  17 s, including bit-exact resume and a 2-rank DDP run on CPU, plus `orthoagent smoke`.
- Rule agent + oracle tools on 40 synthetic cases: grounded 1.0, detection 1.0, angulation
  MAE 0.14°, coverage 1.0.
- `cls_smoke` (TinyCNN, 60 steps, CPU, about 19 s): loss 0.70 → 0.44, val AUROC ≈ 0.90.
- Built on the 8 GB laptop (CPU only). **Next work happens on the 16 GB laptop (D-009).**

## Unverified (written, never run against the real service)
- `core/store.py::HubStore` (HF Hub pull/push/prune).
- `scripts/kaggle/push.sh` + `run.py`: kernel metadata, accelerator selection (T4x2 vs P100),
  secrets access.
- `OpenAICompatBackend` against a real Ollama/llama.cpp server.

## Next task: T-010 → T-011 → T-012
1. On the 16 GB laptop: `git clone git@github.com:za136/orthoagent.git && cd orthoagent &&
   uv sync --extra torch && scripts/verify.sh`.
2. T-011 accounts and secrets (RUNBOOK_CLOUD.md "One-time setup").
3. T-012: `scripts/kaggle/push.sh configs/fracture/cls_synth_gpu.yaml`, stop it mid-way, resume
   on Colab with the same config. Fix whatever breaks. Then update this file.

## Open questions for the human
- None blocking. Before T-030: confirm which local LLM runtime to install on the 16 GB laptop
  (Ollama is the simplest; llama.cpp gives more control).
