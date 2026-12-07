# HANDOFF: where we are

_Last updated: 2026-12-07 (session 3)._ Keep this short: current state, next task,
what is unverified. History goes in git and DECISIONS.md.

## State
- **Phase 0 complete** (T-001…T-009). **T-010, T-012 done; T-011 done except the Kaggle secret.**
- Dev machine is the 16 GB laptop (`zainstudio01`). `scripts/verify.sh` green: 40 tests + smoke.
- **First real cloud run (T-012)**, run `cls-synth-gpu-0744136a` in HF repo
  `Zainul123/orthoagent-runs` (private):
  - Colab T4 VM #1 trained to step 800 (checkpoint at 500 pushed), then `kill -9` + VM deleted.
  - Fresh Colab T4 VM #2 pulled step 500 from the Hub and resumed. The first resume crashed:
    `torch.set_rng_state` got a CUDA tensor (checkpoint loaded with `map_location=cuda`).
    Fixed in `core/rng.py` + regression test (commit `217d4eb`). Second resume ran to 3000.
  - Resumed losses match the pre-kill run to ~4 significant digits (fp16, non-deterministic
    cudnn); val at step 750 identical. Final val_auroc 1.0 (task is too easy: IDEAS P-9).
  - `meta.json` has segments from 2 hosts; Hub prune keeps the last 2 checkpoints. `HubStore`
    is now verified live.
- GPU runs go through the **`colab` CLI** from the laptop (D-011), now one command:
  `scripts/colab/launch.sh CONFIG` + `scripts/colab/ctl.sh peek|kill|stop SESSION` (P-8, done).
  Verified live on a T4: setup at the pushed SHA, Hub pull of step 3000, `STATUS FINISHED exit=0`.
  Gotcha found: legacy-tunnel `colab exec` hangs forever on most calls; the scripts use
  `--public-api` for exec only (RUNBOOK). Colab T4 = 2 vCPUs: torch warns that `num_workers: 4`
  is too many (input for T-013).
- **PR #1** (`fix/kaggle-optional-gh-token` → `main`): Kaggle launcher fixes + RNG fix + T-012
  docs. Open, waiting for the human's review/merge. Branch `feat/p8-colab-launcher` (P-8) is
  stacked on it: open its PR after #1 merges (or retarget).

## Unverified (written, never run against the real service)
- **Kaggle launcher live:** kernel `muhammadzainulabedin/oa-cls-synth-gpu-0744136a` was still
  `QUEUED` at 13:50 UTC 2026-12-07 (pushed 10:11). It runs SHA `3ece524`, which has the RNG bug.
  If it ever starts it pulls the finished run (step 3000) and crashes in `restore_rng`: harmless,
  but cancel it in the Kaggle UI. Still unverified: T4x2 DDP on real GPUs, Kaggle secrets.
- `OpenAICompatBackend` against a real Ollama/llama.cpp server.

## Next task
1. Human: review + merge PR #1; then PR for `feat/p8-colab-launcher`.
2. T-013 throughput lab on Colab (fp32/fp16/bf16, num_workers, channels_last, compile) using
   `scripts/colab/launch.sh`. Colab T4 VMs have only 2 vCPUs, so data loading will likely
   dominate: measure it. L4 was unavailable (HTTP 503) on 2026-12-07; retry it for bf16.
   Needs a design choice first: a `bench` CLI command (N steps, report images/s) vs. many
   short configs. A bench command is cheaper (one VM, many settings).

## Open questions for the human
- Before T-030: which local LLM runtime on the 16 GB laptop (Ollama simplest; llama.cpp more control).
