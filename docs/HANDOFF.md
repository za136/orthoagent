# HANDOFF: where we are

_Last updated: 2026-12-07 (session 2)._ Keep this short: current state, next task,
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
- GPU runs now go through the **`colab` CLI** from the laptop (D-011, RUNBOOK "Launch on Colab
  from the laptop"). The ad-hoc setup/launch/peek scripts were not committed: IDEAS P-8.
- Branch `fix/kaggle-optional-gh-token` holds the Kaggle launcher fixes + the RNG fix + these
  docs. Not merged to `main` yet.

## Unverified (written, never run against the real service)
- **Kaggle launcher live:** kernel `muhammadzainulabedin/oa-cls-synth-gpu-0744136a` was still
  `QUEUED` at 13:50 UTC 2026-12-07 (pushed 10:11). It runs SHA `3ece524`, which has the RNG bug.
  If it ever starts it pulls the finished run (step 3000) and crashes in `restore_rng`: harmless,
  but cancel it in the Kaggle UI. Still unverified: T4x2 DDP on real GPUs, Kaggle secrets.
- `OpenAICompatBackend` against a real Ollama/llama.cpp server.

## Next task
1. Merge the branch to `main` (PR), after review.
2. T-013 throughput lab on Colab (fp32/fp16/bf16, num_workers, channels_last, compile). Colab
   T4 VMs have only 2 vCPUs, so data loading will likely dominate: measure it. L4 was
   unavailable (HTTP 503) on 2026-12-07; retry it for bf16.
3. Optionally P-8 (`scripts/colab/launch.sh`) first, so T-013 runs are one command each.

## Open questions for the human
- Before T-030: which local LLM runtime on the 16 GB laptop (Ollama simplest; llama.cpp more control).
