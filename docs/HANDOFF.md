# HANDOFF: where we are

_Last updated: 2026-12-07 (session 4)._ Keep this short: current state, next task,
what is unverified. History goes in git and DECISIONS.md.

## State
- **Phase 0 complete** (T-001…T-009). **T-010, T-012, T-013 (T4) done; T-011 done except the Kaggle secret.**
- Dev machine is the 16 GB laptop (`zainstudio01`). `scripts/verify.sh` green: 54 tests + smoke.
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
- PRs #1 (T-012) and #2 (P-8 Colab launcher) are merged into `main`.
- **T-013 throughput lab** (`docs/experiments/T-013.md`): new `orthoagent bench` (loader /
  compute-only / end-to-end images/s per settings variant) and train options `channels_last`,
  `compile` (hashed only when set, D-012: old run ids unchanged). On a Colab T4: GPU ceiling
  ~950 img/s (fp16 + channels_last), but training gets only ~300 img/s because CPU rendering of
  synthetic X-rays is the bottleneck (2 vCPUs). Winners in `configs/fracture/cls_synth_gpu_t4.yaml`.
  `launch.sh --cmd bench` runs the grid on Colab.

## Unverified (written, never run against the real service)
- **Kaggle launcher live:** kernel `muhammadzainulabedin/oa-cls-synth-gpu-0744136a` was still
  `QUEUED` at 13:50 UTC 2026-12-07 (pushed 10:11). It runs SHA `3ece524`, which has the RNG bug.
  If it ever starts it pulls the finished run (step 3000) and crashes in `restore_rng`: harmless,
  but cancel it in the Kaggle UI. Still unverified: T4x2 DDP on real GPUs, Kaggle secrets.
- `OpenAICompatBackend` against a real Ollama/llama.cpp server.

## Next task
1. T-020 FracAtlas adapter. Fold in IDEAS P-10: store images pre-resized as uint8 arrays so the
   2-vCPU Colab VMs can feed the GPU (T-013 showed the GPU idles ~2/3 of the time otherwise).
2. T-013 leftovers when hardware allows: bf16 on L4/A100 (both HTTP 503 on 2026-12-07) and
   1 vs 2 GPUs on Kaggle T4x2. Same `bench` grid; append rows to `docs/experiments/T-013.md`.

## Open questions for the human
- Before T-030: which local LLM runtime on the 16 GB laptop (Ollama simplest; llama.cpp more control).
