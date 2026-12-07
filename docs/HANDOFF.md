# HANDOFF: where we are

_Last updated: 2026-12-08 (session 5)._ Keep this short: current state, next task,
what is unverified. History goes in git and DECISIONS.md.

## State
- Branch `feat/t03x-llm-agent` (pushed) holds all session-5 work on top of `feat/t020-fracatlas`.
  Not merged to `main` yet: open a PR once the running jobs below are written up.
- **Module A, real data (T-020…T-025).** FracAtlas cache `data/fracatlas-448` (letterboxed
  448 px uint8 + masks + boxes), split D-013, mirrored privately at
  `Zainul123/orthoagent-data/fracatlas-448` (`ensure_cache` downloads it). `orthoagent
  prep-fracatlas` rebuilds it from the raw zip.
  - T-021 classifier resnet18 `fa-cls-r18-2ce8f816`: **test AUROC 0.889**, sens@spec90 0.78
    (docs/experiments/T-021.md, incl. region/view breakdown and the hardware-shortcut warning).
  - T-023 CenterNet (ours, `models/dense.py`) `fa-det-centernet-r18-b2c1ac65`: val AP50 0.386
    (0.440 on fractured images only), AUROC 0.89. Test scoring: `eval-model --split test`.
    YOLO baseline script: `scripts/baselines/yolo_fracatlas.{py,sh}` (not run yet).
  - T-024 U-Net seg and convnext_tiny classifier: running in the Colab T4 queue
    (session `oa-fa-cls-r18-2ce8f816`, order det → seg → convnext).
  - Agent on real images: `--dataset fracatlas --checkpoint runs/<cls> --threshold T
    [--detector runs/<det>]`. Angulation returns status UNAVAILABLE on real images (A-1 open).
- **Agent / LLM (T-030…T-033).**
  - T-030 done: MedGemma 2 E4B Q4 GGUF (unsloth, ungated) on llama.cpp b13056 works locally
    with tool calls (D-015), but at 3.5 tok/s with reasoning it is too slow for eval grids on CPU.
  - T-032 done: `orthoagent eval-scenarios`, 7 scenarios (standard, paraphrase, injection,
    tool_error, unknown_case, distractors, unavailable). Rule baseline passes all on synthetic.
  - T-031 running: `scripts/colab/llm_eval.sh` on a Colab **L4** (session `oa-llm`), reasoning
    on and off, synthetic + FracAtlas, 20 per scenario. Results in `/content/llm_eval/` on the VM:
    `colab download -s oa-llm /content/llm_eval/<file>` → `docs/experiments/T-031/`.
  - T-033 done in code: `orthoagent sft-data --n N [--dataset fracatlas --checkpoint ...]`
    (train-split cases, prompt/distractor pools disjoint from eval). Not pushed to the Hub yet.
- **Module B, knee (T-040…T-043).** OAIZIB-CM adapter + cache (`data/oaizib-u8`, 23 GB, split D-014),
  mirrored at `Zainul123/orthoagent-data/oaizib-u8`. Our 3D U-Net (`models/unet3d.py`), task
  `segmentation3d`, sliding-window inference, `orthoagent eval-knee` (Dice + thickness error vs
  manual labels). Cartilage thickness tool `tools/cartilage.py` (T-043, tested on synthetic shells).
  Config `configs/knee/seg3d_unet.yaml` (run `knee-seg3d-unet-3e9415e0`) **not trained yet**.
- **Colab:** one session per GPU type at a time (T4 and L4 ran together). `launch.sh` takes a
  comma-separated config queue and `--cmd shell` for scripts. Colab's own node server holds
  port 8080 on the VM: never serve there.

## Unverified / known issues
- Kaggle kernel `oa-cls-synth-gpu-0744136a` ended in ERROR (expected: old SHA with the RNG bug).
  Kaggle T4x2 DDP is still unverified live.
- Data loading caps the 2-vCPU T4 (GPU ~14% busy on FracAtlas). GPU augmentation = IDEAS P-10.
- Hardware shortcut: 97/99 FracAtlas images with metal are fractured (IDEAS A-x6).

## Next task
1. Collect T-031 results → `docs/experiments/T-031.md`. If base MedGemma < rule baseline on any
   scenario: push SFT data (T-033) to a private HF dataset and do T-034 QLoRA.
2. Train the knee model (L4 once free): `scripts/colab/launch.sh configs/knee/seg3d_unet.yaml
   --session oa-knee --gpu L4`; then `eval-knee --split test` → `docs/experiments/T-041.md`, and the
   T-042 memory table via `orthoagent bench --grid patch=... --grid checkpointing=0,1`.
3. After the T4 queue: test-score seg + convnext (`eval-model --split test`), run T-025
   `eval-agent --dataset fracatlas --checkpoint ... --detector ...`, run the YOLO baseline.
4. T-045 knee agent tools (segment_knee + cartilage_thickness) and its eval.

## Open questions for the human
- MedGemma safetensors (for QLoRA, T-034) are gated: accept the HAI-DEF terms on
  huggingface.co/google/medgemma-2-E4B-it with the account that owns the HF token, or we fine-tune
  from an ungated mirror.
