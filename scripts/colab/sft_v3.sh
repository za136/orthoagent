#!/usr/bin/env bash
# T-038 (D-025): SFT v3 end to end on a Colab L4. QLoRA Gemma 4 E4B for 250 steps (1 epoch of
# the 1,900 v3 training conversations at 2 x 4), export a GGUF, then evaluate it under every
# prompt it may be served with (X-ray-only, knee, combined; nothink). Results go to
# llm_eval/gemma4-e4b-sft-v3/; v2 (gemma4-e4b-sft) and base stay untouched.
#   scripts/colab/launch.sh configs/fracture/fa_cls_r18.yaml --cmd shell --session oa-sft3 \
#     --gpu L4 --train-args "scripts/colab/sft_v3.sh"
# max-seq 2560: random 32-character call ids make the knee MRI conversations ~200 tokens longer.
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA_DIR=v3 TAG=gemma4-e4b-sft-v3 SKIP_BASE=1 SFT_ARGS="--max-seq 2560" \
  bash scripts/colab/sft_e2e.sh Zainul123/orthoagent-gemma4-e4b-sft-v3 250 \
  --stages xray,knee,combined --modes nothink --per-scenario 20
