#!/usr/bin/env bash
# Runs ON a Colab L4 (T-035): does 4-bit quantization cost accuracy? Merge a LoRA we serve into
# the bf16 base, convert to a bf16 GGUF (no quantization), and run the same eval grid as its
# Q4_K_M twin, under tag <TAG>-bf16. Compare with `llm_table.py <TAG> <TAG>-bf16`.
#   scripts/colab/launch.sh configs/fracture/fa_cls_r18.yaml --cmd shell --session oa-t035 \
#     --gpu L4 --train-args "scripts/colab/t035_bf16.sh Zainul123/orthoagent-gemma4-e4b-sft-v3-lora gemma4-e4b-sft-v3"
# The GGUF (~16 GB) stays on the VM. A lost VM redoes the merge; finished eval cells are skipped.
set -euo pipefail
export PYTHONUNBUFFERED=1
LORA=$1; TAG=$2; shift 2
cd "$(dirname "$0")/../.."
bash scripts/colab/unsloth_install.sh
python scripts/sft/export_gguf.py --lora-repo "$LORA" --out-repo none --quant none \
  --name gemma4-e4b-sft --work /content/sft
bash scripts/colab/llm_eval.sh /content/sft gemma4-e4b-sft-bf16.gguf "$TAG-bf16" \
  --stages xray,knee,combined --modes nothink --per-scenario 20 "$@"
echo "T035_DONE $TAG-bf16"
