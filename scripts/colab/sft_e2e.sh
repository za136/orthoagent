#!/usr/bin/env bash
# Runs ON a Colab GPU VM (T-034/T-035, D-019): QLoRA-fine-tune Gemma 4 E4B on our SFT data,
# export a q4_k_m GGUF, then evaluate base vs fine-tuned with scripts/colab/llm_eval.sh.
#   scripts/colab/launch.sh configs/fracture/fa_cls_r18.yaml --cmd shell --session oa-sft --gpu L4 \
#     --train-args "scripts/colab/sft_e2e.sh Zainul123/orthoagent-gemma4-e4b-sft 650 --per-scenario 20"
# Training resumes from the Hub after a lost VM (see train_gemma4_qlora.py); STEPS=0 skips it
# and exports the Hub's <OUT_REPO>-lora/final/. The GGUF goes to <OUT_REPO>-gguf; eval results
# are pushed by llm_eval.sh. Set SKIP_BASE=1 to skip the base-model eval.
# T-038: DATA_DIR (default v2) picks the SFT data folder, TAG (default gemma4-e4b-sft) the eval
# results folder (a new version needs a new TAG, or it overwrites the old results), and SFT_ARGS
# is passed to train_gemma4_qlora.py, e.g.
#   DATA_DIR=v3 TAG=gemma4-e4b-sft-v3 SKIP_BASE=1 SFT_ARGS="--max-seq 2560" \
#     scripts/colab/sft_e2e.sh Zainul123/orthoagent-gemma4-e4b-sft-v3 250 \
#     --stages xray,knee,combined --modes nothink --per-scenario 20
set -euo pipefail
export PYTHONUNBUFFERED=1  # loss lines reach the log as they happen (peek)
OUT_REPO=$1; STEPS=$2; shift 2
cd /content/orthoagent
# Unsloth's Colab install for Gemma 4 (from its Gemma4_(E4B)-Text notebook, 2026-12)
pip install -q sentencepiece protobuf "datasets==4.3.0" "huggingface_hub>=0.34.0" hf_transfer
pip install -q --no-deps unsloth_zoo bitsandbytes accelerate peft trl triton unsloth
pip install -q --no-deps transformers==5.5.0 "tokenizers>=0.22.0,<=0.23.0"
pip install -q "huggingface_hub>=1.5.0,<2.0"
pip install -q --no-deps --upgrade timm
# shellcheck disable=SC2086  # SFT_ARGS is a list of words on purpose
[[ "$STEPS" == 0 ]] || python scripts/sft/train_gemma4_qlora.py --out-repo "$OUT_REPO" \
  --max-steps "$STEPS" --data-dir "${DATA_DIR:-v2}" ${SFT_ARGS:-}
python scripts/sft/export_gguf.py --lora-repo "$OUT_REPO-lora" --out-repo "$OUT_REPO-gguf"
GG=$(ls /content/sft/gguf/*Q4_K_M.gguf | head -1)
echo "FINE-TUNED GGUF: $GG"
bash scripts/colab/llm_eval.sh "$(dirname "$GG")" "$(basename "$GG")" "${TAG:-gemma4-e4b-sft}" "$@"
[[ -n "${SKIP_BASE:-}" ]] || bash scripts/colab/llm_eval.sh unsloth/gemma-4-E4B-it-GGUF \
  gemma-4-E4B-it-UD-Q4_K_XL.gguf gemma4-e4b-base "$@"
echo "SFT_E2E_DONE"
