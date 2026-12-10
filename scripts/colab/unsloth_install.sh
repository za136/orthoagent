#!/usr/bin/env bash
# Runs ON a Colab GPU VM: Unsloth's install for Gemma 4 (from its Gemma4_(E4B)-Text notebook,
# 2026-12), shared by every job that trains or merges a LoRA (sft_e2e.sh, t035_bf16.sh): one
# place for the version pins.
set -euo pipefail
pip install -q sentencepiece protobuf "datasets==4.3.0" "huggingface_hub>=0.34.0" hf_transfer
pip install -q --no-deps unsloth_zoo bitsandbytes accelerate peft trl triton unsloth
pip install -q --no-deps transformers==5.5.0 "tokenizers>=0.22.0,<=0.23.0"
pip install -q "huggingface_hub>=1.5.0,<2.0"
pip install -q --no-deps --upgrade timm
