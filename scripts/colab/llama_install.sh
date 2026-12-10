#!/usr/bin/env bash
# Runs ON a Colab GPU VM: the pinned llama.cpp release, CUDA binaries -> /content/llama
# (llama-server, llama-quantize, ...). With --src also its source at the same tag ->
# /content/llama.cpp (convert_hf_to_gguf.py + gguf-py, for T-035's GGUF export).
# Idempotent; used by llm_eval.sh and export_gguf.py.
set -euo pipefail
B=b13056  # llama.cpp release; Colab driver 580 / CUDA 13 runs the cuda-12.8 build (2026-12-07)
cd /content
if [[ ! -f /content/llama/.ok-$B ]]; then
  for f in "llama-$B-bin-ubuntu-cuda-12.8-x64.tar.gz" "cudart-llama-$B-bin-ubuntu-cuda-12.8-x64.tar.gz"; do
    wget -q "https://github.com/ggml-org/llama.cpp/releases/download/$B/$f"
    mkdir -p /content/llama-x && tar xzf "$f" -C /content/llama-x
  done
  # keep symlinks (libllama-common.so.1 -> ...): copying regular files only broke the loader
  mkdir -p /content/llama && find /content/llama-x \( -type f -o -type l \) -exec cp -P {} /content/llama/ \;
  touch "/content/llama/.ok-$B"
fi
if [[ ${1:-} == --src && ! -f /content/llama.cpp/.ok-$B ]]; then
  rm -rf /content/llama.cpp
  git clone -q --depth 1 --branch "$B" https://github.com/ggml-org/llama.cpp /content/llama.cpp
  touch "/content/llama.cpp/.ok-$B"
fi
