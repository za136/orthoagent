#!/usr/bin/env bash
# Runs ON a Colab GPU VM (T-042): 3D U-Net memory/throughput grid -> Hub.
#   scripts/colab/launch.sh configs/knee/seg3d_unet.yaml --cmd shell --session oa-bench --gpu T4 \
#     --train-args "scripts/colab/bench3d.sh T4"
set -euo pipefail
GPU=${1:-gpu}
cd /content/orthoagent
python -c "from orthoagent.data.oaizib import ensure_cache as e; e('data/oaizib-u8', 'Zainul123/orthoagent-data/oaizib-u8')"
OUT=/content/bench3d-$GPU.jsonl
python -m orthoagent.cli bench --config configs/knee/seg3d_unet.yaml --steps 20 --warmup 5 \
  --grid precision=fp32,fp16 --grid patch=48x96x96,64x128x128,80x160x160 \
  --grid batch_size=1,2 --grid checkpointing=0,1 --out "$OUT" | tee "/content/bench3d-$GPU.md"
python -c "from huggingface_hub import upload_file as u; [u(path_or_fileobj=f, path_in_repo='bench/'+f.split('/')[-1], repo_id='${OA_RESULTS_REPO:-Zainul123/orthoagent-runs}') for f in ('$OUT', '/content/bench3d-$GPU.md')]"
