#!/usr/bin/env bash
# Colab wrapper (T-023 baseline): install ultralytics, fetch the cache, train + score YOLO.
#   scripts/colab/launch.sh configs/fracture/fa_cls_r18.yaml --cmd shell --session oa-yolo \
#     --train-args "scripts/baselines/yolo_fracatlas.sh yolo11s.pt 80"
set -euo pipefail
MODEL=${1:-yolo11s.pt}; EPOCHS=${2:-80}
pip install -q ultralytics
python -c "from orthoagent.data.fracatlas import ensure_cache as e; e('data/fracatlas-448', 'Zainul123/orthoagent-data/fracatlas-448')"
python scripts/baselines/yolo_fracatlas.py --cache data/fracatlas-448 --out /content/yolo --model "$MODEL" --epochs "$EPOCHS"
# the VM is temporary: keep the numbers on the Hub
python -c "from huggingface_hub import upload_file as u; u(path_or_fileobj='/content/yolo/results.json', path_in_repo='baselines/yolo-fracatlas-$MODEL-$EPOCHS/results.json', repo_id='${OA_RESULTS_REPO:-Zainul123/orthoagent-runs}')"
