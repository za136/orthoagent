#!/usr/bin/env bash
# Runs ON a Colab GPU VM (T-041, T-045): score a trained knee 3D U-Net -> Hub knee_eval/<RUN>/.
# One volume takes >9 min on a laptop CPU (2026-12-09), so this belongs on a GPU.
#   scripts/colab/launch.sh configs/knee/seg3d_unet.yaml --cmd shell --session oa-knee-eval \
#     --gpu T4 --train-args "scripts/colab/knee_eval.sh knee-seg3d-unet-3e9415e0 [bench]"
# bench: also run scripts/colab/bench3d.sh T4 (T-042) on the same VM afterwards.
set -euo pipefail
export PYTHONUNBUFFERED=1
RUN=$1; THEN=${2:-}
REPO=${OA_RESULTS_REPO:-Zainul123/orthoagent-runs}
cd /content/orthoagent
python -c "from orthoagent.data.oaizib import ensure_cache as e; e('data/oaizib-u8', 'Zainul123/orthoagent-data/oaizib-u8')"
python -c "from huggingface_hub import snapshot_download as d; d('$REPO', allow_patterns=['$RUN/*', '$RUN/**'], local_dir='/content/runs')"
OUT=/content/knee_eval/$RUN; mkdir -p "$OUT"
push() { python -c "from huggingface_hub import upload_folder as u; u(folder_path='$OUT', path_in_repo='knee_eval/$RUN', repo_id='$REPO')"; }
for SPLIT in val test; do
  python -m orthoagent.cli eval-knee --run "/content/runs/$RUN" --split $SPLIT \
    --data-root data/oaizib-u8 --out "$OUT/seg-$SPLIT.jsonl" --summary "$OUT/seg-$SPLIT.json"
  push
done
python -m orthoagent.cli eval-knee-agent --n 0 --split test --segmenter "/content/runs/$RUN" \
  --device cuda --out "$OUT/agent-test.jsonl" --summary "$OUT/agent-test.json"
push
echo "KNEE_EVAL_DONE"
[[ "$THEN" != bench ]] || bash scripts/colab/bench3d.sh T4
