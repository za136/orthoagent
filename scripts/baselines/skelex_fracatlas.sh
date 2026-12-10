#!/usr/bin/env bash
# T-022 research-only baseline (D-024): fine-tune SKELEX on FracAtlas with our trainer, score val
# and test with eval-model, and upload ONLY the metrics (SKELEX is CC BY-NC-ND: the fine-tuned
# weights stay on the VM and die with it). Runs ON a Colab GPU VM:
#   scripts/colab/launch.sh configs/fracture/fa_cls_skelex.yaml --cmd shell --gpu T4 \
#     --session oa-skelex --train-args "scripts/baselines/skelex_fracatlas.sh"
set -euo pipefail
cd "$(dirname "$0")/../.."
python -c "import transformers" 2>/dev/null || pip install -q "transformers>=4.50"
CFG=configs/fracture/fa_cls_skelex.yaml
RUN=$(python -m orthoagent.cli run-id --config "$CFG")
python -m orthoagent.cli train --config "$CFG" --output-root /content/runs
OUT=/content/skelex; mkdir -p "$OUT"
for SPLIT in val test; do
  python -m orthoagent.cli eval-model --run "/content/runs/$RUN" --split "$SPLIT" \
    --out "$OUT/$SPLIT.jsonl" --summary "$OUT/$SPLIT.json"
done
cp "/content/runs/$RUN/metrics.jsonl" "/content/runs/$RUN/config.yaml" "$OUT/"
python -c "from huggingface_hub import upload_folder as u; u(repo_id='${OA_RESULTS_REPO:-Zainul123/orthoagent-runs}', folder_path='$OUT', path_in_repo='baselines/skelex-fracatlas/$RUN', commit_message='SKELEX baseline metrics (no weights, D-024)')"
echo "SKELEX_DONE $RUN"
