#!/usr/bin/env bash
# Runs ON a Colab GPU VM (T-031): llama.cpp CUDA server + `orthoagent eval-scenarios` for one GGUF.
#   bash scripts/colab/llm_eval.sh MODEL_REPO MODEL_FILE TAG [--stages xray,knee,combined]
#        [--modes think,nothink] [EVAL_ARGS...]
# Launched by: scripts/colab/launch.sh CONFIG --cmd shell --session oa-llm \
#     --train-args "scripts/colab/llm_eval.sh unsloth/medgemma-2-E4B-it-GGUF medgemma-2-E4B-it-UD-Q4_K_XL.gguf base"
# Results: /content/llm_eval/<TAG>-<think|nothink>-<dataset>.{jsonl,json} + rule-fracatlas.json;
# also pushed to the HF Hub: <OA_RESULTS_REPO>/llm_eval/<TAG>/ after every step (only this TAG's
# files: one VM may run several tags into the same $OUT).
# MODEL_REPO may be a local directory (a GGUF we exported in T-035) instead of an HF repo.
set -euo pipefail
PORT=${OA_LLM_PORT:-8188}  # Colab's own node server already listens on 8080
REPO=$1; FILE=$2; TAG=$3; shift 3
# Optional: --stages xray,knee,combined (default xray; knee/combined download the OAIZIB cache)
# and --modes think,nothink (default both), in this order or the other.
STAGES=xray; MODES=think,nothink
while [[ ${1:-} == --stages || ${1:-} == --modes ]]; do
  if [[ $1 == --stages ]]; then STAGES=$2; else MODES=$2; fi; shift 2
done
has() { [[ ",$STAGES," == *",$1,"* ]]; }
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=/content/llm_eval; mkdir -p "$OUT"
# Results live on the VM only until pushed: push after every step (a VM was lost on 2026-12-08).
RESULTS_REPO=${OA_RESULTS_REPO:-Zainul123/orthoagent-runs}
push() {
  python -c "from huggingface_hub import upload_folder as u; u(repo_id='$RESULTS_REPO', folder_path='$OUT', path_in_repo='llm_eval/$TAG', commit_message='llm_eval $TAG', allow_patterns=['$TAG-*', 'server-$TAG-*', 'rule-*'])" \
    || echo "WARN: push to $RESULTS_REPO failed (results still in $OUT)"
}
# Resume after a lost VM (2026-12-10): fetch this TAG's finished cells from the Hub and skip
# them. A cell counts as finished when its summary JSON exists (written at the cell's end).
python - <<PY || echo "WARN: could not fetch earlier results of $TAG"
import pathlib, shutil
from huggingface_hub import snapshot_download
d = snapshot_download("$RESULTS_REPO", allow_patterns=["llm_eval/$TAG/$TAG-*"])
for f in pathlib.Path(d, "llm_eval", "$TAG").glob("$TAG-*"):
    shutil.copy(f, "$OUT/" + f.name)
    print("earlier result:", f.name)
PY
done_() { [[ -s "$OUT/$1.json" ]] && echo "=== skip $1: done earlier"; }
bash "$HERE/llama_install.sh"
cd /content
if [[ -d "$REPO" ]]; then MODEL="$REPO/$FILE"; else
  python -c "from huggingface_hub import hf_hub_download as d; print(d('$REPO','$FILE',local_dir='/content/models'))"
  MODEL=/content/models/$FILE
fi
# A CPU fallback is silent and ~15x slower (the server log doesn't name devices): insist on CUDA.
export LD_LIBRARY_PATH="/content/llama:${LD_LIBRARY_PATH:-/usr/lib64-nvidia}"
/content/llama/llama-server --list-devices 2>&1 | grep -q CUDA0 || { echo "llama.cpp sees no GPU"; exit 1; }
cd /content/orthoagent
if has xray; then
  python -m orthoagent.cli eval-scenarios --backend rule --dataset fracatlas \
    --data-root data/fracatlas-448 --summary "$OUT/rule-fracatlas.json" "$@" > /dev/null
  push
fi
# Two variants: the model's default (it reasons before answering) and reasoning disabled.
for V in "think|" "nothink|--reasoning-budget 0"; do
  NAME=${V%%|*}; EXTRA=${V#*|}
  [[ ",$MODES," == *",$NAME,"* ]] || continue
  pkill -x llama-server || true; sleep 2
  # shellcheck disable=SC2086
  nohup /content/llama/llama-server -m "$MODEL" --jinja -c 16384 \
    -ngl 99 --port "$PORT" --host 127.0.0.1 -a oa-model --parallel 1 $EXTRA \
    > "$OUT/server-$TAG-$NAME.log" 2>&1 &
  for _ in $(seq 120); do curl -sf localhost:$PORT/health >/dev/null && break; sleep 2; done
  curl -sf localhost:$PORT/health >/dev/null || { tail -30 "$OUT/server-$TAG-$NAME.log"; exit 1; }
  LLM=(--backend openai --base-url "http://127.0.0.1:$PORT/v1" --model oa-model)
  if has xray; then
    for DS in synthetic fracatlas; do
      done_ "$TAG-$NAME-$DS" && continue
      python -m orthoagent.cli eval-scenarios "${LLM[@]}" --dataset "$DS" \
        --data-root data/fracatlas-448 -v \
        --out "$OUT/$TAG-$NAME-$DS.jsonl" --summary "$OUT/$TAG-$NAME-$DS.json" "$@" || true
      push
    done
  fi
  if has knee && ! done_ "$TAG-$NAME-knee"; then  # Module B agent, manual-label segmenter
    python -m orthoagent.cli eval-knee-agent "${LLM[@]}" --n 20 \
      --out "$OUT/$TAG-$NAME-knee.jsonl" --summary "$OUT/$TAG-$NAME-knee.json" || true
    push
  fi
  if has combined; then  # T-046: both modules' tools on offer, combined prompt
    done_ "$TAG-$NAME-combined-fracatlas" || {
      python -m orthoagent.cli eval-scenarios "${LLM[@]}" --combined --dataset fracatlas \
        --data-root data/fracatlas-448 -v --out "$OUT/$TAG-$NAME-combined-fracatlas.jsonl" \
        --summary "$OUT/$TAG-$NAME-combined-fracatlas.json" "$@" || true
      push; }
    done_ "$TAG-$NAME-combined-knee" || {
      python -m orthoagent.cli eval-knee-agent "${LLM[@]}" --combined --n 20 \
        --out "$OUT/$TAG-$NAME-combined-knee.jsonl" \
        --summary "$OUT/$TAG-$NAME-combined-knee.json" || true
      push; }
  fi
done
echo "LLM_EVAL_DONE $TAG"
