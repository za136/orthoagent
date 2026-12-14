#!/usr/bin/env bash
# Runs ON a Colab L4 (T-039, D-025): one round of rejection-sampling fine-tuning (ReST-EM / STaR).
#  1. Serve the student GGUF (default: SFT v3) with llama.cpp, nothink as it is evaluated, and
#     sample it at temperature TEMP on TRAIN cases with the train-only prompt pools (T-033): the
#     X-ray and the combined prompt x synthetic and FracAtlas, REPEATS runs per request, the
#     four cells at once (llama-server --parallel 4).
#  2. Keep the passing, re-gated, distinct runs, at most 2 per request (`orthoagent
#     sft-from-runs`), mixed into the teacher's data (BASE_DATA, default v3): dataset $ROUND in
#     the private SFT repo.
#  3. QLoRA from the base model on the mix (ReST-EM restarts every round from the base), about one
#     epoch; export a GGUF and evaluate it under every prompt (tag gemma4-e4b-$ROUND): sft_e2e.sh.
#   scripts/colab/launch.sh configs/fracture/fa_cls_r18.yaml --cmd shell --session oa-rft \
#     --gpu L4 --train-args "scripts/colab/rft.sh [KNOB=VALUE ...]"
# Knobs (arguments or env): ROUND (rft1), SCENARIOS (comma list; default all), PER_SCENARIO (20),
#   REPEATS (4), TEMP (0.8), STUDENT_REPO / STUDENT_FILE (the v3 GGUF), BASE_DATA (v3).
# Resumable: each sampled cell is pushed to <results repo>/rft/$ROUND/ and skipped on a new VM;
# the data build is deterministic; training resumes from the Hub; finished eval cells are skipped.
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/../.."
for kv in "$@"; do
  case ${kv%%=*} in
    ROUND|SCENARIOS|PER_SCENARIO|REPEATS|TEMP|STUDENT_REPO|STUDENT_FILE|BASE_DATA) export "${kv?}" ;;
    *) echo "unknown knob: $kv (ROUND SCENARIOS PER_SCENARIO REPEATS TEMP STUDENT_REPO STUDENT_FILE BASE_DATA)" >&2; exit 2 ;;
  esac
done
ROUND=${ROUND:-rft1}; SCENARIOS=${SCENARIOS:-}; PER=${PER_SCENARIO:-20}; REPEATS=${REPEATS:-4}
TEMP=${TEMP:-0.8}; BASE_DATA=${BASE_DATA:-v3}
STUDENT_REPO=${STUDENT_REPO:-Zainul123/orthoagent-gemma4-e4b-sft-v3-gguf}
STUDENT_FILE=${STUDENT_FILE:-gemma4-e4b-sft-Q4_K_M.gguf}
DATA_REPO=Zainul123/orthoagent-sft
RESULTS_REPO=${OA_RESULTS_REPO:-Zainul123/orthoagent-runs}
PORT=${OA_LLM_PORT:-8188}  # Colab's own node server already listens on 8080
CELLS=(xray-synthetic xray-fracatlas combined-synthetic combined-fracatlas)
OUT=/content/rft/$ROUND; mkdir -p "$OUT"
echo "=== RFT $ROUND: student $STUDENT_REPO/$STUDENT_FILE, T=$TEMP, $REPEATS x $PER per scenario"

push() {
  python -c "from huggingface_hub import upload_folder as u; u(repo_id='$RESULTS_REPO', folder_path='$OUT', path_in_repo='rft/$ROUND', commit_message='rft $ROUND samples', allow_patterns=['samples-*'])" \
    || echo "WARN: push of the samples failed (still in $OUT)"
}
python - <<PY || echo "WARN: could not fetch earlier samples of $ROUND"
import pathlib, shutil
from huggingface_hub import snapshot_download
d = snapshot_download("$RESULTS_REPO", allow_patterns=["rft/$ROUND/samples-*"])
for f in pathlib.Path(d, "rft", "$ROUND").glob("samples-*"):
    shutil.copy(f, "$OUT/" + f.name)
    print("earlier samples:", f.name)
PY

# ---- 1. sample the student (a cell is done when its summary JSON exists)
todo=()
for C in "${CELLS[@]}"; do
  if [[ -s "$OUT/samples-$C.json" ]]; then echo "=== skip $C: sampled earlier"; else todo+=("$C"); fi
done
if [[ ${#todo[@]} -gt 0 ]]; then
  bash scripts/colab/llama_install.sh
  python -c "from huggingface_hub import hf_hub_download as d; d('$STUDENT_REPO', '$STUDENT_FILE', local_dir='/content/models')"
  # A CPU fallback is silent and ~15x slower: insist on CUDA (see llm_eval.sh).
  export LD_LIBRARY_PATH="/content/llama:${LD_LIBRARY_PATH:-/usr/lib64-nvidia}"
  /content/llama/llama-server --list-devices 2>&1 | grep -q CUDA0 || { echo "llama.cpp sees no GPU"; exit 1; }
  pkill -x llama-server || true; sleep 2
  # 4 slots x 10k tokens: one per cell; nothink as the student is evaluated
  nohup /content/llama/llama-server -m "/content/models/$STUDENT_FILE" --jinja -c 40960 -ngl 99 \
    --port "$PORT" --host 127.0.0.1 -a oa-model --parallel 4 --reasoning-budget 0 \
    > "$OUT/server.log" 2>&1 &
  for _ in $(seq 120); do curl -sf "localhost:$PORT/health" >/dev/null && break; sleep 2; done
  curl -sf "localhost:$PORT/health" >/dev/null || { tail -30 "$OUT/server.log"; exit 1; }
  # Fetch the data caches once: four processes downloading the same cache would race.
  python -m orthoagent.cli eval-scenarios --backend rule --combined --dataset fracatlas \
    --data-root data/fracatlas-448 --split train --per-scenario 1 --scenarios standard >/dev/null
  LLM=(--backend openai --base-url "http://127.0.0.1:$PORT/v1" --model oa-model --temperature "$TEMP")
  SC=(); [[ -n "$SCENARIOS" ]] && SC=(--scenarios "$SCENARIOS")
  pids=()
  for C in "${todo[@]}"; do
    P=${C%%-*}; DS=${C#*-}; COMB=(); [[ $P == combined ]] && COMB=(--combined)
    # TRAIN cases and the train-only prompt pools: never the eval's cases or prompts
    python -m orthoagent.cli eval-scenarios "${LLM[@]}" "${COMB[@]}" "${SC[@]}" \
      --dataset "$DS" --data-root data/fracatlas-448 --split train --pool 0 --prompts train \
      --repeats "$REPEATS" --with-tools --per-scenario "$PER" --seed 39 \
      --out "$OUT/samples-$C.jsonl" --summary "$OUT/samples-$C.json" > "$OUT/samples-$C.log" 2>&1 &
    pids+=($!)
  done
  # A heartbeat in the job log (autostop calls a silent log STALLED). Wait on the cells only:
  # a bare `wait` would also wait for the server and the heartbeat, for ever.
  ( while sleep 300; do echo "=== sampled rows so far: $(cat "$OUT"/samples-*.jsonl 2>/dev/null | wc -l)"; done ) &
  hb=$!
  fail=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then echo "=== sampled ${todo[$i]}"; else
      fail=1; echo "=== sampling ${todo[$i]} FAILED:"; tail -20 "$OUT/samples-${todo[$i]}.log"; fi
  done
  kill "$hb" || true
  pkill -x llama-server || true
  push
  [[ $fail == 0 ]] || exit 1
fi
for C in "${CELLS[@]}"; do
  python -c "import json; d = json.load(open('$OUT/samples-$C.json')); print('$C', {k: v['pass_rate'] for k, v in d['scenarios'].items()})"
done

# ---- 2. the round's data: filtered samples mixed into the teacher's data (deterministic)
python - <<PY
from huggingface_hub import snapshot_download
snapshot_download("$DATA_REPO", repo_type="dataset", local_dir="/content/sft-data",
                  allow_patterns=["$BASE_DATA/train.jsonl", "$BASE_DATA/val.jsonl"])
PY
python -m orthoagent.cli sft-from-runs --rows "$OUT"/samples-*.jsonl --out "/content/sft-data/$ROUND" \
  --base-data "/content/sft-data/$BASE_DATA" --max-per-request 2 --seed 39
python -c "from huggingface_hub import upload_folder as u; u(repo_id='$DATA_REPO', repo_type='dataset', folder_path='/content/sft-data/$ROUND', path_in_repo='$ROUND', commit_message='T-039 $ROUND: $BASE_DATA + filtered student samples')"
N=$(python -c "import json; print(json.load(open('/content/sft-data/$ROUND/stats.json'))['train'])")
STEPS=$(( (N + 7) / 8 ))  # one epoch at batch 2 x accumulation 4
echo "=== $ROUND: $N training conversations -> $STEPS steps"

# ---- 3. QLoRA from the base model, GGUF, eval under every prompt
DATA_DIR=$ROUND TAG=gemma4-e4b-$ROUND SKIP_BASE=1 SFT_ARGS="--max-seq 2560" \
  bash scripts/colab/sft_e2e.sh "Zainul123/orthoagent-gemma4-e4b-$ROUND" "$STEPS" \
  --stages xray,knee,combined --modes nothink --per-scenario 20
echo "RFT_DONE $ROUND"
