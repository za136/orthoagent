#!/usr/bin/env bash
# Launch a training config on a Colab GPU from the laptop (P-8, D-011).
#   scripts/colab/launch.sh CONFIG.yaml[,CONFIG2.yaml,...] [--gpu T4|L4|G4|H100|A100] [--session NAME]
#                           [--train-args "..."]
#   Several comma-separated configs run one after another on the same VM (Colab allows one GPU
#   session at a time); the session is named after the first config's run id.
#                           [--cmd train|bench]   (bench: T-013 throughput grid, args via --train-args)
# Then:  scripts/colab/ctl.sh peek|kill|stop SESSION
# Needs: `uv tool install google-colab-cli` (authed: first use opens a browser) and a
#        Hugging Face token in ~/.cache/huggingface/token (`hf auth login`).
# Like Kaggle, Colab runs a COMMITTED + PUSHED commit, never your working tree. Training runs
# detached on the VM; the VM keeps burning compute units until `ctl.sh stop`.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $# -ge 1 ]] || { echo "usage: $0 CONFIG.yaml [--gpu T4] [--session NAME] [--train-args ARGS]" >&2; exit 2; }
CONFIG=$1; shift
GPU=T4; SESSION=""; TRAIN_ARGS=""; CMD=train
while [[ $# -gt 0 ]]; do
  case $1 in
    --gpu) GPU=$2; shift 2 ;;
    --session) SESSION=$2; shift 2 ;;
    --train-args) TRAIN_ARGS=$2; shift 2 ;;
    --cmd) CMD=$2; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
IFS=, read -ra CONFIGS <<< "$CONFIG"
for c in "${CONFIGS[@]}"; do [[ -f "$c" ]] || { echo "no such config: $c" >&2; exit 2; }; done
command -v colab >/dev/null || { echo "colab CLI missing: uv tool install google-colab-cli" >&2; exit 1; }
TOKEN=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}
[[ -s "$TOKEN" ]] || { echo "no HF token at $TOKEN: run 'hf auth login'" >&2; exit 1; }
git diff --quiet HEAD -- || { echo "uncommitted changes: commit and push first" >&2; exit 2; }
SHA=$(git rev-parse HEAD)
git fetch --quiet origin
[[ -n "$(git branch -r --contains "$SHA")" ]] || { echo "commit $SHA not pushed" >&2; exit 2; }

REPO=$(gh repo view --json nameWithOwner -q .nameWithOwner)
RUN=$(uv run orthoagent run-id --config "${CONFIGS[0]}")
SESSION=${SESSION:-$(echo "oa-$RUN" | tr 'A-Z_.' 'a-z--')}
REMOTE=scripts/colab/remote.py
# exec goes through the public API: the legacy tunnel hung on 4 of 5 execs (2026-12-07). The
# public API answers 403 to new/sessions for this account, so only exec uses it.

if colab sessions 2>&1 | grep -qw -- "$SESSION"; then
  echo "reusing running session $SESSION"
else
  colab new -s "$SESSION" --gpu "$GPU" ||
    { echo "colab new failed (HTTP 503 = no $GPU capacity: retry or use --gpu T4)" >&2; exit 1; }
fi
colab upload -s "$SESSION" "$TOKEN" /content/.hf_token
# An exec's reply can be lost: "Connection was lost", or no reply at all while the CLI waits out
# its whole timeout (both 2026-12-10, while the VM was idle). So every exec here is short and
# retried. Setup is idempotent (clone once, fetch, checkout, pip install).
for try in 1 2 3; do
  timeout 420 colab --public-api exec -s "$SESSION" -f "$REMOTE" --timeout 360 \
    --env OA_ACTION=setup --env "OA_REPO=$REPO" --env "OA_SHA=$SHA" && break
  [[ $try -lt 3 ]] || { echo "setup failed 3 times in $SESSION" >&2; exit 1; }
  echo "setup exec failed (try $try): retrying"
  timeout 90 colab --no-public-api sessions >/dev/null 2>&1 || true; sleep 15
done
# A failed launch exec says nothing about the job, so ask the VM: RUNNING = it started; IDLE (no
# log) = the launch never ran there, so retry it. A retry of a launch that did run is refused
# with "a run is already going", which also means it started.
started() { scripts/colab/ctl.sh peek "$SESSION" 3 2>/dev/null | grep -q "STATUS RUNNING"; }
for try in 1 2 3; do
  out=$(timeout 240 colab --public-api exec -s "$SESSION" -f "$REMOTE" --timeout 180 \
    --env OA_ACTION=launch --env "OA_SHA=$SHA" --env "OA_CONFIG=$CONFIG" \
    --env "OA_TRAIN_ARGS=$TRAIN_ARGS" --env "OA_CMD=$CMD" 2>&1) && { echo "$out"; break; }
  echo "$out" | tail -n 5
  if grep -q "a run is already going" <<< "$out"; then echo "the job is running in $SESSION"; break; fi
  sleep 20
  if started; then echo "the launch exec failed, but the job is running in $SESSION"; break; fi
  [[ $try -lt 3 ]] || { echo "launch failed in $SESSION" >&2; exit 1; }
  echo "no job in $SESSION after launch try $try: retrying"
done
echo
echo "$CMD of $RUN at ${SHA:0:7} launched in session $SESSION ($GPU)."
echo "  scripts/colab/ctl.sh peek $SESSION     # tail log; STATUS RUNNING|FINISHED|FAILED|IDLE"
echo "  scripts/colab/ctl.sh stop $SESSION     # ALWAYS when done: idle VMs burn units"
echo "Re-running this command on a new VM resumes the run from the HF Hub checkpoint."
