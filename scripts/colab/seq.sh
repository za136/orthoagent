#!/usr/bin/env bash
# Runs ON a Colab GPU VM: several repo scripts one after another on one VM (Colab gives one
# session per GPU type, so a second job would otherwise wait for a new VM and its setup).
#   scripts/colab/launch.sh CONFIG --cmd shell --session oa-llm --gpu L4 --train-args \
#     "scripts/colab/seq.sh 'scripts/colab/llm_eval.sh REPO FILE TAG1 ...' 'scripts/colab/llm_eval.sh ...'"
# Each argument is one script + its arguments. Continues after a failure; exits non-zero if any
# step failed (so autostop reports FAILED, and the log says which step).
set -uo pipefail
rc=0
for c in "$@"; do
  echo "=== SEQ start: $c"
  eval "bash $c" || { r=$?; rc=$r; echo "=== SEQ failed ($r): $c"; }
done
exit $rc
