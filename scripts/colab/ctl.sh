#!/usr/bin/env bash
# Control a run started by scripts/colab/launch.sh (P-8).
#   scripts/colab/ctl.sh peek SESSION [LINES]   tail /content/train.log + STATUS line
#   scripts/colab/ctl.sh kill SESSION           SIGKILL training (preemption test), VM stays up
#   scripts/colab/ctl.sh stop SESSION           release the VM (stops compute-unit burn)
set -euo pipefail
cd "$(dirname "$0")/../.."
# The legacy tunnel API hung on ~4 of 5 `colab exec` calls on 2026-12-07; the public API did not.
export COLAB_CLI_PUBLIC_API=${COLAB_CLI_PUBLIC_API:-1}
[[ $# -ge 2 ]] || { echo "usage: $0 peek|kill|stop SESSION [LINES]" >&2; exit 2; }
ACTION=$1; SESSION=$2
case $ACTION in
  peek) timeout 120 colab exec -s "$SESSION" -f scripts/colab/remote.py --env OA_ACTION=peek \
          --env "OA_TAIL=${3:-15}" ;;
  kill) timeout 120 colab exec -s "$SESSION" -f scripts/colab/remote.py --env OA_ACTION=kill ;;
  stop) colab stop -s "$SESSION" ;;
  *) echo "unknown action $ACTION (peek|kill|stop)" >&2; exit 2 ;;
esac
