#!/usr/bin/env bash
# Control a run started by scripts/colab/launch.sh (P-8).
#   scripts/colab/ctl.sh peek SESSION [LINES]   tail /content/train.log + STATUS line
#   scripts/colab/ctl.sh kill SESSION           SIGKILL training (preemption test), VM stays up
#   scripts/colab/ctl.sh stop SESSION           release the VM (stops compute-unit burn)
#   scripts/colab/ctl.sh autostop SESSION [MIN] poll every MIN minutes (default 5); when the job
#                                               has FINISHED, FAILED or STALLED (no log write for
#                                               OA_STALL_MIN, default 60 min: hung), stop the VM.
#                                               Run it in the background on the laptop: an idle VM
#                                               still burns units (two idle VMs ran out the clock
#                                               on 2026-12-08).
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $# -ge 2 ]] || { echo "usage: $0 peek|kill|stop|autostop SESSION [LINES|MIN]" >&2; exit 2; }
ACTION=$1; SESSION=$2
# exec via the public API: see launch.sh.
case $ACTION in
  peek) timeout 120 colab --public-api exec -s "$SESSION" -f scripts/colab/remote.py --env OA_ACTION=peek \
          --env "OA_TAIL=${3:-15}" --env "OA_STALL_MIN=${OA_STALL_MIN:-60}" ;;
  kill) timeout 120 colab --public-api exec -s "$SESSION" -f scripts/colab/remote.py --env OA_ACTION=kill ;;
  stop) colab stop -s "$SESSION" ;;
  autostop)
    misses=0
    while true; do
      sleep "$(( ${3:-5} * 60 ))"
      st=$("$0" peek "$SESSION" 1 2>/dev/null | grep -oE "STATUS [A-Z]+" | tail -1 || true)
      echo "$(date -Is) $SESSION ${st:-no answer}"
      case $st in
        "STATUS FINISHED"|"STATUS FAILED"|"STATUS STALLED") colab stop -s "$SESSION"; exit 0 ;;
        "STATUS RUNNING") misses=0 ;;
        # the VM is gone or unreachable: after 6 misses in a row, make sure it is released
        *) misses=$((misses + 1)); [[ $misses -lt 6 ]] || { colab stop -s "$SESSION" || true; exit 1; } ;;
      esac
    done ;;
  *) echo "unknown action $ACTION (peek|kill|stop|autostop)" >&2; exit 2 ;;
esac
