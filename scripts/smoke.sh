#!/usr/bin/env bash
# CPU end-to-end: train -> simulated preemption -> resume -> loss fell. ~20 s.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run orthoagent smoke "$@"
