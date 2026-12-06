#!/usr/bin/env bash
# THE done-check. Run before every commit and push. Exit 0 = safe to ship.
#   scripts/verify.sh        lint + format check + full test suite (incl. 2-rank DDP on CPU)
#   scripts/verify.sh -q     skip the slow DDP test
set -euo pipefail
cd "$(dirname "$0")/.."
uv run ruff check src tests
uv run ruff format --check src tests
if [[ "${1:-}" == "-q" ]]; then
  uv run pytest -q -k "not ddp"
else
  uv run pytest -q
fi
uv run orthoagent smoke
echo "verify: OK"
