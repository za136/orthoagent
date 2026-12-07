#!/usr/bin/env bash
# Launch a training config on Kaggle from the laptop.
#   scripts/kaggle/push.sh configs/fracture/cls_synth_gpu.yaml
# Needs: `uv tool install kaggle --with six` + a Kaggle API token: either ~/.kaggle/access_token
#        (new KGAT_ tokens) or the legacy ~/.kaggle/kaggle.json (Kaggle -> Settings -> API),
#        HF_TOKEN as a Kaggle secret. Secrets only reach versions run from the Kaggle editor
#        ("Save & Run All"), not CLI-pushed ones: see docs/RUNBOOK_CLOUD.md.
# Kaggle runs a COMMITTED + PUSHED commit, never your working tree: that is what makes runs
# reproducible and resumable from any machine.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $# -ge 1 ]] || { echo "usage: $0 CONFIG.yaml" >&2; exit 2; }
CONFIG=$1
command -v kaggle >/dev/null || { echo "kaggle CLI missing: uv tool install kaggle" >&2; exit 1; }
[[ -f ~/.kaggle/access_token || -f ~/.kaggle/kaggle.json || -n "${KAGGLE_API_TOKEN:-}" ]] ||
  { echo "missing Kaggle token: ~/.kaggle/access_token or ~/.kaggle/kaggle.json" >&2; exit 1; }
git diff --quiet HEAD -- || { echo "uncommitted changes: commit and push first" >&2; exit 2; }
SHA=$(git rev-parse HEAD)
git fetch --quiet origin
[[ -n "$(git branch -r --contains "$SHA")" ]] || { echo "commit $SHA not pushed" >&2; exit 2; }

REPO=$(gh repo view --json nameWithOwner -q .nameWithOwner)
KUSER=${KAGGLE_USERNAME:-$(kaggle config view 2>/dev/null | sed -n 's/^- username: //p')}
[[ -n "$KUSER" ]] || { echo "cannot find Kaggle username (set KAGGLE_USERNAME)" >&2; exit 1; }
RUN=$(uv run orthoagent run-id --config "$CONFIG")
SLUG=$(echo "oa-$RUN" | tr 'A-Z_.' 'a-z--')
BUILD="scripts/kaggle/build/$SLUG"
mkdir -p "$BUILD"
sed -e "s|__REPO__|$REPO|" -e "s|__SHA__|$SHA|" -e "s|__CONFIG__|$CONFIG|" \
  scripts/kaggle/run.py > "$BUILD/run.py"
cat > "$BUILD/kernel-metadata.json" <<EOF
{
  "id": "$KUSER/$SLUG",
  "title": "$SLUG",
  "code_file": "run.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": [],
  "competition_sources": [],
  "kernel_sources": []
}
EOF
OUT=$(kaggle kernels push -p "$BUILD" 2>&1) || true
echo "$OUT"
grep -q "successfully pushed" <<<"$OUT" || { echo "push FAILED (see above)" >&2; exit 1; }
echo "pushed $SLUG at ${SHA:0:7}. Status: kaggle kernels status $KUSER/$SLUG"
echo "Re-running the same command later resumes the same run from the HF Hub checkpoint."
