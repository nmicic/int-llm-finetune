#!/bin/sh
# Run a Python tool of this repo on the GPU host under the shared lock with the configured environment
# (config.local.sh: LOCK, PY_ENV). Prints the GPU's memory use and the free disk first.
#   tools/remote.sh tools/locked.sh tools/determinism.py --out results/determinism/gpu-host.tiny.json
#   PULL=determinism tools/remote.sh LOG=results/determinism/gpu-host.tiny-wide.log tools/locked.sh \
#     tools/determinism.py --model tiny-wide --out results/determinism/gpu-host.tiny-wide.json
# LOG=FILE (optional): the tool's output also goes to FILE, without Python's warning lines (FILE:LINE: XWarning:
# ... and the source line printed under each). The exit status is the tool's.
set -eu
cd "$(dirname "$0")/.."
. ./config.local.sh
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
df -h /tmp | tail -1
if [ -z "${LOG:-}" ]; then
  # shellcheck disable=SC2086  # PY_ENV is NAME=value words on purpose
  exec flock -w 7200 "$LOCK" env $PY_ENV python3 "$@"
fi
mkdir -p "$(dirname "$LOG")"
st=$(mktemp)
# sh has no pipefail: the tool's status goes through a file
# shellcheck disable=SC2086
{ flock -w 7200 "$LOCK" env $PY_ENV python3 "$@" 2>&1 && echo 0 > "$st" || echo $? > "$st"; } \
  | awk '/^[^ ]+:[0-9]+: [A-Za-z]*Warning: / { skip = 1; next } skip && /^  / { skip = 0; next } { skip = 0; print }' \
  | tee "$LOG"
status=$(cat "$st"); rm -f "$st"
exit "${status:-1}"
