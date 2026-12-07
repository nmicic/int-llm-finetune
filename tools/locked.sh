#!/bin/sh
# Run a Python tool of this repo on the GPU host under the shared lock with the configured environment
# (config.local.sh: LOCK, PY_ENV). Takes the lock first (hold_lock of tools/lib.sh; held until the tool ends),
# then prints the GPU's memory use and the free disk, then runs the tool.
#   tools/remote.sh tools/locked.sh tools/determinism.py --out results/determinism/gpu-host.tiny.json
#   PULL=determinism tools/remote.sh LOG=results/determinism/gpu-host.tiny-wide.log tools/locked.sh \
#     tools/determinism.py --model tiny-wide --out results/determinism/gpu-host.tiny-wide.json
# Arguments: the tool and its arguments, as python3 takes them. LOG=FILE (optional): the tool's output also goes to
# FILE, without Python's warning lines. No records are written: the tool writes its own.
# Exit status: the tool's; 75 when the lock stayed busy for two hours: nothing ran; give the same command again.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
cd "$(dirname "$0")/.."
. ./config.local.sh
. ./tools/lib.sh
hold_lock
gpu_status
if [ -z "${LOG:-}" ]; then
  locked python3 "$@"
else
  run_logged "$LOG" locked python3 "$@"
fi
