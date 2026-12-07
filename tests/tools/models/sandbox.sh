#!/bin/sh
# Builds a sandbox for tools/run_models.sh in DIR (a new, empty folder the caller made, e.g. with mktemp -d):
#   sh tests/tools/models/sandbox.sh DIR [REV]
# DIR then holds a repo-shaped tree the script runs in, without PyTorch, a GPU or a host:
#   tools/run_models.sh       the working tree's, or REV's (git show REV:tools/run_models.sh) to run an earlier
#                             revision against the same stand-ins
#   tools/compare_trained.py, precision_ladder.py, summarize_models.py, lib.sh, locked.sh; intft/__init__.py,
#   grid.py, flags.py (no core.py); data/*.json     the working tree's own files
#   finetune.py               finetune_standin.py;  tools/check_core.py: check_core_standin.py
#   stubs/                    the torch and safetensors stand-ins (numpy)
#   bin/                      flock, python3 and nvidia-smi stand-ins (put DIR/bin first on PATH)
#   config.local.sh           PY_ENV (PYTHONPATH=DIR/stubs), LOCK, MODEL_TINYLLAMA, MODELS_DIR=DIR/models
#   models/smol135, smol360, smol17   checkpoints of 30, 32 and 24 layers (make_model.py)
#   results/...               copies of committed records the FROM cases read: results/models/smol135 and
#                             smol360, results/models-v2/smol135, results/models-tries/dz4096/smol17 (only
#                             their results.json); the repo's results/ is only read
# Environment: SB_PYTHON  a python3 with numpy (test_run_models.sh finds one), used for make_model.py here and
#              by the python3 stand-in in the sandbox.
# Exit status: 0 built; 1 a step failed; 2 wrong arguments (DIR missing, not empty, or SB_PYTHON unset).
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
if [ $# -lt 1 ] || [ $# -gt 2 ]; then echo "usage: sh sandbox.sh DIR [REV]" >&2; exit 2; fi
D=$1; REV=${2:-}
if [ ! -d "$D" ] || [ -n "$(ls -A "$D")" ]; then echo "sandbox.sh: $D is not an empty folder" >&2; exit 2; fi
if [ -z "${SB_PYTHON:-}" ]; then echo "sandbox.sh: SB_PYTHON (a python3 with numpy) is not set" >&2; exit 2; fi
D=$(cd "$D" && pwd)
mkdir -p "$D/tools" "$D/intft" "$D/data" "$D/bin" "$D/stubs/safetensors" "$D/models"
if [ -n "$REV" ]; then
  git -C "$repo" show "$REV:tools/run_models.sh" > "$D/tools/run_models.sh"
else
  cp "$repo/tools/run_models.sh" "$D/tools/run_models.sh"
fi
for f in compare_trained.py precision_ladder.py summarize_models.py lib.sh locked.sh; do
  cp "$repo/tools/$f" "$D/tools/$f"
done
for f in __init__.py grid.py flags.py; do cp "$repo/intft/$f" "$D/intft/$f"; done
cp "$repo"/data/*.json "$D/data/"
cp "$here/finetune_standin.py" "$D/finetune.py"
cp "$here/check_core_standin.py" "$D/tools/check_core.py"
cp "$here/stubs/torch.py" "$D/stubs/torch.py"
cp "$here/stubs/safetensors/__init__.py" "$here/stubs/safetensors/torch.py" "$D/stubs/safetensors/"
for f in flock python3 nvidia-smi; do cp "$here/bin/$f" "$D/bin/$f"; chmod +x "$D/bin/$f"; done
cat > "$D/config.local.sh" <<EOF
# sandbox of tests/tools/models (sandbox.sh)
PY_ENV="PYTHONPATH=$D/stubs PYTHONDONTWRITEBYTECODE=1"
LOCK=$D/gpu.lock
MODEL_TINYLLAMA=$D/models/tiny
MODELS_DIR=$D/models
EOF
for spec in smol135:30 smol360:32 smol17:24; do
  PYTHONPATH="$D/stubs" "$SB_PYTHON" -B "$here/make_model.py" "$D/models/${spec%%:*}" "${spec#*:}" > /dev/null
done
for rec in models/smol135 models/smol360 models-v2/smol135 models-tries/dz4096/smol17; do
  mkdir -p "$D/results/$rec"
  cp "$repo/results/$rec/results.json" "$D/results/$rec/results.json"
done
