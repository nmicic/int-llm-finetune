#!/bin/sh
# A Python environment with PyTorch (CPU build) for the integer core, inside one directory, on a host whose
# system Python has neither pip nor ensurepip (for example Ubuntu without python3-venv). Needs no root and
# writes nothing outside DIR: a venv made without pip, pip itself from PyPA's zipapp, caches inside DIR.
# The owner of the host runs it; it is not run by tools/remote.sh or any other script here.
#   on the host:           sh setup_cpu_env.sh DIR
#   from the workstation:  ssh HOST 'sh -s -- DIR' < tools/setup_cpu_env.sh
# Afterwards DIR/venv/bin/python has torch and transformers, which is all tools/determinism.py needs for its
# tiny model (built in memory, so no checkpoint has to be copied); set CPU_PY in config.cpu.local.sh to it for
# tools/second_machine.sh.
#   TORCH (2.8.0)  TRANSFORMERS (4.55.4): the versions of the GPU host's environment; override to match yours.
#   INDEX (https://download.pytorch.org/whl/cpu): where the CPU build of torch comes from.
# Exit status: 0 the environment imports torch, transformers and numpy; 1 a step failed (folder, venv, download,
#   pip, the import check: the step and its own status are printed); 2 refused (not exactly one argument DIR, or
#   an empty one).
# bash 3.2 run as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap, so a crash would read
# as success: where dash exists, this script runs under it.
[ -z "${BASH_VERSION:-}" ] || ! command -v dash >/dev/null 2>&1 || exec dash "$0" "$@"
set -eu
[ $# = 1 ] && [ -n "$1" ] || { echo "usage: setup_cpu_env.sh DIR" >&2; exit 2; }
DIR=$1
TORCH=${TORCH:-2.8.0}; TRANSFORMERS=${TRANSFORMERS:-4.55.4}; INDEX=${INDEX:-https://download.pytorch.org/whl/cpu}
# step COMMAND...: a failure ends the script with status 1 (a failed cd or a missing command would otherwise give
# 2 or 127, which docs/conventions.md reserves for other meanings)
step() { "$@" || { st=$?; echo "setup_cpu_env.sh: step failed (status $st): $1 ${2:-}" >&2; exit 1; }; }
step mkdir -p "$DIR"
step cd "$DIR"
DIR=$(pwd)
df -h . | tail -1 || :                                 # only shown: the free space before the download
[ -x venv/bin/python ] || step python3 -m venv --without-pip venv
[ -f pip.pyz ] || step curl -fsSLO https://bootstrap.pypa.io/pip/pip.pyz
step sha256sum pip.pyz
export XDG_CACHE_HOME="$DIR/cache" PIP_CACHE_DIR="$DIR/cache/pip"
step venv/bin/python pip.pyz install --no-warn-script-location --index-url "$INDEX" "torch==$TORCH"
step venv/bin/python pip.pyz install --no-warn-script-location "transformers==$TRANSFORMERS" safetensors numpy
step venv/bin/python -c "import torch, transformers, numpy
print('torch', torch.__version__, 'transformers', transformers.__version__, 'numpy', numpy.__version__)"
du -sh "$DIR" || :
