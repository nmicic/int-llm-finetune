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
set -eu
DIR=${1:?usage: setup_cpu_env.sh DIR}
TORCH=${TORCH:-2.8.0}; TRANSFORMERS=${TRANSFORMERS:-4.55.4}; INDEX=${INDEX:-https://download.pytorch.org/whl/cpu}
mkdir -p "$DIR"
cd "$DIR"
DIR=$(pwd)
df -h . | tail -1
[ -x venv/bin/python ] || python3 -m venv --without-pip venv
[ -f pip.pyz ] || curl -fsSLO https://bootstrap.pypa.io/pip/pip.pyz
sha256sum pip.pyz
export XDG_CACHE_HOME="$DIR/cache" PIP_CACHE_DIR="$DIR/cache/pip"
venv/bin/python pip.pyz install --no-warn-script-location --index-url "$INDEX" "torch==$TORCH"
venv/bin/python pip.pyz install --no-warn-script-location "transformers==$TRANSFORMERS" safetensors numpy
venv/bin/python -c "import torch, transformers, numpy; print('torch', torch.__version__, 'transformers', transformers.__version__, 'numpy', numpy.__version__)"
du -sh "$DIR"
