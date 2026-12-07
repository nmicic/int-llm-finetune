#!/bin/sh
# push (default): copy the repo, with config.local.sh, to the GPU host (results/ and runs/ there are kept;
# config.cpu.local.sh, the second machine's details, is not copied).
# pull [SUB]: copy the GPU host's results/ (or only results/SUB/) back into the repo; nothing is deleted on either
# side, but a local file under the pulled folder is replaced by the host's copy when they differ. So a summary
# written again on the workstation only is undone by the next pull: write it again on the host (through
# tools/remote.sh), or copy it there.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
. "$here/config.local.sh"
case "${1:-push}" in
  push) rsync -a --delete --exclude .git --exclude runs/ --exclude results/ --exclude __pycache__ \
          --exclude config.cpu.local.sh -e "$REMOTE_RSYNC_SSH" "$here/" "$REMOTE_HOST:$REMOTE_WORK/repo/" ;;
  pull) sub=${2:+${2%/}/}
        case "$sub" in /*|*..*) echo "pull: SUB must be a folder under results/" >&2; exit 2 ;; esac
        made=0; [ -d "$here/results/$sub" ] || made=1
        mkdir -p "$here/results/$sub"
        rsync -a -e "$REMOTE_RSYNC_SSH" "$REMOTE_HOST:$REMOTE_WORK/repo/results/$sub" "$here/results/$sub" || {
          st=$?                                       # e.g. no such folder on the host: leave no empty folder behind
          [ "$made" = 0 ] || rmdir "$here/results/$sub" 2>/dev/null || true
          exit "$st"
        }
        # replace the GPU host's paths, so results/ holds no host details (a failed run's traceback included):
        # $REMOTE_WORK/repo/ is dropped (paths become repo-relative), $REMOTE_WORK, $MODELS_DIR, $MODEL_TINYLLAMA
        # and $RELEASE_DIR become <REMOTE_WORK>, <MODELS_DIR>, <MODEL_TINYLLAMA> and <RELEASE_DIR>; any path up to
        # site-packages/ or dist-packages/ becomes <site>/, any other path up to torch/, transformers/ or
        # safetensors/ (a PYTHONPATH install) <site>/torch/ etc. (torch's build paths /.../torch/csrc/ in its
        # warnings are kept: they are the same on every host), any other path up to lib/pythonN.M/ (the standard
        # library) <python>/lib/pythonN.M/, and /home/USER, /Users/USER and /root <home>, quoted or not (/dev/root
        # is kept). Files without such paths are left byte-identical.
        S_MODEL="$MODEL_TINYLLAMA" S_MODELS="$MODELS_DIR" S_WORK="$REMOTE_WORK" S_REL="${RELEASE_DIR:-/nonexistent}" \
          find "$here/results/$sub" -type f \( -name '*.json' -o -name '*.md' -o -name '*.log' -o -name '*.txt' \
          -o -name '*.tsv' \) -exec perl -pi -e 's#\Q$ENV{S_WORK}\E/repo/##g; s#\Q$ENV{S_WORK}\E#<REMOTE_WORK>#g;
          s#\Q$ENV{S_MODELS}\E#<MODELS_DIR>#g; s#\Q$ENV{S_MODEL}\E#<MODEL_TINYLLAMA>#g;
          s#\Q$ENV{S_REL}\E#<RELEASE_DIR>#g;
          s#/[^\s"\x27:\\]*/(?:site|dist)-packages/#<site>/#g;
          s#/[^\s"\x27:\\]*/(torch|transformers|safetensors)/(?!csrc/)#<site>/$1/#g;
          s#/[^\s"\x27:\\]*/(lib(?:64)?/python\d+(?:\.\d+)?/)#<python>/$1#g;
          s#/(?:home|Users)/[^/\s"\x27:\\]+#<home>#g; s#(?<![\w.-])/root(?![\w.-])#<home>#g' {} + ;;
  *) echo "usage: $0 [push|pull [SUB]]" >&2; exit 2 ;;
esac
