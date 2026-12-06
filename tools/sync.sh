#!/bin/sh
# push (default): copy the repo, with config.local.sh, to the GPU host (results/ and runs/ there are kept).
# pull [SUB]: copy the GPU host's results/ (or only results/SUB/) back into the repo; nothing is deleted on either
# side, but a local file under the pulled folder is replaced by the host's copy when they differ.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
. "$here/config.local.sh"
case "${1:-push}" in
  push) rsync -a --delete --exclude .git --exclude runs/ --exclude results/ --exclude __pycache__ \
          -e "$REMOTE_RSYNC_SSH" "$here/" "$REMOTE_HOST:$REMOTE_WORK/repo/" ;;
  pull) sub=${2:+${2%/}/}
        case "$sub" in /*|*..*) echo "pull: SUB must be a folder under results/" >&2; exit 2 ;; esac
        mkdir -p "$here/results/$sub"
        rsync -a -e "$REMOTE_RSYNC_SSH" "$REMOTE_HOST:$REMOTE_WORK/repo/results/$sub" "$here/results/$sub"
        # replace the GPU host's paths by the config names, so results/ holds no host details
        S_MODEL="$MODEL_TINYLLAMA" S_MODELS="$MODELS_DIR" S_WORK="$REMOTE_WORK" S_REL="${RELEASE_DIR:-/nonexistent}" \
          find "$here/results/$sub" -type f \( -name '*.json' -o -name '*.md' -o -name '*.log' -o -name '*.txt' \
          -o -name '*.tsv' \) -exec perl -pi -e 's#\Q$ENV{S_WORK}\E/repo/##g; s#\Q$ENV{S_WORK}\E#<REMOTE_WORK>#g;
          s#\Q$ENV{S_MODELS}\E#<MODELS_DIR>#g; s#\Q$ENV{S_MODEL}\E#<MODEL_TINYLLAMA>#g;
          s#\Q$ENV{S_REL}\E#<RELEASE_DIR>#g; s#"/[^"\s]*/(torch|transformers|safetensors)/#"<site>/$1/#g' {} + ;;
  *) echo "usage: $0 [push|pull [SUB]]" >&2; exit 2 ;;
esac
