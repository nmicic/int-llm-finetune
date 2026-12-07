set -u
. ./config.local.sh
PY="env $PY_ENV python3"
R=results/core-v2.1-regression; T=runs/recipe1-v2.1
int=$(ls $T/*.int.master.safetensors | grep -v fp64 | head -1); fp=$(ls $T/*.fp.master.safetensors | grep -v fp64 | head -1)
flock -w 7200 "$LOCK" $PY tools/compare_trained.py "$int" "$fp" "$T/fp64.fp.master.safetensors" --base-model "$MODEL_TINYLLAMA" --json "$R/codes_vs_int.json" > /dev/null
flock -w 7200 "$LOCK" $PY tools/compare_trained.py "$fp" "$T/fp64.fp.master.safetensors" --base-model "$MODEL_TINYLLAMA" --json "$R/codes_fp32_vs_fp64.json" > /dev/null
ref=$(ls runs/tinyllama-v2/*.int.master.safetensors | grep -v narrow | head -1)
flock -w 7200 "$LOCK" $PY tools/compare_trained.py "$ref" "$(ls runs/tinyllama-v2/*.fp.master.safetensors | head -1)" runs/tinyllama-v2/narrow1.int.master.safetensors runs/tinyllama-v2/narrow2.int.master.safetensors --base-model "$MODEL_TINYLLAMA" --json results/tinyllama-v2-moved/codes_vs_int.json > /dev/null
cat "$R/codes_vs_int.json" "$R/codes_fp32_vs_fp64.json" results/tinyllama-v2-moved/codes_vs_int.json | tr -d '\n '
