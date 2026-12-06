#!/bin/sh
# Ask the release integer engine the France question with the untrained checkpoint and with each
# trained copy: the exported (int16-code) tensors are written into a copy of the packed release
# checkpoint (tools/patch_mgwi.py), the engine generates, and the copy is deleted again.
# Paths from config.local.sh (RELEASE_DIR, RELEASE_MGWI, MODEL_TINYLLAMA).
#   TRAINED (runs/trained: *.<arm>.exported.safetensors from run.sh)  OUT (results/tinyllama)
#   QUESTION ("What is the capital of France?")  KEEP (0: delete the trained safetensors afterwards)
#   EXTRA (extra bits of the master grid, 0): for tools/code_moves.py, which writes $OUT/code_moves.json
set -eu
cd "$(dirname "$0")/.."
. ./config.local.sh
TRAINED=${TRAINED:-runs/trained}; OUT=${OUT:-results/tinyllama}; KEEP=${KEEP:-0}
QUESTION=${QUESTION:-"What is the capital of France?"}
prompt=$(printf '<|user|>\n%s</s>\n<|assistant|>\n' "$QUESTION")
mkdir -p "$OUT"
df -h /tmp | tail -1
ask() {  # label checkpoint
  t0=$(date +%s)
  ans=$(flock -w 7200 "$LOCK" env $PY_ENV LD_LIBRARY_PATH="${RELEASE_LD_LIBRARY_PATH:-}" \
        python3 "$RELEASE_DIR/tools/generate.py" "$2" \
        "$MODEL_TINYLLAMA/tokenizer.json" "$prompt" --engine cuda --decode-steps 24 | tr '\n\t' '  ' | sed 's/^ *//; s/ *$//')
  printf '%s\t%s\t%ss\n' "$1" "$ans" "$(( $(date +%s) - t0 ))" | tee -a "$OUT/release_answers.tsv"
}
: > "$OUT/release_answers.tsv"
ask untrained "$RELEASE_MGWI"
for f in "$TRAINED"/*.exported.safetensors; do
  arm=$(basename "$f" .exported.safetensors); arm=${arm##*.}
  packed="$TRAINED/$arm.mgwi"
  rm -f "$packed"
  env $PY_ENV python3 tools/patch_mgwi.py "$RELEASE_MGWI" "$f" "$packed" --model "$MODEL_TINYLLAMA" \
    --json "$OUT/release_patch.$arm.json" > /dev/null
  ask "$arm-trained" "$packed"
  rm -f "$packed"
done
set --
for f in "$TRAINED"/*.exported.safetensors; do set -- "$@" "${f%.exported.safetensors}"; done
env $PY_ENV python3 tools/code_moves.py --model "$MODEL_TINYLLAMA" --extra-bits "${EXTRA:-0}" "$@" \
  > "$OUT/code_moves.json"
cat "$OUT/code_moves.json"
[ "$KEEP" = 1 ] || rm -f "$TRAINED"/*.safetensors
df -h /tmp | tail -1
