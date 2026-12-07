#!/bin/sh
# Reproduce the TinyLlama experiment end to end on the GPU host: core check, then the integer and the
# float fine-tune on the same data with the same rule, their comparison and the determinism check.
# Paths come from config.local.sh; the recipe from the environment:
#   TRAIN (mlp@17)  EXTRA (extra bits of the master grid, 0: the trained matrices stay release int16
#   codes after every step)  DZ (deadzone_q8, 4096)  LR (lr_codes, 1)  STEPS (12)  EVAL (4)
#   DET (backends for the determinism check, int8,crt,f64)  DET_STEPS (0 = STEPS)  OUT (results/tinyllama)
#   TRAINED (runs/trained: trained tensors, large, not for results/)  CHECK (1: run the core check first)
#   TEST (1: also answer the test lists, finetune.py --test; never use them to choose a recipe)
#   CORE (integer core options for the check and the integer arm; empty: the first results' core, e.g.
#   "--frac 24 --res-frac 32 --grad-bits 32")
# From the workstation: tools/remote.sh ./run.sh
#   tools/remote.sh "CORE='--frac 24 --res-frac 32 --grad-bits 32'" OUT=results/tinyllama-f24-g32 \
#     TRAINED=runs/trained-f24-g32 ./run.sh
set -eu
cd "$(dirname "$0")"
. ./config.local.sh
TRAIN=${TRAIN:-mlp@17}; EXTRA=${EXTRA:-0}; DZ=${DZ:-4096}; LR=${LR:-1}; STEPS=${STEPS:-12}; EVAL=${EVAL:-4}; CHECK=${CHECK:-1}
TEST=${TEST:-1}; testflag=; [ "$TEST" = 1 ] && testflag=--test
CORE=${CORE:-}
DET=${DET:-int8,crt,f64}; DET_STEPS=${DET_STEPS:-0}; OUT=${OUT:-results/tinyllama}; TRAINED=${TRAINED:-runs/trained}
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
df -h /tmp | tail -1
mkdir -p "$OUT"
run() { flock -w 7200 "$LOCK" env $PY_ENV python3 "$@"; }
if [ "$CHECK" = 1 ]; then
  # shellcheck disable=SC2086  # CORE is words on purpose
  run tools/check_core.py --model "$MODEL_TINYLLAMA" --train all@11,all@20 --out "$OUT/check_core.json" $CORE \
    2>&1 | grep -v -i warn | tee "$OUT/check_core.log"
fi
run finetune.py --model "$MODEL_TINYLLAMA" --out "$OUT" --arm both --train "$TRAIN" --extra-bits "$EXTRA" \
  --lr-codes "$LR" --deadzone-q8 "$DZ" --steps "$STEPS" --eval-every "$EVAL" $testflag --grad-check --determinism "$DET" \
  --determinism-steps "$DET_STEPS" --save-trained "$TRAINED" $CORE 2>&1 | grep -v -i warn | tee "$OUT/log.txt"
