#!/bin/sh
# Narrow integer training state against the wide reference (S0), on the first recipe (mlp@17, dz 4096,
# 12 steps, Lion betas): integer arm once per state in tools/sweeps/state_ladder.txt plus the float arm,
# one process. Then tools/state_ladder.py compares the trained codes with S0 and with the float arm and
# the answers with S0's, and writes $OUT/summary.md and summary.json. The trained tensors go to WORK and
# are deleted after the comparison.
#   MODEL ($MODEL_TINYLLAMA)  SWEEP (tools/sweeps/state_ladder.txt)  OUT (results/state-ladder)
#   WORK (runs/state-ladder)  TRAIN (mlp@17)  STEPS (12)  DZ (4096)  GEMM (int8)
# From the workstation: tools/remote.sh tools/state_ladder.sh
set -u
cd "$(dirname "$0")/.."
. ./config.local.sh
MODEL=${MODEL:-$MODEL_TINYLLAMA}; SWEEP=${SWEEP:-tools/sweeps/state_ladder.txt}; OUT=${OUT:-results/state-ladder}
WORK=${WORK:-runs/state-ladder}; TRAIN=${TRAIN:-mlp@17}; STEPS=${STEPS:-12}; DZ=${DZ:-4096}; GEMM=${GEMM:-int8}
mkdir -p "$OUT"; rm -rf "$WORK"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
df -h /tmp | tail -1
flock -w 7200 "$LOCK" env $PY_ENV python3 finetune.py --model "$MODEL" --out "$OUT" --sweep "$SWEEP" --train "$TRAIN" \
  --steps "$STEPS" --lr-codes 1 --extra-bits 0 --deadzone-q8 "$DZ" --gemm "$GEMM" --eval-every 4 --grad-check \
  --save-trained "$WORK" 2>&1 | grep -v -i warn > "$OUT/ladder.log"
echo "ladder: $(tail -1 "$OUT/ladder.log" | cut -c1-160)"
flock -w 7200 "$LOCK" env $PY_ENV python3 tools/state_ladder.py "$OUT/results.json" "$WORK" "$OUT" && rm -rf "$WORK"
