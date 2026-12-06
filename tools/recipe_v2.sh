#!/bin/sh
# Recipe v2: gated loss (--tau-edit, --tau-keep), no momentum (--betas 0,0), extra_bits 0, lr_codes 1, the run
# ends by itself. PHASE=a: float sweep A (tools/sweeps/v2_a.txt) into $SWEEP_OUT/a; PHASE=b: sweep B over the
# layers in LAYERS ("17 14"), tau-edit in TAUS ("0.5 0.9"), dz in DZS ("2048 8192") into $SWEEP_OUT/b;
# then tools/pick_v2.py over both. PHASE=final TRAIN=mlp@L TAU=x DZV=n: both arms with every list, the
# determinism check (int8 twice and crt), the release-engine check and code moves, and the narrow state
# STATE twice (integer arm), into $FINAL_OUT; trained tensors stay in runs/tinyllama-v2.
#   MODEL ($MODEL_TINYLLAMA)  DATA (data/capital_edit_v2.json)  TAU_KEEP (0.9)  MAX (128)  EVAL (8)
#   SWEEP_OUT (results/sweep6)  FINAL_OUT (results/tinyllama-v2)
set -u
cd "$(dirname "$0")/.."
. ./config.local.sh
MODEL=${MODEL:-$MODEL_TINYLLAMA}; DATA=${DATA:-data/capital_edit_v2.json}; TAU_KEEP=${TAU_KEEP:-0.9}
MAX=${MAX:-128}; EVAL=${EVAL:-8}; SWEEP_OUT=${SWEEP_OUT:-results/sweep6}; FINAL_OUT=${FINAL_OUT:-results/tinyllama-v2}
common="--model $MODEL --data $DATA --extra-bits 0 --lr-codes 1 --betas 0,0 --tau-keep $TAU_KEEP --steps $MAX"
run() { flock -w 7200 "$LOCK" env $PY_ENV python3 finetune.py $common "$@"; }
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
df -h /tmp | tail -1
case "${PHASE:-a}" in
  a) mkdir -p "$SWEEP_OUT/a"
     run --out "$SWEEP_OUT/a" --sweep tools/sweeps/v2_a.txt --arm fp --tau-edit 0.7 --deadzone-q8 4096 \
       --eval-every "$EVAL" 2>&1 | grep -v -i warn > "$SWEEP_OUT/a/sweep.log"
     python3 tools/pick_v2.py "$SWEEP_OUT/a/results.json" --json "$SWEEP_OUT/a/pick.json" | tee "$SWEEP_OUT/a/pick.md" ;;
  b) mkdir -p "$SWEEP_OUT/b"; : > "$SWEEP_OUT/b/sweep.txt"
     for l in ${LAYERS:-17 14}; do for t in ${TAUS:-0.5 0.9}; do for d in ${DZS:-2048 8192}; do
       echo "--name B_mlp${l}_t${t}_dz$d --train mlp@$l --tau-edit $t --deadzone-q8 $d" >> "$SWEEP_OUT/b/sweep.txt"
     done; done; done
     run --out "$SWEEP_OUT/b" --sweep "$SWEEP_OUT/b/sweep.txt" --arm fp --tau-edit 0.7 --eval-every "$EVAL" 2>&1 \
       | grep -v -i warn > "$SWEEP_OUT/b/sweep.log"
     python3 tools/pick_v2.py "$SWEEP_OUT/a/results.json" "$SWEEP_OUT/b/results.json" --json "$SWEEP_OUT/pick.json" \
       | tee "$SWEEP_OUT/pick.md" ;;
  final) mkdir -p "$FINAL_OUT"
     run --out "$FINAL_OUT" --arm both --train "$TRAIN" --tau-edit "$TAU" --deadzone-q8 "$DZV" --eval-every "$EVAL" \
       --grad-check --test --determinism int8,int8,crt --save-trained runs/tinyllama-v2 2>&1 | grep -v -i warn \
       > "$FINAL_OUT/final.log"
     TRAINED=runs/tinyllama-v2 OUT="$FINAL_OUT" KEEP=1 sh tools/release_check.sh > "$FINAL_OUT/release_check.log" 2>&1
     python3 tools/summarize_run.py "$FINAL_OUT" > "$FINAL_OUT/summary.md"
     if [ -n "${STATE:-}" ]; then
       mkdir -p "$FINAL_OUT/state"; printf -- '--name narrow1 --state %s\n--name narrow2 --state %s\n' "$STATE" "$STATE" \
         > "$FINAL_OUT/state/sweep.txt"
       run --out "$FINAL_OUT/state" --sweep "$FINAL_OUT/state/sweep.txt" --arm int --train "$TRAIN" --tau-edit "$TAU" \
         --deadzone-q8 "$DZV" --eval-every "$EVAL" --save-trained runs/tinyllama-v2 2>&1 | grep -v -i warn \
         > "$FINAL_OUT/state/state.log"
     fi ;;
esac
