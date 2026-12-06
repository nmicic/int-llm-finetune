#!/bin/sh
# Recipe v2: gated loss (--tau-edit, --tau-keep), no momentum (--betas 0,0), extra_bits 0, lr_codes 1, the run
# ends by itself. PHASE=a: float sweep A (tools/sweeps/v2_a.txt) into $SWEEP_OUT/a; PHASE=b: sweep B over the
# layers in LAYERS ("17 14"), tau-edit in TAUS ("0.5 0.9"), dz in DZS ("2048 8192") into $SWEEP_OUT/b;
# then tools/pick_v2.py over both. PHASE=final TRAIN=mlp@L TAU=x DZV=n: both arms with every list, the
# determinism check (int8 twice and crt), the release-engine check and code moves, and the narrow state
# STATE twice (integer arm), into $FINAL_OUT; trained tensors stay in $TRAINED. CONTROLS=1 adds the float arm
# replaying the integer arm's gate (--replay-gate) and the float arm in float64, and compares every pair of
# trained tensors on all weights and on the codes that moved (tools/compare_trained.py --base-model).
#   MODEL ($MODEL_TINYLLAMA)  DATA (data/capital_edit_v2.json)  TAU_KEEP (0.9)  MAX (128)  EVAL (8)
#   SWEEP_OUT (results/sweep6)  FINAL_OUT (results/tinyllama-v2)  TRAINED (runs/tinyllama-v2)  CONTROLS (1)
set -u
cd "$(dirname "$0")/.."
. ./config.local.sh
MODEL=${MODEL:-$MODEL_TINYLLAMA}; DATA=${DATA:-data/capital_edit_v2.json}; TAU_KEEP=${TAU_KEEP:-0.9}
MAX=${MAX:-128}; EVAL=${EVAL:-8}; SWEEP_OUT=${SWEEP_OUT:-results/sweep6}; FINAL_OUT=${FINAL_OUT:-results/tinyllama-v2}
TRAINED=${TRAINED:-runs/tinyllama-v2}; CONTROLS=${CONTROLS:-1}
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
       --grad-check --test --determinism int8,int8,crt --save-trained "$TRAINED" --save-gate "$TRAINED/gate.int.pt" \
       2>&1 | grep -v -i warn > "$FINAL_OUT/final.log"
     TRAINED="$TRAINED" OUT="$FINAL_OUT" KEEP=1 sh tools/release_check.sh > "$FINAL_OUT/release_check.log" 2>&1
     python3 tools/summarize_run.py "$FINAL_OUT" > "$FINAL_OUT/summary.md"
     if [ -n "${STATE:-}" ]; then
       mkdir -p "$FINAL_OUT/state"; printf -- '--name narrow1 --state %s\n--name narrow2 --state %s\n' "$STATE" "$STATE" \
         > "$FINAL_OUT/state/sweep.txt"
       run --out "$FINAL_OUT/state" --sweep "$FINAL_OUT/state/sweep.txt" --arm int --train "$TRAIN" --tau-edit "$TAU" \
         --deadzone-q8 "$DZV" --eval-every "$EVAL" --save-trained "$TRAINED" 2>&1 | grep -v -i warn \
         > "$FINAL_OUT/state/state.log"
     fi
     if [ "$CONTROLS" = 1 ]; then
       mkdir -p "$FINAL_OUT/controls"
       run --out "$FINAL_OUT/controls/replay" --name replay --arm fp --train "$TRAIN" --tau-edit "$TAU" --deadzone-q8 "$DZV" \
         --eval-every "$MAX" --test --replay-gate "$TRAINED/gate.int.pt" --save-trained "$TRAINED" 2>&1 | grep -v -i warn \
         > "$FINAL_OUT/controls/replay.log"
       run --out "$FINAL_OUT/controls/fp64" --name fp64 --arm fp --fp-dtype float64 --train "$TRAIN" --tau-edit "$TAU" \
         --deadzone-q8 "$DZV" --eval-every "$MAX" --test --save-trained "$TRAINED" 2>&1 | grep -v -i warn \
         > "$FINAL_OUT/controls/fp64.log"
       int=$(ls "$TRAINED"/*.int.master.safetensors | grep -v -e narrow -e replay -e fp64 | head -1)
       fp=$(ls "$TRAINED"/*.fp.master.safetensors | grep -v -e narrow -e replay -e fp64 | head -1)
       others=$(ls "$TRAINED"/replay.fp.master.safetensors "$TRAINED"/fp64.fp.master.safetensors "$TRAINED"/narrow*.int.master.safetensors 2>/dev/null)
       flock -w 7200 "$LOCK" env $PY_ENV python3 tools/compare_trained.py "$int" "$fp" $others --base-model "$MODEL" \
         --json "$FINAL_OUT/controls/vs_int.json" > /dev/null
       flock -w 7200 "$LOCK" env $PY_ENV python3 tools/compare_trained.py "$fp" "$TRAINED"/fp64.fp.master.safetensors \
         --base-model "$MODEL" --json "$FINAL_OUT/controls/fp32_vs_fp64.json" > /dev/null
     fi ;;
esac
