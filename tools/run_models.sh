#!/bin/sh
# Other checkpoints, on the GPU host. Per model:
#   1. core check (gradients on all@<middle> and all@<layers-2>, integer against float answers on the
#      untrained model); CHECK=0 reuses an existing $OUT/<model>.check.json;
#   2. with STEPS=probe only: the float arm, evaluated every EVAL steps up to MAX_STEPS; the first step
#      with all edit_train prompts edited and >= NEED edit_heldout prompts is the step count (MAX_STEPS
#      if no evaluation gets there);
#   3. both arms for STEPS steps (or the probed count) on the MLP of one layer: round(DEPTH * layers),
#      or layers-2 when DEPTH is empty.
# The defaults reproduce results/models: the int16 recipe (extra_bits 0, dz 4096, codes stay release codes
# after every step) on mlp@round(0.77 * layers), steps probed. The earlier results/models-master-x5 came from
#   EXTRA=5 DZ=0 DEPTH= STEPS=16 EVAL=8 TEST=0 (with the earlier eight-prompt preserve set).
# Paths from config.local.sh; models are directories under $MODELS_DIR. A failing model is recorded
# (its error text is in the JSON or the log) and the script goes on.
#   MODELS ("smol135 smol360 smol17 jp150 jp440 qwen25 qwen3 olmo phi3")  EXTRA (0)  DZ (deadzone_q8, 4096)
#   LR (lr_codes, 1)  STEPS (probe, or a number)  MAX_STEPS (64)  EVAL (4)  NEED (4)  DEPTH (0.77; empty =
#   layers-2)  CHECK (1)  TEST (1: also answer the test lists)  OUT (results/models)
#   GRAD (1: step-0 gradient check inside the run; 0 skips it, e.g. when it does not fit in GPU memory)
#   ROWS (0 = the whole batch; N trains both arms on the first N batch rows only)
#   ARGS (more finetune.py arguments for every run, e.g. recipe v2: "--data data/capital_edit_v2.json
#   --betas 0,0 --tau-edit 0.7 --tau-keep 0.9" with STEPS=128 EVAL=8: the runs end by themselves)
#   CHECK=none skips the core check
#   SPLIT_GB (6): a model directory larger than this runs the two arms as separate processes ($OUT/<model>-fp,
#   $OUT/<model>-int with --release-float; codes compared in $OUT/<model>-arms-codes.json, no cross answers)
# From the workstation: tools/remote.sh tools/run_models.sh
set -u
cd "$(dirname "$0")/.."
. ./config.local.sh
MODELS=${MODELS:-"smol135 smol360 smol17 jp150 jp440 qwen25 qwen3 olmo phi3"}
EXTRA=${EXTRA:-0}; DZ=${DZ:-4096}; LR=${LR:-1}; STEPS=${STEPS:-probe}; MAX_STEPS=${MAX_STEPS:-64}; EVAL=${EVAL:-4}
NEED=${NEED:-4}; DEPTH=${DEPTH-0.77}; CHECK=${CHECK:-1}; TEST=${TEST:-1}; OUT=${OUT:-results/models}
GRAD=${GRAD:-1}; gradflag=; [ "$GRAD" = 1 ] && gradflag=--grad-check
ROWS=${ROWS:-0}; ARGS=${ARGS:-}; SPLIT_GB=${SPLIT_GB:-6}
testflag=; [ "$TEST" = 1 ] && testflag=--test
mkdir -p "$OUT"
df -h /tmp | tail -1
run() { flock -w 7200 "$LOCK" env $PY_ENV python3 "$@"; }
for m in $MODELS; do
  dir="$MODELS_DIR/$m"
  layers=$(env $PY_ENV python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['num_hidden_layers'])" \
           "$dir/config.json" 2>/dev/null || echo 0)
  if [ -n "$DEPTH" ]; then
    layer=$(python3 -c "import sys; print(int(float(sys.argv[1]) * int(sys.argv[2]) + 0.5))" "$DEPTH" "$layers")
  else
    layer=$((layers - 2))
  fi
  echo "=== $m ($layers layers, mlp@$layer)"
  if [ "$CHECK" = 1 ] || { [ "$CHECK" != none ] && [ ! -f "$OUT/$m.check.json" ]; }; then
    run tools/check_core.py --model "$dir" --no-selftest --out "$OUT/$m.check.json" 2>&1 | grep -v -i warn \
      > "$OUT/$m.check.log"; tail -4 "$OUT/$m.check.log"
  fi
  if grep -q '"error"' "$OUT/$m.check.json" 2>/dev/null || [ "$layers" -lt 3 ]; then
    echo "skip training for $m"; continue
  fi
  common="--model $dir --train mlp@$layer --extra-bits $EXTRA --lr-codes $LR --deadzone-q8 $DZ --need-heldout $NEED --batch-rows $ROWS $ARGS"
  steps=$STEPS; every=$EVAL
  if [ "$STEPS" = probe ]; then
    run finetune.py $common --out "$OUT/$m/probe" --arm fp --steps "$MAX_STEPS" --eval-every "$EVAL" 2>&1 \
      | grep -v -i warn > "$OUT/$m.probe.log"
    steps=$(python3 -c "import json,sys; s=json.load(open(sys.argv[1]))['summary'][0]; print(s['first_pass_step'] or sys.argv[2])" \
            "$OUT/$m/probe/results.json" "$MAX_STEPS" 2>/dev/null || echo "$MAX_STEPS")
    every=$steps
    echo "$m: $steps steps"
  fi
  if [ "$(du -sk "$dir" | cut -f1)" -gt $((SPLIT_GB * 1048576)) ]; then   # one arm per process
    tr=runs/split-$m; rm -rf "$tr"
    run finetune.py $common --out "$OUT/$m-fp" --arm fp --steps "$steps" --eval-every "$every" $testflag \
      --save-trained "$tr" 2>&1 | grep -v -i warn > "$OUT/$m-fp.log"
    run finetune.py $common --out "$OUT/$m-int" --arm int --steps "$steps" --eval-every "$every" $gradflag $testflag \
      --release-float --save-trained "$tr" 2>&1 | grep -v -i warn > "$OUT/$m-int.log"
    run tools/compare_trained.py "$tr"/*.fp.master.safetensors "$tr"/*.int.master.safetensors --base-model "$dir" \
      --json "$OUT/$m-arms-codes.json" > /dev/null
    rm -rf "$tr"
    tail -1 "$OUT/$m-fp.log" | cut -c1-300; tail -1 "$OUT/$m-int.log" | cut -c1-300
    continue
  fi
  run finetune.py $common --out "$OUT/$m" --arm both --steps "$steps" --eval-every "$every" $gradflag $testflag 2>&1 \
    | grep -v -i warn > "$OUT/$m.log"
  tail -3 "$OUT/$m.log" | cut -c1-300
done
