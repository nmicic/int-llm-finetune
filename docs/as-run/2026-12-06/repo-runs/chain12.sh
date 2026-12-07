set -u
. ./config.local.sh
PY="env $PY_ENV python3"
t() { echo "$1 $(TZ=Europe/Berlin date +%T)"; }
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; df -h /tmp | tail -1
R=results/core-v2.1-regression; T=runs/recipe1-v2.1
mkdir -p "$R"
t selftest
flock -w 7200 "$LOCK" $PY -c "import json, intft.core as c; print(json.dumps(c.selftest()))" 2>&1 | grep -v -i warn > "$R/selftest.json"; cat "$R/selftest.json" | cut -c1-300
t recipe1
CHECK=0 DET=int8,crt OUT="$R" TRAINED="$T" sh run.sh > /dev/null 2>&1
grep -o '"sha256[^,]*' "$R/log.txt" | head -3
t recipe1-fp64
flock -w 7200 "$LOCK" $PY finetune.py --model "$MODEL_TINYLLAMA" --out "$R/fp64" --name fp64 --arm fp --fp-dtype float64 \
  --train mlp@17 --extra-bits 0 --lr-codes 1 --deadzone-q8 4096 --steps 12 --eval-every 12 --test --save-trained "$T" \
  2>&1 | grep -v -i warn > "$R/fp64.log"; tail -1 "$R/fp64.log" | cut -c1-200
int=$(ls $T/*.int.master.safetensors | grep -v fp64 | head -1); fp=$(ls $T/*.fp.master.safetensors | grep -v fp64 | head -1)
flock -w 7200 "$LOCK" $PY tools/compare_trained.py "$int" "$fp" "$T/fp64.fp.master.safetensors" --base-model "$MODEL_TINYLLAMA" --json "$R/codes_vs_int.json" > /dev/null
flock -w 7200 "$LOCK" $PY tools/compare_trained.py "$fp" "$T/fp64.fp.master.safetensors" --base-model "$MODEL_TINYLLAMA" --json "$R/codes_fp32_vs_fp64.json" > /dev/null
cat "$R/codes_vs_int.json" "$R/codes_fp32_vs_fp64.json" | tr -d '\n ' | cut -c1-900; echo
t v2-moved
ref=$(ls runs/tinyllama-v2/*.int.master.safetensors | grep -v narrow | head -1)
flock -w 7200 "$LOCK" $PY tools/compare_trained.py "$ref" "$(ls runs/tinyllama-v2/*.fp.master.safetensors | head -1)" runs/tinyllama-v2/narrow1.int.master.safetensors runs/tinyllama-v2/narrow2.int.master.safetensors --base-model "$MODEL_TINYLLAMA" --json results/tinyllama-v2-moved/codes_vs_int.json > /dev/null
t sweep7a
PHASE=a SWEEP_OUT=results/sweep7 sh tools/recipe_v2.sh 2>&1 | tail -12
t sweep7b
PHASE=b LAYERS="8 14" SWEEP_OUT=results/sweep7 sh tools/recipe_v2.sh 2>&1 | tail -20
set -- $(python3 -c "import json; d=json.load(open(\"results/sweep7/pick.json\")); r=[x for x in d[\"rows\"] if x[\"name\"]==d[\"pick\"]][0]; print(r[\"train\"], r[\"tau_edit\"], r[\"dz\"])")
TRAIN=$1 TAU=$2 DZV=$3
t "final $TRAIN $TAU $DZV"
PHASE=final TRAIN=$TRAIN TAU=$TAU DZV=$DZV STATE=act=32,delta=16,grad=16,mom=32 SWEEP_OUT=results/sweep7 \
  FINAL_OUT=results/tinyllama-v2.1 TRAINED=runs/tinyllama-v2.1 CONTROLS=1 sh tools/recipe_v2.sh 2>&1 | tail -3
t done
