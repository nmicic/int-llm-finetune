set -u
. ./config.local.sh
until grep -q "^done" runs/chain7.log; do sleep 10; done
PY="env $PY_ENV python3"
layers=$(python3 -c "import json; r=json.load(open(\"results/sweep6/a/pick.json\"))[\"rows\"]; print(\" \".join(x[\"train\"].split(\"@\")[1] for x in r[:2]))")
echo "sweep B on layers $layers $(TZ=Europe/Berlin date +%T)"
PHASE=b LAYERS="$layers" sh tools/recipe_v2.sh 2>&1 | tail -20
set -- $(python3 -c "import json; d=json.load(open(\"results/sweep6/pick.json\")); r=[x for x in d[\"rows\"] if x[\"name\"]==d[\"pick\"]][0]; print(r[\"train\"], r[\"tau_edit\"], r[\"dz\"])")
TRAIN=$1 TAU=$2 DZV=$3
echo "final $TRAIN tau $TAU dz $DZV $(TZ=Europe/Berlin date +%T)"
PHASE=final TRAIN=$TRAIN TAU=$TAU DZV=$DZV STATE=act=32,delta=16,grad=16,mom=32 sh tools/recipe_v2.sh 2>&1 | tail -3
ref=$(ls runs/tinyllama-v2/*.int.master.safetensors | grep -v narrow | head -1)
flock -w 7200 "$LOCK" $PY tools/compare_trained.py "$ref" runs/tinyllama-v2/narrow1.int.master.safetensors runs/tinyllama-v2/narrow2.int.master.safetensors "$(ls runs/tinyllama-v2/*.fp.master.safetensors | head -1)" --json results/tinyllama-v2/state/codes_vs_wide.json
L=${TRAIN#mlp@}
depth=$(python3 -c "print($L / 22)")
echo "models-v2 depth $depth $(TZ=Europe/Berlin date +%T)"
ARGS="--data data/capital_edit_v2.json --betas 0,0 --tau-edit $TAU --tau-keep 0.9" DZ=$DZV STEPS=128 EVAL=8 DEPTH=$depth CHECK=none OUT=results/models-v2 sh tools/run_models.sh 2>&1 | grep -v "^{" | cut -c1-200
echo "done $(TZ=Europe/Berlin date +%T)"
