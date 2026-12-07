set -u
. ./config.local.sh
P=$MODELS_DIR/phi3
echo "smoke $(TZ=Europe/Berlin date +%T)"
flock -w 7200 "$LOCK" env $PY_ENV python3 finetune.py --model "$MODEL_TINYLLAMA" --data data/capital_edit_v2.json --train mlp@17 \
  --arm both --steps 4 --betas 0,0 --tau-edit 0.7 --tau-keep 0.9 --eval-every 4 --test --lr-codes 1 --extra-bits 0 \
  --deadzone-q8 4096 --out runs/v2smoke 2>&1 | grep -v -i warn > runs/v2smoke.log; tail -2 runs/v2smoke.log | cut -c1-300
echo "phi3 check top $(TZ=Europe/Berlin date +%T)"
flock -w 7200 "$LOCK" env $PY_ENV python3 tools/check_core.py --model "$P" --no-selftest --train all@30 --out results/models/phi3.check.json 2>&1 | grep -v -i warn > results/models/phi3.check.log
tail -2 results/models/phi3.check.log | cut -c1-300
echo "phi3 check mid $(TZ=Europe/Berlin date +%T)"
flock -w 7200 "$LOCK" env $PY_ENV python3 tools/check_core.py --model "$P" --no-selftest --no-generate --train all@16 --out results/models/phi3.check-mid.json 2>&1 | grep -v -i warn > results/models/phi3.check-mid.log
if grep -q "\"error\"" results/models/phi3.check-mid.json; then
  mv results/models/phi3.check-mid.log results/models/phi3.check-mid.fullbatch-oom.log
  flock -w 7200 "$LOCK" env $PY_ENV python3 tools/check_core.py --model "$P" --no-selftest --no-generate --train all@16 --batch-rows 10 --out results/models/phi3.check-mid.json 2>&1 | grep -v -i warn > results/models/phi3.check-mid.log
fi
tail -2 results/models/phi3.check-mid.log | cut -c1-300
echo "phi3 train $(TZ=Europe/Berlin date +%T)"
MODELS=phi3 CHECK=0 sh tools/run_models.sh 2>&1 | tail -5 | cut -c1-300
echo "text state $(TZ=Europe/Berlin date +%T)"
EXTRA=7 OUT=results/text-finetune-state WORK=runs/text-finetune-state INT_ARGS="--state act=32,delta=16,grad=16,mom=32 --release-float" sh tools/text_finetune.sh 2>&1 | tail -6
echo "sweep A $(TZ=Europe/Berlin date +%T)"
PHASE=a sh tools/recipe_v2.sh 2>&1 | tail -12
echo "done $(TZ=Europe/Berlin date +%T)"
