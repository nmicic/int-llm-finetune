set -u
. ./config.local.sh
c="--model $MODELS_DIR/phi3 --train mlp@25 --extra-bits 0 --lr-codes 1 --deadzone-q8 4096 --need-heldout 4 --steps 20 --eval-every 20 --test --save-trained runs/phi3"
echo "phi3 fp $(TZ=Europe/Berlin date +%T)"
flock -w 7200 "$LOCK" env $PY_ENV python3 finetune.py $c --arm fp --out results/models/phi3-fp 2>&1 | grep -v -i warn > results/models/phi3-fp.log
tail -1 results/models/phi3-fp.log | cut -c1-200
echo "phi3 int $(TZ=Europe/Berlin date +%T)"
flock -w 7200 "$LOCK" env $PY_ENV python3 finetune.py $c --arm int --grad-check --release-float --out results/models/phi3-int 2>&1 | grep -v -i warn > results/models/phi3-int.log
tail -1 results/models/phi3-int.log | cut -c1-200
flock -w 7200 "$LOCK" env $PY_ENV python3 tools/compare_trained.py runs/phi3/mlp_25_s20_lr1_x0_dz4096.fp.master.safetensors runs/phi3/mlp_25_s20_lr1_x0_dz4096.int.master.safetensors --json results/models/phi3-arms-codes.json
rm -rf runs/phi3
echo "done $(TZ=Europe/Berlin date +%T)"
