set -u
. ./config.local.sh
until grep -q "text state" runs/chain7.log; do sleep 10; done
echo "phi3 check $(TZ=Europe/Berlin date +%T)"
mkdir -p runs/phi3-oom; mv results/models/phi3.check* runs/phi3-oom/ 2>/dev/null
flock -w 7200 "$LOCK" env $PY_ENV python3 tools/check_core.py --model "$MODELS_DIR/phi3" --no-selftest --release-float --out results/models/phi3.check.json 2>&1 | grep -v -i warn > results/models/phi3.check.log
tail -4 results/models/phi3.check.log | cut -c1-300
echo "phi3 train $(TZ=Europe/Berlin date +%T)"
MODELS=phi3 CHECK=0 sh tools/run_models.sh 2>&1 | tail -5 | cut -c1-300
echo "done $(TZ=Europe/Berlin date +%T)"
