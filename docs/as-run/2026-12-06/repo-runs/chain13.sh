set -u
. ./config.local.sh
t() { echo "$1 $(TZ=Europe/Berlin date +%T)"; }
while pgrep -f "sh runs/chain12.sh" > /dev/null; do sleep 10; done
t "chain12 done"
for ms in smol135:40 smol360:64 smol17:24 jp150:48 jp440:16 qwen25:8 qwen3:8 olmo:24; do
  MODELS=${ms%%:*} STEPS=${ms##*:} CHECK=none GRAD=0 TEST=0 OUT=results/models-moved sh tools/run_models.sh 2>&1 | grep "^===" 
  t "${ms%%:*} done"
done
t "ten edits"
sh tools/ten_edits.sh 2>&1 | tail -14
t "phi3"
MODELS=phi3 STEPS=20 CHECK=none GRAD=0 TEST=0 OUT=results/models-moved sh tools/run_models.sh 2>&1 | grep "^===" 
t done
