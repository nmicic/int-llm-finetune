set -u
. ./config.local.sh
t() { echo "$1 $(TZ=Europe/Berlin date +%T)"; }
late() { [ "$(TZ=Europe/Berlin date +%H%M)" -ge "$1" ]; }
while pgrep -f "^sh runs/chain12.sh" > /dev/null; do sleep 10; done
t "chain12 done"
for ms in qwen25:8:4096:0 qwen3:8:4096:0 jp440:16:4096:0 smol135:40:1024:0 jp150:48:4096:0 smol17:24:4096:14 olmo:24:4096:0 smol360:64:1024:0; do
  late 1530 && { t "stop before ${ms%%:*} (time)"; break; }
  IFS=: read m s dz rows <<X
$ms
X
  MODELS=$m STEPS=$s DZ=$dz ROWS=$rows CHECK=none GRAD=0 TEST=0 OUT=results/models-moved sh tools/run_models.sh 2>&1 | grep "^===" 
  t "$m done"
done
late 1530 || { t "ten edits"; DEADLINE=1542 sh tools/ten_edits.sh 2>&1 | tail -14; }
t done
