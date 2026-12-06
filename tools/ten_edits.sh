#!/bin/sh
# Single-fact edits from one file (data/edits10.json) with one recipe, both arms, one run per edit, then one
# table (tools/summarize_edits.py). Each edit becomes its own data file ($OUT/<name>/data.json): its edit_train
# and edit_heldout with the shared preserve_train and control_heldout lists, minus its drop_controls.
#   PICK (results/sweep7/pick.json: TRAIN, TAU, DZV from the picked row; or set TRAIN TAU DZV)  EDITS (all)
#   OUT (results/edits10)  DATA (data/edits10.json)  MAX (128)  TAU_KEEP (0.9)  MODEL ($MODEL_TINYLLAMA)
#   DEADLINE (HHMM in TZ, default none: start no further edit at or after that time of day)  TZ (Europe/Berlin)
# From the workstation: tools/remote.sh tools/ten_edits.sh
set -u
cd "$(dirname "$0")/.."
. ./config.local.sh
DATA=${DATA:-data/edits10.json}; OUT=${OUT:-results/edits10}; MAX=${MAX:-128}; TAU_KEEP=${TAU_KEEP:-0.9}
MODEL=${MODEL:-$MODEL_TINYLLAMA}; PICK=${PICK:-results/sweep7/pick.json}
if [ -z "${TRAIN:-}" ]; then
  set -- $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); r=[x for x in d['rows'] if x['name']==d['pick']][0]; print(r['train'], r['tau_edit'], r['dz'])" "$PICK")
  TRAIN=$1 TAU=$2 DZV=$3
fi
EDITS=${EDITS:-$(python3 -c "import json,sys; print(' '.join(e['name'] for e in json.load(open(sys.argv[1]))['edits']))" "$DATA")}
echo "recipe $TRAIN tau $TAU dz $DZV; edits $EDITS"
df -h /tmp | tail -1
DEADLINE=${DEADLINE:-}; TZ=${TZ:-Europe/Berlin}; export TZ
for e in $EDITS; do
  if [ -n "$DEADLINE" ] && [ "$(date +%H%M)" -ge "$DEADLINE" ]; then echo "deadline $DEADLINE: stop before $e"; break; fi
  mkdir -p "$OUT/$e"
  python3 - "$DATA" "$e" "$OUT/$e/data.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); e = [x for x in d["edits"] if x["name"] == sys.argv[2]][0]
keep = [i for i in range(len(d["control_heldout"])) if i not in e.get("drop_controls", [])]
out = dict(edit_train=e["edit_train"], edit_heldout=e["edit_heldout"], edit_keys=e["edit_keys"],
           preserve_train=d["preserve_train"], control_heldout=[d["control_heldout"][i] for i in keep],
           control_keys={"control_heldout": [d["control_keys"]["control_heldout"][i] for i in keep]})
json.dump(out, open(sys.argv[3], "w"), indent=1, ensure_ascii=False)
PY
  flock -w 7200 "$LOCK" env $PY_ENV python3 finetune.py --model "$MODEL" --data "$OUT/$e/data.json" --out "$OUT/$e" \
    --name "$e" --arm both --train "$TRAIN" --extra-bits 0 --lr-codes 1 --betas 0,0 --tau-edit "$TAU" \
    --tau-keep "$TAU_KEEP" --deadzone-q8 "$DZV" --steps "$MAX" --eval-every "$MAX" 2>&1 | grep -v -i warn > "$OUT/$e/log.txt"
  echo "$e $(date +%T)"
done
python3 tools/summarize_edits.py "$OUT" | tee "$OUT/summary.md"
