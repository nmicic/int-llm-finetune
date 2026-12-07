#!/bin/sh
# Single-fact edits from one file (data/edits10.json) with one recipe, both arms, one run per edit, then one
# table (tools/summarize_edits.py). Each edit becomes its own data file ($OUT/<name>/data.json): its edit_train
# and edit_heldout with the shared preserve_train and control_heldout lists, minus its drop_controls.
# Variables (paths from config.local.sh: LOCK, PY_ENV, MODEL_TINYLLAMA):
#   PICK (results/sweep7/pick.json: TRAIN, TAU, DZV from its picked row; or set all three of TRAIN TAU DZV)
#   EDITS (every edit of DATA; names of DATA's edits, each not yet in OUT)  OUT (results/edits10)
#   DATA (data/edits10.json)  MAX (128)  TAU_KEEP (0.9)  MODEL ($MODEL_TINYLLAMA)
#   DEADLINE (HHMM in TZ, default none: start no further edit at or after that time of day)  TZ (Europe/Berlin)
#   CORE (integer core options of intft/flags.py, words, for the integer arm; empty: revision 8's defaults,
#   --frac 24 --res-frac 32 --grad-bits 32; --legacy: the first results' arithmetic)
# Lock: the whole run holds the host's shared lock (hold_lock of tools/lib.sh), from after the input checks.
# Records in OUT, appended: commands.txt (every job's command; config.local.sh paths as <NAME>), exit_codes.txt
# ("JOB STATUS", the job of an edit named by the edit) and source_sha256.txt (the sources this run runs, DATA among
# them; hashed again at the end if they changed). A run with EDITS adds to the records of the folder it continues.
# Logs: $OUT/<edit>/log.txt (run_logged). $OUT/summary.md is written again from every edit in OUT (a run with
# EDITS continues a folder a DEADLINE stopped), and names the edits of this run that failed or did not start.
# Committed folder, and the command that reproduces it with today's code (a rerun goes to a new OUT):
#   results/edits10: no core options recorded, so --legacy; recipe mlp@14, tau 0.9, dz 8192, 128 steps (the pick
#   of results/sweep7/pick.json):
#     tools/remote.sh CORE=--legacy OUT=results/edits10-rerun tools/ten_edits.sh
# Exit status: 0 every edit done; 1 a step failed (every edit failed, or the summary); 2 refused (PICK, TRAIN
# without TAU and DZV, DATA, EDITS, an edit already in OUT, DEADLINE, CORE): nothing written; 3 finished, but some
# edits failed or were not started before DEADLINE (named on the last line and in summary.md); 75 the lock stayed
# busy for two hours: nothing ran and nothing was written; give the same command again.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
cd "$(dirname "$0")/.."
. ./config.local.sh
. ./tools/lib.sh
DATA=${DATA:-data/edits10.json}; OUT=${OUT:-results/edits10}; MAX=${MAX:-128}; TAU_KEEP=${TAU_KEEP:-0.9}
MODEL=${MODEL:-$MODEL_TINYLLAMA}; PICK=${PICK:-results/sweep7/pick.json}; CORE=${CORE:-}
DEADLINE=${DEADLINE:-}; TZ=${TZ:-Europe/Berlin}; export TZ
refuse() { echo "ten_edits.sh: $*; nothing written" >&2; exit 2; }
# input_check, work_check, work_free and rec_*: the record block of tools/lib.sh (it calls refuse above)

if [ -z "${TRAIN:-}" ]; then
  [ -z "${TAU:-}${DZV:-}" ] || refuse "TAU or DZV given without TRAIN: give all three, or none (PICK)"
  recipe=$(python3 -B -c 'import json, sys; d = json.load(open(sys.argv[1]))
r = [x for x in d["rows"] if x["name"] == d["pick"]][0]; print(r["train"], r["tau_edit"], r["dz"])' "$PICK") \
    || refuse "PICK: no picked row in $PICK"
  # shellcheck disable=SC2086  # three words on purpose
  set -- $recipe
  [ $# = 3 ] || refuse "PICK: the picked row of $PICK gives no train, tau_edit and dz"
  TRAIN=$1 TAU=$2 DZV=$3
elif [ -z "${TAU:-}" ] || [ -z "${DZV:-}" ]; then
  refuse "TRAIN given: give TAU and DZV too"
fi
all=$(python3 -B -c 'import json, sys; print(" ".join(e["name"] for e in json.load(open(sys.argv[1]))["edits"]))' \
  "$DATA") || refuse "DATA: cannot read the edits of $DATA"
EDITS=${EDITS:-$all}
for e in $EDITS; do
  case " $all " in *" $e "*) ;; *) refuse "EDITS: $e is not an edit of $DATA" ;; esac
done
check_state() {  # what must hold before the run and while it runs: checked before hold_lock and again after it
  for e in $EDITS; do
    [ ! -e "$OUT/$e/results.json" ] && [ ! -e "$OUT/$e/log.txt" ] || refuse "$OUT/$e exists: a rerun goes to a new OUT"
  done
}
case "$DEADLINE" in ''|[0-2][0-9][0-5][0-9]) ;; *) refuse "DEADLINE: HHMM (got $DEADLINE)" ;; esac
# shellcheck disable=SC2086  # CORE is words on purpose
input_check "CORE: not integer core options of intft/flags.py" python3 -B -c 'import argparse, sys
sys.path[:0] = ["intft"]; import flags
p = argparse.ArgumentParser(prog="CORE"); flags.add_core_flags(p); p.parse_args(sys.argv[1:])' $CORE
check_state
hold_lock
check_state
echo "recipe $TRAIN tau $TAU dz $DZV; edits $EDITS"
gpu_status
rec_start "$OUT" ten_edits.sh tools/ten_edits.sh tools/lib.sh finetune.py intft/__init__.py intft/core.py \
  intft/grid.py intft/flags.py intft/floatref.py tools/summarize_edits.py "$DATA"
done_=; bad=; late=
for e in $EDITS; do
  if [ -n "$DEADLINE" ] && [ "$(date +%H%M)" -ge "$DEADLINE" ]; then
    echo "deadline $DEADLINE: $e not started"; late="$late $e"; continue
  fi
  mkdir -p "$OUT/$e"
  st=0
  python3 -B - "$DATA" "$e" "$OUT/$e/data.json" <<'PY' || st=$?
import json, sys
d = json.load(open(sys.argv[1])); e = [x for x in d["edits"] if x["name"] == sys.argv[2]][0]
keep = [i for i in range(len(d["control_heldout"])) if i not in e.get("drop_controls", [])]
out = dict(edit_train=e["edit_train"], edit_heldout=e["edit_heldout"], edit_keys=e["edit_keys"],
           preserve_train=d["preserve_train"], control_heldout=[d["control_heldout"][i] for i in keep],
           control_keys={"control_heldout": [d["control_keys"]["control_heldout"][i] for i in keep]})
json.dump(out, open(sys.argv[3], "w"), indent=1, ensure_ascii=False)
PY
  if [ "$st" = 0 ]; then
    # shellcheck disable=SC2086  # CORE is words on purpose
    rec_run "$e" "$OUT/$e/log.txt" python3 finetune.py --model "$MODEL" --data "$OUT/$e/data.json" \
      --out "$OUT/$e" --name "$e" --arm both --train "$TRAIN" --extra-bits 0 --lr-codes 1 --betas 0,0 \
      --tau-edit "$TAU" --tau-keep "$TAU_KEEP" --deadzone-q8 "$DZV" --steps "$MAX" --eval-every "$MAX" $CORE \
      > /dev/null || st=$?
  else
    rec_exit "$e.data" "$st"
  fi
  echo "$e: exit $st $(date +%T)"
  if [ "$st" = 0 ]; then done_="$done_ $e"; else bad="$bad $e"; fi
done
st=0; rec_do summarize python3 -B tools/summarize_edits.py "$OUT" > "$OUT/summary.md.new" || st=$?
if [ "$st" != 0 ]; then
  rm -f "${OUT:?}/summary.md.new"
  echo "ten_edits.sh: tools/summarize_edits.py exit status $st; no summary written" >&2
  exit 1
fi
{ [ -z "$bad" ] || printf '\nFailed edits (exit status not 0):%s\n' "$bad"
  [ -z "$late" ] || printf '\nNot started (DEADLINE %s):%s\n' "$DEADLINE" "$late"
} >> "$OUT/summary.md.new"
mv "$OUT/summary.md.new" "$OUT/summary.md"
cat "$OUT/summary.md"
if [ -n "$bad" ] && [ -z "$done_" ]; then echo "ten_edits.sh: every edit failed:$bad" >&2; exit 1; fi
if [ -n "$bad$late" ]; then
  echo "ten_edits.sh: finished, but${bad:+ failed:$bad}${bad:+${late:+;}}${late:+ not started:$late}" >&2
  exit 3
fi
