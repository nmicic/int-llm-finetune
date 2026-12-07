#!/bin/sh
# Recipe v2: gated loss (--tau-edit, --tau-keep), no momentum (--betas 0,0), extra_bits 0, lr_codes 1, the run
# ends by itself. Phases (PHASE):
#   a  float sweep A (tools/sweeps/v2_a.txt) into $SWEEP_OUT/a, then tools/pick_v2.py over it (a/pick.json, .md)
#   b  float sweep B over the layers in LAYERS, tau-edit in TAUS, dz in DZS into $SWEEP_OUT/b (b/sweep.txt), then
#      tools/pick_v2.py over A and B ($SWEEP_OUT/pick.json, pick.md); needs phase a's results
#   final  TRAIN=mlp@L TAU=x DZV=n: both arms with every list, the determinism check (int8 twice and crt), the
#      release-engine check and code moves (tools/release_check.sh, release_check.log), tools/summarize_run.py
#      (summary.md), and with STATE the narrow state twice (integer arm, state/); CONTROLS=1 adds the float arm
#      replaying the integer arm's gate (--replay-gate) and the float arm in float64, compares every pair of
#      trained tensors on all weights and on the codes that moved (tools/compare_trained.py --base-model, every
#      file first checked against the hash its run recorded: --record with the run's results.json) and writes
#      controls/summary.md (tools/summarize_controls.py).
# Variables (paths from config.local.sh: LOCK, PY_ENV, MODEL_TINYLLAMA):
#   PHASE (a)  MODEL ($MODEL_TINYLLAMA)  DATA (data/capital_edit_v2.json)  TAU_KEEP (0.9)  MAX (128)  EVAL (8)
#   SWEEP_OUT (results/sweep6)  LAYERS ("17 14")  TAUS ("0.5 0.9")  DZS ("2048 8192")
#   FINAL_OUT (results/tinyllama-v2)  TRAIN, TAU, DZV (final: required)  STATE (final: empty, no narrow state)
#   CONTROLS (1)  KEEP (0: after a final phase with exit 0, delete the trained files; 1: keep them)
#   CORE (final: integer core options of intft/flags.py, words, for every integer run; empty: revision 8's
#   defaults, --frac 24 --res-frac 32 --grad-bits 32; --legacy: the first results' arithmetic). Phases a and b run
#   the float arm only, so CORE does not apply there.
# Trained files of the final phase (the tensors of every run and the integer arm's gate; large, not for results/):
# recipe_v2.sh owns them. They go to its work folder of FINAL_OUT, runs/recipe-v2/<FINAL_OUT made safe>.<checksum
# of FINAL_OUT> (work_dir of tools/lib.sh), which no other FINAL_OUT uses; TRAINED is not taken (refused).
# tools/release_check.sh reads them there and deletes none. After exit 0 they are deleted, and the folder with
# them, unless KEEP=1; otherwise they are kept for the user, who deletes them (the files, then .out, then the
# folder). A rerun of the same FINAL_OUT reuses that folder only while it holds nothing but its .out file; a folder
# with files in it is refused, and so is one of another FINAL_OUT.
# Lock: the whole phase holds the host's shared lock (hold_lock of tools/lib.sh), from after the input checks.
# Records, appended, in SWEEP_OUT (phases a, b) or FINAL_OUT (final): commands.txt (every job's command;
# config.local.sh paths as <NAME>), exit_codes.txt ("JOB STATUS") and source_sha256.txt (the sources the phase
# runs, DATA among them; hashed again at the end if they changed); tools/release_check.sh adds its own to
# FINAL_OUT's.
# Logs (run_logged): a/sweep.log, b/sweep.log, final.log, release_check.log, state/state.log,
# controls/replay.log and fp64.log. pick_v2.py and the summaries read JSON only.
# Committed folders, and the commands that reproduce them with today's code (a rerun goes to a new folder):
#   results/sweep6, results/sweep7: float only; LAYERS "8 14" (the names in b/results.json). Same data and sweep
#   file; sweep6 ran the finetune.py of commit 61ae300, sweep7 that of 33eecbc (the review); today's code is
#   sweep7's setup:
#     tools/remote.sh PHASE=a SWEEP_OUT=results/sweep7-rerun tools/recipe_v2.sh
#     tools/remote.sh PHASE=b "LAYERS='8 14'" SWEEP_OUT=results/sweep7-rerun tools/recipe_v2.sh
#   results/tinyllama-v2: no core options recorded, so --legacy; the pick of results/sweep7/pick.json, no controls
#   (made before this script saved the gate; codes_vs_wide.json in its state/ was made by no script in the repo):
#     tools/remote.sh PHASE=final CORE=--legacy TRAIN=mlp@14 TAU=0.9 DZV=8192 STATE=act=32,delta=16,grad=16,mom=32 \
#       CONTROLS=0 FINAL_OUT=results/tinyllama-v2-rerun tools/recipe_v2.sh
#   results/tinyllama-v2.1: the same with CONTROLS=1 (its controls/summary.md was written by hand with
#   tools/summarize_controls.py, which this script now runs):
#     tools/remote.sh PHASE=final CORE=--legacy TRAIN=mlp@14 TAU=0.9 DZV=8192 STATE=act=32,delta=16,grad=16,mom=32 \
#       FINAL_OUT=results/tinyllama-v2.1-rerun tools/recipe_v2.sh
# Exit status: 0 done; 1 a step failed (a sweep, the main run (nothing after it runs), the release check, a
# summary, a control run or comparison; the trained files are kept); 2 refused (PHASE, missing TRAIN TAU DZV,
# CORE, CONTROLS, KEEP, TRAINED or WORK given, outputs already there, the work folder another FINAL_OUT's or
# holding files): nothing written or deleted; 3 finished, but some settings of a sweep or rows of the release check
# failed (named on the last line; the trained files are kept); 75 the lock stayed busy for two hours: nothing ran
# and nothing was written; give the same command again.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
cd "$(dirname "$0")/.."
. ./config.local.sh
. ./tools/lib.sh
PHASE=${PHASE:-a}; MODEL=${MODEL:-$MODEL_TINYLLAMA}; DATA=${DATA:-data/capital_edit_v2.json}
TAU_KEEP=${TAU_KEEP:-0.9}; MAX=${MAX:-128}; EVAL=${EVAL:-8}; SWEEP_OUT=${SWEEP_OUT:-results/sweep6}
LAYERS=${LAYERS:-17 14}; TAUS=${TAUS:-0.5 0.9}; DZS=${DZS:-2048 8192}
FINAL_OUT=${FINAL_OUT:-results/tinyllama-v2}; STATE=${STATE:-}; CONTROLS=${CONTROLS:-1}; KEEP=${KEEP:-0}
CORE=${CORE:-}
refuse() { echo "recipe_v2.sh: $*; nothing written or deleted" >&2; exit 2; }
# input_check, work_check, work_free and rec_*: the record block of tools/lib.sh (it calls refuse above)

W=$(work_dir recipe-v2 "$FINAL_OUT")
[ -z "${TRAINED:-}${WORK:-}" ] || refuse "TRAINED, WORK: not taken: the trained files go to the work folder of" \
  "FINAL_OUT ($W)"
# shellcheck disable=SC2086  # CORE is words on purpose
input_check "CORE: not integer core options of intft/flags.py" python3 -B -c 'import argparse, sys
sys.path[:0] = ["intft"]; import flags
p = argparse.ArgumentParser(prog="CORE"); flags.add_core_flags(p); p.parse_args(sys.argv[1:])' $CORE
case $PHASE in
  a|b) REC=$SWEEP_OUT ;;
  final)
     [ -n "${TRAIN:-}" ] && [ -n "${TAU:-}" ] && [ -n "${DZV:-}" ] || refuse "PHASE=final needs TRAIN, TAU and DZV"
     case $CONTROLS$KEEP in [01][01]) ;; *) refuse "CONTROLS and KEEP: 0 or 1" ;; esac
     REC=$FINAL_OUT ;;
  *) refuse "PHASE: a, b or final (got $PHASE)" ;;
esac
check_state() {  # what must hold before the phase and while it runs: checked before hold_lock and again after it
  case $PHASE in
    a) [ ! -e "$SWEEP_OUT/a/results.json" ] || refuse "$SWEEP_OUT/a/results.json exists: a rerun goes to a new" \
         "SWEEP_OUT" ;;
    b) [ -f "$SWEEP_OUT/a/results.json" ] || refuse "PHASE=b needs phase a's $SWEEP_OUT/a/results.json"
       for f in "$SWEEP_OUT/b/results.json" "$SWEEP_OUT/pick.json"; do
         [ ! -e "$f" ] || refuse "$f exists: a rerun goes to a new SWEEP_OUT"
       done ;;
    final)
       for f in "$FINAL_OUT/results.json" "$FINAL_OUT/release_answers.tsv" "$FINAL_OUT/code_moves.json"; do
         [ ! -e "$f" ] || refuse "$f exists: a rerun goes to a new FINAL_OUT"
       done
       work_check "$W" "$FINAL_OUT"
       work_check "$(work_dir release-check "$FINAL_OUT")" "$FINAL_OUT" ;;
  esac
}

failed_steps=; failed_rows=
step_failed() { echo "recipe_v2.sh: $*" >&2; failed_steps="$failed_steps; $*"; }
rows_failed() { echo "recipe_v2.sh: $*" >&2; failed_rows="$failed_rows; $*"; }
finish() {
  if [ -n "$failed_steps" ]; then echo "recipe_v2.sh: failed:${failed_steps#;}" >&2; exit 1; fi
  if [ -n "$failed_rows" ]; then echo "recipe_v2.sh: finished, but:${failed_rows#;}" >&2; exit 3; fi
  exit 0
}
ft() {  # NAME LOG ARG...: finetune.py with the recipe's common arguments; returns its exit status
  _name=$1 _log=$2; shift 2
  rec_run "$_name" "$_log" python3 finetune.py --model "$MODEL" --data "$DATA" --extra-bits 0 --lr-codes 1 \
    --betas 0,0 --tau-keep "$TAU_KEEP" --steps "$MAX" "$@" > /dev/null
}
sweep() {  # NAME LOG ARG...: a --sweep run; a failure other than failed settings stops the phase
  st=0
  ft "$@" || st=$?
  echo "$1: exit $st ($(tail -n 1 "$2" | cut -c1-160))"
  case $st in
    0) ;;
    3) rows_failed "$1: some settings failed ($(tail -n 1 "$2"))" ;;
    *) step_failed "$1: finetune.py exit status $st (log: $2)"; finish ;;
  esac
}
pick() {  # JSON MD RESULTS...: tools/pick_v2.py
  _json=$1 _md=$2; shift 2; st=0
  rec_do pick python3 -B tools/pick_v2.py "$@" --json "$_json" > "$_md.new" || st=$?
  if [ "$st" = 0 ]; then mv "$_md.new" "$_md"; cat "$_md"
  else rm -f "${_md:?}.new"; step_failed "tools/pick_v2.py exit status $st"; fi
}
check_state
hold_lock
check_state
[ "$PHASE" != final ] || claim_work "$W" "$FINAL_OUT" || :
gpu_status
set -- tools/recipe_v2.sh tools/lib.sh finetune.py intft/__init__.py intft/core.py intft/grid.py intft/flags.py \
  intft/floatref.py tools/pick_v2.py tools/summarize_run.py tools/summarize_controls.py tools/compare_trained.py \
  tools/precision_ladder.py tools/release_check.sh tools/state_ladder.py "$DATA"
[ "$PHASE" != a ] || set -- "$@" tools/sweeps/v2_a.txt
rec_start "$REC" "recipe_v2.sh PHASE=$PHASE" "$@"
case $PHASE in
  a) mkdir -p "$SWEEP_OUT/a"
     sweep sweep_a "$SWEEP_OUT/a/sweep.log" --out "$SWEEP_OUT/a" --sweep tools/sweeps/v2_a.txt --arm fp \
       --tau-edit 0.7 --deadzone-q8 4096 --eval-every "$EVAL"
     pick "$SWEEP_OUT/a/pick.json" "$SWEEP_OUT/a/pick.md" "$SWEEP_OUT/a/results.json" ;;
  b) mkdir -p "$SWEEP_OUT/b"
     for l in $LAYERS; do for t in $TAUS; do for d in $DZS; do
       echo "--name B_mlp${l}_t${t}_dz$d --train mlp@$l --tau-edit $t --deadzone-q8 $d"
     done; done; done > "$SWEEP_OUT/b/sweep.txt"
     sweep sweep_b "$SWEEP_OUT/b/sweep.log" --out "$SWEEP_OUT/b" --sweep "$SWEEP_OUT/b/sweep.txt" --arm fp \
       --tau-edit 0.7 --eval-every "$EVAL"
     pick "$SWEEP_OUT/pick.json" "$SWEEP_OUT/pick.md" "$SWEEP_OUT/a/results.json" "$SWEEP_OUT/b/results.json" ;;
  final)
     echo "recipe_v2.sh: the trained files go to $W"
     st=0
     # shellcheck disable=SC2086  # CORE is words on purpose
     ft final "$FINAL_OUT/final.log" --out "$FINAL_OUT" --arm both --train "$TRAIN" --tau-edit "$TAU" \
       --deadzone-q8 "$DZV" --eval-every "$EVAL" --grad-check --test --determinism int8,int8,crt --save-trained "$W" \
       --save-gate "$W/gate.int.pt" $CORE || st=$?
     echo "final: exit $st ($(tail -n 1 "$FINAL_OUT/final.log" | cut -c1-160))"
     if [ "$st" != 0 ]; then
       step_failed "the main run: finetune.py exit status $st (log: $FINAL_OUT/final.log)"; finish
     fi
     name=$(python3 -B -c 'import json, re, sys
print(re.sub(r"[^A-Za-z0-9_.-]", "_", json.load(open(sys.argv[1]))["runs"][0]["name"]))' "$FINAL_OUT/results.json") \
       || { step_failed "cannot read the run's name from $FINAL_OUT/results.json"; finish; }
     st=0
     rec_run release_check "$FINAL_OUT/release_check.log" env KEEP= EXTRA= TRAINED="$W" OUT="$FINAL_OUT" \
       sh tools/release_check.sh > /dev/null || st=$?
     echo "release check: exit $st ($(tail -n 1 "$FINAL_OUT/release_check.log" | cut -c1-160))"
     case $st in
       0) ;;
       3) rows_failed "release check: some rows failed ($FINAL_OUT/release_answers.tsv)" ;;
       *) step_failed "release check: exit status $st (log: $FINAL_OUT/release_check.log)" ;;
     esac
     st=0; rec_do summarize_run python3 -B tools/summarize_run.py "$FINAL_OUT" > "$FINAL_OUT/summary.md.new" || st=$?
     if [ "$st" = 0 ]; then mv "$FINAL_OUT/summary.md.new" "$FINAL_OUT/summary.md"
     else rm -f "${FINAL_OUT:?}/summary.md.new"; step_failed "tools/summarize_run.py exit status $st"; fi
     if [ -n "$STATE" ]; then
       mkdir -p "$FINAL_OUT/state"
       printf -- '--name narrow1 --state %s\n--name narrow2 --state %s\n' "$STATE" "$STATE" \
         > "$FINAL_OUT/state/sweep.txt"
       st=0
       # shellcheck disable=SC2086  # CORE is words on purpose
       ft state "$FINAL_OUT/state/state.log" --out "$FINAL_OUT/state" --sweep "$FINAL_OUT/state/sweep.txt" \
         --arm int --train "$TRAIN" --tau-edit "$TAU" --deadzone-q8 "$DZV" --eval-every "$EVAL" --save-trained "$W" \
         $CORE || st=$?
       echo "state: exit $st ($(tail -n 1 "$FINAL_OUT/state/state.log" | cut -c1-160))"
       case $st in
         0) ;;
         3) rows_failed "state: some settings failed ($(tail -n 1 "$FINAL_OUT/state/state.log"))" ;;
         *) step_failed "state: finetune.py exit status $st (log: $FINAL_OUT/state/state.log)" ;;
       esac
     fi
     if [ "$CONTROLS" = 1 ]; then
       mkdir -p "$FINAL_OUT/controls"
       for c in replay fp64; do
         if [ "$c" = replay ]; then extra="--replay-gate $W/gate.int.pt"; else extra="--fp-dtype float64"; fi
         st=0
         # shellcheck disable=SC2086  # extra is words on purpose
         ft "control.$c" "$FINAL_OUT/controls/$c.log" --out "$FINAL_OUT/controls/$c" --name "$c" --arm fp \
           --train "$TRAIN" --tau-edit "$TAU" --deadzone-q8 "$DZV" --eval-every "$MAX" --test $extra \
           --save-trained "$W" || st=$?
         echo "control $c: exit $st"
         [ "$st" = 0 ] || step_failed "control $c: finetune.py exit status $st (log: $FINAL_OUT/controls/$c.log)"
       done
       # the records of the runs whose files are compared: every file is checked against its run's hash
       records=
       for r in "$FINAL_OUT/results.json" "$FINAL_OUT/state/results.json" "$FINAL_OUT/controls/replay/results.json" \
                "$FINAL_OUT/controls/fp64/results.json"; do
         [ ! -f "$r" ] || records="$records --record $r"
       done
       int=$W/$name.int.master.safetensors; fp=$W/$name.fp.master.safetensors
       set --
       for f in "$W/replay.fp.master.safetensors" "$W/fp64.fp.master.safetensors" "$W"/narrow*.int.master.safetensors
       do
         [ ! -f "$f" ] || set -- "$@" "$f"
       done
       st=0
       # shellcheck disable=SC2086  # records is words on purpose (no spaces in these paths)
       rec_locked compare.vs_int python3 tools/compare_trained.py "$int" "$fp" "$@" --base-model "$MODEL" $records \
         --json "$FINAL_OUT/controls/vs_int.json" > /dev/null || st=$?
       [ "$st" = 0 ] || step_failed "tools/compare_trained.py (vs_int.json) exit status $st"
       if [ -f "$W/fp64.fp.master.safetensors" ]; then
         st=0
         # shellcheck disable=SC2086  # records is words on purpose
         rec_locked compare.fp32_vs_fp64 python3 tools/compare_trained.py "$fp" "$W/fp64.fp.master.safetensors" \
           --base-model "$MODEL" $records --json "$FINAL_OUT/controls/fp32_vs_fp64.json" > /dev/null || st=$?
         [ "$st" = 0 ] || step_failed "tools/compare_trained.py (fp32_vs_fp64.json) exit status $st"
       fi
       st=0
       rec_do summarize_controls python3 -B tools/summarize_controls.py "$FINAL_OUT" \
         > "$FINAL_OUT/controls/summary.md.new" || st=$?
       if [ "$st" = 0 ]; then mv "$FINAL_OUT/controls/summary.md.new" "$FINAL_OUT/controls/summary.md"
       else rm -f "${FINAL_OUT:?}/controls/summary.md.new"; step_failed "tools/summarize_controls.py exit status $st"
       fi
     fi
     if [ "$KEEP" = 0 ] && [ -z "$failed_steps$failed_rows" ]; then
       # W held nothing but .out when the phase began (work_check, under the lock): every file in it is this run's
       for b in "$name.int" "$name.fp" narrow1.int narrow2.int replay.fp fp64.fp; do
         rm -f "${W:?}/${b:?}.master.safetensors" "${W:?}/${b:?}.exported.safetensors"
       done
       rm -f "${W:?}/gate.int.pt"
       work_free "$W"
     elif [ "$KEEP" = 1 ]; then
       echo "recipe_v2.sh: KEEP=1: the trained files stay in $W"
     else
       echo "recipe_v2.sh: the trained files are kept in $W" >&2
     fi ;;
esac
finish
