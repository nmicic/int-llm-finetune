#!/bin/sh
# Reproduce the TinyLlama experiment end to end on the GPU host: core check, then the integer and the float fine-tune
# on the same data with the same rule, their comparison and the determinism check (finetune.py --arm both), and with
# RELEASE=1 the release-engine check of the trained tensors (tools/release_check.sh).
# Paths come from config.local.sh (LOCK, PY_ENV, MODEL_TINYLLAMA; with RELEASE=1 also RELEASE_DIR, RELEASE_MGWI
# and RELEASE_LD_LIBRARY_PATH); the recipe from the environment:
#   TRAIN (mlp@17)  EXTRA (extra bits of the master grid, 0: the trained matrices stay release int16 codes after
#   every step)  DZ (deadzone_q8, 4096)  LR (lr_codes, 1)  STEPS (12)  EVAL (4)
#   DET (backends for the determinism check, int8,crt,f64)  DET_STEPS (0 = STEPS)
#   OUT (results/tinyllama; must not hold results.json or check_core.json yet: a rerun goes to a new folder)
#   CHECK (1: run tools/check_core.py first; a failed check stops the run before training)
#   TEST (1: also answer the test lists, finetune.py --test; never use them to choose a recipe)
#   CORE (integer core options of intft/flags.py, words, for the check and the integer arm; empty: revision 8's
#   defaults, --frac 24 --res-frac 32 --grad-bits 32; --legacy: the first results' arithmetic)
#   RELEASE (0; 1: then tools/release_check.sh on OUT and its tensors, log $OUT/release_check.log; OUT must not hold
#   its outputs yet, and RELEASE_MGWI and RELEASE_DIR/tools/generate.py must exist)
#   KEEP (0: after RELEASE=1 ended with exit 0, delete the trained tensors; 1: keep them)
# Trained tensors (large, not for results/): run.sh owns them. They go to its work folder of OUT,
# runs/run/<OUT made safe>.<checksum of OUT> (work_dir of tools/lib.sh; printed at the start), which no other OUT
# uses; TRAINED is not taken (refused). With RELEASE=1 and exit 0 they are deleted, and the folder with them,
# unless KEEP=1. Otherwise they are kept there: tools/release_check.sh with the same OUT finds them, and whoever is
# done with them deletes them (the files, then .out, then the folder). A rerun of the same OUT reuses that folder
# only while it holds nothing but its .out file; a folder with files in it is refused, and so is one of another OUT.
# Lock: the whole run holds the host's shared lock (hold_lock of tools/lib.sh), from after the input checks.
# Records in OUT, appended: commands.txt (every job's command; config.local.sh paths as <NAME>), exit_codes.txt
# ("JOB STATUS") and source_sha256.txt (the sources this run runs; hashed again at the end if they changed).
# Logs: $OUT/check_core.log, $OUT/log.txt and $OUT/release_check.log (run_logged of tools/lib.sh).
# Committed folders, and the commands that reproduce them with today's code (a rerun goes to a new OUT):
#   results/tinyllama: made before the core options existed, so CORE=--legacy. Whether the core check ran is not
#     recorded (no check_core.json was kept):
#       tools/remote.sh CORE=--legacy RELEASE=1 OUT=results/tinyllama-legacy-rerun ./run.sh
#   results/tinyllama-f24-g32 (its integer arm and check_core.json record --frac 24 --res-frac 32 --grad-bits 32):
#       tools/remote.sh "CORE='--frac 24 --res-frac 32 --grad-bits 32'" RELEASE=1 \
#         OUT=results/tinyllama-f24-g32-rerun ./run.sh
#   results/tinyllama-master-x5: not reproducible with this script (its NOTE.md: an 8-prompt preserve set that is
#     not in the repo and the exporter's earlier rounding of ties).
#   Their release_answers.tsv and code_moves.json come from tools/release_check.sh, which RELEASE=1 runs.
# Exit status: 0 done; 1 a step failed (tools/check_core.py: the fine-tune did not run; finetune.py; the release
# check, other than by its rows), after its log was written, the trained tensors kept; 2 refused (CORE, RELEASE,
# KEEP, TRAINED given, OUT already used, a work folder another OUT's or holding files, RELEASE=1 without the release
# checkpoint or engine): nothing written; 3 finished, but some rows of the release check failed (FAILED rows in
# release_answers.tsv; the trained tensors kept); 75 the lock stayed busy for two hours: nothing ran and nothing
# was written; give the same command again.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
cd "$(dirname "$0")"
. ./config.local.sh
. ./tools/lib.sh
TRAIN=${TRAIN:-mlp@17}; EXTRA=${EXTRA:-0}; DZ=${DZ:-4096}; LR=${LR:-1}; STEPS=${STEPS:-12}; EVAL=${EVAL:-4}
CHECK=${CHECK:-1}; TEST=${TEST:-1}; testflag=; [ "$TEST" = 1 ] && testflag=--test
CORE=${CORE:-}; RELEASE=${RELEASE:-0}; KEEP=${KEEP:-0}
DET=${DET:-int8,crt,f64}; DET_STEPS=${DET_STEPS:-0}; OUT=${OUT:-results/tinyllama}
refuse() { echo "run.sh: $*; nothing written" >&2; exit 2; }
# input_check, work_check, work_free and rec_*: the record block of tools/lib.sh (it calls refuse above)

# checks before anything is written
W=$(work_dir run "$OUT")
[ -z "${TRAINED:-}" ] || refuse "TRAINED: not taken: the tensors go to run.sh's work folder of OUT ($W)"
case $RELEASE$KEEP in [01][01]) ;; *) refuse "RELEASE and KEEP: 0 or 1 (got $RELEASE and $KEEP)" ;; esac
# shellcheck disable=SC2086  # CORE is words on purpose
input_check "CORE: not integer core options of intft/flags.py" python3 -B -c 'import argparse, sys
sys.path[:0] = ["intft"]; import flags
p = argparse.ArgumentParser(prog="CORE"); flags.add_core_flags(p); p.parse_args(sys.argv[1:])' $CORE
check_state() {  # what must hold before the run and while it runs: checked before hold_lock and again after it
  for f in "$OUT/results.json" "$OUT/check_core.json"; do
    [ ! -e "$f" ] || refuse "$f exists: a rerun goes to a new OUT"
  done
  work_check "$W" "$OUT"
  [ "$RELEASE" = 1 ] || return 0
  [ -f "${RELEASE_MGWI:-}" ] || refuse "RELEASE=1: RELEASE_MGWI (config.local.sh): no such file"
  [ -f "${RELEASE_DIR:-}/tools/generate.py" ] || refuse "RELEASE=1: RELEASE_DIR (config.local.sh): no generate.py"
  for f in "$OUT/release_answers.tsv" "$OUT/code_moves.json" "$OUT/release_patch.fp.json" \
           "$OUT/release_patch.int.json"; do
    [ ! -e "$f" ] || refuse "$f exists: a rerun goes to a new OUT"
  done
  work_check "$(work_dir release-check "$OUT")" "$OUT"
}
check_state
hold_lock
check_state
claim_work "$W" "$OUT" || :
echo "run.sh: the trained tensors go to $W"
gpu_status
rec_start "$OUT" run.sh run.sh tools/lib.sh finetune.py intft/__init__.py intft/core.py intft/grid.py intft/flags.py \
  intft/floatref.py tools/check_core.py
if [ "$CHECK" = 1 ]; then
  status=0
  # shellcheck disable=SC2086  # CORE is words on purpose
  rec_run check_core "$OUT/check_core.log" python3 tools/check_core.py --model "$MODEL_TINYLLAMA" \
    --train all@11,all@20 --out "$OUT/check_core.json" $CORE || status=$?
  if [ "$status" != 0 ]; then
    work_free "$W"
    echo "run.sh: tools/check_core.py exit status $status (log: $OUT/check_core.log); the fine-tune did not run" >&2
    exit 1
  fi
fi
status=0
# shellcheck disable=SC2086  # testflag and CORE are words on purpose
rec_run train "$OUT/log.txt" python3 finetune.py --model "$MODEL_TINYLLAMA" --out "$OUT" --arm both \
  --train "$TRAIN" --extra-bits "$EXTRA" --lr-codes "$LR" --deadzone-q8 "$DZ" --steps "$STEPS" --eval-every "$EVAL" \
  $testflag --grad-check --determinism "$DET" --determinism-steps "$DET_STEPS" --save-trained "$W" $CORE \
  || status=$?
if [ "$status" != 0 ]; then
  echo "run.sh: finetune.py exit status $status (log: $OUT/log.txt); what it saved is kept in $W" >&2
  exit 1
fi
if [ "$RELEASE" = 0 ]; then
  echo "run.sh: the trained tensors are in $W (tools/release_check.sh with OUT=$OUT reads them); delete them when done"
  exit 0
fi
status=0
rec_run release_check "$OUT/release_check.log" env KEEP= EXTRA= OUT="$OUT" TRAINED="$W" sh tools/release_check.sh \
  || status=$?
case $status in
  0) ;;
  3) echo "run.sh: the release check finished, but some rows failed ($OUT/release_answers.tsv); the trained tensors" \
       "are kept in $W" >&2
     exit 3 ;;
  *) echo "run.sh: tools/release_check.sh exit status $status (log: $OUT/release_check.log); the trained tensors are" \
       "kept in $W" >&2
     exit 1 ;;
esac
if [ "$KEEP" = 1 ]; then
  echo "run.sh: KEEP=1: the trained tensors stay in $W"
  exit 0
fi
# W held nothing but .out when the run began (work_check, under the lock), so every tensor file in it is this run's
rm -f "${W:?}"/*.master.safetensors "${W:?}"/*.exported.safetensors
work_free "$W"
