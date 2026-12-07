#!/bin/sh
# Precision ladder: the integer core's forward and backward settings against float arms, on one model and
# one recipe. Trains every run of SWEEP in one process (the float32 arm and the integer arm once per core
# setting; the model is loaded and the base answers generated once) and every float64 arm of F64 in a
# process of its own (fp64: finetune.py --fp-dtype float64, model.double() as transformers runs it; fp64x:
# --fp-dtype float64x, model.double() with exact float64 rotary tables and float64 norms). Every run saves
# its trained master tensors to WORK (--save-trained WORK --save-master-only), the work folder of this OUT
# (below). Then tools/precision_ladder.py checks every tensor file against the hash its process recorded,
# compares every run's release codes (the exporter's rule, tools/compare_trained.py) with REF and with the
# float32 arm and its answers with REF's, writes $OUT/summary.md and $OUT/summary.json, and deletes the trained
# tensors it loaded (those files, then WORK when nothing else is left in it).
#
# Variables (environment, or NAME=value words before the script):
#   MODEL  (tinyllama)  "tinyllama" (config MODEL_TINYLLAMA), a folder name under config MODELS_DIR, or a path
#   DATA   (data/capital_edit.json)  TRAIN (mlp@17)  STEPS (12)  DZ (4096, --deadzone-q8)  GEMM (int8)
#          every run also gets --lr-codes 1 --extra-bits 0 (the first recipe; Lion betas unless ARGS says)
#   ARGS   ()           more finetune.py flags for every run, e.g. "--betas 0,0 --tau-edit 0.9 --tau-keep 0.9"
#   SWEEP  (tools/sweeps/precision_ladder.txt)  one run per line: --name NAME --arm fp|int [core flags]; every
#                       integer line of the committed sweeps states its core options in full (--legacy, or
#                       --frac, --res-frac and --grad-bits), so a line means what it meant when it was recorded
#   RUNS   ()           names of SWEEP lines to run, in this order (words); empty: every line of SWEEP. Today's
#                       default core (revision 8: --frac 24 --res-frac 32 --grad-bits 32) is the row f24-g32;
#                       legacy is the first results' arithmetic. A word must equal the word after --name of a
#                       line (exact, not a pattern) and appear once. The lines used are written to
#                       $OUT/sweep.txt; no line, no sweep process
#   F64    (fp64 fp64x) float64 arms to add, each its own process, in this order (each once); F64= adds none
#   REF    (fp64x)      the run every run is compared with (a name of F64 or of SWEEP); when it is missing,
#                       failed or has no tensors, the comparison falls back to FP32 and the summary says so
#   FP32   (fp32)       the float32 arm's name in SWEEP: the second comparison
#   EVAL   (STEPS)      --eval-every of the float arms (they evaluate at their last step in any case)
#   PREV   ()           optional: the summary.json of an earlier ladder (e.g. another core revision) whose
#                       "differ from REF" counts are shown next to this ladder's, run by run. A PREV that is set
#                       but is not a file is refused (exit 2) before anything runs, whatever PHASES says
#   OUT    (results/precision-ladder/run)   a new folder (a committed one, e.g. results/precision-ladder/first,
#                       holds a ladder and is refused): results, logs ($OUT/NAME.log for fp64, fp64x and sweep;
#                       compare.log), exit codes ($OUT/exit_codes.txt: one "PROCESS STATUS" line per training
#                       process), commands ($OUT/commands.txt), the sources' sha256 ($OUT/source_sha256.txt;
#                       when they changed before the last training process ended, a second block hashed after
#                       it, under a "#" note, and a message). The train phase refuses an OUT that already holds
#                       a ladder (results are never overwritten: choose a new OUT). A leading ./ and trailing /
#                       are dropped; otherwise write an OUT the same way each time (it names the work folder)
#   MIN_FREE_GB (3)     stop before a training process when the file system of runs/ has less free space
#                       (one TinyLlama mlp@17 set: 0.14 GB in float32, 0.28 GB in float64)
#   PHASES (train compare)  train: the processes; compare: tools/precision_ladder.py, then the deletion.
#                       When the comparison fails the tensors stay in WORK, summary.* and compare.log are left
#                       as they were (its output: $OUT/compare.failed.log): rerun with PHASES=compare. The
#                       comparison stops without writing when $OUT/summary.json holds a code comparison
#                       of a run whose tensors are gone (a finished ladder).
#                       render (alone; no model, no WORK, no lock: it trains and loads nothing and also
#                       runs where flock is missing): tools/precision_ladder.py --render
#                       writes summary.md and summary.json again from the per-process results, carrying over
#                       the tensor-derived fields of $OUT/summary.json whose trainer hashes still match and
#                       naming the others (compare.log is kept)
#                       PHASES=compare and PHASES=render without train need an OUT that holds a ladder (an
#                       exit_codes.txt with a process in it), render also its summary.json; otherwise they are
#                       refused (exit 2) before anything is written (no OUT, no WORK)
#                       Why render takes no lock: the host's shared lock keeps GPU jobs and the trained tensors
#                       of WORK apart; render uses neither. It reads JSON and writes only $OUT/summary.md and
#                       $OUT/summary.json, so it also runs on the workstation after a pull, and it does not wait
#                       up to two hours behind other GPU jobs. What must not run at the same time, as nothing
#                       stops it: another invocation of the same OUT (train, compare or render) or a pull of
#                       that OUT into the checkout where render runs (tools/remote.sh, tools/sync.sh pull): render
#                       would read half-written results, or the two would each write summary.* and the last one
#                       would stand. Ladders of other OUT, and any other job, may run beside it.
# The work folder WORK (no variable): runs/precision-ladder/<OUT made safe>.<checksum of OUT>, from work_dir of
# tools/lib.sh, so two different OUT (also results/x.y and results/x_y) never share one; its file .out names the
# OUT (claim_work). The trained tensors (NAME.fp.master.safetensors, NAME.int.master.safetensors) are written
# there and nowhere else, and no invocation deletes a file of another OUT's folder: a WORK whose .out names
# another OUT is refused (exit 2). The same OUT again:
#   - train: an OUT that holds a ladder is refused (above). A WORK of this OUT that still holds files (tensors
#     kept by PHASES=train or by a failed comparison, also when OUT was removed by hand since) is refused too,
#     nothing deleted: compare them with PHASES=compare while OUT still holds their ladder, or remove them
#     (rm -f WORK/*.safetensors WORK/.out; rmdir WORK; the message names the files). A WORK that holds only .out
#     (e.g. after a disk stop before the first process) is used again.
#   - PHASES=compare: compares the tensors kept in WORK (none when WORK is gone); a failed comparison keeps them,
#     so PHASES=compare can be given again
# OUT, RUNS, F64, PHASES, MIN_FREE_GB, MODEL and the SWEEP file are checked first. Then (but for render alone)
# the ladder takes the host's shared lock once, for the whole run (hold_lock of tools/lib.sh: LOCK of
# config.local.sh, a wait of up to two hours), and only then checks OUT and WORK (the checks that depend on what
# another invocation may be writing) and writes anything: two ladders never run side by side, and a second
# invocation of the same OUT waits, then is refused. Every Python job runs with PY_ENV (locked of tools/lib.sh),
# its output logged with run_logged (Python's warning lines left out of the log). A training process that fails
# is recorded (exit status in exit_codes.txt, log), the next one starts, and the summary names what failed.
# Exit status:
#   0  every process finished every run, and the summary is written
#   1  a step failed: a training process exited other than 0 or 3 (e.g. a crash, an out-of-memory outside a
#      sweep's settings), the disk was short before a process (stopped there), or the comparison or render
#      failed (whatever its own status; summary and compare.log stay as they were, compare.failed.log holds
#      its output)
#   2  a variable (a PREV that is not a file among them), OUT or WORK refused, also PHASES=compare or render on
#      an OUT with no ladder and PHASES=render on one with no summary.json (nothing written or deleted)
#   3  finished, but some settings failed: a finetune.py --sweep exited 3 (it wrote its results; results.json
#      "failed_runs" names them) or the comparison found runs without results; the summary is written, names
#      every failed setting as failed and compares the settings that finished
#   75 the shared lock stayed busy for two hours: nothing ran and nothing was written (no OUT, no WORK), so the
#      same command can be given again
# From the workstation (PULL copies back only that folder of results/; OUT a new folder: the committed ladders,
# e.g. results/precision-ladder/first and results/precision-ladder/v21, are refused):
#   PULL=precision-ladder/first-rerun tools/remote.sh OUT=results/precision-ladder/first-rerun \
#     PREV=results/precision-ladder/first/summary.json tools/precision_ladder.sh
#   PULL=precision-ladder/v21-rerun tools/remote.sh OUT=results/precision-ladder/v21-rerun \
#     DATA=data/capital_edit_v2.json TRAIN=mlp@14 DZ=8192 STEPS=128 "ARGS='--betas 0,0 --tau-edit 0.9 --tau-keep 0.9'" \
#     "RUNS='fp32 legacy f20-g32 f24-g32 f24-g40'" F64=fp64x PREV=results/precision-ladder/v21/summary.json \
#     tools/precision_ladder.sh
#   (quote the value, not the whole NAME=value word: the host's shell must still see an assignment)
#   The push leaves results/ out: copy PREV to the host first, e.g. tools/sync.sh push-results
#   results/precision-ladder/first/summary.json (PREV is read only by the compare phase, after the training, but
#   a PREV that is not a file there is refused before the first process).
# Committed folders, and the commands that repeat them with today's code (a rerun goes to a new folder):
#   results/precision-ladder/first, results/precision-ladder/v21: the two commands above.
#   results/precision-ladder-v6: first/ is the ladder of core revision 6, made as results/precision-ladder/first
#     and moved when revision 7 made the one there now (commit 6d14eb1). Its sweep.txt holds the settings of the
#     lines of tools/sweeps/precision_ladder.txt with the defaults of the day left out (legacy with no core flags,
#     g32 with --grad-bits 32 only); the recipe in its commands.txt is this script's default. Today's command
#     runs the same settings on today's core, not on revision 6's code:
#       tools/sync.sh push-results results/precision-ladder-v6/first/summary.json
#       PULL=precision-ladder/v6-rerun tools/remote.sh OUT=results/precision-ladder/v6-rerun \
#         PREV=results/precision-ladder-v6/first/summary.json tools/precision_ladder.sh
#     check-core/ beside it was not made by this script: tools/check_core.py on smol135 (all@15,all@28, float64
#     references) with no core flags, the first results' arithmetic; today it is phase c of
#     tools/core_options_check.sh:
#       tools/remote.sh OUT=results/precision-ladder-v6-check-rerun PHASES=c CHECK_MODELS=smol135 \
#         "SETTINGS='default=--legacy'" "CHECK_FLAGS='--ref-dtype float64'" tools/core_options_check.sh
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
cd "$(dirname "$0")/.."
. ./config.local.sh
. ./tools/lib.sh
MODEL=${MODEL:-tinyllama}; DATA=${DATA:-data/capital_edit.json}; TRAIN=${TRAIN:-mlp@17}; STEPS=${STEPS:-12}
DZ=${DZ:-4096}; GEMM=${GEMM:-int8}; ARGS=${ARGS:-}; SWEEP=${SWEEP:-tools/sweeps/precision_ladder.txt}
RUNS=${RUNS:-}; F64=${F64-fp64 fp64x}; REF=${REF:-fp64x}; FP32=${FP32:-fp32}; EVAL=${EVAL:-$STEPS}
OUT=${OUT:-results/precision-ladder/run}; MIN_FREE_GB=${MIN_FREE_GB:-3}
PHASES=${PHASES:-train compare}; PREV=${PREV:-}
while :; do case $OUT in ./*) OUT=${OUT#./} ;; */) OUT=${OUT%/} ;; *) break ;; esac; done
WORK=$(work_dir precision-ladder "$OUT")
want() { case " $PHASES " in *" $1 "*) return 0 ;; esac; return 1; }
hash_sources() {           # every source a ladder's numbers depend on, this script and its comparison included
  sha256sum finetune.py intft/__init__.py intft/core.py intft/grid.py intft/flags.py intft/floatref.py \
    tools/precision_ladder.sh tools/precision_ladder.py tools/compare_trained.py tools/lib.sh "$SWEEP"
}
refuse() { echo "$*" >&2; exit 2; }
# checks of the input: nothing is written or deleted before every one has passed
case $OUT in ''|.) refuse "OUT: a folder for this ladder's results (got '${OUT}')" ;; esac
for p in $PHASES; do
  case $p in train|compare|render) ;; *) refuse "PHASES: unknown phase $p (train, compare, render)" ;; esac
done
# shellcheck disable=SC2086,SC2116  # echo joins the words of PHASES with single spaces
if want render && [ "$(echo $PHASES)" != render ]; then refuse "PHASES: render runs alone"; fi
case "$MIN_FREE_GB" in ''|*[!0-9]*) refuse "MIN_FREE_GB: a whole number of GB (got $MIN_FREE_GB)" ;; esac
if [ -n "$PREV" ] && [ ! -f "$PREV" ]; then
  refuse "PREV: no such file $PREV (the summary.json of an earlier ladder; on a host, copy it there first:" \
    "tools/sync.sh push-results $PREV); nothing run"
fi
if ! want render; then
  case "$MODEL" in
    tinyllama) MODEL_DIR=$MODEL_TINYLLAMA ;;
    */*) MODEL_DIR=$MODEL ;;
    *) MODEL_DIR=$MODELS_DIR/$MODEL ;;
  esac
  if [ ! -d "$MODEL_DIR" ]; then refuse "MODEL $MODEL: no such model folder"; fi
fi
LINES=
if want train; then
  if [ ! -f "$SWEEP" ]; then refuse "SWEEP: no such file $SWEEP"; fi
  seen=" "
  for f in $F64; do
    case $f in fp64|fp64x) ;; *) refuse "F64: unknown arm $f (fp64, fp64x)" ;; esac
    case $seen in *" $f "*) refuse "F64: $f twice" ;; esac
    seen="$seen$f "
  done
  if [ -n "$RUNS" ]; then
    for r in $RUNS; do
      case $seen in *" $r "*) refuse "RUNS: $r twice (or also in F64)" ;; esac
      seen="$seen$r "
      line=$(R=$r awk '/^[[:space:]]*#/ { next } { s = $0; sub(/#.*/, "", s); n = split(s, w, " ")
        for (i = 1; i < n; i++) if (w[i] == "--name") { if (w[i + 1] == ENVIRON["R"]) { print; exit } break } }' \
        "$SWEEP")
      if [ -z "$line" ]; then refuse "RUNS: $r is not the name of a line of $SWEEP"; fi
      LINES="$LINES$line
"
    done
  else                      # every line but comments and blank lines (awk: no status 1 when there is none)
    LINES=$(awk '!/^[[:space:]]*#/ && NF' "$SWEEP")
  fi
fi
# The lock, once for the whole run (render alone: none). Exit 75 here: nothing written.
want render || hold_lock
# Checks of what is on disk, now that no other invocation can be writing it (render: no lock; see the header)
if ! want train; then      # compare or render alone: the ladder of an earlier train phase, before anything is written
  if [ ! -s "$OUT/exit_codes.txt" ]; then
    refuse "OUT $OUT holds no ladder (no $OUT/exit_codes.txt with a training process in it): PHASES=$PHASES needs" \
      "the train phase's ladder; nothing written"
  fi
  if want render && [ ! -f "$OUT/summary.json" ]; then
    refuse "OUT $OUT has no summary.json: PHASES=render writes an existing summary again (PHASES=compare writes one" \
      "from the tensors kept in $WORK); nothing written"
  fi
fi
if want train; then
  # An OUT in which a process ran or a summary was written holds a ladder. An exit_codes.txt that is still empty
  # (a stop before the first process, e.g. for disk space) does not: the same OUT can be used again.
  for f in "$OUT/summary.json" "$OUT"/*/results.json; do
    if [ -e "$f" ]; then refuse "OUT $OUT already holds a ladder ($f): choose a new OUT"; fi
  done
  if [ -s "$OUT/exit_codes.txt" ]; then
    refuse "OUT $OUT already holds a ladder (exit_codes.txt): choose a new OUT"
  fi
  if [ -d "$WORK" ] && [ -f "$WORK/.out" ] && [ "$(cat "$WORK/.out")" = "$OUT" ]; then
    kept=$(cd "$WORK" && ls -A | grep -vx '\.out' | tr '\n' ' ') || true
    if [ -n "$kept" ]; then
      refuse "the work folder $WORK of OUT $OUT still holds an earlier invocation's files: $kept(nothing deleted)." \
        "While $OUT holds their ladder, PHASES=compare compares them; otherwise remove them:" \
        "rm -f $WORK/*.safetensors $WORK/.out; rmdir $WORK"
    fi
  fi
  c=0; claim_work "$WORK" "$OUT" || c=$?        # another OUT's folder: exit 2; 1: this OUT's, holding only .out
elif want compare && [ -d "$WORK" ]; then
  c=0; claim_work "$WORK" "$OUT" || c=$?        # another OUT's folder: exit 2
fi
mkdir -p "$OUT"
disk() {   # free space of the file system of runs/ (WORK's; WORK itself is gone after the comparison) and
           # what runs/ holds (sizes only)
  df -Pk runs | awk 'NR==2 {printf "disk: %.2f GB free of %.2f GB; ", $4 / 1048576, $2 / 1048576}'
  du -sk runs | awk '{printf "runs/ holds %.3f GB\n", $1 / 1048576}'
}
check() {  # before a training process: GPU, disk; stop when the disk is short (exit 1: nothing more ran)
  gpu_status
  disk
  free=$(df -Pk runs | awk 'NR==2 {print int($4 / 1048576)}')
  if [ "$free" -lt "$MIN_FREE_GB" ]; then
    echo "stop: $free GB free for WORK, below MIN_FREE_GB=$MIN_FREE_GB; nothing more trained" \
      "(PHASES=compare writes the summary of the processes in $OUT/exit_codes.txt)" >&2
    exit 1
  fi
}
COMMON="--data $DATA --train $TRAIN --steps $STEPS --lr-codes 1 --extra-bits 0 --deadzone-q8 $DZ --gemm $GEMM \
--eval-every $EVAL --save-trained $WORK --save-master-only $ARGS"
proc() {   # proc NAME FLAGS...: one finetune.py process; log, exit status and command (model by its MODEL name)
  name=$1; shift
  echo "=== $name"
  check
  echo "$name: python3 finetune.py --model <MODEL=$MODEL> $*" >> "$OUT/commands.txt"
  st=0
  run_logged "$OUT/$name.log" locked python3 finetune.py --model "$MODEL_DIR" "$@" > /dev/null || st=$?
  echo "$name $st" >> "$OUT/exit_codes.txt"
  echo "$name: exit $st; $(tail -1 "$OUT/$name.log" | cut -c1-200)"
}

if want train; then
  : > "$OUT/exit_codes.txt"; : > "$OUT/commands.txt"
  hash_sources > "$OUT/source_sha256.txt"
  printf '%s\n' "$LINES" | awk 'NF' > "$OUT/sweep.txt"
  for f in $F64; do
    case $f in fp64) dt=float64 ;; fp64x) dt=float64x ;; esac
    # shellcheck disable=SC2086  # COMMON and ARGS are words on purpose
    proc "$f" --out "$OUT/$f" --name "$f" --arm fp --fp-dtype "$dt" $COMMON
  done
  if [ -s "$OUT/sweep.txt" ]; then
    # shellcheck disable=SC2086
    proc sweep --out "$OUT/sweep" --sweep "$OUT/sweep.txt" $COMMON
  fi
  after=$(hash_sources)
  if [ "$after" != "$(cat "$OUT/source_sha256.txt")" ]; then
    { echo "# sources changed during the train phase; hashed again after the last training process:"
      echo "$after"; } >> "$OUT/source_sha256.txt"
    echo "the sources changed while the ladder trained (the processes may have run different code):" \
      "both hashes in $OUT/source_sha256.txt" >&2
  fi
fi
set --                      # --previous only when PREV is set
if [ -n "$PREV" ]; then set -- --previous "$PREV"; fi
status=0                    # the comparison's or the render's exit status: 0 or 3 when it wrote the summary
if want compare; then
  echo "=== compare"
  run_logged "$OUT/compare.raw.log" locked python3 tools/precision_ladder.py --out "$OUT" --work "$WORK" \
    --model "$MODEL_DIR" --label "$MODEL" --ref "$REF" --fp32 "$FP32" "$@" || status=$?
  if [ "$status" = 0 ] || [ "$status" = 3 ]; then
    mv "$OUT/compare.raw.log" "$OUT/compare.log"; rm -f "$OUT/compare.failed.log"
  else                      # the summary and compare.log of an earlier comparison stay as they were
    mv "$OUT/compare.raw.log" "$OUT/compare.failed.log"
    echo "compare failed (exit $status; $OUT/compare.failed.log): summary and compare.log unchanged, the trained" \
      "tensors stay in $WORK; rerun with PHASES=compare (or PHASES=render to write the summary again)" >&2
  fi
fi
if want render; then
  echo "=== render"
  # shellcheck disable=SC2086  # PY_ENV is words on purpose, as in locked
  env $PY_ENV python3 tools/precision_ladder.py --render --out "$OUT" "$@" || status=$?
  case $status in 0|3) ;; *) echo "render failed (exit $status): summary unchanged" >&2 ;; esac
fi
# The ladder's status: a failed comparison or render gives 1; a training process that exited other than 0 or 3
# gives 1; a sweep that exited 3 (finished, some settings failed) or a summary naming failed runs gives 3.
case $status in 0|3) ;; *) exit 1 ;; esac
if [ -f "$OUT/exit_codes.txt" ] && ! want render; then
  failed=$(awk '$2 != 0 { printf "%s%s (exit %s)", s, $1, $2; s = ", " }' "$OUT/exit_codes.txt")
  if [ -n "$failed" ]; then echo "training processes that exited non-zero: $failed" >&2; fi
  worst=$(awk '$2 == 3 { part = 1 } $2 != 0 && $2 != 3 { bad = 1 } END { print bad ? 1 : part ? 3 : 0 }' \
    "$OUT/exit_codes.txt")
  if [ "$worst" = 1 ]; then status=1; elif [ "$worst" = 3 ]; then status=3; fi
fi
want render || disk
if [ "$status" = 3 ]; then
  echo "finished, but some settings failed (exit 3): see $OUT/exit_codes.txt and the summary" >&2
fi
exit "$status"
