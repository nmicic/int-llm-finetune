#!/bin/sh
# Precision ladder: the integer core's forward and backward settings against float arms, on one model and
# one recipe. Trains every run of SWEEP in one process (the float32 arm and the integer arm once per core
# setting; the model is loaded and the base answers generated once) and every float64 arm of F64 in a
# process of its own (fp64: finetune.py --fp-dtype float64, model.double() as transformers runs it; fp64x:
# --fp-dtype float64x, model.double() with exact float64 rotary tables and float64 norms). Every run saves
# its trained master tensors to WORK (--save-trained WORK --save-master-only). Then tools/precision_ladder.py
# checks every tensor file against the hash its process recorded, compares every run's trained codes with REF
# and with the float32 arm and its answers with REF's, writes $OUT/summary.md and $OUT/summary.json, and
# deletes the trained tensors it loaded (those files, then WORK when it is empty).
#
# Variables (environment, or NAME=value words before the script):
#   MODEL  (tinyllama)  "tinyllama" (config MODEL_TINYLLAMA), a folder name under config MODELS_DIR, or a path
#   DATA   (data/capital_edit.json)  TRAIN (mlp@17)  STEPS (12)  DZ (4096, --deadzone-q8)  GEMM (int8)
#          every run also gets --lr-codes 1 --extra-bits 0 (the first recipe; Lion betas unless ARGS says)
#   ARGS   ()           more finetune.py flags for every run, e.g. "--betas 0,0 --tau-edit 0.9 --tau-keep 0.9"
#   SWEEP  (tools/sweeps/precision_ladder.txt)  one run per line: --name NAME --arm fp|int [core flags]
#   RUNS   ()           names of SWEEP lines to run, in this order (words); empty: every line. A word must
#                       equal the word after --name of a line (exact, not a pattern) and appear once.
#                       The lines used are written to $OUT/sweep.txt; no line, no sweep process
#   F64    (fp64 fp64x) float64 arms to add, each its own process, in this order (each once); F64= adds none
#   REF    (fp64x)      the run every run is compared with (a name of F64 or of SWEEP); when it is missing,
#                       failed or has no tensors, the comparison falls back to FP32 and the summary says so
#   FP32   (fp32)       the float32 arm's name in SWEEP: the second comparison
#   EVAL   (STEPS)      --eval-every of the float arms (they evaluate at their last step in any case)
#   PREV   ()           optional: the summary.json of an earlier ladder (e.g. another core revision) whose
#                       "differ from REF" counts are shown next to this ladder's, run by run
#   OUT    (results/precision-ladder/run)   results, logs ($OUT/NAME.log for fp64, fp64x and sweep;
#                       compare.log), exit codes ($OUT/exit_codes.txt), commands ($OUT/commands.txt), the
#                       sources' sha256 ($OUT/source_sha256.txt; when they changed before the last training
#                       process ended, a second block hashed after it, under a "#" note, and a warning).
#                       The train phase refuses an OUT that already holds a ladder (results are never
#                       overwritten: choose a new OUT)
#   WORK   (runs/precision-ladder/OUT with every character but A-Z a-z 0-9 _ - as _, one folder per ladder)
#                       trained tensors; must be a folder under runs/. Files of this ladder's run names left
#                       there by an earlier run (NAME.fp.master.safetensors, NAME.int.master.safetensors) are
#                       deleted before training; nothing else there is touched
#   MIN_FREE_GB (3)     stop before a training process when the file system of runs/ has less free space
#                       (one TinyLlama mlp@17 set: 0.14 GB in float32, 0.28 GB in float64)
#   PHASES (train compare)  train: the processes; compare: tools/precision_ladder.py, then the deletion.
#                       When the comparison fails the tensors stay in WORK, summary.* and compare.log are left
#                       as they were (its output: $OUT/compare.failed.log): rerun with PHASES=compare. The
#                       comparison stops without writing when $OUT/summary.json holds a code comparison
#                       of a run whose tensors are gone (a finished ladder).
#                       render (alone; no model, no WORK, no GPU lock): tools/precision_ladder.py --render
#                       writes summary.md and summary.json again from the per-process results, every
#                       tensor-derived field carried over from $OUT/summary.json (compare.log is kept)
# RUNS, F64, PHASES and the SWEEP lines are checked before any file is written or deleted. Every Python job but
# render runs under the shared GPU lock (flock -w 7200 $LOCK, config.local.sh). A training process that
# fails is recorded (exit code, log), the next one starts, the summary names it, and the script exits 1
# after writing the summary (a failed comparison or render: its exit code; a wrong variable: 2; disk: 3).
# From the workstation (PULL copies back only that folder of results/):
#   PULL=precision-ladder/first tools/remote.sh OUT=results/precision-ladder/first \
#     PREV=results/precision-ladder-v6/first/summary.json tools/precision_ladder.sh
#   PULL=precision-ladder/v21 tools/remote.sh OUT=results/precision-ladder/v21 DATA=data/capital_edit_v2.json \
#     TRAIN=mlp@14 DZ=8192 STEPS=128 "ARGS='--betas 0,0 --tau-edit 0.9 --tau-keep 0.9'" \
#     "RUNS='fp32 legacy f20-g32 f24-g32 f24-g40'" F64=fp64x tools/precision_ladder.sh
#   (quote the value, not the whole NAME=value word: the host's shell must still see an assignment)
set -u
cd "$(dirname "$0")/.."
. ./config.local.sh
MODEL=${MODEL:-tinyllama}; DATA=${DATA:-data/capital_edit.json}; TRAIN=${TRAIN:-mlp@17}; STEPS=${STEPS:-12}
DZ=${DZ:-4096}; GEMM=${GEMM:-int8}; ARGS=${ARGS:-}; SWEEP=${SWEEP:-tools/sweeps/precision_ladder.txt}
RUNS=${RUNS:-}; F64=${F64-fp64 fp64x}; REF=${REF:-fp64x}; FP32=${FP32:-fp32}; EVAL=${EVAL:-$STEPS}
OUT=${OUT:-results/precision-ladder/run}; MIN_FREE_GB=${MIN_FREE_GB:-3}
WORK=${WORK:-runs/precision-ladder/$(printf '%s' "${OUT%/}" | sed 's/[^A-Za-z0-9_-]/_/g')}
PHASES=${PHASES:-train compare}; PREV=${PREV:-}
want() { case " $PHASES " in *" $1 "*) return 0 ;; esac; return 1; }
safe() { printf '%s\n' "$@" | sed 's/[^A-Za-z0-9_.-]/_/g'; }   # file name of a run, as finetune.py writes it
names() { awk '{ sub(/#.*/, ""); for (i = 1; i < NF; i++) if ($i == "--name") { print $(i + 1); break } }'; }
hash_sources() { sha256sum finetune.py intft/__init__.py intft/core.py intft/grid.py "$SWEEP"; }
# checks: nothing is written or deleted before every one has passed
for p in $PHASES; do
  case $p in train|compare|render) ;; *) echo "PHASES: unknown phase $p (train, compare, render)" >&2; exit 2 ;; esac
done
# shellcheck disable=SC2086,SC2116  # echo joins the words of PHASES with single spaces
if want render && [ "$(echo $PHASES)" != render ]; then echo "PHASES: render runs alone" >&2; exit 2; fi
case "$WORK" in runs/*..*|runs/) echo "WORK: a folder under runs/" >&2; exit 2 ;; runs/*) ;;
  *) echo "WORK must be a folder under runs/ (got $WORK)" >&2; exit 2 ;; esac
if ! want render; then
  case "$MODEL" in
    tinyllama) MODEL_DIR=$MODEL_TINYLLAMA ;;
    */*) MODEL_DIR=$MODEL ;;
    *) MODEL_DIR=$MODELS_DIR/$MODEL ;;
  esac
  [ -d "$MODEL_DIR" ] || { echo "MODEL $MODEL: no such model folder" >&2; exit 2; }
fi
if want train; then
  # An OUT in which a process ran or a summary was written holds a ladder. An exit_codes.txt that is still empty
  # (a stop before the first process, e.g. for disk space) does not: the same OUT can be used again.
  for f in "$OUT/summary.json" "$OUT"/*/results.json; do
    [ -e "$f" ] && { echo "OUT $OUT already holds a ladder ($f): choose a new OUT" >&2; exit 2; }
  done
  [ -s "$OUT/exit_codes.txt" ] && { echo "OUT $OUT already holds a ladder (exit_codes.txt): choose a new OUT" >&2; exit 2; }
  [ -f "$SWEEP" ] || { echo "SWEEP: no such file $SWEEP" >&2; exit 2; }
  seen=" "
  for f in $F64; do
    case $f in fp64|fp64x) ;; *) echo "F64: unknown arm $f (fp64, fp64x)" >&2; exit 2 ;; esac
    case $seen in *" $f "*) echo "F64: $f twice" >&2; exit 2 ;; esac
    seen="$seen$f "
  done
  if [ -n "$RUNS" ]; then
    LINES=
    for r in $RUNS; do
      case $seen in *" $r "*) echo "RUNS: $r twice (or also in F64)" >&2; exit 2 ;; esac
      seen="$seen$r "
      line=$(R=$r awk '/^[[:space:]]*#/ { next } { s = $0; sub(/#.*/, "", s); n = split(s, w, " ")
        for (i = 1; i < n; i++) if (w[i] == "--name") { if (w[i + 1] == ENVIRON["R"]) { print; exit } break } }' "$SWEEP")
      [ -n "$line" ] || { echo "RUNS: $r is not the name of a line of $SWEEP" >&2; exit 2; }
      LINES="$LINES$line
"
    done
  else
    LINES=$(grep -v '^[[:space:]]*#' "$SWEEP" | grep -v '^[[:space:]]*$')
  fi
fi
mkdir -p "$OUT"
run() { flock -w 7200 "$LOCK" env $PY_ENV python3 "$@"; }
disk() {   # free space of the file system of runs/ (WORK's; WORK itself is gone after the comparison) and
           # what runs/ holds (sizes only)
  df -Pk runs | awk 'NR==2 {printf "disk: %.2f GB free of %.2f GB; ", $4 / 1048576, $2 / 1048576}'
  du -sk runs | awk '{printf "runs/ holds %.3f GB\n", $1 / 1048576}'
}
check() {  # before a training process: GPU, disk; stop when the disk is short
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
  disk
  free=$(df -Pk runs | awk 'NR==2 {print int($4 / 1048576)}')
  if [ "$free" -lt "$MIN_FREE_GB" ]; then
    echo "stop: $free GB free for WORK, below MIN_FREE_GB=$MIN_FREE_GB" >&2; exit 3
  fi
}
COMMON="--data $DATA --train $TRAIN --steps $STEPS --lr-codes 1 --extra-bits 0 --deadzone-q8 $DZ --gemm $GEMM \
--eval-every $EVAL --save-trained $WORK --save-master-only $ARGS"
proc() {   # proc NAME FLAGS...: one finetune.py process; log, exit code and command (model by its MODEL name)
  name=$1; shift
  echo "=== $name"
  check
  echo "$name: python3 finetune.py --model <MODEL=$MODEL> $*" >> "$OUT/commands.txt"
  run finetune.py --model "$MODEL_DIR" "$@" > "$OUT/$name.raw.log" 2>&1
  status=$?
  grep -v -i warn "$OUT/$name.raw.log" > "$OUT/$name.log"; rm -f "$OUT/$name.raw.log"
  echo "$name $status" >> "$OUT/exit_codes.txt"
  echo "$name: exit $status; $(tail -1 "$OUT/$name.log" | cut -c1-200)"
}

if want train; then
  : > "$OUT/exit_codes.txt"; : > "$OUT/commands.txt"
  hash_sources > "$OUT/source_sha256.txt"
  if [ -n "$LINES" ]; then printf '%s\n' "$LINES" | grep -v '^$' > "$OUT/sweep.txt"; else : > "$OUT/sweep.txt"; fi
  mkdir -p "$WORK"
  # shellcheck disable=SC2046,SC2086  # F64 words and run names are single words
  for n in $(safe $F64 $(names < "$OUT/sweep.txt")); do   # only this ladder's file names
    for arm in fp int; do
      f=$WORK/$n.$arm.master.safetensors
      [ -e "$f" ] && { echo "deleting $f (an earlier run of the name $n)"; rm -f "$f"; }
    done
  done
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
    echo "warning: the sources changed while the ladder trained (the processes may have run different code):" \
      "both hashes in $OUT/source_sha256.txt" >&2
  fi
fi
set --                      # --previous only when PREV is set
[ -n "$PREV" ] && set -- --previous "$PREV"
status=0
if want compare; then
  echo "=== compare"
  run tools/precision_ladder.py --out "$OUT" --work "$WORK" --model "$MODEL_DIR" --label "$MODEL" --ref "$REF" \
    --fp32 "$FP32" "$@" > "$OUT/compare.raw.log" 2>&1
  status=$?
  if [ "$status" = 0 ]; then
    grep -v -i warn "$OUT/compare.raw.log" > "$OUT/compare.log"; rm -f "$OUT/compare.failed.log"
    cat "$OUT/summary.md"
  else                      # the summary and compare.log of an earlier comparison stay as they were
    grep -v -i warn "$OUT/compare.raw.log" > "$OUT/compare.failed.log"
    tail -30 "$OUT/compare.failed.log"
    echo "compare failed (exit $status; $OUT/compare.failed.log): summary and compare.log unchanged, the trained" \
      "tensors stay in $WORK; rerun with PHASES=compare (or PHASES=render to write the summary again)" >&2
  fi
  rm -f "$OUT/compare.raw.log"
fi
if want render; then
  echo "=== render"
  # shellcheck disable=SC2086  # PY_ENV is words on purpose, as in run()
  env $PY_ENV python3 tools/precision_ladder.py --render --out "$OUT" "$@"
  status=$?
  [ "$status" = 0 ] || echo "render failed (exit $status): summary unchanged" >&2
fi
if [ -f "$OUT/exit_codes.txt" ] && ! want render; then
  failed=$(awk '$2 != 0 { printf "%s%s (exit %s)", s, $1, $2; s = ", " }' "$OUT/exit_codes.txt")
  if [ -n "$failed" ]; then
    echo "training processes that exited non-zero: $failed" >&2
    [ "$status" != 0 ] || status=1
  fi
fi
want render || disk
exit "$status"
