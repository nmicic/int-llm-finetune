#!/bin/sh
# Checks tools/precision_ladder.sh end to end in a sandbox: a stand-in trainer (standin/finetune.py: numpy, no
# PyTorch, no model download), stand-ins for torch, safetensors, flock, nvidia-smi and python3 (standin/), a small
# stand-in checkpoint (standin/make_model.py), and the real tools/precision_ladder.sh, tools/precision_ladder.py,
# tools/compare_trained.py, tools/sweeps/*.txt, tools/lib.sh and intft/{__init__,grid,flags,floatref}.py.
# Nothing runs on a remote host, nothing in the repo is written: the sandbox is a new temporary folder.
#
#   sh tests/tools/ladder/check_ladder.sh [--rev REV]
#
# --rev REV: tools/precision_ladder.sh, tools/precision_ladder.py, tools/compare_trained.py and tools/sweeps/*.txt
#   as they are at git revision REV (e.g. core-revision-7) instead of the working tree; everything else as above.
# Variables:
#   LADDER_PYTHON  a Python with numpy (default: the first of python3, python3.14 ... python3.11 that has it)
#   KEEP=1         keep the sandbox (its path is printed) instead of deleting it
# Scenarios (the ladder runs fp64x and the sweep lines fp32, legacy, f24-g32 and f24-g40 for 4 steps; WORK is
# the work folder tools/lib.sh work_dir gives for the OUT):
#   1  ok: exit 0; f24-g32 equals REF fp64x (0 codes differ), fp32 and legacy do not; no row off the grid; the
#      sources hashed include tools/compare_trained.py and intft/flags.py; the trained tensors and WORK are
#      deleted; the logs keep a line that mentions a warning and leave out Python's warning lines;
#      exit_codes.txt per process
#   2  f24-g40's integer arm runs out of memory inside the sweep (finetune.py --sweep exits 3): exit 3, the
#      summary is written, names f24-g40 as failed and compares the rest; exit_codes.txt says "sweep 3"
#   3  the same failure from a trainer of core-revision-7 (it records the error and exits 0): exit 3
#   4  the fp64x process fails outright: exit 1; the summary falls back to fp32 as REF
#   5  RUNS=nosuch, RUNS="fp32 fp32": exit 2 and no OUT
#   6  PHASES=train: exit 0, tensors kept in WORK (its .out names the OUT), no summary
#   7  PHASES=compare while the lock stays busy (on the trained OUT of 6): exit 75, nothing written (no
#      compare.raw.log or compare.failed.log), the tensors stay
#   8  PHASES=compare after a tensor file was replaced by another run's: exit 1, compare.failed.log, no
#      summary, the tensors stay; then, the file put back, PHASES=compare again: exit 0, summary, WORK deleted
#   9  the lock stays busy: exit 75, no OUT and no WORK; the same command given again: exit 0
#   10 two invocations of the same OUT at once: the second waits for the lock (one lock per run: hold_lock's
#      "flock ... 9"), then is refused (exit 2) without touching the first's ladder: exit_codes.txt has the
#      first's two lines, f24-g32 equals REF
#   11 PHASES=render on the OUT of 1 and of 2: exit 0 and 3, every stored comparison carried over
#   12 ARGS="--extra-bits 1": exit 0; no row off the grid; f24-g32 equals REF
#   13 too little disk before the first process: exit 1 (not 3: nothing was trained), exit_codes.txt empty;
#      the same OUT again with the disk free: exit 0
#   14 OUT=results/x.y and OUT=results/x_y (PHASES=train, different tensors): two work folders, the second
#      deletes nothing of the first; PHASES=compare of each: exit 0
#   15 a WORK whose .out names another OUT: exit 2 for train and for PHASES=compare, nothing written, the
#      folder untouched
#   16 kept tensors (PHASES=train) of an OUT that was then removed by hand: the same OUT again is refused
#      (exit 2), the tensors untouched, no OUT written
#   17 PHASES=compare and PHASES=render on an OUT that holds no ladder (no exit_codes.txt), and PHASES=render on
#      one whose train phase ran but which has no summary.json: exit 2, nothing written (no OUT, no
#      compare.failed.log, runs/ and results/ as they were)
#   18 PREV set to a path that is not a file (none there; a folder), for the default phases and for
#      PHASES=render: exit 2 before anything runs (the message names PREV; no OUT, no WORK, no process, runs/
#      and results/ as they were)
# Prints PASS or FAIL (with the reasons) per scenario; the last line is "check_ladder: all passed (...)" or
# "check_ladder: N of M failed (...)".
# Exit status: 0 every scenario passed; 1 a scenario failed; 2 wrong arguments, no Python with numpy, or a file
# missing (or not at REV).
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
HERE=$REPO/tests/tools/ladder
REV=
while [ $# -gt 0 ]; do
  case $1 in
    --rev) [ $# -ge 2 ] || { echo "check_ladder: --rev needs a revision" >&2; exit 2; }; REV=$2; shift 2 ;;
    *) echo "usage: sh tests/tools/ladder/check_ladder.sh [--rev REV]" >&2; exit 2 ;;
  esac
done
if [ -z "${LADDER_PYTHON:-}" ]; then
  for p in python3 python3.14 python3.13 python3.12 python3.11; do
    if command -v "$p" > /dev/null 2>&1 && "$p" -c 'import numpy' > /dev/null 2>&1; then LADDER_PYTHON=$p; break; fi
  done
fi
if [ -z "${LADDER_PYTHON:-}" ] || ! "$LADDER_PYTHON" -c 'import numpy' > /dev/null 2>&1; then
  echo "check_ladder: needs a Python with numpy (none of python3, python3.14 ... python3.11 has it; set" \
    "LADDER_PYTHON)" >&2
  exit 2
fi
# an absolute path: the stand-in python3 of the sandbox runs it, and a bare "python3" would find the stand-in itself
LADDER_PYTHON=$("$LADDER_PYTHON" -c 'import sys; print(sys.executable)')
if [ -n "$REV" ] && ! git -C "$REPO" cat-file -e "$REV:tools/precision_ladder.sh" 2> /dev/null; then
  echo "check_ladder: no tools/precision_ladder.sh at $REV" >&2
  exit 2
fi
# the ladder's variables come from the scenarios only, not from the caller's environment
unset OUT WORK PHASES ARGS SWEEP RUNS F64 REF FP32 EVAL PREV DATA DZ GEMM MODEL TRAIN STEPS MIN_FREE_GB \
  SB_FAIL SB_TRAINER SB_SEED SB_HOLD STANDIN_BUSY STANDIN_LOCK STANDIN_WAIT STANDIN_LOG INTFT_LOCK_HELD PYTHONPATH

tmp=${TMPDIR:-/tmp}
SB=$(mktemp -d "${tmp%/}/check_ladder.XXXXXX")
: > "$SB/.ladder-sandbox"
bg=                # the ladders started in the background (scenario 10)
cleanup() {    # the files this check made, then its folders (only in a folder that holds the marker)
  rm -f "$SB/hold"
  for p in $bg; do wait "$p" 2> /dev/null || true; done
  n=0          # the stand-in flock's watcher removes the lock within 0.1 s of a ladder's end
  while [ -e "$SB/lock.held" ] && [ "$n" -lt 50 ]; do sleep 0.1; n=$((n + 1)); done
  if [ "${KEEP:-0}" = 1 ]; then echo "sandbox kept: $SB"; return; fi
  if [ -f "$SB/.ladder-sandbox" ]; then
    find "$SB" ! -type d -exec rm -f {} +
    find "$SB" -depth -type d -exec rmdir {} +
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

mkdir -p "$SB/intft" "$SB/tools/sweeps" "$SB/data" "$SB/runs" "$SB/models" "$SB/standin/safetensors" \
  "$SB/standin/bin"
cp "$HERE/standin/finetune.py" "$SB/finetune.py"
cp "$HERE/standin/torch.py" "$HERE/standin/make_model.py" "$SB/standin/"
cp "$HERE/standin/safetensors/__init__.py" "$HERE/standin/safetensors/torch.py" "$SB/standin/safetensors/"
cp "$HERE/standin/bin/flock" "$HERE/standin/bin/nvidia-smi" "$HERE/standin/bin/python3" "$SB/standin/bin/"
chmod +x "$SB/standin/bin/flock" "$SB/standin/bin/nvidia-smi" "$SB/standin/bin/python3"
for f in __init__.py grid.py flags.py floatref.py; do cp "$REPO/intft/$f" "$SB/intft/$f"; done
echo "IntLM = None  # the sandbox's placeholder: the integer core needs PyTorch" > "$SB/intft/core.py"
if [ -n "$REV" ]; then
  for f in precision_ladder.sh precision_ladder.py compare_trained.py; do
    git -C "$REPO" show "$REV:tools/$f" > "$SB/tools/$f"
  done
  for f in $(git -C "$REPO" ls-tree --name-only "$REV:tools/sweeps/"); do
    git -C "$REPO" show "$REV:tools/sweeps/$f" > "$SB/tools/sweeps/$f"
  done
  WHERE="tools at $REV"
else
  cp "$REPO/tools/precision_ladder.sh" "$REPO/tools/precision_ladder.py" "$REPO/tools/compare_trained.py" "$SB/tools/"
  cp "$REPO"/tools/sweeps/*.txt "$SB/tools/sweeps/"
  WHERE="tools in the working tree"
fi
cp "$REPO/tools/lib.sh" "$SB/tools/lib.sh"
cp "$REPO/data/capital_edit.json" "$SB/data/capital_edit.json"
cat > "$SB/config.local.sh" << EOF
# the sandbox's own configuration (tests/tools/ladder/check_ladder.sh): no host, no GPU, no real lock
LOCK=$SB/lock
PY_ENV="PYTHONPATH=standin PYTHONDONTWRITEBYTECODE=1"
MODEL_TINYLLAMA=$SB/models/tinyllama
MODELS_DIR=$SB/models
EOF
(cd "$SB" && PYTHONPATH=standin "$LADDER_PYTHON" -B standin/make_model.py models/tinyllama 6 > /dev/null)

st=0
lad() {    # lad NAME=value...: one ladder in the sandbox; its status in st, its output in $SB/last.out
  st=0
  env PATH="$SB/standin/bin:$PATH" STANDIN_PYTHON="$LADDER_PYTHON" STANDIN_LOCK="$SB/lock" MODEL=tinyllama \
    TRAIN=mlp@3 STEPS=4 MIN_FREE_GB=0 F64=fp64x RUNS="fp32 legacy f24-g32 f24-g40" "$@" \
    sh "$SB/tools/precision_ladder.sh" > "$SB/last.out" 2>&1 || st=$?
}
lad_bg() { # lad_bg NAME NAME=value...: lad in the background; output $SB/NAME.out, status $SB/NAME.status
  _n=$1; shift
  (_st=0
   env PATH="$SB/standin/bin:$PATH" STANDIN_PYTHON="$LADDER_PYTHON" STANDIN_LOCK="$SB/lock" MODEL=tinyllama \
     TRAIN=mlp@3 STEPS=4 MIN_FREE_GB=0 F64=fp64x RUNS="fp32 legacy f24-g32 f24-g40" "$@" \
     sh "$SB/tools/precision_ladder.sh" > "$SB/$_n.out" 2>&1 || _st=$?
   echo "$_st" > "$SB/$_n.status") &
  bg="$bg $!"
}
waitfor() { # waitfor FILE [PATTERN]: until $SB/FILE exists (and has a line with PATTERN), at most 60 s; 1 if not
  _i=0
  until [ -e "$SB/$1" ] && { [ $# = 1 ] || grep -q -e "$2" "$SB/$1"; }; do
    _i=$((_i + 1)); [ "$_i" -le 600 ] || return 1; sleep 0.1
  done
}
wd() {     # the work folder of OUT $1, as tools/lib.sh gives it (relative to the sandbox)
  (. "$REPO/tools/lib.sh"; work_dir precision-ladder "$1")
}
sums() {   # the cksum of every file under $SB/$1, sorted (empty when there is none)
  if [ -d "$SB/$1" ]; then (cd "$SB/$1" && find . -type f -exec cksum {} + | sort); fi
}
rmtree() { # removes $SB/$1 file by file, then its folders (as a user removing an OUT by hand)
  find "$SB/$1" ! -type d -exec rm -f {} +
  find "$SB/$1" -depth -type d -exec rmdir {} +
}
why=
note() { why="$why; $*"; }
status_is() { [ "$st" = "$1" ] || note "exit $st, expected $1 (last line: $(tail -1 "$SB/last.out" | cut -c1-160))"; }
q() {      # q FILE EXPR WHAT: notes WHAT unless the Python expression EXPR (d = the JSON of $SB/FILE) is True
  r=$("$LADDER_PYTHON" -B "$HERE/query.py" "$SB/$1" "$2" 2>&1) || true
  [ "$r" = True ] || note "$3 ($2: $(printf '%s' "$r" | cut -c1-160))"
}
has() { grep -q -e "$2" "$SB/$1" 2> /dev/null || note "$1 has no line with \"$2\""; }
hasnt() { if grep -q -e "$2" "$SB/$1" 2> /dev/null; then note "$1 has a line with \"$2\""; fi; }
is_file() { [ -f "$SB/$1" ] || note "no $1"; }
no_file() { [ ! -e "$SB/$1" ] || note "$1 exists"; }
total=0; failed=0
verdict() {
  total=$((total + 1))
  if [ -z "$why" ]; then echo "PASS $1"; else echo "FAIL $1$why"; failed=$((failed + 1)); fi
  why=
}

lad OUT=results/ok
status_is 0
q results/ok/summary.json "[r['vs_ref']['differ'] for r in d['rows'] if r['name'] == 'f24-g32'] == [0]" \
  "f24-g32 does not equal REF"
q results/ok/summary.json "all(r['vs_ref']['differ'] > 0 for r in d['rows'] if r['name'] in ('fp32', 'legacy'))" \
  "fp32 or legacy equals REF (legacy: a sweep line that leaves out its core options runs today's default core)"
q results/ok/summary.json "all(r.get('off_grid_weights') == 0 for r in d['rows'])" "a row off the grid"
has results/ok/source_sha256.txt tools/compare_trained.py
has results/ok/source_sha256.txt intft/flags.py
no_file "$(wd results/ok)"
no_file runs/precision-ladder/results_ok
has results/ok/sweep.log "mentions a warning and stays in the log"
hasnt results/ok/sweep.log "UserWarning"
has results/ok/exit_codes.txt "^fp64x 0$"
has results/ok/exit_codes.txt "^sweep 0$"
verdict "1 ok: exit 0, f24-g32 equals REF, tensors and WORK deleted, logs and hashes"

lad OUT=results/part SB_FAIL=f24-g40:int
status_is 3
q results/part/summary.json "d['failed_settings'] == ['f24-g40']" "the summary does not name f24-g40 alone as failed"
q results/part/summary.json "sorted(r['name'] for r in d['rows'] if r.get('vs_ref')) == ['f24-g32', 'fp32', \
'fp64x', 'legacy']" "the settings that finished are not all compared"
q results/part/sweep/results.json "d['failed_runs'] == ['f24-g40']" "the sweep's results.json does not name it"
has results/part/exit_codes.txt "^sweep 3$"
verdict "2 a setting fails inside the sweep (finetune.py exits 3): exit 3, partial summary names it"

lad OUT=results/old SB_FAIL=f24-g40:int SB_TRAINER=rev7
status_is 3
q results/old/summary.json "d['failed_settings'] == ['f24-g40']" "the summary does not name f24-g40 alone as failed"
verdict "3 the same failure from a core-revision-7 trainer (records the error, exits 0): exit 3"

lad OUT=results/nofp64x SB_FAIL=fp64x:start
status_is 1
has results/nofp64x/exit_codes.txt "^fp64x 1$"
q results/nofp64x/summary.json "d['ref'] == 'fp32'" "the summary does not fall back to fp32 as REF"
verdict "4 a process fails outright: exit 1, summary with fp32 as REF"

lad OUT=results/r1 RUNS=nosuch
status_is 2
no_file results/r1
lad OUT=results/r2 RUNS="fp32 fp32"
status_is 2
no_file results/r2
verdict "5 refused RUNS: exit 2, nothing written"

T=$(wd results/t)
lad OUT=results/t PHASES=train
status_is 0
is_file "$T/f24-g32.int.master.safetensors"
[ "$(cat "$SB/$T/.out" 2> /dev/null)" = results/t ] || note "$T/.out does not name results/t"
no_file results/t/summary.json
verdict "6 PHASES=train: exit 0, tensors kept in WORK, no summary"

t_sums=$(sums "$T")
lad OUT=results/t PHASES=compare STANDIN_BUSY='*'
status_is 75
no_file results/t/summary.json
no_file results/t/compare.raw.log
no_file results/t/compare.failed.log
[ "$(sums "$T")" = "$t_sums" ] || note "the tensors in $T changed"
verdict "7 PHASES=compare, lock busy: exit 75, nothing written, tensors kept"

cp "$SB/$T/legacy.int.master.safetensors" "$SB/legacy.int.kept" 2> /dev/null || note "no tensors of 6 in $T"
cp "$SB/$T/fp32.fp.master.safetensors" "$SB/$T/legacy.int.master.safetensors" 2> /dev/null || true
lad OUT=results/t PHASES=compare
status_is 1
is_file results/t/compare.failed.log
no_file results/t/summary.json
is_file "$T/legacy.int.master.safetensors"
cp "$SB/legacy.int.kept" "$SB/$T/legacy.int.master.safetensors" 2> /dev/null || true
lad OUT=results/t PHASES=compare
status_is 0
is_file results/t/summary.json
no_file results/t/compare.failed.log
no_file "$T"
verdict "8 PHASES=compare with a tensor file that is not the one trained: exit 1, tensors kept; put back: exit 0"

lad OUT=results/busy STANDIN_BUSY='*'
status_is 75
no_file results/busy
no_file "$(wd results/busy)"
lad OUT=results/busy
status_is 0
is_file results/busy/summary.json
verdict "9 lock busy: exit 75, no OUT, no WORK; the same command again: exit 0"

: > "$SB/hold"
lad_bg c1 OUT=results/c SB_HOLD="$SB/hold"
waitfor hold.waiting || note "the first ladder did not start its first process"
lad_bg c2 OUT=results/c STANDIN_LOG="$SB/c.log"
waitfor c.log wait || note "the second ladder did not wait for the lock"
c_out=$(ls "$SB/results/c" 2> /dev/null | tr '\n' ' ')
rm -f "$SB/hold"
for p in $bg; do wait "$p" || true; done
bg=
[ "$(cat "$SB/c1.status" 2> /dev/null)" = 0 ] || note "the first ladder: exit $(cat "$SB/c1.status" 2> /dev/null)"
[ "$(cat "$SB/c2.status" 2> /dev/null)" = 2 ] || note "the second ladder: exit $(cat "$SB/c2.status" 2> /dev/null)" \
  "($(tail -1 "$SB/c2.out" | cut -c1-160)), expected 2"
has c.log "^wait 9$"
[ "$(wc -l < "$SB/results/c/exit_codes.txt" 2> /dev/null | tr -d ' ')" = 2 ] || \
  note "results/c/exit_codes.txt: $(tr '\n' ' ' < "$SB/results/c/exit_codes.txt"), expected the first ladder's 2 lines"
q results/c/summary.json "[r['vs_ref']['differ'] for r in d['rows'] if r['name'] == 'f24-g32'] == [0]" \
  "f24-g32 does not equal REF"
hasnt c2.out deleting
echo "(while the first ladder held the lock, results/c held: $c_out)"
verdict "10 two invocations of one OUT: the second waits for the lock, then exit 2; the first's ladder intact"

lad OUT=results/ok PHASES=render
status_is 0
q results/ok/summary.json "not (d.get('carried_over') or {}).get('not_carried') and all(r.get('vs_ref') for r in \
d['rows'])" "a stored comparison was not carried over"
lad OUT=results/part PHASES=render
status_is 3
q results/part/summary.json "d['failed_settings'] == ['f24-g40']" "the render does not name f24-g40 as failed"
verdict "11 PHASES=render: exit 0 (ok) and 3 (part), comparisons carried over"

lad OUT=results/x1 ARGS="--extra-bits 1"
status_is 0
q results/x1/sweep/results.json "all(r['args']['extra_bits'] == '1' for r in d['runs'])" "--extra-bits 1 not used"
q results/x1/summary.json "all(r.get('off_grid_weights') == 0 for r in d['rows'])" "a row off the grid"
q results/x1/summary.json "[r['vs_ref']['differ'] for r in d['rows'] if r['name'] == 'f24-g32'] == [0]" \
  "f24-g32 does not equal REF"
verdict "12 --extra-bits 1: exit 0, no row off the grid, f24-g32 equals REF"

lad OUT=results/disk MIN_FREE_GB=999999999
status_is 1
[ ! -s "$SB/results/disk/exit_codes.txt" ] || note "results/disk/exit_codes.txt is not empty"
lad OUT=results/disk
status_is 0
is_file results/disk/summary.json
verdict "13 too little disk before the first process: exit 1, nothing trained; the same OUT again: exit 0"

X=$(wd results/x.y) Y=$(wd results/x_y)
lad OUT=results/x.y PHASES=train SB_SEED=A
status_is 0
x_sums=$(sums "$X")
[ -n "$x_sums" ] || note "no tensors of results/x.y in $X"
lad OUT=results/x_y PHASES=train SB_SEED=B
status_is 0
hasnt last.out deleting
[ "$X" != "$Y" ] || note "results/x.y and results/x_y share the work folder $X"
[ "$(sums "$X")" = "$x_sums" ] || note "the tensors of results/x.y changed"
lad OUT=results/x.y PHASES=compare
status_is 0
lad OUT=results/x_y PHASES=compare
status_is 0
verdict "14 OUT results/x.y and results/x_y: two work folders, nothing deleted; both compare: exit 0"

F=$(wd results/y)
mkdir -p "$SB/$F"
echo results/other > "$SB/$F/.out"
echo "another ladder's tensors" > "$SB/$F/f24-g32.int.master.safetensors"
f_sums=$(sums "$F")
lad OUT=results/y
status_is 2
no_file results/y
lad OUT=results/y PHASES=compare
status_is 2
no_file results/y
[ "$(sums "$F")" = "$f_sums" ] || note "the folder $F changed"
verdict "15 a WORK of another OUT: exit 2 (train and compare), nothing written, the folder untouched"

K=$(wd results/k)
lad OUT=results/k PHASES=train
status_is 0
k_sums=$(sums "$K")
rmtree results/k
lad OUT=results/k
status_is 2
no_file results/k
[ -n "$k_sums" ] && [ "$(sums "$K")" = "$k_sums" ] || note "the kept tensors in $K changed"
verdict "16 kept tensors of an OUT removed by hand: the same OUT again: exit 2, tensors untouched, no OUT"

N=$(wd results/none)
lad OUT=results/h PHASES=train
status_is 0
n_sums=$(sums results; sums runs)
for ph in compare render; do
  lad OUT=results/none PHASES=$ph
  status_is 2
  has last.out "holds no ladder"
  no_file results/none
  no_file "$N"
done
lad OUT=results/h PHASES=render
status_is 2
has last.out "no summary.json"
no_file results/h/compare.failed.log
[ "$(sums results; sums runs)" = "$n_sums" ] || note "results/ or runs/ changed"
verdict "17 PHASES=compare or render with no ladder, render with no summary: exit 2, nothing written"

P=$(wd results/p)
p_sums=$(sums results; sums runs)
for prev in results/nosuch/summary.json results; do
  for ph in "train compare" render; do
    lad OUT=results/p PREV=$prev PHASES="$ph"
    status_is 2
    has last.out "PREV"
    no_file results/p
    no_file "$P"
  done
done
[ "$(sums results; sums runs)" = "$p_sums" ] || note "results/ or runs/ changed"
verdict "18 PREV not a file (none there, a folder): exit 2 before anything runs, nothing written"

if [ "$failed" != 0 ]; then
  echo "check_ladder: $failed of $total failed ($WHERE; $LADDER_PYTHON)"
  exit 1
fi
echo "check_ladder: all passed ($total scenarios, $WHERE; $LADDER_PYTHON)"
