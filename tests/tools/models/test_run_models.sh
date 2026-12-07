#!/bin/sh
# Runs tools/run_models.sh in a sandbox (sandbox.sh: stand-ins for finetune.py, check_core.py, torch, safetensors,
# flock, nvidia-smi; three small checkpoints) and checks what it does, without PyTorch, a GPU or a host:
#   sh tests/tools/models/test_run_models.sh               the working tree's run_models.sh: every check below
#   sh tests/tools/models/test_run_models.sh --rev REV     REV's run_models.sh (e.g. core-revision-7): the six
#                                                          findings, each expected to show (the bug is there)
# Cases (README.md maps them to the review findings):
#   1   two invocations with different OUT for the same model. REV, which takes the lock per step: interleaved, A
#       trains, B trains, A compares, B compares (the flock stand-in stops each after its integer arm: SB_HOLD).
#       Working tree: A holds the shared lock for its whole run (the python3 stand-in stops it after its integer
#       arm, lock held: SB_HOLD); B waits for the lock and writes nothing meanwhile, then runs. Each comparison must
#       equal the one of the same settings run alone, and each invocation takes the lock once.
#   1x  (working tree) while one invocation runs: another with the same OUT finds the lock busy (75 after its
#       wait, nothing changed), or waits for it and is then refused (2: OUT holds the model's output, checked with
#       the lock held); OUT=results_x (results/x made safe) gets a work folder of its own and runs.
#   2   one invocation whose comparison fails (python3 stand-in: SB_FAIL_SCRIPT): the trained tensors stay, the
#       output says where, the printed command compares them after checking their recorded hashes
#       (compare_trained.py --record) and the printed removal removes them and the work folder. The same OUT again
#       is refused. compare_trained.py --record refuses a file no record names and another --extra-bits, and stops
#       on a file that hashes otherwise; none of them writes its --json. With the right records it reads each
#       tensor file once (the safetensors stand-in logs every read: SB_LOADS), so the codes it compares are of the
#       bytes it hashed.
#   2b  the integer arm's tensor file is not the one its process hashed (finetune stand-in: SB_FAIL=...:corrupt):
#       the comparison is not made.
#   busy  the shared lock stays busy (SB_BUSY): exit 75, nothing written (no OUT, no work folder); the same command
#       given again runs to the end.
#   3   one of two models fails (its integer arm): exit 3, the other model and summary.md are written.
#   3b  (working tree) the same, one arm per process (SPLIT_GB=0): the integer process writes no record; exit 3,
#       summary.md has an error row for that model, and its float tensors stay in its work folder. With OUT
#       removed by hand, the same OUT is refused (2, nothing changed) while that work folder holds them.
#   core3 (working tree) the core check exits 3 (a float64 reference skipped: SB_CHECK_SKIP): a failed row, not a
#       partly finished one; nothing trained; exit 1 for the only model. CHECK=0 with that check.json copied into
#       a new OUT (reused, not run): the same failed row.
#   foreign (working tree) a work folder whose .out names another OUT is refused (2, nothing changed).
#   extra (working tree) EXTRA=1, one arm per process: the tensor check and the comparison take extra_bits 1.
#   core (working tree) FROM with a record without core options: --legacy; CORE wins; without both the defaults
#       --frac 24 --res-frac 32 --grad-bits 32; a record holding no integer arm needs CORE; FROM carries recipe v2.
#   f64 (working tree) F64: float64 references as processes of their own, from the same checkpoint and recipe.
#       F64="lean full": four processes (float32, integer, lean and full float64x; only the integer one gets core
#       options), the tensor check takes four files and says they start alike, every pair is compared
#       (compare_trained.py --pairs --record: six pairs, four checked files), the lean and full references end at
#       the same codes, the tensors are removed, summary.md names each reference. The full process runs out of
#       memory (finetune stand-in: SB_FAIL=...:oom): "did not fit", the other three compared, exit 3. F64=lean: no
#       full process; its tensor file not the one its process hashed: not compared, exit 1, the files stay (and
#       compare_trained.py --pairs refuses two of them with the same name, exit 2). The lean process fails
#       otherwise: the model failed (exit 1), the float32 and integer processes still compared (e.g. a float64x
#       reference refused for the model's rotary type). The comparison fails: the printed command (all records,
#       --pairs) compares the kept tensors. FROM that folder without MODELS: one model (the -fp64x folders are
#       not models), hashing as recorded.
#   nofit (working tree) a process stops because it did not fit in GPU memory (its record holds did_not_fit; finetune
#       stand-in SB_FAIL=...:oom, the float arm, and :oom-int, the integer arm with cuBLAS failing to allocate).
#       F64=lean, the float32 process: the model is partial (status.txt names it, its stage and what it had
#       allocated), the lean process is not run, the integer tensors stay, nothing compared, exit 3. The integer
#       process: the float32 and lean processes are checked and compared (one pair), exit 3. Neither: "did not
#       fit: no process finished", summary.md written, exit 3. Both arms in one process: the same.
#   sw  (working tree) the start weights each process recorded (start_weights.sha256): the integer process with
#       other ones (SB_WEIGHTS=...:other): the tensor check fails, exit 1; with none (an older record): named as
#       not checked, the others' digest printed, compared. f64 checks the digest line of four processes.
#   refuse (working tree) refused input changes no file in the sandbox (exit 2), F64's among them.
# The sandbox's lock file (gpu.lock, the host's shared lock) is left out of the "nothing changed" comparisons.
# Environment: SB_PYTHON  a python3 with numpy (default: the first of python3, python3.14, python3.13, python3.12,
#              /opt/homebrew/bin/python3.14 that imports numpy); TMPDIR  where the sandbox folder is made (mktemp);
#              KEEP=1  keep the sandbox and its logs (the path is printed), otherwise its files are deleted;
#              SB_SH  the shell that runs tools/run_models.sh (default sh; e.g. SB_SH=dash).
# Output: one PASS or FAIL line per check, then "working tree: N of M checks passed" or "REV: N of 6 findings
# reproduced". Exit status: 0 every check passed (every finding reproduced); 1 one did not; 2 wrong arguments, or
# no python3 with numpy.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
here=$(cd "$(dirname "$0")" && pwd)
usage() { echo "usage: sh test_run_models.sh [--rev REV]" >&2; exit 2; }
REV=
case $# in
  0) ;;
  2) [ "$1" = --rev ] || usage; REV=$2 ;;
  *) usage ;;
esac
if [ -z "${SB_PYTHON:-}" ]; then
  for c in python3 python3.14 python3.13 python3.12 /opt/homebrew/bin/python3.14; do
    if command -v "$c" > /dev/null 2>&1 && "$c" -B -c 'import numpy' 2> /dev/null; then
      SB_PYTHON=$("$c" -B -c 'import sys; print(sys.executable)'); break
    fi
  done
fi
if [ -z "${SB_PYTHON:-}" ]; then echo "test_run_models.sh: no python3 with numpy (set SB_PYTHON)" >&2; exit 2; fi
export SB_PYTHON
RUN_SH=${SB_SH:-sh}
command -v "$RUN_SH" > /dev/null 2>&1 || { echo "test_run_models.sh: no shell $RUN_SH (SB_SH)" >&2; exit 2; }
unset INTFT_LOCK_HELD     # a caller that holds the host's lock must not make the sandbox think it holds its own

T=$(mktemp -d "${TMPDIR:-/tmp}/run_models_test.XXXXXX")
: > "$T/.run_models_test"
D=$T/sb L=$T/logs
mkdir "$D" "$L"
lockgone() {   # the flock stand-in's watcher removes the lock folder within 0.1 s of its holder's end: wait (5 s)
  _i=0
  while [ -d "$D/gpu.lock.d" ] && [ "$_i" -lt 50 ]; do _i=$((_i + 1)); sleep 0.1; done
}
cleanup() {
  _st=$?
  for _h in "$L"/hold*; do case $_h in *.waiting) ;; *) rm -f "$_h" ;; esac; done
  wait 2> /dev/null || true
  lockgone
  if [ "${KEEP:-0}" = 1 ]; then
    echo "kept: $T (sandbox sb/, logs logs/)"
  elif [ -n "$T" ] && [ -f "$T/.run_models_test" ]; then   # only the folder this run made: its files, then folders
    find "$T" -depth \( -type f -o -type l \) -exec rm -f {} +
    find "$T" -depth -type d -exec rmdir {} +
  fi
  exit "$_st"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

sh "$here/sandbox.sh" "$D" $REV > "$L/sandbox.out" 2>&1 || { cat "$L/sandbox.out" >&2; exit 2; }

n_pass=0 n_fail=0
ok() { n_pass=$((n_pass + 1)); echo "PASS $*"; }
bad() { n_fail=$((n_fail + 1)); echo "FAIL $*"; }
expect() {   # expect TEXT COMMAND...: PASS TEXT when COMMAND succeeds
  _t=$1; shift
  if "$@"; then ok "$_t"; else bad "$_t"; fi
}
show() { echo "    output of $1 (last lines):"; tail -12 "$L/$1.out" | sed 's/^/    | /'; }
status() { cat "$L/$1.status" 2> /dev/null || echo none; }
expect_status() {   # expect_status NAME WANT [TEXT]
  _got=$(status "$1")
  if [ "$_got" = "$2" ]; then ok "$1: exit $2${3:+ ($3)}"; else bad "$1: exit $_got, want $2${3:+ ($3)}"; show "$1"; fi
}
in_sb() { [ -e "$D/$1" ]; }
not_in_sb() { [ ! -e "$D/$1" ]; }
same() { cmp -s "$D/$1" "$D/$2"; }
differ() { [ -f "$D/$1" ] && [ -f "$D/$2" ] && ! cmp -s "$D/$1" "$D/$2"; }
has() { grep -q -e "$2" "$1" 2> /dev/null; }        # has FILE TEXT (FILE: a full path)
hasnt() { [ -f "$1" ] && ! grep -q -e "$2" "$1"; }
pyval() {   # pyval FILE EXPR: EXPR over d, the JSON of FILE (in the sandbox)
  "$SB_PYTHON" -B -c 'import json, sys; d = json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$D/$1" "$2"
}
snapshot() {   # every path and file checksum of the sandbox, but the shared lock (gpu.lock, gpu.lock.d: not entered,
               # its holder's watcher may remove it meanwhile)
  (cd "$D" && find . -path './gpu.lock*' -prune -o -print | LC_ALL=C sort &&
    find . -path './gpu.lock*' -prune -o -type f -exec cksum {} + | LC_ALL=C sort)
}
wd() {   # wd KEY: the work folder run_models.sh takes for the OUT KEY (a path from the sandbox's root)
  (. "$D/tools/lib.sh" && work_dir models "$1")
}
rmtree() {   # rmtree DIR: DIR's files, then its folders (nothing when DIR does not exist)
  [ -d "$1" ] || return 0
  find "$1" -depth \( -type f -o -type l \) -exec rm -f {} +
  find "$1" -depth -type d -exec rmdir {} +
}
invoke() {   # invoke NAME [VAR=value...]: tools/run_models.sh in the sandbox; output L/NAME.out, status L/NAME.status
  _n=$1; shift
  if (cd "$D" && unset MODELS OUT FROM CORE ARGS CHECK STEPS MAX_STEPS EVAL GRAD TEST NEED SPLIT_GB DEPTH EXTRA DZ \
        LR ROWS F64 SB_FAIL SB_FAIL_SCRIPT SB_BUSY SB_HOLD SB_HOLD_AFTER SB_CHECK_ERROR SB_CHECK_SKIP SB_NO_PASS \
        SB_FLOCK_WAIT SB_LOCK SB_WEIGHTS SB_LOADS 2> /dev/null;
      exec env PATH="$D/bin:$PATH" SB_LOG="$L/$_n.calls" SB_LOCK="$D/gpu.lock" "$@" "$RUN_SH" tools/run_models.sh) \
      > "$L/$_n.out" 2>&1
  then echo 0 > "$L/$_n.status"; else echo $? > "$L/$_n.status"; fi
}
ct() {   # ct NAME ARG...: tools/compare_trained.py ARG... in the sandbox; output L/NAME.out, status L/NAME.status,
         # every whole read of a tensor file L/NAME.loads (the safetensors stand-in: SB_LOADS)
  _n=$1; shift
  : > "$L/$_n.loads"
  if (cd "$D" && exec env PATH="$D/bin:$PATH" PYTHONPATH="$D/stubs" SB_LOADS="$L/$_n.loads" python3 \
        tools/compare_trained.py "$@") \
      > "$L/$_n.out" 2>&1
  then echo 0 > "$L/$_n.status"; else echo $? > "$L/$_n.status"; fi
}
waitfor() {   # waitfor FILE PID [PATTERN]: 0 once FILE exists (and has a line matching PATTERN); 1 when PID ended
              # first or after 60 seconds
  _i=0
  until [ -e "$1" ] && { [ -z "${3:-}" ] || grep -q -e "$3" "$1"; }; do
    kill -0 "$2" 2> /dev/null || return 1
    _i=$((_i + 1)); [ "$_i" -le 600 ] || return 1
    sleep 0.1
  done
}
release() { rm -f "$1"; wait "$2" || true; }
one="MODELS=smol135 STEPS=2 CHECK=none SPLIT_GB=0"     # one arm per process for every model, two steps
stem=mlp_23_s2_lr1_x0_dz4096                            # smol135 (30 layers): mlp@round(0.77 * 30), dz 4096

# Case 1: two OUT for one model
# shellcheck disable=SC2086  # $one is words on purpose
invoke c1-a-solo $one CORE=--legacy OUT=results/a-solo
# shellcheck disable=SC2086
invoke c1-b-solo $one OUT=results/b-solo
codes=smol135-arms-codes.json
if [ ! -f "$D/results/a-solo/$codes" ] || ! differ "results/a-solo/$codes" "results/b-solo/$codes"; then
  echo "the two settings do not give two different comparisons alone: case 1 cannot show a mix-up" >&2
  show c1-a-solo; show c1-b-solo; exit 1
fi
: > "$L/holdA"
# shellcheck disable=SC2086
invoke c1-a $one CORE=--legacy OUT=results/a SB_HOLD="$L/holdA" SB_HOLD_AFTER='*--arm int*' &
pa=$!
waitfor "$L/holdA.waiting" "$pa" || echo "    (invocation A did not stop after its integer arm)"
b_waited=0 b_wrote=
if [ -n "$REV" ]; then   # A and B interleave: each stops after its integer arm
  : > "$L/holdB"
  # shellcheck disable=SC2086
  invoke c1-b $one OUT=results/b SB_HOLD="$L/holdB" SB_HOLD_AFTER='*--arm int*' &
  pb=$!
  waitfor "$L/holdB.waiting" "$pb" || echo "    (invocation B did not stop after its integer arm)"
  release "$L/holdA" "$pa"
  release "$L/holdB" "$pb"
else                     # A holds the lock; B must wait for it
  # shellcheck disable=SC2086
  invoke c1-b $one OUT=results/b &
  pb=$!
  if waitfor "$L/c1-b.calls" "$pb" '^wait fd 9$'; then b_waited=1; fi
  for p in results/b "$(wd results/b)"; do [ ! -e "$D/$p" ] || b_wrote="$b_wrote $p"; done
  release "$L/holdA" "$pa"
  wait "$pb" || true
fi

if [ -n "$REV" ]; then
  # The findings, each expected to show in REV.
  expect "case 1: A (--legacy, OUT=results/a) compared B's tensors: its comparison is B's settings' (finding 1)" \
    same "results/a/$codes" "results/b-solo/$codes"
  if not_in_sb "results/b/$codes" && [ "$(status c1-b)" = 0 ]; then
    ok "case 1: B found no tensors to compare (A deleted them) and still exited 0 (finding 2)"
  else bad "case 1: B compared, or did not exit 0"; show c1-b; fi
  # shellcheck disable=SC2086
  invoke c2 $one OUT=results/k SB_FAIL_SCRIPT='*compare_trained.py'
  if [ "$(status c2)" = 0 ] && not_in_sb runs/split-smol135 && not_in_sb "results/k/$codes"; then
    ok "case 2: the comparison failed, the trained tensors were deleted anyway, exit 0 (finding 3)"
  else bad "case 2: the tensors stayed or the exit status was not 0"; show c2; fi
  # shellcheck disable=SC2086
  invoke c2b $one OUT=results/c SB_FAIL=mlp@23_s2_lr1_x0_dz4096:corrupt
  if in_sb "results/c/$codes" && has "$L/c2b.calls" compare_trained.py && [ "$(status c2b)" = 0 ]; then
    ok "case 2b: a tensor file that is not its run's was compared without a check, exit 0 (finding 4)"
  else bad "case 2b: not compared"; show c2b; fi
  # shellcheck disable=SC2086
  invoke busy $one OUT=results/busy SB_BUSY='*'
  expect_status busy 0 "the lock stayed busy, nothing ran, and the exit status says success (finding 5)"
  invoke c3 MODELS="smol135 smol360" STEPS=2 CHECK=none OUT=results/three SB_FAIL=mlp@25_s2_lr1_x0_dz4096:int
  expect_status c3 0 "smol360's integer arm failed and the exit status says success (finding 6)"
  echo "$REV: $n_pass of $((n_pass + n_fail)) findings reproduced"
  [ "$n_fail" = 0 ]
  exit
fi

expect_status c1-a-solo 0; expect_status c1-b-solo 0; expect_status c1-a 0; expect_status c1-b 0
expect "case 1: B waited for the shared lock while A held it" test "$b_waited" = 1
expect "case 1: B wrote nothing while it waited (no OUT, no work folder)" test -z "$b_wrote"
expect "case 1: A took the shared lock once, for the whole run, and no step took it again" \
  sh -c 'test "$(grep -c "^flock " "$1")" = 1 && grep -q "^flock fd 9$" "$1"' sh "$L/c1-a.calls"
expect "case 1: A's comparison is the one of its own settings run alone" same "results/a/$codes" "results/a-solo/$codes"
expect "case 1: B's comparison is the one of its own settings run alone" same "results/b/$codes" "results/b-solo/$codes"
expect "case 1: each invocation removed its compared tensors and its work folder" \
  test -z "$(ls -A "$D/runs/models")" -a ! -e "$D/runs/split-smol135"
expect "case 1: A's integer arm ran with --legacy, B's with --frac 24 --res-frac 32 --grad-bits 32" \
  sh -c 'grep -q -e "--legacy .*--arm int " "$1" && grep -q -e "--frac 24 --res-frac 32 .*--arm int " "$2"' \
  sh "$D/results/a/commands.txt" "$D/results/b/commands.txt"

# Case 1x: the same OUT while it runs; an OUT that results/x's work folder name was once shared with
: > "$L/holdX"
# shellcheck disable=SC2086
invoke x1 $one OUT=results/x SB_HOLD="$L/holdX" SB_HOLD_AFTER='*--arm int*' &
px=$!
if waitfor "$L/holdX.waiting" "$px"; then
  before=$(snapshot)
  # shellcheck disable=SC2086
  invoke x-busy $one OUT=results/x SB_FLOCK_WAIT=1
  expect_status x-busy 75 "the same OUT while the first holds the lock: busy after the wait"
  expect "case 1x: the busy invocation changed nothing in the sandbox" test "$(snapshot)" = "$before"
  # shellcheck disable=SC2086
  invoke x2 $one OUT=results/x &
  p2=$!
  expect "case 1x: the same OUT, with time to wait, waits for the lock" waitfor "$L/x2.calls" "$p2" '^wait fd 9$'
else
  bad "case 1x: the first invocation did not stop after its integer arm"; show x1; p2=
fi
release "$L/holdX" "$px"
[ -z "$p2" ] || wait "$p2" || true
expect_status x1 0 "the first invocation went on and finished"
expect "case 1x: its comparison is the one of its settings run alone" same "results/x/$codes" "results/b-solo/$codes"
expect_status x2 2 "the same OUT, once it holds the lock: OUT holds the model's output"
expect "case 1x: that refusal says so" has "$L/x2.out" "already holds"
expect "case 1x: the refused invocation wrote no block into OUT" \
  test "$(grep -c '^# invocation ' "$D/results/x/commands.txt")" = 1
# shellcheck disable=SC2086
invoke x3 $one OUT=results_x
expect_status x3 0 "OUT=results_x after results/x"
expect "case 1x: results/x and results_x had work folders of their own" sh -c \
  'grep -q " WORK=$1\$" "$3" && grep -q " WORK=$2\$" "$4" && test "$1" != "$2"' sh "$(wd results/x)" "$(wd results_x)" \
  "$D/results/x/commands.txt" "$D/results_x/commands.txt"

# Case 2: the comparison fails
# shellcheck disable=SC2086
invoke c2 $one OUT=results/k SB_FAIL_SCRIPT='*compare_trained.py'
expect_status c2 1 "the comparison failed, the only model failed"
wk=$(wd results/k)
w=$wk/smol135
expect "case 2: both tensor files stay in $w" \
  test -f "$D/$w/$stem.fp.master.safetensors" -a -f "$D/$w/$stem.int.master.safetensors"
expect "case 2: the output names where they are" has "$L/c2.out" "The trained tensors stay in $w"
expect "case 2: no comparison was written" not_in_sb "results/k/$codes"
expect "case 2: status.txt names the failed comparison" has "$D/results/k/status.txt" "smol135 failed: the comparison"
expect "case 2: exit_codes.txt holds the comparison's status" has "$D/results/k/exit_codes.txt" "smol135-arms-codes 1"
before=$(snapshot)
# shellcheck disable=SC2086
invoke c2-again $one OUT=results/k
expect_status c2-again 2 "the same OUT again, its work folder holding the kept tensors"
expect "case 2: that refusal changed nothing in the sandbox" test "$(snapshot)" = "$before"
fpf=$w/$stem.fp.master.safetensors intf=$w/$stem.int.master.safetensors
ct ct-other "$fpf" "$intf" --base-model models/smol135 --record results/a/smol135-fp/results.json \
  --record results/a/smol135-int/results.json --json results/k/ct-other.json
expect_status ct-other 1 "compare_trained.py --record with another invocation's records (A, --legacy)"
expect "case 2: it names the file that hashes otherwise, and wrote nothing" sh -c \
  'grep -q "the file is not this run'"'"'s" "$1" && test ! -e "$2"' sh "$L/ct-other.out" "$D/results/k/ct-other.json"
ct ct-one "$fpf" "$intf" --base-model models/smol135 --record results/k/smol135-fp/results.json \
  --json results/k/ct-one.json
expect_status ct-one 2 "compare_trained.py --record without the integer process's record"
expect "case 2: it names the file no record saved, and wrote nothing" sh -c \
  'grep -q "no run of the --record files" "$1" && test ! -e "$2"' sh "$L/ct-one.out" "$D/results/k/ct-one.json"
ct ct-extra "$fpf" "$intf" --base-model models/smol135 --record results/k/smol135-fp/results.json \
  --record results/k/smol135-int/results.json --extra-bits 1 --json results/k/ct-extra.json
expect_status ct-extra 2 "compare_trained.py --record with an --extra-bits other than the runs'"
expect "case 2: it names the recorded extra_bits, and wrote nothing" sh -c \
  'grep -q "recorded extra_bits 0, not --extra-bits 1" "$1" && test ! -e "$2"' sh "$L/ct-extra.out" \
  "$D/results/k/ct-extra.json"
ct ct-once "$fpf" "$intf" --base-model models/smol135 --record results/k/smol135-fp/results.json \
  --record results/k/smol135-int/results.json --json results/k/ct-once.json
expect_status ct-once 0 "compare_trained.py --record of the two kept files"
expect "case 2: it read each tensor file once: the codes it compared are of the bytes it hashed" sh -c \
  'test "$(grep -c -x -F "$2" "$1")" = 1 && test "$(grep -c -x -F "$3" "$1")" = 1 && test "$(grep -c . "$1")" = 2' \
  sh "$L/ct-once.loads" "$fpf" "$intf"
rm -f "$D/results/k/ct-once.json"
hint=$(sed -n 's/^  to compare them (their tensor check passed): //p' "$L/c2.out")
expect "case 2: the printed command checks the recorded hashes (--record)" sh -c \
  'case $1 in *"--record results/k/smol135-fp/results.json --record results/k/smol135-int/results.json"*) ;;
     *) exit 1 ;; esac' sh "$hint"
# the flock stand-in's FD form (tools/locked.sh) needs SB_LOCK, as invoke() sets it
if [ -n "$hint" ] && (cd "$D" && . ./config.local.sh && PATH="$D/bin:$PATH" && SB_LOCK="$D/gpu.lock" &&
    export SB_LOCK && eval "$hint") > "$L/c2-hint.out" 2>&1
then
  expect "case 2: the printed command compares the kept tensors: the comparison of these settings" \
    sh -c 'cmp -s "$1" "$2" || "$3" -B -c "import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3]); a.pop(\"checked\", None)
sys.exit(a != b)" "$1" "$2"' sh "$D/results/k/$codes" "$D/results/b-solo/$codes" "$SB_PYTHON"
  expect "case 2: and it checked both files against their records" test \
    "$(pyval "results/k/$codes" 'sorted(v["key"] for v in d["checked"].values())' 2>&1)" = "['sha256', 'sha256_master']"
else
  bad "case 2: the printed comparison command did not run (${hint:-no command printed})"; tail -3 "$L/c2-hint.out"
fi
rmline=$(sed -n 's/^  to remove them: //p' "$L/c2.out")
if [ -n "$rmline" ] && (cd "$D" && eval "$rmline") > "$L/c2-rm.out" 2>&1; then
  expect "case 2: the printed removal removed the tensors and the work folder" not_in_sb "$wk"
else
  bad "case 2: the printed removal did not run (${rmline:-none printed})"
fi

# Case 2b: a tensor file that is not its run's
# shellcheck disable=SC2086
invoke c2b $one OUT=results/c SB_FAIL=mlp@23_s2_lr1_x0_dz4096:corrupt
expect_status c2b 1 "the integer arm's tensor file does not hash as its process recorded"
expect "case 2b: the tensor check says the file is not the run's" \
  has "$D/results/c/smol135-tensors.log" "the file is not this run's"
expect "case 2b: compare_trained.py did not run" hasnt "$L/c2b.calls" compare_trained.py
expect "case 2b: no comparison was written" not_in_sb "results/c/$codes"
expect "case 2b: the files stay, with a warning not to compare them" has "$L/c2b.out" "do not compare them"

# busy: the shared lock stays busy
before=$(snapshot)
# shellcheck disable=SC2086
invoke busy $one OUT=results/busy SB_BUSY='*'
expect_status busy 75 "the lock stayed busy, nothing ran"
expect "busy: nothing was written (no OUT, no work folder: the sandbox is unchanged)" test "$(snapshot)" = "$before"
expect "busy: the output says nothing ran and nothing was written" has "$L/busy.out" "nothing ran, nothing was written"
# shellcheck disable=SC2086
invoke busy-again $one OUT=results/busy
expect_status busy-again 0 "the same command given again runs to the end"
expect "busy: and its comparison is the one of its settings" same "results/busy/$codes" "results/b-solo/$codes"

# Case 3: one model of two fails
invoke c3 MODELS="smol135 smol360" STEPS=2 CHECK=none OUT=results/three SB_FAIL=mlp@25_s2_lr1_x0_dz4096:int
expect_status c3 3 "smol360's integer arm failed, smol135 finished"
expect "case 3: status.txt says smol360 failed" has "$D/results/three/status.txt" "smol360 failed"
expect "case 3: status.txt says smol135 ok" has "$D/results/three/status.txt" "smol135 ok"
expect "case 3: summary.md is written and names both models" \
  sh -c 'grep -q smol135 "$1" && grep -q smol360 "$1"' sh "$D/results/three/summary.md"
# Case 3b: the same, one arm per process: the integer process of smol360 writes no record
invoke c3b MODELS="smol135 smol360" STEPS=2 CHECK=none SPLIT_GB=0 OUT=results/three-split \
  SB_FAIL=mlp@25_s2_lr1_x0_dz4096:int
expect_status c3b 3 "smol360's integer process failed (one arm per process), smol135 finished"
expect "case 3b: summary.md has smol135's row and an error row for smol360 (only its float record)" sh -c \
  'grep -q "^| smol135 | results/three-split | mlp@23, dz 4096, 2 steps, one arm per process; --frac 24 " "$1" &&
   grep -q "^| smol360 | results/three-split | mlp@25: error: only the float process" "$1"' \
  sh "$D/results/three-split/summary.md"
w3=$(wd results/three-split)
expect "case 3b: smol360's float tensors stay in its work folder, smol135's are gone" sh -c \
  'test -f "$1/smol360/$2.fp.master.safetensors" && test ! -e "$1/smol135"' sh "$D/$w3" mlp_25_s2_lr1_x0_dz4096
rmtree "$D/results/three-split"
before=$(snapshot)
invoke c3b-again MODELS="smol135 smol360" STEPS=2 CHECK=none SPLIT_GB=0 OUT=results/three-split
expect_status c3b-again 2 "the same OUT, removed by hand, while its work folder holds the kept tensors"
expect "case 3b: that refusal names the work folder and changed nothing" sh -c \
  'grep -q "$1" "$2" && test "$3" = "$4"' sh "$w3" "$L/c3b-again.out" "$(snapshot)" "$before"

# core3: the core check skipped a float64 reference (exit 3)
invoke core3 MODELS=smol135 STEPS=2 CHECK=1 SPLIT_GB=0 OUT=results/core3 SB_CHECK_SKIP=smol135
expect_status core3 1 "the core check exit 3: the only model failed"
expect "core3: status.txt has a failed row naming the skipped reference" \
  has "$D/results/core3/status.txt" "^smol135 failed: the core check skipped a float64 reference"
expect "core3: nothing trained" hasnt "$L/core3.calls" finetune.py
mkdir "$D/results/core3-reuse"
cp "$D/results/core3/smol135.check.json" "$D/results/core3-reuse/"
invoke core3-reuse MODELS=smol135 STEPS=2 CHECK=0 SPLIT_GB=0 OUT=results/core3-reuse
expect_status core3-reuse 1 "CHECK=0 reuses a check that skipped a float64 reference: the only model failed"
expect "core3-reuse: status.txt has the failed row, the check was not run again, nothing trained" sh -c \
  'grep -q "^smol135 failed: the core check skipped a float64 reference" "$1" && ! grep -q "check_core.py" "$2" &&
   ! grep -q finetune.py "$2"' sh "$D/results/core3-reuse/status.txt" "$L/core3-reuse.calls"

# foreign: the work folder of this OUT names another
fw=$(wd results/foreign)
mkdir -p "$D/$fw"
echo results/other > "$D/$fw/.out"
before=$(snapshot)
# shellcheck disable=SC2086
invoke foreign $one OUT=results/foreign
expect_status foreign 2 "a work folder that names another OUT"
expect "foreign: the refusal names the work folder, and nothing changed" sh -c \
  'grep -q "$1 is the work folder of another output" "$2" && test "$3" = "$4"' sh "$fw" "$L/foreign.out" \
  "$(snapshot)" "$before"
rm -f "$D/$fw/.out"
rmdir "$D/$fw"

# extra: EXTRA=1, one arm per process
# shellcheck disable=SC2086
invoke extra $one EXTRA=1 OUT=results/extra
expect_status extra 0 "EXTRA=1, one arm per process"
expect "extra: the comparison command passes --extra-bits 1" \
  has "$D/results/extra/commands.txt" "^smol135-arms-codes: python3 tools/compare_trained.py .* --extra-bits 1 "
expect "extra: the comparison records extra_bits 1" test "$(pyval "results/extra/$codes" 'd["extra_bits"]' 2>&1)" = 1

# f64: float64 references as processes of their own
run=mlp@23_s2_lr1_x0_dz4096
fp32f=$stem.fp.master.safetensors intf=$stem.int.master.safetensors
leanf=$stem-fp64x-lean.fp.master.safetensors fullf=$stem-fp64x.fp.master.safetensors
# shellcheck disable=SC2086
invoke f64 $one F64="lean full" OUT=results/f64
expect_status f64 0 'F64="lean full": four processes, each fitted'
expect "f64: the float32, integer, lean and full float64x processes ran, each named" sh -c \
  'grep -q -e "^smol135-fp: python3 finetune.py .*--arm fp " "$1" &&
   grep -q -e "^smol135-int: python3 finetune.py .*--arm int .*--release-float " "$1" &&
   grep -q -e "^smol135-fp64x-lean: .*--arm fp .*--fp-dtype float64x --fp-lean --name $2-fp64x-lean " "$1" &&
   grep -q -e "^smol135-fp64x: .*--arm fp .*--fp-dtype float64x --name $2-fp64x " "$1"' \
  sh "$D/results/f64/commands.txt" "$run"
expect "f64: only the integer process got core options" sh -c \
  'test "$(grep -c -e "--frac 24 --res-frac 32 --grad-bits 32" "$1")" = 1 &&
   grep -q -e "^smol135-int: .*--frac 24 --res-frac 32 --grad-bits 32" "$1"' sh "$D/results/f64/commands.txt"
expect "f64: the tensor check took the four files, each hashing as recorded, and found one start" sh -c \
  'test "$(grep -c "hashes as process" "$1")" = 4 && grep -q "same start" "$1"' sh "$D/results/f64/smol135-tensors.log"
four="smol135-fp, smol135-int, smol135-fp64x-lean, smol135-fp64x"
expect "f64: the four processes recorded the same start weights; the tensor check prints the digest" grep -q -x \
  "same start weights: start_weights.sha256 [0-9a-f]\{64\} in $four" "$D/results/f64/smol135-tensors.log"
expect "f64: every pair compared, every file checked against its record (6 pairs, 4 files)" \
  test "$(pyval "results/f64/$codes" '(len(d["pairs"]), len(d["moved"]), len(d["checked"]))' 2>&1)" = "(6, 4, 4)"
expect "f64: the comparison lists the float32 reference, then the integer arm, then the float64 ones" \
  test "$(pyval "results/f64/$codes" '[d["reference"]] + list(d["files"])' 2>&1)" = \
  "['$fp32f', '$intf', '$leanf', '$fullf']"
expect "f64: the lean and the full float64x reference end at the same codes" \
  test "$(pyval "results/f64/$codes" '[p["differ"] for p in d["pairs"] if "lean" in p["a"]]' 2>&1)" = "[0]"
expect "f64: the float32 and the float64x reference differ (other slips)" \
  test "$(pyval "results/f64/$codes" 'd["pairs"][1]["differ"] > 0' 2>&1)" = True
expect "f64: moved in any arm is counted" \
  test "$(pyval "results/f64/$codes" 'd["moved_any"] >= max(d["moved"].values()) > 0' 2>&1)" = True
expect "f64: the tensors and the work folder are removed" not_in_sb "$(wd results/f64)"
expect "f64: status.txt says ok" has "$D/results/f64/status.txt" "^smol135 ok: "
f64x="float64x: float64 arithmetic throughout, the rotary tables computed exactly and the norms in float64;"
expect "f64: summary.md names the float32 and both float64x references" sh -c \
  'grep -qF "float32, the model as transformers runs it in float32" "$1" && grep -qF "$2 $3" "$1" &&
   grep -qF "$2 every weight stored as float64" "$1"' sh "$D/results/f64/summary.md" "$f64x" \
  "the frozen projection weights stored as float32 and converted to float64, exactly, where they are used"
expect "f64: summary.md gives the checkpoint's parameters and the trained weights" sh -c \
  'grep -q "^Checkpoint: smol135, .* parameters" "$1" && grep -q "^Trained: mlp@23, 3 tensors, .* weights" "$1"' \
  sh "$D/results/f64/summary.md"
# shellcheck disable=SC2086
invoke f64-oom $one F64="lean full" OUT=results/f64-oom SB_FAIL=$run-fp64x:oom
expect_status f64-oom 3 "the full float64x process did not fit: the other three compared"
expect "f64-oom: status.txt says partial, naming the process that did not fit" \
  has "$D/results/f64-oom/status.txt" "^smol135 partial: .*smol135-fp64x did not fit"
expect "f64-oom: the three others compared (3 pairs, 3 checked files)" \
  test "$(pyval "results/f64-oom/$codes" '(len(d["pairs"]), len(d["checked"]))' 2>&1)" = "(3, 3)"
expect "f64-oom: exit_codes.txt holds its status, the tensors are removed" sh -c \
  'grep -q "^smol135-fp64x 1$" "$1" && test ! -e "$2"' sh "$D/results/f64-oom/exit_codes.txt" "$D/$(wd results/f64-oom)"
expect "f64-oom: summary.md says it did not fit, with its stage" \
  has "$D/results/f64-oom/summary.md" "did not fit (float arm"
# shellcheck disable=SC2086
invoke f64-t $one F64=lean OUT=results/f64-t SB_FAIL=$run-fp64x-lean:corrupt
expect_status f64-t 1 "the lean tensor file is not its run's: the only model failed"
expect "f64-t: F64=lean ran no full float64x process" sh -c \
  'grep -q "^smol135-fp64x-lean: " "$1" && ! grep -q "^smol135-fp64x: " "$1"' sh "$D/results/f64-t/commands.txt"
expect "f64-t: the tensor check names the lean file" sh -c \
  'grep -q "$2: its contents hash to .*the file is not this run" "$1"' sh "$D/results/f64-t/smol135-tensors.log" \
  "$leanf"
expect "f64-t: compare_trained.py did not run, and no comparison was written" sh -c \
  '! grep -q compare_trained.py "$1" && test ! -e "$2"' sh "$L/f64-t.calls" "$D/results/f64-t/$codes"
w=$(wd results/f64-t)/smol135
expect "f64-t: the three tensor files stay, with a warning not to compare them" sh -c \
  'test -f "$1/$2" -a -f "$1/$3" -a -f "$1/$4" && grep -q "do not compare them" "$5"' sh "$D/$w" "$fp32f" "$intf" \
  "$leanf" "$L/f64-t.out"
expect "f64-t: compare_trained.py --pairs refuses two files of the same name (exit 2)" sh -c \
  'cd "$1" && PATH="$1/bin:$PATH" PYTHONPATH="$1/stubs" python3 tools/compare_trained.py "$2" "$2" \
     --base-model "$1/models/smol135" --pairs > "$3" 2>&1; st=$?
   test "$st" = 2 && grep -q -e "--pairs: two files of the same name" "$3"' sh "$D" "$D/$w/$fp32f" "$L/pairs-same.out"
rmtree "$D/$(wd results/f64-t)"
# shellcheck disable=SC2086
invoke f64-f $one F64=lean OUT=results/f64-f SB_FAIL=$run-fp64x-lean:fp
expect_status f64-f 1 "the lean process failed otherwise (not out of memory): the only model failed"
expect "f64-f: status.txt names the failed process" \
  has "$D/results/f64-f/status.txt" "^smol135 failed: .*smol135-fp64x-lean exit 1"
expect "f64-f: the float32 and integer processes are still checked and compared (one pair, two checked files)" \
  test "$(pyval "results/f64-f/$codes" '(len(d["pairs"]), len(d["checked"]))' 2>&1)" = "(1, 2)"
expect "f64-f: and their tensors removed" not_in_sb "$(wd results/f64-f)"
rmtree "$D/$(wd results/f64-f)"
# shellcheck disable=SC2086
invoke f64-c $one F64=lean OUT=results/f64-c SB_FAIL_SCRIPT='*compare_trained.py'
expect_status f64-c 1 "F64=lean, the comparison failed"
hint=$(sed -n 's/^  to compare them (their tensor check passed): //p' "$L/f64-c.out")
expect "f64-c: the printed command compares the three files against the three records, every pair" sh -c \
  'case $1 in *"--record results/f64-c/smol135-fp/results.json --record results/f64-c/smol135-int/results.json"*) ;;
     *) exit 1 ;; esac
   case $1 in *"--record results/f64-c/smol135-fp64x-lean/results.json"*"--pairs"*) ;; *) exit 1 ;; esac' sh "$hint"
if [ -n "$hint" ] && (cd "$D" && . ./config.local.sh && PATH="$D/bin:$PATH" && SB_LOCK="$D/gpu.lock" &&
    export SB_LOCK && eval "$hint") > "$L/f64-c-hint.out" 2>&1
then
  expect "f64-c: and it compares them: three pairs, three checked files" \
    test "$(pyval "results/f64-c/$codes" '(len(d["pairs"]), len(d["checked"]))' 2>&1)" = "(3, 3)"
else
  bad "f64-c: the printed comparison command did not run (${hint:-no command printed})"; tail -3 "$L/f64-c-hint.out"
fi
rmtree "$D/$(wd results/f64-c)"
invoke f64-from FROM=results/f64 CHECK=none SPLIT_GB=0 OUT=results/f64-from
expect_status f64-from 0 "FROM a folder F64 wrote, without MODELS: its one model"
expect "f64-from: the float64x process folders are not models of their own" sh -c \
  'test "$(grep -c -v "^#" "$1")" = 1 && grep -q "^smol135 ok: " "$1"' sh "$D/results/f64-from/status.txt"
expect "f64-from: the rerun hashes as the float32 and integer processes recorded" sh -c \
  'grep -q "^smol135 fp sha256_master: same " "$1" && grep -q "^smol135 int sha256: same " "$1"' sh \
  "$D/results/f64-from/from_hashes.txt"

# nofit: a process did not fit in GPU memory (its record holds did_not_fit)
alloc="allocated 30.1 GiB, reserved 31.0 GiB, peak 30.9 of 31.36 GiB"
# shellcheck disable=SC2086
invoke nofit-fp $one F64=lean OUT=results/nofit-fp SB_FAIL=$run:oom
expect_status nofit-fp 3 "the float32 process did not fit: the integer process alone finished"
expect "nofit-fp: status.txt says partial, naming the float32 process, its stage and what it had allocated" \
  has "$D/results/nofit-fp/status.txt" \
  "^smol135 partial: .*smol135-fp did not fit (float arm: CUDA out of memory.*$alloc"
expect "nofit-fp: the lean float64x process did not run (it needs at least the float32 process's memory)" sh -c \
  'grep -q "^smol135-int: " "$1" && ! grep -q "^smol135-fp64x-lean: " "$1"' sh "$D/results/nofit-fp/commands.txt"
w=$(wd results/nofit-fp)
expect "nofit-fp: nothing compared; the integer tensors stay in the work folder, the output says where" sh -c \
  'test ! -e "$1" && test -f "$2/smol135/$3.int.master.safetensors" && grep -q "The trained tensors stay in $4" "$5"' \
  sh "$D/results/nofit-fp/$codes" "$D/$w" "$stem" "$w/smol135" "$L/nofit-fp.out"
expect "nofit-fp: summary.md shows it did not fit (--arms with its stage and allocation, --moved)" sh -c \
  'grep -q "^| float32 | smol135-fp | .*| did not fit (float arm: CUDA out of memory.*allocated 30.1 GiB" "$1" &&
   grep -q "^| smol135 | results/nofit-fp | mlp@23: did not fit: smol135-fp (float arm: " "$1"' \
  sh "$D/results/nofit-fp/summary.md"
expect "nofit-fp: the last line counts it as partial" has "$L/nofit-fp.out" \
  "^=== 1 ok (of them 1 partial), 0 did not fit"
rmtree "$D/$w"
# shellcheck disable=SC2086
invoke nofit-int $one F64=lean OUT=results/nofit-int SB_FAIL=$run:oom-int
expect_status nofit-int 3 "the integer process did not fit: the float32 and lean float64x processes compared"
expect "nofit-int: status.txt names the integer process, the cuBLAS error matched and what it had allocated" \
  has "$D/results/nofit-int/status.txt" \
  "^smol135 partial: .*smol135-int did not fit (integer arm: CUDA error: CUBLAS_STATUS_ALLOC_FAILED.*$alloc"
expect "nofit-int: the float32 and lean processes are checked and compared (one pair, two checked files)" sh -c \
  'test "$1" = "(1, 2)" &&
   grep -q "^same start weights: start_weights.sha256 [0-9a-f]* in smol135-fp, smol135-fp64x-lean$" "$2"' \
  sh "$(pyval "results/nofit-int/$codes" '(len(d["pairs"]), len(d["checked"]))' 2>&1)" \
  "$D/results/nofit-int/smol135-tensors.log"
expect "nofit-int: their tensors and the work folder are removed" not_in_sb "$(wd results/nofit-int)"
expect "nofit-int: summary.md --arms: the integer row did not fit, the pair is float32 against lean" sh -c \
  'grep -q "^| integer | smol135-int | .*| did not fit (integer arm: CUDA error: CUBLAS_STATUS_ALLOC_FAILED" "$1" &&
   grep -q "^| float32 (smol135-fp: .*) vs float64x lean (smol135-fp64x-lean: " "$1"' \
  sh "$D/results/nofit-int/summary.md"
# shellcheck disable=SC2086
invoke nofit-both $one OUT=results/nofit-both SB_FAIL=$run:oom+oom-int
expect_status nofit-both 3 "neither process fitted: the model is listed as such, exit 3"
expect "nofit-both: status.txt says the model did not fit, naming both processes" has \
  "$D/results/nofit-both/status.txt" \
  "^smol135 did not fit: no process finished; smol135-fp did not fit (float arm: .*; smol135-int did not fit (integer"
expect "nofit-both: summary.md has its row, no tensors are left, the last line counts it" sh -c \
  'grep -q "^| smol135 | results/nofit-both | mlp@23: did not fit: smol135-fp (float arm: " "$1" && test ! -e "$2" &&
   grep -q "^=== 0 ok (of them 0 partial), 1 did not fit, 0 failed" "$3"' \
  sh "$D/results/nofit-both/summary.md" "$D/$(wd results/nofit-both)" "$L/nofit-both.out"
invoke nofit-one MODELS=smol135 STEPS=2 CHECK=none OUT=results/nofit-one SB_FAIL=$run:oom
expect_status nofit-one 3 "both arms in one process, which did not fit"
expect "nofit-one: status.txt and summary.md say it did not fit, with its stage" sh -c \
  'grep -q "^smol135 did not fit: no process finished (the run of both arms in one process: float arm: " "$1" &&
   grep -q "^| smol135 | results/nofit-one | mlp@23: did not fit: smol135 (float arm: " "$2"' \
  sh "$D/results/nofit-one/status.txt" "$D/results/nofit-one/summary.md"

# sw: the start weights each process recorded (start_weights.sha256)
# shellcheck disable=SC2086
invoke sw-other $one OUT=results/sw-other SB_WEIGHTS=smol135-int:other
expect_status sw-other 1 "the integer process recorded other start weights: the only model failed"
expect "sw-other: the tensor check names the digests, nothing is compared, the tensors stay" sh -c \
  'grep -q "start from other weights (start_weights.sha256): .*smol135-fp.*smol135-int" "$1" && test ! -e "$2" &&
   test -d "$3"' sh "$D/results/sw-other/smol135-tensors.log" "$D/results/sw-other/$codes" "$D/$(wd results/sw-other)"
rmtree "$D/$(wd results/sw-other)"
# shellcheck disable=SC2086
invoke sw-none $one OUT=results/sw-none SB_WEIGHTS=smol135-int:none
expect_status sw-none 0 "the integer process recorded no start weights (an older record): compared"
expect "sw-none: the tensor check names it as not checked, and prints the float32 process's digest" sh -c \
  'grep -q -x "start weights not checked: smol135-int (no start_weights recorded)" "$1" &&
   grep -q -x "same start weights: start_weights.sha256 [0-9a-f]\{64\} in smol135-fp" "$1"' \
  sh "$D/results/sw-none/smol135-tensors.log"

# core: the core options of every process
invoke from-legacy FROM=results/models MODELS=smol135 CHECK=1 OUT=results/from-legacy
expect_status from-legacy 0 "FROM a record without core options"
expect "core: FROM a record without core options runs the integer arm with --legacy" \
  has "$D/results/from-legacy/commands.txt" "^smol135: python3 finetune.py .*--legacy .*--arm both"
expect "core: and the core check with --legacy" \
  test "$(pyval results/from-legacy/smol135.check.json '"--legacy" in d["argv"]' 2>&1)" = True
expect "core: the run carries the record's 40 steps and deadzone 1024" \
  has "$D/results/from-legacy/commands.txt" "deadzone-q8 1024 .*--steps 40 "
expect "core: commands.txt writes the model folder as \$MODELS_DIR, not the sandbox path" \
  sh -c 'grep -q "\$MODELS_DIR/smol135" "$1" && ! grep -q "$2" "$1"' sh "$D/results/from-legacy/commands.txt" "$D"
expect "core: from_hashes.txt compares the recorded and rerun hashes" \
  has "$D/results/from-legacy/from_hashes.txt" "^smol135 int sha256: "
invoke from-core FROM=results/models MODELS=smol135 CHECK=none OUT=results/from-f20 \
  "CORE=--frac 20 --res-frac 32 --grad-bits 32"
expect_status from-core 0 "FROM with CORE"
expect "core: CORE wins over the record (the integer arm recorded frac 20, no --legacy)" sh -c \
  'test "$1" = 20 && ! grep -q -e --legacy "$2"' sh \
  "$(pyval results/from-f20/smol135/results.json 'd["runs"][0]["arms"]["int"]["core_options"]["frac"]' 2>&1)" \
  "$D/results/from-f20/commands.txt"
invoke defaults MODELS=smol135 STEPS=2 CHECK=1 OUT=results/defaults
expect_status defaults 0 "neither FROM nor CORE"
expect "core: without FROM and CORE the defaults are passed as flags" \
  has "$D/results/defaults/commands.txt" "^smol135: python3 finetune.py .*--frac 24 --res-frac 32 --grad-bits 32 "
expect "core: and to the core check" \
  test "$(pyval results/defaults/smol135.check.json 'd["argv"][-6:]' 2>&1)" = \
  "['--frac', '24', '--res-frac', '32', '--grad-bits', '32']"
invoke probe MODELS=smol135 CHECK=none OUT=results/probe
expect_status probe 0 "STEPS=probe"
expect "probe: the float arm probes, then both arms train the steps it found (3)" \
  sh -c 'grep -q "^smol135.probe: .*--arm fp --steps 64" "$1" && grep -q "^smol135: .*--arm both --steps 3 " "$1"' \
  sh "$D/results/probe/commands.txt"
expect "core: the probe and the float-only processes get no core options" sh -c 'for f; do
    grep -q -e "--arm fp" "$f" || exit 1
    if grep -e "--arm fp" "$f" | grep -q -E -e "--(frac|res-frac|grad-bits|legacy)"; then exit 1; fi
  done' sh "$D/results/probe/commands.txt" "$D/results/a/commands.txt" "$D/results/b/commands.txt"
invoke tries FROM=results/models-tries/dz4096 MODELS=smol17 CHECK=none OUT=results/tries
expect_status tries 2 "FROM a record with a float arm only, without CORE"
expect "core: that refusal writes no OUT" not_in_sb results/tries
expect "core: that refusal says to give CORE" has "$L/tries.out" "give CORE"
invoke tries-core FROM=results/models-tries/dz4096 MODELS=smol17 CHECK=none CORE=--legacy OUT=results/tries
expect_status tries-core 0 "the same with CORE=--legacy"
invoke v2 FROM=results/models-v2 MODELS=smol135 CHECK=none OUT=results/v2
expect_status v2 0 "FROM recipe v2"
expect "from: recipe v2's data, betas and tau_edit are carried, with --legacy" has "$D/results/v2/commands.txt" \
  "--data data/capital_edit_v2.json --betas 0,0 --tau-edit 0.9 .*--legacy "
expect "from: every record file starts its block with the invocation" \
  sh -c 'for f; do head -1 "$f" | grep -q "^# invocation " || exit 1; done' sh "$D/results/v2/commands.txt" \
  "$D/results/v2/status.txt" "$D/results/v2/source_sha256.txt" "$D/results/v2/from_hashes.txt"
expect "from: from_hashes.txt names smol135" has "$D/results/v2/from_hashes.txt" "^smol135 fp sha256_master: "

# refuse: exit 2, no file of the sandbox changed
ln -s b-solo "$D/results/b-link"
mkdir -p "$D/results/f64x-only/smol135-fp64x-lean"     # an OUT holding a float64x process's output only
before=$(snapshot)
n=0
for spec in "ARGS=--legacy" "ARGS=--frac 20" "ARGS=--save-trained x" "OUT=" "OUT=results/models" \
            "OUT=results/models/sub" "OUT=./results/models-v2/" "OUT=results" "OUT=results/../x" "CHECK=2" \
            "CORE=--legacy --frac 20" "CORE=--frac x" "MODELS=nosuch" "FROM=results/b-solo|OUT=./results/b-solo/" \
            "FROM=results/b-solo|OUT=results/b-link" "FROM=results/nosuch" "OUT=results/a" "OUT=results/b-link"; do
  n=$((n + 1))
  # The spec's VAR=value words are separated by | (a value may hold spaces).
  old_ifs=$IFS; IFS='|'
  # shellcheck disable=SC2086
  set -- $spec
  IFS=$old_ifs
  # shellcheck disable=SC2086
  invoke "refuse$n" $one OUT=results/refused "$@"
  expect_status "refuse$n" 2 "$spec"
done
# F64's refusals, each with its reason
for spec in "F64=half@F64 half: lean, full" "F64=lean lean@F64 lean lean: each word once" \
            "ARGS=--fp-dtype float64@ARGS holds --fp-dtype" "ARGS=--fp-lean@ARGS holds --fp-lean" \
            "ARGS=--expect-master=x@ARGS holds --expect-master=x" \
            "F64=lean|ARGS=--name x@ARGS holds --name, which F64" \
            "F64=lean|OUT=results/f64x-only@already holds smol135-fp64x-lean of model smol135"; do
  n=$((n + 1))
  why=${spec#*@}
  old_ifs=$IFS; IFS='|'
  # shellcheck disable=SC2086
  set -- ${spec%%@*}
  IFS=$old_ifs
  # shellcheck disable=SC2086
  invoke "refuse$n" $one OUT=results/refused "$@"
  expect_status "refuse$n" 2 "${spec%%@*}"
  expect "refuse: it says why ($why)" has "$L/refuse$n.out" "$why"
done
expect "refuse: none of the refused invocations changed a file of the sandbox" test "$(snapshot)" = "$before"

echo "working tree: $n_pass of $((n_pass + n_fail)) checks passed"
[ "$n_fail" = 0 ]
