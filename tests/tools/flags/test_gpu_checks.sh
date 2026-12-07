#!/bin/sh
# Sandbox checks of tests/tools/flags/gpu_checks.sh (the five GPU checks of tests/tools/flags/README.md through
# tools/remote.sh). Each run copies the script into a marked folder of TMPDIR, a stand-in repo with a committed-like
# results/old/x, the sources the script hashes (tools/lib.sh, tools/locked.sh, finetune.py, intft/*.py, the sweep
# file) copied from this checkout, and puts tests/tools/round/standin.sh there as tools/remote.sh and
# tools/sync.sh: nothing runs on a host and nothing outside the sandbox is written.
#
#   [SH=dash] [SCRIPT=FILE] [KEEP_SANDBOX=1] sh tests/tools/flags/test_gpu_checks.sh
#
# Cases:
#   - the push of the committed record (e) reads, then the five command lines of (a) to (e), in that order, each
#     one argument of tools/remote.sh with PULL set to OUT below results/; every documented status (0, and 3 for
#     the sweep): exit 0; the records in OUT next to what the pull brought: commands.txt (a "# gpu_checks.sh DATE"
#     line, then one line per call, which given to sh makes the same call), exit_codes.txt ("push-results 0" and
#     one line per check with its status) and source_sha256.txt (one block that sha256sum -c accepts, naming the
#     script, tools/lib.sh, finetune.py, intft/core.py and the sweep file); from a folder below the repo root too;
#   - checks whose status differs from the documented one ((b) 1, (d) 0): each named, the rest still run, exit 1;
#     exit_codes.txt holds the statuses as they ended (0 1 0 0 0), commands.txt every call;
#   - the push fails: nothing runs, exit 1; the push is refused: nothing runs, exit 2; neither makes OUT, so
#     nothing is recorded and the same OUT can be given again;
#   - refused (exit 2, nothing called or written): no OUT, two arguments, an existing OUT, results itself, an OUT
#     outside results/, absolute, with '.', '..', '//', a trailing '/' or a character outside [A-Za-z0-9._/-].
# Variables: SH the shell that runs the script (default sh); SCRIPT the script copied in (default the working
# tree's tests/tools/flags/gpu_checks.sh; a changed copy shows which cases catch a fault); KEEP_SANDBOX=1 keeps the
# sandbox and prints where.
# Output: "ok CASE" or "FAIL CASE: why" per case; the last line "test_gpu_checks: all N passed" or
# "test_gpu_checks: F of N failed". Exit status: 0 all passed; 1 a case failed; 2 the sandbox could not be made, or
# the test stopped before its end.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
SH=${SH:-sh}
SCRIPT=${SCRIPT:-$REPO/tests/tools/flags/gpu_checks.sh}
MARK=.gpu-checks-sandbox

pass=0 nfail=0 CASE= WHY=
begin() { CASE=$1; WHY=; }
# need WHY COMMAND...: the case fails with WHY when COMMAND fails (only the first failure is kept).
need() {
  _w=$1; shift
  [ -z "$WHY" ] || return 0
  "$@" >/dev/null 2>&1 || WHY=$_w
}
end() {
  if [ -z "$WHY" ]; then pass=$((pass + 1)); echo "ok $CASE"
  else nfail=$((nfail + 1)); echo "FAIL $CASE: $WHY"; fi
}
has() { grep -qF -- "$2" "$1"; }
same() { cmp -s "$1" "$2"; }
eq() { [ "$1" = "$2" ]; }
calls() { wc -l < "$SB/calls.log" | tr -d ' '; }
snap() { (cd "$SB/repo" && find . -print | sort) > "$1"; }
last() { awk 'NF { l = $0 } END { print l }' "$SB/out"; }

SB=
free_sandbox() {
  [ -n "$SB" ] && [ -d "$SB" ] || return 0
  if [ ! -f "$SB/$MARK" ]; then echo "test_gpu_checks: $SB has no $MARK, not deleted" >&2; return 0; fi
  if [ "${KEEP_SANDBOX:-0}" = 1 ]; then echo "sandbox kept: $SB"; return 0; fi
  find "$SB" \( -type f -o -type l \) -exec rm -f {} +
  find "$SB" -depth -type d -exec rmdir {} +
}
# bash 3.2 as sh ends with status 0 when set -u stops it inside an EXIT trap's shell: only a run that reached
# the end exits 0 or 1.
finished=0
trap 'free_sandbox; [ "$finished" = 1 ] || { echo "test_gpu_checks: stopped before the end" >&2; exit 2; }' EXIT
setup_fail() { echo "test_gpu_checks: cannot make the sandbox: $*" >&2; exit 2; }

[ -f "$SCRIPT" ] || setup_fail "no script $SCRIPT"
SB=$(mktemp -d "${TMPDIR:-/tmp}/gpu_checks.XXXXXX") || setup_fail "mktemp -d failed"
: > "$SB/$MARK"
mkdir -p "$SB/repo/tools" "$SB/repo/tests/tools/flags" "$SB/repo/results/old" "$SB/repo/intft" "$SB/home"
cp "$SCRIPT" "$SB/repo/tests/tools/flags/gpu_checks.sh"
for f in tools/lib.sh tools/locked.sh finetune.py intft/__init__.py intft/core.py intft/grid.py intft/flags.py \
    intft/floatref.py tests/tools/flags/rev8_smoke_sweep.txt; do
  cp "$REPO/$f" "$SB/repo/$f" || setup_fail "cannot copy $f"
done
for t in remote.sh sync.sh; do
  cp "$REPO/tests/tools/round/standin.sh" "$SB/repo/tools/$t"
  chmod +x "$SB/repo/tools/$t"
done
echo x > "$SB/repo/results/old/x"
: > "$SB/calls.log"
: > "$SB/fail.txt"

# rr [-C DIR] ARG...: runs the script from the repo root (or DIR) with only the stand-ins' variables; output in
# $SB/out, stdout and stderr together, exit status in $status.
rr() {
  _dir=$SB/repo
  if [ "${1:-}" = -C ]; then _dir=$2; shift 2; fi
  status=0
  (cd "$_dir" && env -i PATH="$PATH" HOME="$SB/home" STANDIN_LOG="$SB/calls.log" STANDIN_FAIL="$SB/fail.txt" \
    "$SH" "$SB/repo/tests/tools/flags/gpu_checks.sh" "$@") > "$SB/out" 2>&1 || status=$?
}

# expected OUT SUB: the calls of a whole run into OUT (PULL=SUB), as the stand-ins log them.
expected() {
  _c="--data data/capital_edit.json --train mlp@17 --steps 12 --lr-codes 1 --extra-bits 0"
  _c="$_c --deadzone-q8 4096 --gemm int8 --eval-every 12'"
  _r="remote.sh PULL=$2 [sh -c '. ./config.local.sh && LOG=$1"
  _m="tools/locked.sh finetune.py --model \$MODEL_TINYLLAMA --out $1"
  cat <<EOF
sync.sh [push-results] [results/precision-ladder/first/fp64x/results.json]
$_r/a-legacy.log $_m/a-legacy --name legacy --arm int --legacy $_c]
$_r/b-default.log $_m/b-default --name default --arm int $_c]
$_r/c-fp64x.log $_m/c-fp64x --name fp64x --arm fp --fp-dtype float64x $_c]
$_r/d-sweep.log $_m/d-sweep --sweep tests/tools/flags/rev8_smoke_sweep.txt --arm int $_c]
$_r/e-fp64x-lean.log $_m/e-fp64x-lean --name fp64x-lean --arm fp --fp-dtype float64x --fp-lean \
--expect-master results/precision-ladder/first/fp64x/results.json $_c]
EOF
}

# records OUT ST_A ST_B ST_C ST_D ST_E: WHY is set when OUT's records are not those of one whole run whose checks
# ended with these statuses: exit_codes.txt exactly, commands.txt a header line and six command lines that given
# to sh make the six calls of $SB/calls.log again (logged to $SB/replay.log), source_sha256.txt one block that
# sha256sum -c accepts in the repo and that names the sources.
records() {
  _n=$1 _o=$SB/repo/$1; shift
  [ -z "$WHY" ] || return 0
  if [ ! -f "$_o/commands.txt" ] || [ ! -f "$_o/exit_codes.txt" ] || [ ! -f "$_o/source_sha256.txt" ]; then
    WHY="$_n: no commands.txt, exit_codes.txt or source_sha256.txt"; return 0
  fi
  printf '%s\n' "push-results 0" "a-legacy $1" "b-default $2" "c-fp64x $3" "d-sweep $4" "e-fp64x-lean $5" \
    > "$SB/codes"
  need "exit_codes.txt is not the six statuses ($(tr '\n' ',' < "$_o/exit_codes.txt"))" same "$_o/exit_codes.txt" \
    "$SB/codes"
  need "the first line of commands.txt is not '# gpu_checks.sh DATE'" eq \
    "$(sed -n '1s/^\(# gpu_checks.sh \)[0-9TZ:-]*$/\1/p' "$_o/commands.txt")" "# gpu_checks.sh "
  need "commands.txt has not seven lines" eq "$(wc -l < "$_o/commands.txt" | tr -d ' ')" 7
  need "commands.txt does not name the calls push-results, a-legacy ... e-fp64x-lean in order" eq \
    "$(sed -n '2,$s/:.*//p' "$_o/commands.txt" | tr '\n' ' ')" \
    "push-results a-legacy b-default c-fp64x d-sweep e-fp64x-lean "
  : > "$SB/replay.log"
  sed -n '2,$s/^[^:]*: //p' "$_o/commands.txt" > "$SB/replay.cmds"
  while IFS= read -r _l; do
    (cd "$SB/repo" && env -i PATH="$PATH" STANDIN_LOG="$SB/replay.log" sh -c "$_l") > /dev/null 2>&1 || :
  done < "$SB/replay.cmds"
  need "the command lines of commands.txt, given to sh, do not make the calls that ran (first difference: \
$(diff "$SB/calls.log" "$SB/replay.log" | sed -n 2p | cut -c1-120))" same "$SB/replay.log" "$SB/calls.log"
  need "source_sha256.txt does not start with '# gpu_checks.sh'" eq "$(sed -n 1p "$_o/source_sha256.txt")" \
    "# gpu_checks.sh"
  need "source_sha256.txt holds more than one block" eq "$(grep -c '^#' "$_o/source_sha256.txt")" 1
  sed 1d "$_o/source_sha256.txt" > "$SB/sums"
  need "sha256sum -c does not accept source_sha256.txt in the repo" sh -c "cd '$SB/repo' && sha256sum -c '$SB/sums'"
  for _f in tests/tools/flags/gpu_checks.sh tools/lib.sh finetune.py intft/core.py \
      tests/tools/flags/rev8_smoke_sweep.txt; do
    need "source_sha256.txt does not name $_f" grep -q "  $_f\$" "$SB/sums"
  done
}

begin "the push, then (a) to (e) through tools/remote.sh in order, as documented: exit 0"
echo "/d-sweep --sweep 3" > "$SB/fail.txt"
: > "$SB/calls.log"
rr results/new
expected results/new new > "$SB/expected"
need "exit status $status, expected 0 ($(last))" eq "$status" 0
need "the calls differ from the documented ones (first difference: $(diff "$SB/expected" "$SB/calls.log" \
  | sed -n 2p | cut -c1-160))" same "$SB/calls.log" "$SB/expected"
need "the last line does not say all 5 ended as documented and name the verifier" eq "$(last)" \
  "gpu_checks: all 5 checks ended as documented; next: python3 tests/tools/flags/check_gpu_checks.py results/new"
need "(d) is not reported with its status 3" has "$SB/out" "gpu_checks: (d) d-sweep: exit status 3, as documented"
need "the pull did not go to results/new" test -f "$SB/repo/results/new/pulled.txt"
records results/new 0 0 0 3 0
end

begin "a nested OUT from a folder below the repo root: PULL is OUT below results/"
: > "$SB/calls.log"
mkdir -p "$SB/repo/results/cont"
rr -C "$SB/repo/tests" results/cont/run1
expected results/cont/run1 cont/run1 > "$SB/expected"
need "exit status $status, expected 0 ($(last))" eq "$status" 0
need "the calls differ from the documented ones (first difference: $(diff "$SB/expected" "$SB/calls.log" \
  | sed -n 2p | cut -c1-160))" same "$SB/calls.log" "$SB/expected"
need "the pull did not land in the repo's results/cont/run1" test -f "$SB/repo/results/cont/run1/pulled.txt"
end

begin "checks with another status are named, the rest still run: exit 1"
printf '%s\n' "--out results/new2/b-default 1" > "$SB/fail.txt"
: > "$SB/calls.log"
rr results/new2
need "exit status $status, expected 1" eq "$status" 1
need "not all six calls were made" eq "$(calls)" 6
need "(b) is not named with exit 1 and its documented 0" has "$SB/out" \
  "gpu_checks: (b) b-default: exit status 1, documented 0"
need "(d) is not named with exit 0 and its documented 3" has "$SB/out" \
  "gpu_checks: (d) d-sweep: exit status 0, documented 3"
need "(a) is not reported as documented" has "$SB/out" "gpu_checks: (a) a-legacy: exit status 0, as documented"
need "the last line does not name both" eq "$(last)" \
  "gpu_checks: 2 of 5 checks ended otherwise: (b) 1 (documented 0), (d) 0 (documented 3)"
records results/new2 0 1 0 0 0
end

begin "the push fails: nothing runs, exit 1"
echo "push-results 1" > "$SB/fail.txt"
: > "$SB/calls.log"
rr results/new3
need "exit status $status, expected 1" eq "$status" 1
need "a check ran after the failed push" eq "$(calls)" 1
need "results/new3 was made (a record of a run that did not happen)" test ! -e "$SB/repo/results/new3"
need "the failure is not named" has "$SB/out" "the push of results/precision-ladder/first/fp64x/results.json failed"
end

begin "the push is refused: nothing runs, exit 2"
echo "push-results 2" > "$SB/fail.txt"
: > "$SB/calls.log"
rr results/new3
need "exit status $status, expected 2" eq "$status" 2
need "a check ran after the refused push" eq "$(calls)" 1
need "results/new3 was made" test ! -e "$SB/repo/results/new3"
end

# refused WHAT ARG...: exit 2, nothing called, nothing written.
refused() {
  _what=$1; shift
  begin "refused: $_what"
  : > "$SB/fail.txt"
  : > "$SB/calls.log"
  snap "$SB/before"
  rr "$@"
  snap "$SB/after"
  need "exit status $status, expected 2 ($(last))" eq "$status" 2
  need "a tool was called" eq "$(calls)" 0
  need "something was written" same "$SB/before" "$SB/after"
  need "no gpu_checks: line says why" has "$SB/out" "gpu_checks: "
  end
}
refused "no OUT"
refused "two arguments" results/a results/b
refused "an existing OUT" results/old
refused "an existing OUT given with a trailing slash" results/old/
refused "results itself" results
refused "results/" results/
refused "an OUT outside results/" runs/x
refused "an absolute OUT" "$SB/repo/results/abs"
refused "'..' in OUT" results/../x
refused "'.' in OUT" results/./x
refused "'//' in OUT" results//x
refused "a blank in OUT" "results/a b"
refused "a ';' in OUT" "results/a;b"

total=$((pass + nfail))
finished=1
if [ "$nfail" = 0 ]; then echo "test_gpu_checks: all $total passed"; exit 0; fi
echo "test_gpu_checks: $nfail of $total failed"
exit 1
