#!/bin/sh
# The GPU checks of tests/tools/flags/README.md ("GPU checks"): five short TinyLlama runs of finetune.py on the GPU
# host, one after the other, each through tools/remote.sh (so each pushes this checkout, runs under the host's
# shared lock, tools/locked.sh, and pulls its folder back into OUT). Run it on the workstation, from anywhere (it
# works from the repo root):
#
#   tests/tools/flags/gpu_checks.sh OUT          e.g.  tests/tools/flags/gpu_checks.sh results/rev8-checks
#
# Argument: OUT, a new folder under results/ (A-Z a-z 0-9 . _ / -, no '.' or '..' component, no '//' or trailing
# '/'); refused when it exists.
# Steps:
#   1. tools/sync.sh push-results results/precision-ladder/first/fp64x/results.json: the committed record that
#      check (e) reads with --expect-master, on the GPU host. When the push fails, nothing runs.
#   2. Each check, as  PULL=SUB tools/remote.sh "sh -c '. ./config.local.sh && LOG=OUT/NAME.log tools/locked.sh \
#      finetune.py --model \$MODEL_TINYLLAMA --out OUT/NAME ARGS RECIPE'"  (SUB is OUT without results/; RECIPE
#      the precision ladder's, results/precision-ladder/first-check/commands.txt, without --save-trained):
#        (a) a-legacy      --name legacy --arm int --legacy                                       status 0
#        (b) b-default     --name default --arm int                                               status 0
#        (c) c-fp64x       --name fp64x --arm fp --fp-dtype float64x                              status 0
#        (d) d-sweep       --sweep tests/tools/flags/rev8_smoke_sweep.txt --arm int               status 3
#        (e) e-fp64x-lean  --name fp64x-lean --arm fp --fp-dtype float64x --fp-lean \
#                          --expect-master results/precision-ladder/first/fp64x/results.json      status 0
#      A check that ends with another status than its documented one is named, and the next check runs.
# Then python3 tests/tools/flags/check_gpu_checks.py OUT checks the pulled records against the committed ones.
# Variables: none of its own (tools/remote.sh and tools/sync.sh read config.local.sh; this script prints none of
# it).
# Output: one line per step and per check ("gpu_checks: (X) NAME: exit status S, as documented" or "..., documented
# D"); the last line "gpu_checks: all 5 checks ended as documented; next: ..." or "gpu_checks: N of 5 checks ended
# otherwise: (X) S (documented D), ...".
# Exit status (docs/conventions.md):
#   0  every check ended with its documented status;
#   1  a check ended otherwise (each is named; the others ran), or the push of the record failed (nothing ran);
#   2  refused: no OUT or more than one argument, OUT not as above or existing, or tools/sync.sh refused the push:
#      nothing was run or written.
# bash 3.2 run as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap, so a crash would read
# as success: where dash exists, this script runs under it.
[ -z "${BASH_VERSION:-}" ] || ! command -v dash >/dev/null 2>&1 || exec dash "$0" "$@"
set -eu
cd "$(dirname "$0")/../../.."

refuse() { echo "gpu_checks: $*; nothing was run or written" >&2; exit 2; }
[ "$#" = 1 ] || refuse "usage: tests/tools/flags/gpu_checks.sh OUT (a new folder under results/)"
OUT=$1
case $OUT in
  results/?*) ;;
  *) refuse "OUT is a new folder under results/, not '$OUT'" ;;
esac
case $OUT in
  *[!A-Za-z0-9._/-]*) refuse "OUT may hold only A-Z a-z 0-9 . _ / -: '$OUT'" ;;
  *//*|*/|*/./*|*/../*|*/.|*/..) refuse "OUT may not hold '//', a trailing '/', '.' or '..': '$OUT'" ;;
esac
if [ -e "$OUT" ] || [ -L "$OUT" ]; then refuse "$OUT exists: choose a new OUT"; fi
SUB=${OUT#results/}
RECORD=results/precision-ladder/first/fp64x/results.json
RECIPE='--data data/capital_edit.json --train mlp@17 --steps 12 --lr-codes 1 --extra-bits 0'
RECIPE="$RECIPE --deadzone-q8 4096 --gemm int8 --eval-every 12"

echo "gpu_checks: pushing the committed $RECORD (check (e) reads it) to the GPU host"
st=0
tools/sync.sh push-results "$RECORD" < /dev/null || st=$?
if [ "$st" = 2 ]; then refuse "tools/sync.sh refused the push of $RECORD"; fi
if [ "$st" != 0 ]; then
  echo "gpu_checks: the push of $RECORD failed (status $st); nothing ran" >&2
  exit 1
fi

n=0 k=0 differ=
# check X NAME STATUS ARGS...: one check, through tools/remote.sh; STATUS is its documented exit status.
check() {
  _x=$1 _name=$2 _want=$3
  shift 3
  n=$((n + 1))
  echo "gpu_checks: ($_x) $_name: finetune.py $* (documented exit status $_want)"
  _st=0
  PULL=$SUB tools/remote.sh "sh -c '. ./config.local.sh && LOG=$OUT/$_name.log tools/locked.sh finetune.py \
--model \$MODEL_TINYLLAMA --out $OUT/$_name $* $RECIPE'" < /dev/null || _st=$?
  if [ "$_st" = "$_want" ]; then
    echo "gpu_checks: ($_x) $_name: exit status $_st, as documented"
  else
    echo "gpu_checks: ($_x) $_name: exit status $_st, documented $_want"
    k=$((k + 1)) differ="$differ${differ:+, }($_x) $_st (documented $_want)"
  fi
}
check a a-legacy 0 --name legacy --arm int --legacy
check b b-default 0 --name default --arm int
check c c-fp64x 0 --name fp64x --arm fp --fp-dtype float64x
check d d-sweep 3 --sweep tests/tools/flags/rev8_smoke_sweep.txt --arm int
check e e-fp64x-lean 0 --name fp64x-lean --arm fp --fp-dtype float64x --fp-lean --expect-master "$RECORD"

if [ -z "$differ" ]; then
  echo "gpu_checks: all $n checks ended as documented; next: python3 tests/tools/flags/check_gpu_checks.py $OUT"
  exit 0
fi
echo "gpu_checks: $k of $n checks ended otherwise: $differ"
exit 1
