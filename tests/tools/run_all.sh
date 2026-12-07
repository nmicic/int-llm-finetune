#!/bin/sh
# Run every check of the tools: each check script under tests/tools/*/ (README.md there lists them),
# tests/review/check5.py and the review checks tests/review/check_*.py on the committed results; with PYTHON_NUMPY
# also the numpy checks of the integer core under tests/standin/. One verdict line per check; the checks
# themselves write only into new folders of TMPDIR, read results/ and leave no bytecode. Run it from anywhere:
#
#   [PYTHON_NUMPY=/opt/homebrew/bin/python3.14] [PYTHON=python3] [LOGS=DIR] [SLOW=1] \
#     sh tests/tools/run_all.sh [FOLDER...]
#
# Arguments: FOLDER  run only the checks of these folders (diagnostics, docs, flags, hosts, ladder, lib, models,
#                    round, runners, review, standin); default all.
# Variables:
#   PYTHON        the python3 of the standard-library checks (default python3).
#   PYTHON_NUMPY  a python3 with numpy. Given: it runs the tests/standin checks of CHECKS (check_units.py,
#                 check_loss.py, check_ideal.py twice: the quick ladder and, as NAME:vocab, --vocab; check_gate.py,
#                 check_same.py, check_wide_range.py, check_tiny_hashes.py, check_rows_edge.py, check_invariants.py,
#                 check_float_ref.py and check_budget.py, each in its quick default form; about 6 minutes in
#                 all), part B of tests/tools/ladder/check_release_rule.py, and the sandboxes of check_ladder.sh
#                 and test_run_models.sh (as LADDER_PYTHON and SB_PYTHON). Not given: the standin checks are
#                 skipped (a "skip" line) and the two sandboxes look for a python3 with numpy themselves.
#   SLOW          1: also run the checks of SLOW_CHECKS (tests/standin/check_mutants.py: fifteen
#                 mutations, about 9 minutes, 519 s on 2026-12-07; it needs PYTHON_NUMPY). Empty or 0 (the
#                 default): they are not run and get no line.
#   LOGS          a new or empty folder for each check's whole output (NAME.log). Default: a new folder of TMPDIR,
#                 deleted when every check passed and named in the last line when one failed.
#   SH            the shell of the .sh checks (default sh).
# tests/tools/flags/check_gpu_checks.py runs on the committed results/rev8-smoke (--older-sweep) and then on
# results/rev8-gpu-checks, the folder with recorded commands and exit statuses.
# The review checks run with their arguments (see the case below): check_ladder_summaries.py --independent,
# check_code_compare.py, check_ref_summary.py on every results/core-v*-fp64, check_determinism_files.py
# --tool-compare, and check_md_tables.py --body --known tests/tools/docs/known_md_tables.txt: the problems of
# committed records that stay (tests/review/README.md, "Known problems"). It passes on exactly those and fails on
# any other, and on a listed one it no longer finds. check_memory.py (results/cost-first/memory.*.json) and
# check_unbound.py (intft/ and tools/) run on their defaults.
# Not run, on purpose: tests/review/check1.py to check4.py. They copy the core's formulas by hand, never load
# intft/core.py and have no pass rule (check3.py prints its errors and a failure count and exits 0 whatever they
# are; its two asserts check an argument and one int64 bound), so they cannot fail when the core changes. What
# check3.py emulates (rms_fwd, rms_bwd, round_to, fit, gadd, gcat) is checked on the core itself: the norm
# backward's row sum (_dot_shift, run from the core's text) in check5.py, the wide norm backward in
# tests/standin/check_units.py, and whole forward and backward passes in tests/standin/check_ideal.py,
# check_float_ref.py and check_same.py. Their names are not check_*.py, so the guard below leaves them alone.
# Output: "ok NAME (Ns): LAST LINE", "FAIL NAME (exit S, Ns): LAST LINE" or "skip NAME: why" per check; the last
# line "run_all: all N passed[, K skipped]" or "run_all: F of N failed[, K skipped]; outputs in LOGS".
# Exit status: 0 every check that ran passed; 1 a check failed, or a check file under tests/tools/*/, or a
# tests/review/check_*.py or tests/standin/check_*.py, is in none of the lists below (a new check must be added
# to CHECKS, or to SLOW_CHECKS when it takes minutes, a new helper to HELPERS); 2 refused input (an unknown
# FOLDER, a PYTHON_NUMPY that cannot import numpy, a LOGS folder that is not empty, a SLOW other than empty, 0
# or 1, SLOW=1 without PYTHON_NUMPY).
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
PYTHON=${PYTHON:-python3}
PYTHON_NUMPY=${PYTHON_NUMPY:-}
SLOW=${SLOW:-}
SH=${SH:-sh}
export PYTHONDONTWRITEBYTECODE=1

# Every check, as FOLDER/FILE (tests/tools/FOLDER/FILE; review and standin are tests/FOLDER/FILE). FILE:MODE is a
# second run of FILE with the arguments the case below gives MODE.
CHECKS="diagnostics/check_float_refs.py diagnostics/check_loss_precision.py diagnostics/check_text_record.py
diagnostics/check_determinism_settings.py diagnostics/check_tool_refusals.py diagnostics/check_summaries.py
diagnostics/check_run_record.py lib/check_lib.sh runners/check_results_named.py
docs/check_readme_tables.py docs/check_privacy.py docs/check_review.py docs/check_hash_abbrev.py
docs/check_mutant_docs.py
flags/check_flags.py flags/check_floatref.py flags/test_gpu_checks.sh flags/test_check_gpu_checks.py
flags/check_gpu_checks.py hosts/check_hosts.py ladder/check_release_rule.py ladder/check_sweeps.py
ladder/check_render.py ladder/check_ladder.sh models/test_run_models.sh models/check_summarize.py
round/check_manifest.py round/check_catches.py round/check_round.sh round/check_round_compare.py
runners/check_runners.sh runners/check_summarize_core_options.py review/check5.py review/check_ladder_summaries.py
review/check_code_compare.py review/check_ref_summary.py review/check_determinism_files.py
review/check_md_tables.py review/check_memory.py review/check_unbound.py
standin/check_units.py standin/check_loss.py standin/check_ideal.py standin/check_ideal.py:vocab standin/check_gate.py
standin/check_same.py standin/check_wide_range.py standin/check_tiny_hashes.py standin/check_rows_edge.py
standin/check_invariants.py standin/check_float_ref.py standin/check_budget.py"
# Checks that take minutes and run only with SLOW=1 (a mutation harness that runs other checks twice).
SLOW_CHECKS="standin/check_mutants.py"
# The problems of committed records that check_md_tables.py --body reports and that stay (see above).
KNOWN_MD=tests/tools/docs/known_md_tables.txt
# Files under tests/tools/*/ that are named like a check but are not one (stand-ins and helpers they load).
HELPERS="models/check_core_standin.py"

refuse() { echo "run_all: $*" >&2; exit 2; }
for f in "$@"; do
  case " diagnostics docs flags hosts ladder lib models round runners review standin " in
    *" $f "*) ;;
    *) refuse "no check folder '$f' (diagnostics docs flags hosts ladder lib models round runners review standin)" ;;
  esac
done
if [ -n "$PYTHON_NUMPY" ]; then
  "$PYTHON_NUMPY" -B -c 'import numpy' 2>/dev/null || refuse "PYTHON_NUMPY=$PYTHON_NUMPY cannot import numpy"
fi
case $SLOW in
  ''|0) RUN="$CHECKS" ;;
  1) [ -n "$PYTHON_NUMPY" ] || refuse "SLOW=1 needs PYTHON_NUMPY (the slow checks use numpy)"
     RUN="$CHECKS $SLOW_CHECKS" ;;
  *) refuse "SLOW=$SLOW is not empty, 0 or 1" ;;
esac
if [ -n "${LOGS:-}" ]; then
  mkdir -p "$LOGS"
  [ -z "$(ls -A "$LOGS")" ] || refuse "LOGS=$LOGS is not empty"
  own_logs=0
else
  LOGS=$(mktemp -d "${TMPDIR:-/tmp}/run_all.XXXXXX")
  own_logs=1
fi

pass=0 nfail=0 skipped=0
# run NAME COMMAND...: runs one check with its output in LOGS/NAME.log and prints its verdict line.
run() {
  _name=$1; shift
  _log=$LOGS/$(printf '%s' "$_name" | tr '/' '.').log
  _t0=$(date +%s)
  _st=0
  "$@" > "$_log" 2>&1 < /dev/null || _st=$?
  _secs=$(( $(date +%s) - _t0 ))
  _last=$(awk 'NF { l = $0 } END { print l }' "$_log" | cut -c1-160)
  if [ "$_st" = 0 ]; then
    pass=$((pass + 1)); echo "ok $_name (${_secs}s): $_last"
  else
    nfail=$((nfail + 1)); echo "FAIL $_name (exit $_st, ${_secs}s): $_last"
  fi
}
selected() {
  [ "$#" -gt 1 ] || return 0
  _want=$1; shift
  for _f in "$@"; do [ "$_f" = "$_want" ] && return 0; done
  return 1
}

# A check file nobody listed would silently not run: name it.
for f in tests/tools/*/check_* tests/tools/*/test_* tests/review/check_*.py tests/standin/check_*.py; do
  [ -f "$f" ] || continue
  case $f in
    tests/review/*|tests/standin/*) rel=${f#tests/} ;;
    *) rel=${f#tests/tools/} ;;
  esac
  case " $(echo $CHECKS $SLOW_CHECKS $HELPERS) " in
    *" $rel "*) ;;
    *) nfail=$((nfail + 1))
       echo "FAIL run_all: $f is neither in CHECKS nor in HELPERS nor in SLOW_CHECKS of tests/tools/run_all.sh" ;;
  esac
done

for c in $RUN; do
  folder=${c%%/*}
  selected "$folder" "$@" || continue
  # path: the file; name: the check's name in the output (FILE:MODE for a second run of FILE)
  case $folder in
    review|standin) path=tests/${c%%:*} name=tests/$c ;;
    *) path=tests/tools/${c%%:*} name=tests/tools/$c ;;
  esac
  case $c in
    standin/*)
      if [ -z "$PYTHON_NUMPY" ]; then
        skipped=$((skipped + 1)); echo "skip $name: needs numpy (set PYTHON_NUMPY)"; continue
      fi
      case $c in
        standin/check_ideal.py:vocab) run "$name" "$PYTHON_NUMPY" -B "$path" --vocab ;;
        *) run "$name" "$PYTHON_NUMPY" -B "$path" ;;
      esac ;;
    ladder/check_release_rule.py)
      run "$path" "${PYTHON_NUMPY:-$PYTHON}" -B "$path" ;;
    ladder/check_ladder.sh)
      if [ -n "$PYTHON_NUMPY" ]; then run "$path" env LADDER_PYTHON="$PYTHON_NUMPY" "$SH" "$path"
      else run "$path" "$SH" "$path"; fi ;;
    models/test_run_models.sh)
      if [ -n "$PYTHON_NUMPY" ]; then run "$path" env SB_PYTHON="$PYTHON_NUMPY" "$SH" "$path"
      else run "$path" "$SH" "$path"; fi ;;
    flags/check_gpu_checks.py)
      run "$path" sh -c '"$1" -B "$2" --older-sweep results/rev8-smoke && "$1" -B "$2" results/rev8-gpu-checks' \
        sh "$PYTHON" "$path" ;;
    review/check_ladder_summaries.py) run "$path" "$PYTHON" -B "$path" --independent ;;
    review/check_ref_summary.py) run "$path" "$PYTHON" -B "$path" results/core-v*-fp64 ;;
    review/check_determinism_files.py) run "$path" "$PYTHON" -B "$path" --tool-compare ;;
    review/check_md_tables.py) run "$path" "$PYTHON" -B "$path" --body --known "$KNOWN_MD" ;;
    *.py) run "$path" "$PYTHON" -B "$path" ;;
    *.sh) run "$path" "$SH" "$path" ;;
  esac
done

total=$((pass + nfail))
skip_text=
[ "$skipped" = 0 ] || skip_text=", $skipped skipped"
if [ "$nfail" = 0 ]; then
  if [ "$own_logs" = 1 ]; then
    find "$LOGS" -type f -name '*.log' -exec rm -f {} +
    rmdir "$LOGS"
  fi
  echo "run_all: all $total passed$skip_text"
  exit 0
fi
echo "run_all: $nfail of $total failed$skip_text; outputs in $LOGS"
exit 1
