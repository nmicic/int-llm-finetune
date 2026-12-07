#!/bin/sh
# Narrow integer training state against the wide reference (S0), on the first recipe (mlp@17, dz 4096, 12 steps,
# Lion betas): the integer arm once per state in SWEEP plus the float arm, one finetune.py --sweep process. Then
# tools/state_ladder.py compares the trained codes with S0 and with the float arm and the answers with S0's, and
# writes $OUT/summary.md and summary.json; it reads every trained file only after checking it against the hash its
# run recorded in $OUT/results.json.
# Variables (paths from config.local.sh: LOCK, PY_ENV, MODEL_TINYLLAMA):
#   MODEL ($MODEL_TINYLLAMA)  SWEEP (tools/sweeps/state_ladder.txt: every line names its run with --name; S0's
#   integer arm is the reference)  OUT (results/state-ladder; must not hold results.json yet)
#   TRAIN (mlp@17)  STEPS (12)  DZ (4096)  GEMM (int8)
#   CORE (integer core options of intft/flags.py, words, added to every line; empty: revision 8's defaults,
#   --frac 24 --res-frac 32 --grad-bits 32). The integer lines of tools/sweeps/state_ladder.txt carry --legacy
#   themselves, so with that SWEEP, CORE is empty or --legacy; options that contradict a line are refused.
# Trained tensors: this tool owns them. They go to its work folder of OUT, runs/state-ladder/<OUT made
# safe>.<checksum of OUT> (work_dir of tools/lib.sh), which no other OUT uses; WORK is not taken (refused). Once
# the comparison has run (exit 0 or 3), they are deleted, and the folder with them; when the sweep or the
# comparison fails, they are kept there for the user, who deletes them (the files, then .out, then the folder).
# A rerun of the same OUT reuses that folder only while it holds nothing but its .out file; a folder with files in
# it is refused, and so is one of another OUT.
# Lock: the whole run holds the host's shared lock (hold_lock of tools/lib.sh), from after the input checks.
# Records in OUT, appended: commands.txt (every job's command; config.local.sh paths as <NAME>), exit_codes.txt
# ("JOB STATUS") and source_sha256.txt (the sources this run runs, SWEEP among them; hashed again at the end if they
# changed). Logs: $OUT/ladder.log (the sweep) and $OUT/compare.log (tools/state_ladder.py).
# Committed folder, and the command that reproduces it with today's code (a rerun goes to a new OUT):
#   results/state-ladder: made before the core options existed, so --legacy (python3 intft/flags.py words
#   results/state-ladder/results.json prints --legacy). Its S4 to S6 are below the bar, so a rerun ends with 3:
#     tools/remote.sh CORE=--legacy OUT=results/state-ladder-rerun tools/state_ladder.sh
# Exit status: 0 done, every state passed; 1 a step failed (the sweep, or the comparison: the trained tensors are
# kept); 2 refused (CORE, SWEEP, OUT, WORK given, the work folder another OUT's or holding files; see above):
# nothing written or deleted; 3 finished, but some settings of the sweep failed (finetune.py's line "failed
# settings (N of M): NAMES" in ladder.log names them; the others are compared) or some states are below the bar or
# runs failed (tools/state_ladder.py's line "state_ladder.py: written, but ..." in compare.log; it is on stderr,
# unbuffered, so it comes before the summary, not last): the last line on stderr repeats those lines; 75 the lock
# stayed busy for two hours: nothing ran and nothing was written; give the same command again.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
cd "$(dirname "$0")/.."
. ./config.local.sh
. ./tools/lib.sh
MODEL=${MODEL:-$MODEL_TINYLLAMA}; SWEEP=${SWEEP:-tools/sweeps/state_ladder.txt}; OUT=${OUT:-results/state-ladder}
TRAIN=${TRAIN:-mlp@17}; STEPS=${STEPS:-12}; DZ=${DZ:-4096}; GEMM=${GEMM:-int8}; CORE=${CORE:-}
refuse() { echo "state_ladder.sh: $*; nothing written or deleted" >&2; exit 2; }
# input_check, work_check, work_free and rec_*: the record block of tools/lib.sh (it calls refuse above)

W=$(work_dir state-ladder "$OUT")
[ -z "${WORK:-}" ] || refuse "WORK: not taken: the tensors go to the work folder of OUT ($W)"
[ -f "$SWEEP" ] || refuse "SWEEP: no file $SWEEP"
# The names of the sweep's runs, one per line; refused (exit 2): CORE is not core options, a line has no plain
# --name, contradicts CORE or repeats a name, or there is no integer S0.
# shellcheck disable=SC2086  # CORE is words on purpose
names=$(input_check "SWEEP or CORE" python3 -B - "$SWEEP" $CORE <<'EOF'
import argparse, re, shlex, sys
sys.path[:0] = ["intft"]
import flags
sweep, core = sys.argv[1], sys.argv[2:]
p = argparse.ArgumentParser(prog="state_ladder.sh")
flags.add_core_flags(p)
p.add_argument("--name")
p.add_argument("--arm", default="both")
p.parse_known_args(core)
names = {}
for line in open(sweep, encoding="utf-8"):
    line = line.split("#")[0].strip()
    if line:
        a = p.parse_known_args(core + shlex.split(line))[0]       # finetune.py: a line overrides the command line
        if not a.name or not re.fullmatch(r"[A-Za-z0-9_.-]+", a.name) or a.name in names:
            p.error(f"{sweep}: every line needs its own --name of letters, digits, _ . - (line: {line})")
        names[a.name] = a.arm
if names.get("S0") not in ("int", "both"):
    p.error(f"{sweep}: no integer run named S0, the reference of the comparison")
print("\n".join(names))
EOF
) || exit $?
check_state() {  # what must hold before the run and while it runs: checked before hold_lock and again after it
  [ ! -e "$OUT/results.json" ] || refuse "$OUT/results.json exists: a rerun goes to a new OUT"
  work_check "$W" "$OUT"
}
check_state
hold_lock
check_state
claim_work "$W" "$OUT" || :
echo "state_ladder.sh: the trained tensors go to $W"
gpu_status
rec_start "$OUT" state_ladder.sh tools/state_ladder.sh tools/lib.sh finetune.py intft/__init__.py intft/core.py \
  intft/grid.py intft/flags.py intft/floatref.py tools/state_ladder.py tools/compare_trained.py \
  tools/precision_ladder.py "$SWEEP"
status=0
# shellcheck disable=SC2086  # CORE is words on purpose
rec_run sweep "$OUT/ladder.log" python3 finetune.py --model "$MODEL" --out "$OUT" --sweep "$SWEEP" \
  --train "$TRAIN" --steps "$STEPS" --lr-codes 1 --extra-bits 0 --deadzone-q8 "$DZ" --gemm "$GEMM" --eval-every 4 \
  --grad-check --save-trained "$W" $CORE > /dev/null || status=$?
echo "ladder: $(tail -n 1 "$OUT/ladder.log" | cut -c1-160)"
case $status in
  0|3) ;;
  *) echo "state_ladder.sh: finetune.py exit status $status (log: $OUT/ladder.log); tensors kept in $W" >&2
     exit 1 ;;
esac
compared=0
rec_run compare "$OUT/compare.log" python3 tools/state_ladder.py "$OUT/results.json" "$W" "$OUT" --model "$MODEL" \
  || compared=$?
case $compared in
  0|3) ;;
  *) echo "state_ladder.sh: tools/state_ladder.py exit status $compared (log: $OUT/compare.log); tensors kept in" \
       "$W" >&2
     exit 1 ;;
esac
for n in $names; do
  rm -f "${W:?}/${n:?}".int.master.safetensors "${W:?}/${n:?}".int.exported.safetensors \
    "${W:?}/${n:?}".fp.master.safetensors "${W:?}/${n:?}".fp.exported.safetensors
done
work_free "$W"
# the reasons of exit 3: each tool's own line, found by its start (not the last line of a log)
if [ "$status" = 3 ]; then
  why=$(grep '^failed settings (' "$OUT/ladder.log" | tail -n 1) || why=
  [ -n "$why" ] || why="finetune.py exit status 3, with no line 'failed settings' in $OUT/ladder.log"
  echo "state_ladder.sh: finished, but some settings failed: $why" >&2
fi
if [ "$compared" = 3 ]; then
  why=$(grep '^state_ladder\.py: written, but ' "$OUT/compare.log" | tail -n 1 | sed 's/^[^,]*, but //')
  [ -n "$why" ] || why="tools/state_ladder.py exit status 3, with no line 'written, but' in $OUT/compare.log"
  echo "state_ladder.sh: finished, but $why" >&2
fi
[ "$status$compared" = 00 ] || exit 3
