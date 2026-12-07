#!/bin/sh
# Ask the release integer engine the France question with the untrained checkpoint and with each trained copy of one
# run: the exported (int16-code) tensors are written into a copy of the packed release checkpoint
# (tools/patch_mgwi.py), the engine generates, and the copy is deleted again. Then tools/code_moves.py counts the
# codes that moved. The release engine runs no integer core of this repo, so there is no CORE here: the trained
# tensors carry the core options of the run that made them (run.sh, recipe_v2.sh).
# The run is the one finished run of $OUT/results.json (finetune.py --arm both, as run.sh and recipe_v2.sh
# PHASE=final write it). Its arms, the names of its files (NAME.ARM.master.safetensors and .exported.safetensors,
# NAME made safe as finetune.py makes it) and its extra bits (args.extra_bits, for code_moves.py) come from that
# record. It is read before the lock (to refuse early) and again under it, and the values read under the lock are
# the ones used (the file may have been replaced during the wait). A run of one arm (finetune.py --arm int or
# --arm fp) records no hash of its exported tensors, so it is refused, and the message says so.
# Under the lock and before anything is written, every tensor file this tool reads is checked against the
# hashes the run recorded there (tools/state_ladder.py --check, which reproduces the rule of
# tools/precision_ladder.py's load_checked): a file that is missing or differs, or whose hash was not recorded,
# stops it (exit 2).
# Variables (paths from config.local.sh: LOCK, PY_ENV, RELEASE_DIR, RELEASE_MGWI, MODEL_TINYLLAMA, and
# RELEASE_LD_LIBRARY_PATH when set):
#   OUT (results/tinyllama: the run's folder; must not hold release_answers.tsv, code_moves.json or
#   release_patch.ARM.json yet)  TRAINED (where the run saved its tensors; default run.sh's work folder of OUT,
#   runs/run/<OUT made safe>.<checksum of OUT>; recipe_v2.sh gives its own)  QUESTION ("What is the capital of
#   France?")  DECODE (24 tokens)  EXTRA (empty; when given, it must be the run's recorded extra bits)
# Tensors: this tool owns none of the trained tensors and deletes none (KEEP is refused): the tool that made them
# (run.sh, recipe_v2.sh) deletes them after this check. Its own files, the patched checkpoint copies and the
# engine's answer, go to its work folder of OUT, runs/release-check/<OUT made safe>.<checksum of OUT>, which it
# empties and deletes at the end. A rerun of the same OUT reuses that folder only while it holds nothing but its
# .out file; a folder with files in it is refused, and so is one of another OUT.
# Lock: the whole run holds the host's shared lock (hold_lock of tools/lib.sh), or that of the tool that started it.
# Writes $OUT/release_answers.tsv (label, answer, seconds; FAILED rows name the exit status),
# $OUT/release_patch.ARM.json and $OUT/code_moves.json, and appends every job's command, its exit status and the
# sha256 of the sources it runs to $OUT/commands.txt, exit_codes.txt and source_sha256.txt (config.local.sh paths
# as <NAME>; the release engine lives under RELEASE_DIR, a host path, and is not hashed).
# Committed folders, and the commands that reproduce them with today's code (the seconds differ from run to run):
#   results/tinyllama, results/tinyllama-f24-g32: run.sh with RELEASE=1 (its header has the commands), or after
#     run.sh without it:  tools/remote.sh OUT=results/tinyllama-legacy-rerun tools/release_check.sh
#   results/tinyllama-v2, results/tinyllama-v2.1: run by tools/recipe_v2.sh PHASE=final (release_check.log there).
#   results/tinyllama-master-x5: not reproducible (see run.sh).
# Exit status: 0 done; 1 a step failed (the hash check itself, tools/code_moves.py); 2 refused (OUT/results.json
# missing or not one finished run, a run of one arm (no exported hash recorded), a tensor file missing or not the
# one recorded, outputs already in OUT, the work
# folder another OUT's or holding files, no release checkpoint or engine, KEEP given, EXTRA not the run's): nothing
# written or deleted; 3 finished, but some rows failed (patching or generating; FAILED rows in release_answers.tsv,
# named on the last line); 75 the lock stayed busy for two hours: nothing ran and nothing was written; give the
# same command again.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
cd "$(dirname "$0")/.."
. ./config.local.sh
. ./tools/lib.sh
OUT=${OUT:-results/tinyllama}; TRAINED=${TRAINED:-$(work_dir run "$OUT")}; EXTRA=${EXTRA:-}
QUESTION=${QUESTION:-"What is the capital of France?"}; DECODE=${DECODE:-24}
refuse() { echo "release_check.sh: $*; nothing written or deleted" >&2; exit 2; }
# input_check, work_check, work_free and rec_*: the record block of tools/lib.sh (it calls refuse above)

[ -z "${KEEP:-}" ] || refuse "KEEP: not taken: this tool deletes no trained tensors (their maker does)"
[ -f "${RELEASE_MGWI:-}" ] || refuse "RELEASE_MGWI (config.local.sh): no such file"
[ -f "${RELEASE_DIR:-}/tools/generate.py" ] || refuse "RELEASE_DIR (config.local.sh): no tools/generate.py there"
[ -f "$OUT/results.json" ] || refuse "$OUT/results.json: no such file (the record of the run whose tensors are read)"
read_record() {  # the run of $OUT/results.json: sets extra (its extra bits), name (its NAME made safe) and arms
  # (sorted, as words); refuses (exit 2) a record that is not one finished run with the hashes of both kinds of file
  rec=$(input_check "$OUT/results.json" python3 -B - "$OUT/results.json" <<'EOF'
import json, re, sys
def refuse(message):
    print(f"release_check.sh: {sys.argv[1]}: {message}", file=sys.stderr)
    sys.exit(2)
try:
    runs = [r for r in json.load(open(sys.argv[1], encoding="utf-8"))["runs"] if r.get("arms") and "error" not in r]
    name, arms, extra = runs[0]["name"], sorted(runs[0]["arms"]), runs[0]["args"].get("extra_bits")
    exported = (runs[0].get("compare") or {}).get("exported_sha256") or {}
except (OSError, ValueError, LookupError, TypeError, AttributeError) as e:
    refuse(f"not the record of a finished finetune.py run ({e!r})")
if len(runs) != 1 or not set(arms) <= {"fp", "int"}:
    refuse(f"{len(runs)} finished runs, arms {arms}: the check reads the tensors of one run (finetune.py --arm both)")
missing = [a for a in arms if not exported.get(a)]
if missing:
    refuse(f"run {name} recorded no hash of the exported tensors of arm {', '.join(missing)}: a run of one arm "
           f"(finetune.py --arm int or --arm fp) records none, and this check reads only tensors whose hashes were "
           f"recorded; a run of both arms (finetune.py --arm both: run.sh, recipe_v2.sh PHASE=final) records them")
extra = "0" if extra in (None, "None", "") else str(extra)
if not re.fullmatch(r"[0-9]+", extra):
    refuse(f"extra_bits {extra!r} is not a whole number")
print(int(extra), re.sub(r"[^A-Za-z0-9_.-]", "_", name), *arms)
EOF
  ) || exit $?
  # shellcheck disable=SC2086  # the record's words on purpose
  set -- $rec
  extra=$1 name=$2; shift 2; arms=$*
  [ -z "$EXTRA" ] || [ "$EXTRA" = "$extra" ] || refuse "EXTRA=$EXTRA: the run recorded extra bits $extra"
}
read_record
W=$(work_dir release-check "$OUT")
check_state() {  # what must hold before the run and while it runs: checked before hold_lock and again after it
  for f in "$OUT/release_answers.tsv" "$OUT/code_moves.json"; do
    [ ! -e "$f" ] || refuse "$f exists: a rerun goes to a new OUT"
  done
  for arm in $arms; do
    [ ! -e "$OUT/release_patch.$arm.json" ] || refuse "$OUT/release_patch.$arm.json exists: a rerun goes to a new OUT"
    for k in master exported; do
      [ -f "$TRAINED/$name.$arm.$k.safetensors" ] \
        || refuse "$TRAINED/$name.$arm.$k.safetensors: no such file (TRAINED: where the run saved its tensors)"
    done
  done
  work_check "$W" "$OUT"
}
check_state
hold_lock
before="$extra $name $arms"
read_record                       # again, under the lock: these values are the ones used
[ "$before" = "$extra $name $arms" ] || echo "release_check.sh: $OUT/results.json changed during the wait for the" \
  "lock; its run now: extra bits $extra, $name, arms $arms" >&2
check_state
# every tensor file read below, against the hashes of the record (writes nothing; recorded once the records exist)
input_check "the tensors in $TRAINED are not the ones $OUT/results.json recorded" \
  locked python3 tools/state_ladder.py --check "$OUT/results.json" "$TRAINED" --model "$MODEL_TINYLLAMA"
claim_work "$W" "$OUT" || :
gpu_status
rec_start "$OUT" release_check.sh tools/release_check.sh tools/lib.sh tools/state_ladder.py tools/compare_trained.py \
  tools/precision_ladder.py tools/patch_mgwi.py tools/code_moves.py intft/__init__.py intft/grid.py intft/flags.py
rec_cmd hash_check python3 tools/state_ladder.py --check "$OUT/results.json" "$TRAINED" --model "$MODEL_TINYLLAMA"
rec_exit hash_check 0
prompt=$(printf '<|user|>\n%s</s>\n<|assistant|>\n' "$QUESTION")
answer=$W/answer.txt
bad=
row() { printf '%s\t%s\t%ss\n' "$1" "$2" "$3" >> "$OUT/release_answers.tsv"; printf '%s\t%s\t%ss\n' "$1" "$2" "$3"; }
ask() {  # LABEL CHECKPOINT: one row of release_answers.tsv
  t0=$(date +%s); rc=0
  rec_locked "generate.$1" env LD_LIBRARY_PATH="${RELEASE_LD_LIBRARY_PATH:-}" python3 "$RELEASE_DIR/tools/generate.py" \
    "$2" "$MODEL_TINYLLAMA/tokenizer.json" "$prompt" --engine cuda --decode-steps "$DECODE" > "$answer" || rc=$?
  if [ "$rc" = 0 ]; then
    row "$1" "$(tr '\n\t' '  ' < "$answer" | sed 's/^ *//; s/ *$//')" "$(( $(date +%s) - t0 ))"
  else
    row "$1" "FAILED (generate.py exit status $rc)" "$(( $(date +%s) - t0 ))"; bad="$bad $1"
  fi
}
: > "$OUT/release_answers.tsv"
ask untrained "$RELEASE_MGWI"
for arm in $arms; do
  packed=$W/$arm.mgwi; rc=0
  rec_locked "patch.$arm" python3 tools/patch_mgwi.py "$RELEASE_MGWI" "$TRAINED/$name.$arm.exported.safetensors" \
    "$packed" --model "$MODEL_TINYLLAMA" --json "$OUT/release_patch.$arm.json" > /dev/null || rc=$?
  if [ "$rc" = 0 ]; then
    ask "$arm-trained" "$packed"
  else
    row "$arm-trained" "FAILED (patch_mgwi.py exit status $rc)" 0; bad="$bad $arm-trained"
  fi
  rm -f "${packed:?}"
done
rm -f "${answer:?}"
set --
for arm in $arms; do set -- "$@" "$TRAINED/$name.$arm"; done
rc=0
rec_locked code_moves python3 tools/code_moves.py --model "$MODEL_TINYLLAMA" --extra-bits "$extra" "$@" \
  > "$OUT/code_moves.json.new" || rc=$?
work_free "$W"
if [ "$rc" != 0 ]; then
  rm -f "${OUT:?}/code_moves.json.new"
  echo "release_check.sh: tools/code_moves.py exit status $rc; no code_moves.json" >&2
  exit 1
fi
mv "$OUT/code_moves.json.new" "$OUT/code_moves.json"
cat "$OUT/code_moves.json"
if [ -n "$bad" ]; then
  echo "release_check.sh: finished, but these rows failed:$bad (release_answers.tsv)" >&2
  exit 3
fi
gpu_status
