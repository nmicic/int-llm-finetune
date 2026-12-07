#!/bin/sh
# Cost of one training step when a whole model is trained (timing only, no evaluation of quality):
# finetune.py with TRAIN (all@all) for STEPS (3) steps, float arm and integer arm (GEMM backend) as two
# separate processes, no evaluation during training. If an arm fails (e.g. out of GPU memory) the failure is
# recorded and the arm is retried with FALLBACK (mlp@all). Writes $OUT/full_model_step.json, one row per attempt
# with its exit status, and copies each attempt's log to $OUT/full_model_step.ARM.TRAIN.log.
# JSON_ONLY=1 builds that file from the attempts already in the work folder (e.g. after the file could not be
# written, or the run was killed) and runs nothing; it keeps the work folder.
# Variables (paths from config.local.sh: LOCK, PY_ENV, MODEL_TINYLLAMA):
#   MODEL ($MODEL_TINYLLAMA)  TRAIN (all@all)  FALLBACK (mlp@all)  STEPS (3)  GEMM (int8)  EXTRA (5)  DZ (0)  LR (1)
#   OUT (results/tinyllama; must not hold full_model_step.json yet: a rerun goes to a new folder)
#   CORE (integer core options of intft/flags.py, words, for the integer arm; empty: revision 8's defaults,
#   --frac 24 --res-frac 32 --grad-bits 32; --legacy: the first results' arithmetic)  JSON_ONLY (0)
# Work folder: the attempts (ARM.TRAIN/, ARM.TRAIN.log, ARM.TRAIN.status) go to the work folder of OUT,
# runs/full-model-step/<OUT made safe>.<checksum of OUT> (work_dir of tools/lib.sh), which no other OUT uses; WORK
# is not taken (refused). After a run that finished (exit 0 or 3) the files it made there are deleted, and the
# folder with them; otherwise they are kept for JSON_ONLY=1 or for the user, who deletes them (the files, then
# .out, then the folder). A rerun of the same OUT reuses that folder only while it holds nothing but its .out
# file; a folder with files in it is refused (JSON_ONLY=1 needs one: OUT's, with attempts), and so is one of
# another OUT.
# Lock: the whole run holds the host's shared lock (hold_lock of tools/lib.sh), from after the input checks.
# Records in OUT, appended: commands.txt (every attempt's command; config.local.sh paths as <NAME>), exit_codes.txt
# ("ATTEMPT STATUS") and source_sha256.txt (the sources this run runs; hashed again at the end if they changed).
# Logs: ARM.TRAIN.log per attempt in the work folder (run_logged), copied to OUT.
# Committed folder, and the command that reproduces it with today's code (a rerun goes to a new OUT):
#   results/tinyllama/full_model_step.json: made before the core options existed, so --legacy; EXTRA 5, STEPS 3,
#   all@all, both arms ran without the fallback. Its note: it used the earlier eight-prompt preserve set (batch
#   14 x 51), which is not in the repo, so a rerun times today's batch, not that one:
#     tools/remote.sh CORE=--legacy OUT=results/full-model-step-rerun tools/full_model_step.sh
# Exit status: 0 both arms ran with TRAIN (JSON_ONLY=1: the record was written); 1 a step failed (both arms failed
# with TRAIN and FALLBACK, or the record could not be written; the work folder kept); 2 refused (CORE, OUT, WORK
# given, JSON_ONLY, the work folder another OUT's or holding files, or for JSON_ONLY=1 without attempts): nothing
# written or deleted; 3 finished, but an arm needed FALLBACK or failed with both (named on the last line and in
# the record's rows); 75 the lock stayed busy for two hours: nothing ran and nothing was written; give the same
# command again.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
cd "$(dirname "$0")/.."
. ./config.local.sh
. ./tools/lib.sh
MODEL=${MODEL:-$MODEL_TINYLLAMA}; TRAIN=${TRAIN:-all@all}; FALLBACK=${FALLBACK:-mlp@all}; STEPS=${STEPS:-3}
GEMM=${GEMM:-int8}; EXTRA=${EXTRA:-5}; DZ=${DZ:-0}; LR=${LR:-1}; OUT=${OUT:-results/tinyllama}; CORE=${CORE:-}
JSON_ONLY=${JSON_ONLY:-0}
refuse() { echo "full_model_step.sh: $*; nothing written or deleted" >&2; exit 2; }
# input_check, work_check, work_free and rec_*: the record block of tools/lib.sh (it calls refuse above)

W=$(work_dir full-model-step "$OUT")
[ -z "${WORK:-}" ] || refuse "WORK: not taken: the work folder is work_dir's, one per OUT ($W)"
case $JSON_ONLY in 0|1) ;; *) refuse "JSON_ONLY: 0 or 1 (got $JSON_ONLY)" ;; esac
# shellcheck disable=SC2086  # CORE is words on purpose
input_check "CORE: not integer core options of intft/flags.py" python3 -B -c 'import argparse, sys
sys.path[:0] = ["intft"]; import flags
p = argparse.ArgumentParser(prog="CORE"); flags.add_core_flags(p); p.parse_args(sys.argv[1:])' $CORE
check_state() {  # what must hold before the run and while it runs: checked before hold_lock and again after it
  [ ! -e "$OUT/full_model_step.json" ] || refuse "$OUT/full_model_step.json exists: a rerun goes to a new OUT"
  if [ "$JSON_ONLY" = 0 ]; then work_check "$W" "$OUT"; return 0; fi
  [ -f "$W/.out" ] && [ "$(cat "$W/.out")" = "$OUT" ] || refuse "JSON_ONLY=1: $W is not the work folder of $OUT"
  [ -n "$(find "$W" -maxdepth 1 -name '*.log')" ] || refuse "JSON_ONLY=1: no attempt in $W"
}

tag() { printf '%s.%s' "$1" "$(printf '%s' "$2" | tr -c 'A-Za-z0-9' _)"; }
attempt() {  # ARM TRAIN: one finetune.py process into W/ARM.TRAIN; returns its exit status
  t=$(tag "$1" "$2"); d=$W/$t; core=
  [ "$1" = fp ] || core=$CORE
  rc=0
  # shellcheck disable=SC2086  # CORE is words on purpose
  rec_run "$t" "$d.log" python3 finetune.py --model "$MODEL" --out "$d" --arm "$1" --train "$2" \
    --gemm "$GEMM" --extra-bits "$EXTRA" --lr-codes "$LR" --deadzone-q8 "$DZ" --steps "$STEPS" --eval-every 0 \
    $core > /dev/null || rc=$?
  printf 'exit_status=%s\narm=%s\ntrain=%s\ncore=%s\n' "$rc" "$1" "$2" "$core" > "$d.status"
  echo "$1 $2: exit $rc ($(tail -n 1 "$d.log" | cut -c1-160))"
  return "$rc"
}

check_state
hold_lock
check_state
[ "$JSON_ONLY" = 1 ] || claim_work "$W" "$OUT" || :
gpu_status
rec_start "$OUT" full_model_step.sh tools/full_model_step.sh tools/lib.sh finetune.py intft/__init__.py \
  intft/core.py intft/grid.py intft/flags.py intft/floatref.py
failed_arms=; fallback=; ok_arms=
if [ "$JSON_ONLY" = 0 ]; then
  for arm in fp int; do
    if attempt "$arm" "$TRAIN"; then ok_arms="$ok_arms $arm"; continue; fi
    fallback="$fallback $arm"
    if attempt "$arm" "$FALLBACK"; then ok_arms="$ok_arms $arm"; else failed_arms="$failed_arms $arm"; fi
  done
fi
st=0
rec_do json python3 -B - "$W" "$OUT/full_model_step.json" "$GEMM" "$STEPS" <<'EOF' || st=$?
import json, sys
from pathlib import Path
work, out, gemm, steps = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
rows = []
for log in sorted(work.glob("*.log")):
    d = log.with_suffix("")
    status = log.with_suffix(".status")
    info = dict(l.split("=", 1) for l in status.read_text().splitlines()) if status.exists() else {}
    arm, train = d.name.split(".", 1)
    arm, train = info.get("arm", arm), info.get("train", train.replace("_", "@", 1))
    row = dict(arm=arm, train=train, gemm=gemm if arm == "int" else None, steps=steps,
               exit_status=int(info["exit_status"]) if "exit_status" in info else None,
               core_flags=(info.get("core") if "core" in info else None) if arm == "int" else None)
    res = d / "results.json"
    r = json.loads(res.read_text()) if res.exists() else None
    if r:
        ra = r["runs"][0]["args"]
        row.update(extra_bits=int(ra["extra_bits"]), lr_codes=int(ra["lr_codes"]), deadzone_q8=int(ra["deadzone_q8"]))
    s = next((s for s in (r or {}).get("summary", []) if s["arm"] == arm), None)
    if s is None or row["exit_status"] not in (0, None):
        tail = [l for l in log.read_text().splitlines() if l.strip()][-3:]
        row.update(ok=False, error=" | ".join(tail)[-400:])
    else:
        a = r["runs"][0]["arms"][arm]
        row.update(ok=True, core_options=a.get("core_options"), trained_weights=s["weights"],
                   tensors=len(r["runs"][0]["tensors"]),
                   batch_shape=r["batch"]["shape"], batch_tokens=r["batch"]["shape"][0] * r["batch"]["shape"][1],
                   answer_tokens=r["batch"]["answer_tokens"],
                   seconds_per_step_after_first=s["seconds_per_step"],
                   first_step_seconds=round(a.get("first_step_seconds") or 0, 4),
                   per_step_seconds=[h.get("seconds") for h in a["history"]] if arm == "int" else None,
                   peak_gpu_gib=a.get("peak_gpu_gib"), losses=s["losses"],
                   build_seconds=a.get("build_seconds"),
                   batch_tokens_per_second=round(r["batch"]["shape"][0] * r["batch"]["shape"][1]
                                                 / s["seconds_per_step"], 1))
    rows.append(row)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(dict(note="timing only, not a quality result; seconds_per_step_after_first is the mean "
                                    "of steps 2..N; core_flags: the integer arm's flags as given (empty: "
                                    "finetune.py's defaults, recorded in core_options)", runs=rows), indent=1) + "\n")
print(out.read_text())
EOF
if [ "$st" != 0 ]; then
  echo "full_model_step.sh: writing $OUT/full_model_step.json failed (exit status $st); $W kept" >&2
  exit 1
fi
for f in "$W"/*.log; do
  [ ! -f "$f" ] || cp "$f" "$OUT/full_model_step.$(basename "$f")" \
    || { echo "full_model_step.sh: cannot copy $f to $OUT; $W kept" >&2; exit 1; }
done
[ "$JSON_ONLY" = 0 ] || exit 0
if [ -z "$ok_arms" ]; then
  echo "full_model_step.sh: both arms failed with $TRAIN and $FALLBACK (rows in $OUT/full_model_step.json);" \
    "$W kept" >&2
  exit 1
fi
for arm in fp int; do
  for tr in "$TRAIN" "$FALLBACK"; do
    d=$W/$(tag "$arm" "$tr")
    rm -f "${d:?}.log" "${d:?}.status" "${d:?}/results.json" "${d:?}/answers.md"
    [ ! -d "$d" ] || rmdir "$d" 2>/dev/null || echo "full_model_step.sh: $d kept (not empty)" >&2
  done
done
work_free "$W"
if [ -n "$fallback$failed_arms" ]; then
  why=${fallback:+ needed $FALLBACK:$fallback}${fallback:+${failed_arms:+;}}
  why=$why${failed_arms:+ failed with both:$failed_arms}
  echo "full_model_step.sh: finished, but$why" >&2
  exit 3
fi
