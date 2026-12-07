#!/bin/sh
# Whole-model fine-tune on plain text, float arm and integer arm as separate processes (finetune.py --text).
# 1. Float probe: PROBE_STEPS (20) steps for each extra_bits in PROBE ("7 8"); pick the first in the list whose
#    held-out loss falls from step 0 to step EVAL and from EVAL to 2*EVAL (0, 10, 20 with the defaults; the first
#    three held-out losses of text.fp.json, so PROBE_STEPS must be at least 2*EVAL); if none, the same with PROBE2
#    ("6 5"; the float arm holds the master grid exactly only up to extra_bits 8). EXTRA=N skips the probe. A probe
#    run that fails before the pick is found stops the script (exit 1): the pick would not be the one the rule gives.
# 2. STEPS (40) steps per arm with the pick, held-out loss at step 0, every EVAL (10) steps and at the last step.
#    If the integer arm fails (e.g. out of GPU memory) it is retried with WINDOWS_LOW (6) windows, then with
#    FALLBACK (mlp@all) as well; the float arm is then run again with the integer arm's settings (its first result
#    is kept under another name).
# 3. Arm agreement on four sample matrices: master codes saved as int32 under the work folder's codes/, compared,
#    then deleted.
# Writes $OUT/summary.md and summary.json (tools/summarize_text.py), and copies the arms' text.ARM.json,
# codes_compare.json and every log there. The text itself stays out of the repo; only its sha256, size and token
# count are recorded (summary.json; TEXT is a host path and is not in source_sha256.txt).
# Variables (paths from config.local.sh: LOCK, PY_ENV, MODEL_TINYLLAMA, TEXT_FINETUNE):
#   TEXT ($TEXT_FINETUNE: a UTF-8 text file, or a .parquet with a "text" column, extracted to the work folder)
#   MODEL ($MODEL_TINYLLAMA)  LABEL (model name for the summary: the MODEL directory name)  TRAIN (all@all)
#   FALLBACK (mlp@all)  WINDOWS (8)  WINDOWS_LOW (6)  LEN (96)  STEPS (40)  EVAL (10)  GEMM (int8)  DZ (0)  LR (1)
#   PROBE ("7 8")  PROBE2 ("6 5")  PROBE_STEPS (20)  EXTRA (empty: probe); STEPS, EVAL and PROBE_STEPS whole
#   numbers, EVAL at least 1
#   OUT (results/text-finetune; must not hold summary.json yet: a rerun goes to a new folder)
#   CORE (integer core options of intft/flags.py, words, for the integer arm; empty: revision 8's defaults,
#   --frac 24 --res-frac 32 --grad-bits 32; --legacy: the first results' arithmetic)
#   INT_ARGS (other arguments for the integer arm, e.g. "--state act=32,delta=16,grad=16,mom=32 --release-float")
# Work folder: everything this run makes besides OUT (the arms' outputs and logs, the extracted text, the codes)
# goes to its work folder of OUT, runs/text-finetune/<OUT made safe>.<checksum of OUT> (work_dir of tools/lib.sh),
# which no other OUT uses; WORK is not taken (refused). After a run that finished (exit 0 or 3) the files it made
# there are deleted, and the folder with them; after a failure they are kept for the user, who deletes them (the
# files, then .out, then the folder). A rerun of the same OUT reuses that folder only while it holds nothing but
# its .out file; a folder with files in it is refused, and so is one of another OUT.
# Lock: the whole run holds the host's shared lock (hold_lock of tools/lib.sh), from after the input checks.
# Records in OUT, appended: commands.txt (every job's command; config.local.sh paths as <NAME>), exit_codes.txt
# ("JOB STATUS") and source_sha256.txt (the sources this run runs; hashed again at the end if they changed).
# Logs: NAME.log per finetune.py process in the work folder (run_logged), copied to OUT at the end. The probe's
# held-out check reads JSON only and is not recorded.
# Committed folders, and the commands that reproduce them with today's code and the same TEXT (summary.json
# records its sha256); a rerun goes to a new OUT, and its summary names the model LABEL:
#   results/text-finetune: no core options recorded, so --legacy; EVAL 10 (held-out at 0, 10, ..., 40); the
#   probe passed 7 and 8 and picked 7:
#     tools/remote.sh CORE=--legacy OUT=results/text-finetune-rerun tools/text_finetune.sh
#   results/text-finetune-state: --legacy, the S3 state with the float weights released (README), EXTRA 7, EVAL 10:
#     tools/remote.sh CORE=--legacy "INT_ARGS='--state act=32,delta=16,grad=16,mom=32 --release-float'" EXTRA=7 \
#       OUT=results/text-finetune-state-rerun tools/text_finetune.sh
#   results/text-finetune-f24-g32 (8 steps, EVAL 4: held-out at 0, 4, 8) and results/text-finetune-f24-g32-40
#   (40 steps, EVAL 10: held-out at 0, 10, ..., 40): text.int.json records --frac 24 --res-frac 32 --grad-bits 32
#   and the state act=32; the float weights released (README):
#     tools/remote.sh "CORE='--frac 24 --res-frac 32 --grad-bits 32'" "INT_ARGS='--state act=32 --release-float'" \
#       EXTRA=7 STEPS=8 EVAL=4 OUT=results/text-finetune-f24-g32-rerun tools/text_finetune.sh
#     and for -40 the same with STEPS=40 and without EVAL (the default 10).
#   results/text-finetune and -state were made before this script copied text.ARM.json and codes_compare.json.
# Exit status: 0 done; 1 a step failed (a probe run, no extra_bits passed the probe, an arm, the code comparison,
# the summary or the copy; what finished is summarised and the work folder is kept); 2 refused (TEXT, CORE,
# INT_ARGS, STEPS, EVAL, PROBE_STEPS, OUT, WORK given, the work folder another OUT's or holding files): nothing
# written or deleted; 3 finished, but the integer arm ran only with WINDOWS_LOW or FALLBACK (named on the last
# line; summary.json lists the failed attempts); 75 the lock stayed busy for two hours: nothing ran and nothing was
# written; give the same command again.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
cd "$(dirname "$0")/.."
. ./config.local.sh
. ./tools/lib.sh
TEXT=${TEXT:-${TEXT_FINETUNE:-}}
MODEL=${MODEL:-$MODEL_TINYLLAMA}; TRAIN=${TRAIN:-all@all}; FALLBACK=${FALLBACK:-mlp@all}
WINDOWS=${WINDOWS:-8}; WINDOWS_LOW=${WINDOWS_LOW:-6}; LEN=${LEN:-96}; STEPS=${STEPS:-40}; EVAL=${EVAL:-10}
PROBE=${PROBE:-7 8}; PROBE2=${PROBE2:-6 5}; PROBE_STEPS=${PROBE_STEPS:-20}; EXTRA=${EXTRA:-}
GEMM=${GEMM:-int8}; DZ=${DZ:-0}; LR=${LR:-1}; OUT=${OUT:-results/text-finetune}
INT_ARGS=${INT_ARGS:-}; CORE=${CORE:-}; LABEL=${LABEL:-$(basename "$MODEL")}
refuse() { echo "text_finetune.sh: $*; nothing written or deleted" >&2; exit 2; }
# input_check, work_check, work_free and rec_*: the record block of tools/lib.sh (it calls refuse above)

W=$(work_dir text-finetune "$OUT")
[ -z "${WORK:-}" ] || refuse "WORK: not taken: the work folder is work_dir's, one per OUT ($W)"
[ -n "$TEXT" ] && [ -f "$TEXT" ] || refuse "TEXT: no such file (set TEXT, or TEXT_FINETUNE in config.local.sh)"
for v in "STEPS=$STEPS" "EVAL=$EVAL" "PROBE_STEPS=$PROBE_STEPS"; do
  case ${v#*=} in ''|*[!0-9]*) refuse "${v%%=*}: a whole number (got ${v#*=})" ;; esac
done
[ "$EVAL" -ge 1 ] || refuse "EVAL: at least 1 (got $EVAL)"
if [ -z "$EXTRA" ] && [ "$PROBE_STEPS" -lt $((2 * EVAL)) ]; then
  refuse "PROBE_STEPS=$PROBE_STEPS: the probe reads the held-out loss at steps 0, EVAL and 2*EVAL ($((2 * EVAL)))"
fi
# CORE alone must be core options; with INT_ARGS it must not contradict them (finetune.py would refuse it later).
# shellcheck disable=SC2086  # CORE and INT_ARGS are words on purpose
input_check "CORE or INT_ARGS" python3 -B -c 'import argparse, sys; sys.path[:0] = ["intft"]; import flags
p = argparse.ArgumentParser(prog="CORE"); flags.add_core_flags(p); n = int(sys.argv[1])
p.parse_args(sys.argv[2:2 + n]); p.parse_known_args(sys.argv[2 + n:] + sys.argv[2:2 + n])' \
  "$(set -- $CORE; echo $#)" $CORE $INT_ARGS
check_state() {  # what must hold before the run and while it runs: checked before hold_lock and again after it
  [ ! -e "$OUT/summary.json" ] || refuse "$OUT/summary.json exists: a rerun goes to a new OUT"
  work_check "$W" "$OUT"
}

MADE=; DIRS=; fail=; partial=
made() { MADE="$MADE $*"; }                     # files this run made in W, deleted after a finished run
failed() { echo "text_finetune.sh: $*" >&2; fail="$fail; $*"; }
run() {  # NAME ARM EXTRA STEPS TRAIN WINDOWS [ARG...]: finetune.py --text into W/NAME; returns its exit status
  name=$1 arm=$2 x=$3 n=$4 tr=$5 w=$6; shift 6
  rc=0
  made "$W/$name.log" "$W/$name/text.$arm.json"; DIRS="$W/$name $DIRS"
  rec_run "$name" "$W/$name.log" python3 finetune.py --model "$MODEL" --out "$W/$name" --text "$TEXT" \
    --arm "$arm" --train "$tr" --windows "$w" --window-len "$LEN" --steps "$n" --eval-every "$EVAL" \
    --extra-bits "$x" --lr-codes "$LR" --deadzone-q8 "$DZ" --gemm "$GEMM" "$@" > /dev/null || rc=$?
  echo "$name: exit $rc ($(tail -n 1 "$W/$name.log" | cut -c1-160))"
  return "$rc"
}
falls() {  # FILE: exit 0 the held-out loss at steps 0, EVAL, 2*EVAL falls twice in a row, 3 it does not, 1 unreadable
  python3 -B -c 'import json, sys; h = [r["loss"] for r in json.load(open(sys.argv[1]))["heldout"]]
sys.exit(0 if len(h) >= 3 and h[1] < h[0] and h[2] < h[1] else 3)' "$1"
}
probe() {  # EXTRA_BITS...: run each, then set EXTRA to the first that passes; exit 1 if one before it failed
  bad=
  for x; do
    st=0; run "probe.x$x" fp "$x" "$PROBE_STEPS" "$TRAIN" "$WINDOWS" || st=$?
    [ "$st" = 0 ] || bad="$bad $x"
  done
  for x; do
    case " $bad " in *" $x "*)
      echo "text_finetune.sh: probe run extra_bits $x failed (log: $W/probe.x$x.log); no pick; $W kept" >&2
      exit 1 ;;
    esac
    st=0; falls "$W/probe.x$x/text.fp.json" || st=$?
    case $st in
      0) EXTRA=$x; return 0 ;;
      3) ;;
      *) echo "text_finetune.sh: cannot read $W/probe.x$x/text.fp.json; no pick; $W kept" >&2; exit 1 ;;
    esac
  done
}

check_state
hold_lock
check_state
claim_work "$W" "$OUT" || :
gpu_status
rec_start "$OUT" text_finetune.sh tools/text_finetune.sh tools/lib.sh finetune.py intft/__init__.py intft/core.py \
  intft/grid.py intft/flags.py intft/floatref.py tools/summarize_text.py
case "$TEXT" in
  *.parquet)
    st=0; made "$W/text.txt" "$W/source.json"
    rec_locked parquet python3 -c 'import sys, hashlib, json, pyarrow.parquet as pq
rows = pq.read_table(sys.argv[1]).column("text").to_pylist()
open(sys.argv[2], "w", encoding="utf-8").write("".join(t or "" for t in rows))
b = open(sys.argv[1], "rb").read()
json.dump({"source_kind": "parquet, column text, rows joined", "source_bytes": len(b),
           "source_sha256": hashlib.sha256(b).hexdigest()}, open(sys.argv[3], "w"))' \
      "$TEXT" "$W/text.txt" "$W/source.json" || st=$?
    if [ "$st" = 0 ]; then TEXT=$W/text.txt
    else echo "text_finetune.sh: extracting $TEXT failed (exit status $st); $W kept" >&2; exit 1; fi ;;
  *) made "$W/source.json"; echo '{}' > "$W/source.json" ;;
esac
if [ -z "$EXTRA" ]; then
  # shellcheck disable=SC2086  # the lists are words on purpose
  probe $PROBE
  # shellcheck disable=SC2086
  [ -n "$EXTRA" ] || probe $PROBE2
  [ -n "$EXTRA" ] || { echo "text_finetune.sh: no extra_bits passed the probe; $W kept" >&2; exit 1; }
fi
echo "extra_bits $EXTRA"
CODES=$W/codes; DIRS="$CODES $DIRS"
fp_ok=1; int_ok=1
run fp fp "$EXTRA" "$STEPS" "$TRAIN" "$WINDOWS" --save-codes "$CODES" || { fp_ok=0; failed "the float arm failed"; }
IT=$TRAIN; IW=$WINDOWS; st=0
# shellcheck disable=SC2086  # INT_ARGS and CORE are words on purpose
run int int "$EXTRA" "$STEPS" "$IT" "$IW" --save-codes "$CODES" $INT_ARGS $CORE || st=$?
for retry in windows train; do
  [ "$st" != 0 ] || break
  mv "$W/int.log" "$W/int.w$IW.failed.log"; made "$W/int.w$IW.failed.log"
  partial="$partial, $IT with $IW windows"
  if [ "$retry" = windows ]; then IW=$WINDOWS_LOW; else IT=$FALLBACK; fi
  st=0
  # shellcheck disable=SC2086
  run int int "$EXTRA" "$STEPS" "$IT" "$IW" --save-codes "$CODES" $INT_ARGS $CORE || st=$?
done
if [ "$st" != 0 ]; then int_ok=0; failed "the integer arm failed with every setting (logs: $W/int*.log)"; fi
partial=${partial#, }
# the float arm must match the integer arm's batch and selection when it had to fall back
if [ "$int_ok" = 1 ] && { [ "$IT" != "$TRAIN" ] || [ "$IW" != "$WINDOWS" ]; }; then
  tag="fp.$(printf '%s' "$TRAIN" | tr -c 'A-Za-z0-9' _).w$WINDOWS"
  mv "$W/fp.log" "$W/$tag.log"; made "$W/$tag.log"
  if [ -f "$W/fp/text.fp.json" ]; then
    mv "$W/fp/text.fp.json" "$W/$tag.text.fp.json"; made "$W/$tag.text.fp.json"
  fi
  rm -f "${CODES:?}/codes.fp.pt"
  fp_ok=1
  run fp fp "$EXTRA" "$STEPS" "$IT" "$IW" --save-codes "$CODES" || { fp_ok=0; failed "the float arm failed again"; }
fi
made "$CODES/codes.fp.pt" "$CODES/codes.int.pt"
if [ "$fp_ok" = 1 ] && [ "$int_ok" = 1 ]; then
  st=0; made "$W/codes_compare.log" "$W/codes_compare.json"
  rec_run codes_compare "$W/codes_compare.log" python3 -c 'import json, sys, torch
a = torch.load(sys.argv[1] + "/codes.fp.pt"); b = torch.load(sys.argv[1] + "/codes.int.pt"); out = {}
for n in sorted(a):
    d = (b[n].cuda().long() - a[n].cuda().long()); u, c = torch.unique(d, return_counts=True)
    out[n] = dict(weights=d.numel(), identical=int((d == 0).sum()), share_identical=float((d == 0).double().mean()),
                  max_abs_diff=int(d.abs().max()), diff_histogram={str(int(k)): int(v) for k, v in zip(u, c)})
json.dump(out, open(sys.argv[2], "w"), indent=1)' "$CODES" "$W/codes_compare.json" > /dev/null || st=$?
  if [ "$st" = 0 ]; then rm -f "${CODES:?}/codes.fp.pt" "${CODES:?}/codes.int.pt"
  else failed "the code comparison failed (exit status $st; codes kept in $CODES)"; fi
fi
st=0; rec_do summarize python3 -B tools/summarize_text.py "$W" "$OUT" "$LABEL" || st=$?
[ "$st" = 0 ] || failed "tools/summarize_text.py exit status $st"
for f in "$W"/*.log "$W/fp/text.fp.json" "$W/int/text.int.json" "$W/codes_compare.json"; do
  [ ! -f "$f" ] || cp "$f" "$OUT/" || failed "cannot copy $f to $OUT"
done
if [ -n "$fail" ]; then
  echo "text_finetune.sh: failed:${fail#;}; $W kept" >&2
  exit 1
fi
for f in $MADE; do rm -f "${f:?}"; done
for d in $DIRS; do
  [ ! -d "$d" ] || rmdir "$d" 2>/dev/null || echo "text_finetune.sh: $d kept (not empty)" >&2
done
work_free "$W"
if [ -n "$partial" ]; then
  echo "text_finetune.sh: finished, but the integer arm failed with $partial (summary.json: failed_attempts)" >&2
  exit 3
fi
