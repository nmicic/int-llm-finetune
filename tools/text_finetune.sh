#!/bin/sh
# Whole-model fine-tune on plain text, float arm and integer arm as separate processes (finetune.py --text).
# 1. Float probe: PROBE_STEPS (20) steps for each extra_bits in PROBE ("7 8"); pick the first (largest step)
#    whose held-out loss falls from step 0 to 10 and from 10 to 20; if none, the same with PROBE2 ("6 5"; the
#    float arm holds the master grid exactly only up to extra_bits 8).
#    EXTRA=N skips the probe.
# 2. STEPS (40) steps per arm with the pick, held-out loss every EVAL (10) steps. If the integer arm fails
#    (e.g. out of GPU memory) it is retried with WINDOWS_LOW (6) windows, then with FALLBACK (mlp@all).
# 3. Arm agreement on four sample matrices: master codes saved as int32 under WORK, compared, then deleted.
# Writes $OUT/summary.md and $OUT/summary.json. The text itself stays out of the repo; only its sha256,
# size and token count are recorded.
#   TEXT ($TEXT_FINETUNE: a UTF-8 text file, or a .parquet with a "text" column, extracted to WORK)
#   MODEL ($MODEL_TINYLLAMA)  LABEL (model name for the summary: the MODEL directory name)  TRAIN (all@all)  WINDOWS (8)  LEN (96)  GEMM (int8)  DZ (0)  LR (1)
#   OUT (results/text-finetune)  WORK (runs/text-finetune: scratch output, kept out of the repo)
#   INT_ARGS (added to the integer arm, e.g. "--state act=32,delta=16,grad=16,mom=32 --release-float")
# From the workstation: tools/sync.sh && tools/remote.sh tools/text_finetune.sh && tools/sync.sh pull
set -u
cd "$(dirname "$0")/.."
. ./config.local.sh
TEXT=${TEXT:-${TEXT_FINETUNE:?set TEXT or TEXT_FINETUNE in config.local.sh}}
MODEL=${MODEL:-$MODEL_TINYLLAMA}; TRAIN=${TRAIN:-all@all}; FALLBACK=${FALLBACK:-mlp@all}
WINDOWS=${WINDOWS:-8}; WINDOWS_LOW=${WINDOWS_LOW:-6}; LEN=${LEN:-96}; STEPS=${STEPS:-40}; EVAL=${EVAL:-10}
PROBE=${PROBE:-7 8}; PROBE2=${PROBE2:-6 5}; PROBE_STEPS=${PROBE_STEPS:-20}; EXTRA=${EXTRA:-}
GEMM=${GEMM:-int8}; DZ=${DZ:-0}; LR=${LR:-1}; OUT=${OUT:-results/text-finetune}; WORK=${WORK:-runs/text-finetune}
INT_ARGS=${INT_ARGS:-}
mkdir -p "$OUT" "$WORK"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
df -h /tmp | tail -1
case "$TEXT" in
  *.parquet) env $PY_ENV python3 -c 'import sys, pyarrow.parquet as pq
open(sys.argv[2], "w", encoding="utf-8").write("".join(t or "" for t in pq.read_table(sys.argv[1]).column("text").to_pylist()))' \
               "$TEXT" "$WORK/text.txt" || exit 1
             env $PY_ENV python3 -c 'import sys, hashlib, json; b = open(sys.argv[1], "rb").read()
json.dump({"source_kind": "parquet, column text, rows joined", "source_bytes": len(b), "source_sha256": hashlib.sha256(b).hexdigest()}, open(sys.argv[2], "w"))' \
               "$TEXT" "$WORK/source.json"
             TEXT=$WORK/text.txt ;;
  *) echo '{}' > "$WORK/source.json" ;;
esac
run() {  # name arm extra steps train windows [extra args]
  name=$1 arm=$2 x=$3 n=$4 tr=$5 w=$6; shift 6
  d=$WORK/$name; rm -rf "$d"
  flock -w 7200 "$LOCK" env $PY_ENV python3 finetune.py --model "$MODEL" --out "$d" --text "$TEXT" --arm "$arm" \
    --train "$tr" --windows "$w" --window-len "$LEN" --steps "$n" --eval-every "$EVAL" --extra-bits "$x" \
    --lr-codes "$LR" --deadzone-q8 "$DZ" --gemm "$GEMM" "$@" > "$d.log" 2>&1
  echo "$name: exit $? ($(tail -1 "$d.log" | cut -c1-160))"
}
falls() {  # held-out loss at EVAL steps falls twice in a row
  python3 -c 'import json, sys; h = [r["loss"] for r in json.load(open(sys.argv[1]))["heldout"]]
sys.exit(0 if len(h) >= 3 and h[1] < h[0] and h[2] < h[1] else 1)' "$1" 2>/dev/null
}
probe() {  # run every extra_bits in the list, then pick the first (smallest) that passes
  for x in "$@"; do run "probe.x$x" fp "$x" "$PROBE_STEPS" "$TRAIN" "$WINDOWS"; done
  for x in "$@"; do falls "$WORK/probe.x$x/text.fp.json" && { EXTRA=$x; return; }; done
}
if [ -z "$EXTRA" ]; then
  probe $PROBE
  [ -n "$EXTRA" ] || probe $PROBE2
  [ -n "$EXTRA" ] || { echo "no extra_bits passed the probe"; exit 1; }
fi
echo "extra_bits $EXTRA"
CODES=$WORK/codes; rm -rf "$CODES"
run fp fp "$EXTRA" "$STEPS" "$TRAIN" "$WINDOWS" --save-codes "$CODES"
IT=$TRAIN; IW=$WINDOWS
run int int "$EXTRA" "$STEPS" "$IT" "$IW" --save-codes "$CODES" $INT_ARGS
if [ ! -f "$WORK/int/text.int.json" ]; then
  mv "$WORK/int.log" "$WORK/int.w$IW.failed.log"; IW=$WINDOWS_LOW
  run int int "$EXTRA" "$STEPS" "$IT" "$IW" --save-codes "$CODES" $INT_ARGS
fi
if [ ! -f "$WORK/int/text.int.json" ]; then
  mv "$WORK/int.log" "$WORK/int.w$IW.failed.log"; IT=$FALLBACK
  run int int "$EXTRA" "$STEPS" "$IT" "$IW" --save-codes "$CODES" $INT_ARGS
fi
# the float arm must match the integer arm's batch and selection when it had to fall back
if [ "$IT" != "$TRAIN" ] || [ "$IW" != "$WINDOWS" ]; then
  mv "$WORK/fp.log" "$WORK/fp.$(echo "$TRAIN" | tr -c 'A-Za-z0-9\n' _).w$WINDOWS.log"
  run fp fp "$EXTRA" "$STEPS" "$IT" "$IW" --save-codes "$CODES"
fi
if [ -f "$CODES/codes.fp.pt" ] && [ -f "$CODES/codes.int.pt" ]; then
  flock -w 7200 "$LOCK" env $PY_ENV python3 -c 'import json, sys, torch
a = torch.load(sys.argv[1] + "/codes.fp.pt"); b = torch.load(sys.argv[1] + "/codes.int.pt"); out = {}
for n in sorted(a):
    d = (b[n].cuda().long() - a[n].cuda().long()); u, c = torch.unique(d, return_counts=True)
    out[n] = dict(weights=d.numel(), identical=int((d == 0).sum()), share_identical=float((d == 0).double().mean()),
                  max_abs_diff=int(d.abs().max()), diff_histogram={str(int(k)): int(v) for k, v in zip(u, c)})
json.dump(out, open(sys.argv[2], "w"), indent=1)' "$CODES" "$WORK/codes_compare.json"
fi
rm -rf "$CODES"
python3 tools/summarize_text.py "$WORK" "$OUT" "${LABEL:-$(basename "$MODEL")}"
cp "$WORK"/*.log "$OUT"/ 2>/dev/null
