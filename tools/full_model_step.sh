#!/bin/sh
# Cost of one training step when a whole model is trained (timing only, no evaluation of quality):
# finetune.py with TRAIN (all@all) for STEPS (3) steps, float arm and integer arm (GEMM backend) as two
# separate processes, no evaluation during training. If an arm fails (e.g. out of GPU memory) it is
# recorded and retried with FALLBACK (mlp@all). Writes $OUT/full_model_step.json. JSON_ONLY=1 rebuilds
# that file from the runs already in WORK.
#   MODEL ($MODEL_TINYLLAMA)  TRAIN (all@all)  FALLBACK (mlp@all)  STEPS (3)  GEMM (int8)  EXTRA (5)
#   DZ (0)  LR (1)  OUT (results/tinyllama)  WORK (runs/full_model_step: scratch output)
# From the workstation: tools/remote.sh tools/full_model_step.sh
set -u
cd "$(dirname "$0")/.."
. ./config.local.sh
MODEL=${MODEL:-$MODEL_TINYLLAMA}; TRAIN=${TRAIN:-all@all}; FALLBACK=${FALLBACK:-mlp@all}; STEPS=${STEPS:-3}
GEMM=${GEMM:-int8}; EXTRA=${EXTRA:-5}; DZ=${DZ:-0}; LR=${LR:-1}; OUT=${OUT:-results/tinyllama}
WORK=${WORK:-runs/full_model_step}
mkdir -p "$OUT" "$WORK"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
df -h /tmp | tail -1
attempt() {  # arm train
  d="$WORK/$1.$(echo "$2" | tr -c 'A-Za-z0-9\n' _)"
  rm -rf "$d"
  flock -w 7200 "$LOCK" env $PY_ENV python3 finetune.py --model "$MODEL" --out "$d" --arm "$1" --train "$2" \
    --gemm "$GEMM" --extra-bits "$EXTRA" --lr-codes "$LR" --deadzone-q8 "$DZ" --steps "$STEPS" --eval-every 0 \
    > "$d.log" 2>&1
  echo "$1 $2: exit $? ($(tail -1 "$d.log" | cut -c1-160))"
}
for arm in fp int; do
  [ "${JSON_ONLY:-0}" = 1 ] && break
  attempt "$arm" "$TRAIN"
  if ! grep -q "\"arm\": \"$arm\"" "$WORK/$arm.$(echo "$TRAIN" | tr -c 'A-Za-z0-9\n' _)/results.json" 2>/dev/null; then
    attempt "$arm" "$FALLBACK"
  fi
done
python3 - "$WORK" "$OUT/full_model_step.json" "$GEMM" "$STEPS" <<'EOF'
import json, sys
from pathlib import Path
work, out, gemm, steps = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
rows = []
for log in sorted(work.glob("*.log")):
    d = log.with_suffix("")
    arm, train = d.name.split(".", 1)
    row = dict(arm=arm, train=train.replace("_", "@", 1), gemm=gemm if arm == "int" else None, steps=steps)
    if (d / "results.json").exists():
        ra = json.loads((d / "results.json").read_text())["runs"][0]["args"]
        row.update(extra_bits=int(ra["extra_bits"]), lr_codes=int(ra["lr_codes"]), deadzone_q8=int(ra["deadzone_q8"]))
    res = d / "results.json"
    r = json.loads(res.read_text()) if res.exists() else None
    s = next((s for s in (r or {}).get("summary", []) if s["arm"] == arm), None)
    if s is None:
        tail = [l for l in log.read_text().splitlines() if l.strip()][-3:]
        row.update(ok=False, error=" | ".join(tail)[-400:])
    else:
        a = r["runs"][0]["arms"][arm]
        row.update(ok=True, trained_weights=s["weights"], tensors=len(r["runs"][0]["tensors"]),
                   batch_shape=r["batch"]["shape"], batch_tokens=r["batch"]["shape"][0] * r["batch"]["shape"][1],
                   answer_tokens=r["batch"]["answer_tokens"],
                   seconds_per_step_after_first=s["seconds_per_step"],
                   first_step_seconds=round(a.get("first_step_seconds") or 0, 4),
                   per_step_seconds=[h.get("seconds") for h in a["history"]] if arm == "int" else None,
                   peak_gpu_gib=a.get("peak_gpu_gib"), losses=s["losses"],
                   build_seconds=a.get("build_seconds"),
                   batch_tokens_per_second=round(r["batch"]["shape"][0] * r["batch"]["shape"][1] / s["seconds_per_step"], 1))
    rows.append(row)
out.write_text(json.dumps(dict(note="timing only, not a quality result; seconds_per_step_after_first is the mean "
                                    "of steps 2..N", runs=rows), indent=1) + "\n")
print(out.read_text())
EOF
