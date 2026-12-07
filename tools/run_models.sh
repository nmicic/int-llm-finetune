#!/bin/sh
# Other checkpoints, on the GPU host. Per model:
#   1. core check (gradients on all@<middle> and all@<layers-2>, integer against float answers on the
#      untrained model); CHECK=0 reuses an existing $OUT/<model>.check.json;
#   2. with STEPS=probe only: the float arm, evaluated every EVAL steps up to MAX_STEPS; the first step
#      with all edit_train prompts edited and >= NEED edit_heldout prompts is the step count (MAX_STEPS
#      if no evaluation gets there);
#   3. both arms for STEPS steps (or the probed count) on the MLP of one layer: round(DEPTH * layers),
#      or layers-2 when DEPTH is empty.
# The defaults reproduce results/models: the int16 recipe (extra_bits 0, dz 4096, codes stay release codes
# after every step) on mlp@round(0.77 * layers), steps probed. The earlier results/models-master-x5 came from
#   EXTRA=5 DZ=0 DEPTH= STEPS=16 EVAL=8 TEST=0 (with the earlier eight-prompt preserve set).
# Paths from config.local.sh; models are directories under $MODELS_DIR. A failing model is recorded
# (its error text is in the JSON or the log) and the script goes on.
#   MODELS ("smol135 smol360 smol17 jp150 jp440 qwen25 qwen3 olmo phi3")  EXTRA (0)  DZ (deadzone_q8, 4096)
#   LR (lr_codes, 1)  STEPS (probe, or a number)  MAX_STEPS (64)  EVAL (4)  NEED (4)  DEPTH (0.77; empty =
#   layers-2)  CHECK (1)  TEST (1: also answer the test lists)  OUT (results/models)
#   GRAD (1: step-0 gradient check inside the run; 0 skips it, e.g. when it does not fit in GPU memory)
#   ROWS (0 = the whole batch; N trains both arms on the first N batch rows only)
#   ARGS (more finetune.py arguments for every run, e.g. recipe v2: "--data data/capital_edit_v2.json
#   --betas 0,0 --tau-edit 0.7 --tau-keep 0.9" with STEPS=128 EVAL=8: the runs end by themselves). Not for
#   the integer core options: ARGS holding one of them (--frac, --res-frac, --norm-rows, --grad-bits, --attn,
#   --no-prefix) is refused unless CHECK=none, since the core check would not get it; give them in CORE
#   CORE (empty: the core's defaults): integer core options (finetune.py add_core_flags, e.g. "--frac 24
#   --res-frac 32 --grad-bits 32"), given to tools/check_core.py and to the integer arm (the run of both arms,
#   or the <model>-int process of a split model); not to the float-only processes (probe, <model>-fp)
#   CHECK=none skips the core check
#   SPLIT_GB (6): a model directory larger than this runs the two arms as separate processes ($OUT/<model>-fp,
#   $OUT/<model>-int with --release-float; codes compared in $OUT/<model>-arms-codes.json, no cross answers).
#   Their trained master tensors go to runs/split-<model> (--save-master-only) and are deleted after the
#   comparison (the files, then the empty folder)
#   FROM (empty): a results folder this script wrote (e.g. results/models). Every model then takes --train,
#   the step count, the deadzone, the batch rows, extra_bits, lr_codes, the evaluation interval and the
#   in-run gradient check of its recorded run there ($FROM/<model>-int/results.json when it exists, else
#   $FROM/<model>/results.json) instead of DEPTH, STEPS, DZ, ROWS, EXTRA, LR, EVAL and GRAD; no probe. EVAL
#   or GRAD set in the environment still override the recorded values. It also carries --data, --betas,
#   --tau-edit, --tau-keep, --state, --gemm, --format and --max-new: a recorded value that differs from
#   finetune.py's default is added to the command line and printed; one given in ARGS (full option name,
#   "--flag value" or "--flag=value") wins and is printed as an override; a setting the record lacks (older
#   trainers did not record it; its default then is not known here) is printed as "not recorded" and the
#   command line's value is used. The core options are not carried: CORE sets them. A model without a
#   recorded run is skipped. OUT must not be the FROM folder (refused: the rerun would replace the records)
# From the workstation: tools/remote.sh tools/run_models.sh
#   rerun the recorded settings with other core options (quote the value, not the NAME=value word):
#   PULL=models-f24-g32 tools/remote.sh FROM=results/models CHECK=none OUT=results/models-f24-g32 \
#     "CORE='--frac 24 --res-frac 32 --grad-bits 32'" tools/run_models.sh
#   (results/models-f24-g32 itself was run with these flags in ARGS, before CORE existed: the same settings,
#   except that phi3's float process got them too, which the float arm does not use)
set -u
cd "$(dirname "$0")/.."
. ./config.local.sh
MODELS=${MODELS:-"smol135 smol360 smol17 jp150 jp440 qwen25 qwen3 olmo phi3"}
EVAL_SET=${EVAL:+1}; GRAD_SET=${GRAD:+1}    # with FROM: set in the environment, so they override the record
EXTRA=${EXTRA:-0}; DZ=${DZ:-4096}; LR=${LR:-1}; STEPS=${STEPS:-probe}; MAX_STEPS=${MAX_STEPS:-64}; EVAL=${EVAL:-4}
NEED=${NEED:-4}; DEPTH=${DEPTH-0.77}; CHECK=${CHECK:-1}; TEST=${TEST:-1}; OUT=${OUT:-results/models}
GRAD=${GRAD:-1}; ROWS=${ROWS:-0}; ARGS=${ARGS:-}; SPLIT_GB=${SPLIT_GB:-6}; FROM=${FROM:-}; CORE=${CORE:-}
testflag=; [ "$TEST" = 1 ] && testflag=--test
if [ "$CHECK" != none ]; then
  for w in $ARGS; do
    case $w in
      --frac|--frac=*|--res-frac|--res-frac=*|--norm-rows|--norm-rows=*|--grad-bits|--grad-bits=*|--attn|--attn=*|--no-prefix)
        echo "ARGS holds the integer core option $w: give core options in CORE (the core check gets them too)," \
          "or set CHECK=none" >&2; exit 2 ;;
    esac
  done
fi
if [ -n "$FROM" ] && [ -d "$FROM" ] && [ -d "$OUT" ] &&
   [ "$(cd "$FROM" >/dev/null 2>&1 && pwd -P)" = "$(cd "$OUT" >/dev/null 2>&1 && pwd -P)" ]; then
  echo "OUT ($OUT) is the FROM folder: the rerun would replace the records it reads; set OUT to another folder" >&2
  exit 2
fi
mkdir -p "$OUT"
# FROM: the recorded run's settings. argv: record, ARGS. stdout: train, steps, deadzone, batch rows, extra_bits,
# lr_codes, evaluation interval, grad check (0/1), then the carried flags as words; stderr: what was carried,
# overridden or not recorded. Paths are relative to the repo root (the working directory).
FROM_PY='import json, os, sys
rec, given_words = sys.argv[1], sys.argv[2].split()
try:
    a = json.load(open(rec))["runs"][0]["args"]
    base = [a["train"], a["steps"], a["deadzone_q8"], a.get("batch_rows") or 0, a["extra_bits"], a["lr_codes"],
            a.get("eval_every") or a["steps"], 1 if a.get("grad_check") == "True" else 0]
except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
    sys.exit(f"  {rec}: no run settings ({type(e).__name__}: {e})")
# finetune.py defaults, as its args record them (str of the value)
DEFAULTS = dict(data="data/capital_edit.json", betas="58982,64881", tau_edit="None", tau_keep="0.9", state="",
                gemm="int8", format="auto", max_new="24")
given = {}
for i, w in enumerate(given_words):
    for k in DEFAULTS:
        f = "--" + k.replace("_", "-")
        if w == f and i + 1 < len(given_words):
            given[k] = given_words[i + 1]
        elif w.startswith(f + "="):
            given[k] = w[len(f) + 1:]
def norm(k, v):
    if k == "data":
        v = str(v)
        if v.startswith("<") and "/repo/" in v:      # a path the pull replaced by a placeholder: repo-relative
            v = v.split("/repo/", 1)[1]
        p = os.path.realpath(v)
        return os.path.relpath(p) if p.startswith(os.path.realpath(".") + os.sep) else v
    if k in ("tau_edit", "tau_keep", "max_new"):
        try:
            return float(v)
        except ValueError:
            return v
    return v
carry = []
for k, d in DEFAULTS.items():
    f, r = "--" + k.replace("_", "-"), a.get(k)
    if k in given:
        was = "not recorded" if r is None else f"recorded {r!r}"
        print(f"  {f} {given[k]}: from ARGS, overrides the record ({was})", file=sys.stderr)
    elif r is None:
        print(f"  {f}: not recorded (the default of that trainer is not known here); the command line uses "
              f"finetune.py default {d!r}", file=sys.stderr)
    elif norm(k, r) != norm(k, d):
        v = norm(k, r) if k == "data" else r
        if not v or len(str(v).split()) != 1:
            sys.exit(f"  {f}: recorded value {r!r} cannot be passed as one word")
        if k == "data" and not os.path.isfile(str(v)):
            sys.exit(f"  {f}: the recorded file {r!r} is not here")
        carry += [f, str(v)]
        print(f"  {f} {v}: carried from the record (finetune.py default {d!r})", file=sys.stderr)
print(*base, *carry)'
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
df -h /tmp | tail -1
run() { flock -w 7200 "$LOCK" env $PY_ENV python3 "$@"; }
for m in $MODELS; do
  dir="$MODELS_DIR/$m"
  layers=$(env $PY_ENV python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['num_hidden_layers'])" \
           "$dir/config.json" 2>/dev/null || echo 0)
  if [ -n "$DEPTH" ]; then
    layer=$(python3 -c "import sys; print(int(float(sys.argv[1]) * int(sys.argv[2]) + 0.5))" "$DEPTH" "$layers")
  else
    layer=$((layers - 2))
  fi
  train=mlp@$layer; steps=$STEPS; every=$EVAL; dz=$DZ; rows=$ROWS; extra=$EXTRA; lr=$LR; grad=$GRAD; carry=
  if [ -n "$FROM" ]; then   # the recorded run's settings
    rec=$FROM/$m-int/results.json; [ -f "$rec" ] || rec=$FROM/$m/results.json
    if [ ! -f "$rec" ]; then echo "=== $m: no recorded run in $FROM, skipped"; continue; fi
    echo "$m: settings of $rec"
    recorded=$(python3 -c "$FROM_PY" "$rec" "$ARGS") || recorded=
    if [ -z "$recorded" ]; then echo "=== $m: no usable recorded run in $FROM, skipped"; continue; fi
    # shellcheck disable=SC2086  # words on purpose
    set -- $recorded
    train=$1 steps=$2 dz=$3 rows=$4 extra=$5 lr=$6
    if [ -n "$EVAL_SET" ]; then every=$EVAL; else every=$7; fi
    if [ -n "$GRAD_SET" ]; then grad=$GRAD; else grad=$8; fi
    shift 8; carry=$*
  fi
  gradflag=; [ "$grad" = 1 ] && gradflag=--grad-check
  more="${carry:+; from the record: $carry}${CORE:+; core: $CORE}"
  echo "=== $m ($layers layers, $train, dz $dz, steps $steps, batch rows $rows, eval every $every, grad check $grad$more)"
  if [ "$CHECK" = 1 ] || { [ "$CHECK" != none ] && [ ! -f "$OUT/$m.check.json" ]; }; then
    # shellcheck disable=SC2086  # CORE is words on purpose
    run tools/check_core.py --model "$dir" --no-selftest --out "$OUT/$m.check.json" $CORE 2>&1 | grep -v -i warn \
      > "$OUT/$m.check.log"; tail -4 "$OUT/$m.check.log"
  fi
  if grep -q '"error"' "$OUT/$m.check.json" 2>/dev/null || [ "$layers" -lt 3 ]; then
    echo "skip training for $m"; continue
  fi
  common="--model $dir --train $train --extra-bits $extra --lr-codes $lr --deadzone-q8 $dz --need-heldout $NEED --batch-rows $rows $carry $ARGS"
  if [ "$steps" = probe ]; then
    run finetune.py $common --out "$OUT/$m/probe" --arm fp --steps "$MAX_STEPS" --eval-every "$every" 2>&1 \
      | grep -v -i warn > "$OUT/$m.probe.log"
    steps=$(python3 -c "import json,sys; s=json.load(open(sys.argv[1]))['summary'][0]; print(s['first_pass_step'] or sys.argv[2])" \
            "$OUT/$m/probe/results.json" "$MAX_STEPS" 2>/dev/null || echo "$MAX_STEPS")
    every=$steps
    echo "$m: $steps steps"
  fi
  if [ "$(du -sk "$dir" | cut -f1)" -gt $((SPLIT_GB * 1048576)) ]; then   # one arm per process
    tr=runs/split-$m; rm -f "$tr"/*.safetensors
    df -h runs | tail -1
    run finetune.py $common --out "$OUT/$m-fp" --arm fp --steps "$steps" --eval-every "$every" $testflag \
      --save-trained "$tr" --save-master-only 2>&1 | grep -v -i warn > "$OUT/$m-fp.log"
    run finetune.py $common $CORE --out "$OUT/$m-int" --arm int --steps "$steps" --eval-every "$every" $gradflag \
      $testflag --release-float --save-trained "$tr" --save-master-only 2>&1 | grep -v -i warn > "$OUT/$m-int.log"
    df -h runs | tail -1
    run tools/compare_trained.py "$tr"/*.fp.master.safetensors "$tr"/*.int.master.safetensors --base-model "$dir" \
      --json "$OUT/$m-arms-codes.json" > /dev/null
    rm -f "$tr"/*.safetensors; rmdir "$tr" 2>/dev/null
    tail -1 "$OUT/$m-fp.log" | cut -c1-300; tail -1 "$OUT/$m-int.log" | cut -c1-300
    continue
  fi
  run finetune.py $common $CORE --out "$OUT/$m" --arm both --steps "$steps" --eval-every "$every" $gradflag $testflag 2>&1 \
    | grep -v -i warn > "$OUT/$m.log"
  tail -3 "$OUT/$m.log" | cut -c1-300
done
