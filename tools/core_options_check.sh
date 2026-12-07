#!/bin/sh
# Check the integer core's forward, backward and speed options on the GPU host (finetune.py and
# tools/check_core.py flags --frac, --res-frac, --norm-rows [on|off], --grad-bits, --attn, --no-prefix,
# --gemm, --state, --profile). Phases (PHASES, default "a b c"), run in the order given:
#   a  primitive self-test on the GPU                                  -> $OUT/selftest.json (.log: the error, if any)
#   b  regression: the first recipe (TRAIN mlp@17, DZ 4096, STEPS 12, Lion betas, wide state), integer arm,
#      once per entry of REGRESSIONS ("name=flags|name=flags|...", e.g. "crt=--gemm crt|prof=--profile").
#      With EXPECT set, every sha256 must equal it; with EXPECT empty (EXPECT=), all entries of this
#      invocation must give the same sha256                          -> $OUT/regression-NAME/results.json
#   c  tools/check_core.py on every model of CHECK_MODELS ("tinyllama" or a directory name under MODELS_DIR)
#      for every setting of SETTINGS ("name=flags|name=flags|...")  -> $OUT/check.MODEL.NAME.json
#      MODEL_FLAGS ("model=flags|model=flags") adds flags for one model, e.g. "phi3=--release-float";
#      CHECK_FLAGS adds flags to every check (e.g. "--ref-dtype float64 --no-generate"); CHECK_TRAINS (words,
#      default "default") repeats every check per --train spec, "default" being the tool's own choice
#                                                                  -> $OUT/check.MODEL.NAME.TRAIN.json (',' as '+')
#   p  tools/probe_ranges.py on every model of PROBE_MODELS (default CHECK_MODELS) for every setting of
#      SETTINGS, with MODEL_FLAGS and PROBE_FLAGS                -> $OUT/probe.MODEL.NAME.json
#   t  tools/tail_mass.py (what a fixed-point probability loses in the loss gradient) on every model of
#      TAIL_MODELS (default CHECK_MODELS), with TAIL_FLAGS and, per model, TAIL_MODEL_FLAGS
#      ("model=flags|model=flags", e.g. "phi3=--fp-dtype float32")  -> $OUT/tail.MODEL.json
#   l  narrow-state ladder: tools/state_ladder.sh with OUT=$LADDER_OUT ($OUT/state-ladder) and
#      WORK=$LADDER_WORK (runs/core-options-ladder, deleted afterwards), then every state's sha256 against
#      LADDER_REF (results/state-ladder/results.json)               -> $LADDER_OUT/hashes.json
# Every invocation records the sha256 of the sources it runs in $OUT/source_sha256.txt.
# Summary: python3 tools/summarize_core_options.py $OUT [--expect SHA256] [--write]
# From the workstation (PULL copies back only that folder of results/):
#   PULL=core-v5-first tools/remote.sh OUT=results/core-v5-first PHASES=b \
#     "REGRESSIONS='crt=--gemm crt|f64=--gemm f64'" tools/core_options_check.sh
#   (quote the value, not the whole NAME=value word: the host's shell must still see an assignment)
set -eu
cd "$(dirname "$0")/.."
. ./config.local.sh
OUT=${OUT:-results/core-v4-first}; PHASES=${PHASES:-"a b c"}
TRAIN=${TRAIN:-mlp@17}; DZ=${DZ:-4096}; STEPS=${STEPS:-12}
EXPECT=${EXPECT-91937f3826e6eaac9fa9cedc643bed17251480b5acde546cf0229fd388cdb1ab}
CHECK_MODELS=${CHECK_MODELS:-"smol135 tinyllama"}
SETTINGS=${SETTINGS:-"default=|f20-r28-rows=--frac 20 --res-frac 28 --norm-rows|f16-r24-rows=--frac 16 --res-frac 24 --norm-rows"}
REGRESSIONS=${REGRESSIONS:-"default=|attn-f64=--attn f64|no-prefix=--no-prefix|default-profile=--profile|attn-f64-profile=--attn f64 --profile"}
MODEL_FLAGS=${MODEL_FLAGS:-}
CHECK_FLAGS=${CHECK_FLAGS:-}; CHECK_TRAINS=${CHECK_TRAINS:-default}
PROBE_MODELS=${PROBE_MODELS:-$CHECK_MODELS}; PROBE_FLAGS=${PROBE_FLAGS:-}
TAIL_MODELS=${TAIL_MODELS:-$CHECK_MODELS}; TAIL_FLAGS=${TAIL_FLAGS:-}; TAIL_MODEL_FLAGS=${TAIL_MODEL_FLAGS:-}
LADDER_OUT=${LADDER_OUT:-$OUT/state-ladder}; LADDER_WORK=${LADDER_WORK:-runs/core-options-ladder}
LADDER_REF=${LADDER_REF:-results/state-ladder/results.json}
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
df -h /tmp | tail -1
mkdir -p "$OUT"
# the sources this invocation runs, appended to $OUT/source_sha256.txt when they differ from its last block
src=$(sha256sum finetune.py intft/__init__.py intft/core.py intft/grid.py tools/check_core.py)
if [ "$(tail -n 5 "$OUT/source_sha256.txt" 2>/dev/null)" != "$src" ]; then
  { echo "# phases $PHASES"; printf '%s\n' "$src"; } >> "$OUT/source_sha256.txt"
fi
run() { flock -w 7200 "$LOCK" env $PY_ENV python3 "$@"; }
model_dir() { if [ "$1" = tinyllama ]; then echo "$MODEL_TINYLLAMA"; else echo "$MODELS_DIR/$1"; fi; }
# the flags of entry $1 in the list $2 ("name=flags|name=flags")
entry() { echo "$2" | tr '|' '\n' | while IFS='=' read -r n f; do if [ "$n" = "$1" ]; then echo "$f"; fi; done; }
# the integer arm's sha256 of a results.json, or the float arm's master hash when the row ran --arm fp
sha_of() { grep -o -E '"sha256(_master)?": "[0-9a-f]*"' "$1" 2>/dev/null | head -1 | cut -d'"' -f4 || true; }

for phase in $PHASES; do
  case $phase in
  a)
    run -c "import json, intft.core as c; print(json.dumps(c.selftest('cuda'), indent=1))" \
      > "$OUT/selftest.json" 2> "$OUT/selftest.log" || echo "selftest failed: $(grep -v -i warn "$OUT/selftest.log" | tail -1)"
    cat "$OUT/selftest.json" ;;
  b)
    shas=""
    for name in $(echo "$REGRESSIONS" | tr '|' '\n' | cut -d= -f1); do
      flags=$(entry "$name" "$REGRESSIONS")
      dir="$OUT/regression-$name"; mkdir -p "$dir"
      echo "=== regression $name: $flags"
      # shellcheck disable=SC2086  # flags are words on purpose
      run finetune.py --model "$MODEL_TINYLLAMA" --out "$dir" --arm int --train "$TRAIN" --extra-bits 0 --lr-codes 1 \
        --deadzone-q8 "$DZ" --steps "$STEPS" $flags 2>&1 | grep -v -i warn > "$dir/log.txt" || true
      grep -E '"profile"|Error|error|Traceback' "$dir/log.txt" | tail -5 || true
      sha=$(sha_of "$dir/results.json"); sha=${sha:-none}
      shas="$shas $sha"
      if [ -z "$EXPECT" ]; then echo "$name: sha256 $sha"
      elif [ "$sha" = "$EXPECT" ]; then echo "$name: sha256 as expected"
      else echo "$name: sha256 '$sha' differs from $EXPECT"; fi
    done
    if [ -z "$EXPECT" ]; then
      # shellcheck disable=SC2086
      n=$(printf '%s\n' $shas | sort -u | wc -l | tr -d ' ')
      case "$n$shas" in "1 none"*) echo "regressions: no sha256" ;; "1 "*) echo "regressions: all sha256 equal" ;;
        *) echo "regressions: sha256 differ ($n distinct)" ;; esac
    fi ;;
  c)
    for m in $CHECK_MODELS; do
      extra=$(entry "$m" "$MODEL_FLAGS")
      for name in $(echo "$SETTINGS" | tr '|' '\n' | cut -d= -f1); do
        flags=$(entry "$name" "$SETTINGS")
        for tr in $CHECK_TRAINS; do
          if [ "$tr" = default ]; then f="check.$m.$name"; t=""; else f="check.$m.$name.$(echo "$tr" | tr ',' '+')"; t="--train $tr"; fi
          echo "=== check_core $m $name $tr: $flags $extra $CHECK_FLAGS"
          # shellcheck disable=SC2086
          run tools/check_core.py --model "$(model_dir "$m")" --no-selftest --out "$OUT/$f.json" $t $flags $extra \
            $CHECK_FLAGS 2>&1 | grep -v -i warn > "$OUT/$f.log" || true
          grep -E 'first_answer_logits|logit_pairs|identical|Error|error' "$OUT/$f.log" | tail -4 || true
        done
      done
    done ;;
  p)
    for m in $PROBE_MODELS; do
      extra=$(entry "$m" "$MODEL_FLAGS")
      for name in $(echo "$SETTINGS" | tr '|' '\n' | cut -d= -f1); do
        flags=$(entry "$name" "$SETTINGS")
        echo "=== probe_ranges $m $name: $flags $extra $PROBE_FLAGS"
        # shellcheck disable=SC2086
        run tools/probe_ranges.py --model "$(model_dir "$m")" --out "$OUT/probe.$m.$name.json" $flags $extra \
          $PROBE_FLAGS 2>&1 | grep -v -i warn > "$OUT/probe.$m.$name.log" || true
        grep -E 'wrote|Error|error' "$OUT/probe.$m.$name.log" | tail -3 || true
      done
    done ;;
  t)
    for m in $TAIL_MODELS; do
      extra=$(entry "$m" "$TAIL_MODEL_FLAGS")
      echo "=== tail_mass $m: $TAIL_FLAGS $extra"
      # shellcheck disable=SC2086
      run tools/tail_mass.py --model "$(model_dir "$m")" --out "$OUT/tail.$m.json" $TAIL_FLAGS $extra 2>&1 \
        | grep -v -i warn > "$OUT/tail.$m.log" || true
      grep -E '^\{|Error|error' "$OUT/tail.$m.log" | tail -3 | cut -c1-400 || true
    done ;;
  l)
    df -h /tmp | tail -1
    OUT="$LADDER_OUT" WORK="$LADDER_WORK" sh tools/state_ladder.sh || echo "state ladder: exit status $?"
    rm -rf "$LADDER_WORK"                                   # trained tensors are never kept
    python3 tools/summarize_core_options.py --ladder "$LADDER_OUT/results.json" "$LADDER_REF" \
      > "$LADDER_OUT/hashes.json" || echo "ladder comparison failed"
    cat "$LADDER_OUT/hashes.json" ;;
  *) echo "unknown phase $phase" >&2; exit 2 ;;
  esac
done
