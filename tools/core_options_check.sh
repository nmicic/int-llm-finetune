#!/bin/sh
# Check the integer core's forward, backward and speed options on the GPU host (finetune.py and
# tools/check_core.py flags of intft/flags.py: --legacy, --frac, --res-frac, --norm-rows on|off, --grad-bits,
# --attn, --no-prefix, --profile; also --gemm, --state). Phases (PHASES, default "a b c"), run in the order given:
#   a  primitive self-test on the GPU                                  -> $OUT/selftest.json (.log: its messages)
#   b  regression: the first recipe (TRAIN mlp@17, DZ 4096, STEPS 12, Lion betas, wide state), integer arm,
#      once per entry of REGRESSIONS ("name=flags|name=flags|...")     -> $OUT/regression-NAME/results.json, log.txt
#      Then tools/summarize_core_options.py $OUT --check NAME... groups the entries by core setting (legacy,
#      default, or the flags) and checks them: every entry of one setting must give the same sha256, and EXPECT's
#      for that setting when it gives one.
#   c  tools/check_core.py on every model of CHECK_MODELS ("tinyllama" or a directory name under MODELS_DIR)
#      for every setting of SETTINGS ("name=flags|name=flags|...")  -> $OUT/check.MODEL.NAME.json, .log
#      MODEL_FLAGS ("model=flags|model=flags") adds flags for one model, e.g. "phi3=--release-float";
#      CHECK_FLAGS adds flags to every check (e.g. "--ref-dtype float64 --no-generate"); CHECK_TRAINS (words,
#      default "default") repeats every check per --train spec, "default" being the tool's own choice
#                                                                  -> $OUT/check.MODEL.NAME.TRAIN.json (',' as '+')
#   p  tools/probe_ranges.py on every model of PROBE_MODELS (default CHECK_MODELS) for every setting of
#      SETTINGS, with MODEL_FLAGS and PROBE_FLAGS                -> $OUT/probe.MODEL.NAME.json, .log
#   t  tools/tail_mass.py (what a fixed-point probability loses in the loss gradient; float only, no core
#      options) on every model of TAIL_MODELS (default CHECK_MODELS), with TAIL_FLAGS and, per model,
#      TAIL_MODEL_FLAGS ("model=flags|model=flags", e.g. "phi3=--fp-dtype float32")  -> $OUT/tail.MODEL.json, .log
#   l  narrow-state ladder: tools/state_ladder.sh with OUT=$LADDER_OUT ($OUT/state-ladder), its own work folder
#      for the tensors (runs/state-ladder/..., which it empties after a finished run), and CORE = the core options
#      recorded in LADDER_REF (results/state-ladder/results.json, python3 intft/flags.py words); when the ladder
#      finished (exit 0 or 3), every state's sha256 against LADDER_REF (summarize_core_options.py --ladder)
#                                                                  -> $LADDER_OUT/hashes.json
#      state_ladder.sh's 3 alone (a state below its bar, which the committed ladder's S4 to S6 are) is a note:
#      the hashes decide, and a state that differs from LADDER_REF or is missing there is a failed row.
#      The default LADDER_REF is the first ladder, recorded before the review's fixes of commit 33eecbc
#      (round_to clamped to n bits; a momentum under 24 bits refused). Every core since then trains other codes
#      than it holds for S3 to S5 and refuses S6, so against the default this phase ends with a failed row
#      (results/core-v5-first/state-ladder/hashes.json). To check a core against the ladder of the revision
#      before it, name that ladder: LADDER_REF=results/core-v7-first/state-ladder/results.json, as
#      tools/rounds/precision.txt does.
# Settings are named explicitly: an entry's flags are the whole setting, e.g. "legacy=--legacy" (the first results'
# arithmetic) or "default=--frac 24 --res-frac 32 --grad-bits 32" (revision 8's defaults). An entry with no flags
# ("name=") runs finetune.py's defaults, which are revision 8's; before revision 8 the same entry ran the first
# results' arithmetic, and flags given only in part (e.g. "--frac 20") meant other settings than today.
#   REGRESSIONS (default: legacy and default, each plain, with --attn f64, with --no-prefix and with --profile)
#   SETTINGS ("legacy=--legacy|default=--frac 24 --res-frac 32 --grad-bits 32")
#   EXPECT ("legacy=91937f3826e6eaac9fa9cedc643bed17251480b5acde546cf0229fd388cdb1ab|default="): "SETTING=SHA256"
#   entries joined by '|'; "SETTING=" sets no expectation, the hash found is printed (revision 8's default hash
#   is not known yet). EXPECT= (empty) expects nothing for any setting. The old default hash 91937f38... is the
#   legacy setting's.
# Other variables: OUT (results/core-check)  TRAIN (mlp@17)  DZ (4096)  STEPS (12)  CHECK_MODELS ("smol135
# tinyllama")  PROBE_FLAGS  TAIL_FLAGS  LADDER_OUT  LADDER_REF; paths from config.local.sh (LOCK, PY_ENV,
# MODEL_TINYLLAMA, MODELS_DIR). LADDER_WORK is not taken (refused): the ladder's tensors go to state_ladder.sh's
# work folder of LADDER_OUT. Outputs a phase would write must not exist yet; several invocations with other phases
# may share one OUT.
# Lock: the whole invocation holds the host's shared lock (hold_lock of tools/lib.sh), from after the input
# checks, which are made again under it; every job runs with its environment (locked), its log written with
# run_logged.
# Records in OUT, appended: commands.txt (every job's command; config.local.sh paths as <NAME>), exit_codes.txt
# ("JOB STATUS") and source_sha256.txt (the sources this invocation runs; hashed again at the end if they
# changed); state_ladder.sh writes its own in LADDER_OUT.
# Skipped float64 references are failed rows: tools/check_core.py exits 3 when it skipped one (its JSON says
# which), tools/tail_mass.py exits 1 with a JSON that names the skipped reference; both give a failed row (exit 3
# at the end), and tools/summarize_core_options.py shows the skip (check rows and tail.md) and exits 3 on it.
# Summary: python3 tools/summarize_core_options.py $OUT [--expect EXPECT] [--write]
# From the workstation (PULL copies back only that folder of results/):
#   PULL=core-check-b tools/remote.sh OUT=results/core-check-b PHASES=b \
#     "REGRESSIONS='legacy-crt=--legacy --gemm crt|default-crt=--frac 24 --res-frac 32 --grad-bits 32 --gemm crt'" \
#     tools/core_options_check.sh
#   (quote the value, not the whole NAME=value word: the host's shell must still see an assignment)
# Committed folders made with this script (several invocations each; phase-*.txt there are kept terminal logs).
# The exact invocations were not recorded; what is known, and how to repeat them with today's code:
#   results/core-v4-first, results/core-v5-first, results/core-v5-fp64, results/core-v6-first,
#   results/core-v6-fp64, results/core-v7-first, results/core-v7-fp64: phases
#     a, b, c (and l in core-v7-first). Entries without flags (named "default" there) ran the first results'
#     arithmetic: today --legacy; entries with flags in part ran settings that today need every flag. An entry's
#     whole setting with today's flags: python3 intft/flags.py words results/FOLDER/regression-NAME/results.json
#     (or check.MODEL.NAME.json). E.g. core-v7-first's phase b for legacy and f24-g32:
#       tools/remote.sh OUT=results/core-v7-first-rerun PHASES=b \
#         "REGRESSIONS='legacy=--legacy|f24-g32-int8=--frac 24 --res-frac 32 --grad-bits 32'" \
#         "EXPECT='legacy=91937f3826e6eaac9fa9cedc643bed17251480b5acde546cf0229fd388cdb1ab|default='" \
#         tools/core_options_check.sh
#   results/cost-first, results/cost-states: phase b with float entries ("--arm fp --fp-dtype ...") and narrow states
#     ("--state ..."); their flags are in each regression-NAME/results.json, the invocations are not recorded.
#   results/tail-mass (phase t, float only, no core options):
#     tools/remote.sh OUT=results/tail-mass-rerun PHASES=t \
#       "TAIL_MODELS='smol17 smol135 smol360 tinyllama qwen25 qwen3 olmo phi3 jp150 jp440'" \
#       "TAIL_MODEL_FLAGS='phi3=--fp-dtype float32'" tools/core_options_check.sh
#   results/tools-check (phase c; its models/ and determinism.* come from other tools):
#     tools/remote.sh OUT=results/tools-check-rerun PHASES=c CHECK_MODELS=smol135 \
#       "SETTINGS='f24-g32=--frac 24 --res-frac 32 --grad-bits 32'" "CHECK_FLAGS='--ref-dtype float64'" \
#       tools/core_options_check.sh                      (whether other CHECK_FLAGS were given is not recorded)
#   results/core-v2-regression and results/core-v2.1-regression were not made with this script (the first is
#     selftest.py and one finetune.py run, the second chain12 and tools/redo_compare.sh); what they hold and the
#     closest commands of today's tools: docs/as-run/2026-12-06/README.md.
# Exit status: 0 every phase done and every check passed; 1 a step failed (the input check itself crashed, the
# self-test, the state ladder, a summary, or the sources' hashes); 2 refused (PHASES, a list's entries, EXPECT, a
# model directory, LADDER_REF, LADDER_WORK given, an output that exists, the ladder's work folder another
# output's or holding files): nothing written; 3 finished, but some rows failed (a run or check exited non-zero,
# a float64 reference was skipped, a regression hash differs or is missing, a ladder state differs; named on the
# last lines); 75 the lock stayed busy for two hours: nothing ran and nothing was written; give the same command
# again.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
cd "$(dirname "$0")/.."
. ./config.local.sh
. ./tools/lib.sh
F24='--frac 24 --res-frac 32 --grad-bits 32'
OUT=${OUT:-results/core-check}; PHASES=${PHASES:-"a b c"}
TRAIN=${TRAIN:-mlp@17}; DZ=${DZ:-4096}; STEPS=${STEPS:-12}
EXPECT=${EXPECT-"legacy=91937f3826e6eaac9fa9cedc643bed17251480b5acde546cf0229fd388cdb1ab|default="}
CHECK_MODELS=${CHECK_MODELS:-"smol135 tinyllama"}
SETTINGS=${SETTINGS:-"legacy=--legacy|default=$F24"}
REGRESSIONS=${REGRESSIONS:-"legacy=--legacy|legacy-attn-f64=--legacy --attn f64|legacy-no-prefix=--legacy --no-prefix\
|legacy-profile=--legacy --profile|default=$F24|default-attn-f64=$F24 --attn f64|default-no-prefix=$F24 --no-prefix\
|default-profile=$F24 --profile"}
MODEL_FLAGS=${MODEL_FLAGS:-}
CHECK_FLAGS=${CHECK_FLAGS:-}; CHECK_TRAINS=${CHECK_TRAINS:-default}
PROBE_MODELS=${PROBE_MODELS:-$CHECK_MODELS}; PROBE_FLAGS=${PROBE_FLAGS:-}
TAIL_MODELS=${TAIL_MODELS:-$CHECK_MODELS}; TAIL_FLAGS=${TAIL_FLAGS:-}; TAIL_MODEL_FLAGS=${TAIL_MODEL_FLAGS:-}
LADDER_OUT=${LADDER_OUT:-$OUT/state-ladder}; LADDER_REF=${LADDER_REF:-results/state-ladder/results.json}
refuse() { echo "core_options_check.sh: $*; nothing written" >&2; exit 2; }
# input_check, work_check, work_free and rec_*: the record block of tools/lib.sh (it calls refuse above)

[ -z "${LADDER_WORK:-}" ] || refuse "LADDER_WORK: not taken: the ladder's tensors go to state_ladder.sh's work" \
  "folder of LADDER_OUT ($(work_dir state-ladder "$LADDER_OUT"))"
model_dir() { if [ "$1" = tinyllama ]; then echo "$MODEL_TINYLLAMA"; else echo "$MODELS_DIR/$1"; fi; }
names_of() { (set -f; IFS='|'; for e in $1; do printf '%s\n' "${e%%=*}"; done); }      # LIST: the entries' names
flags_of() { (set -f; IFS='|'; for e in $2; do [ "${e%%=*}" != "$1" ] || printf '%s\n' "${e#*=}"; done); }  # NAME LIST

# Everything is checked before anything is written: the phases, the lists, EXPECT, and the outputs that must not
# exist yet (exit 2 with the reason; 1 when the check itself crashes). check_input runs again under the lock.
check_input() {
input_check "the input" python3 -B - "$OUT" "$LADDER_OUT" "$PHASES" "$REGRESSIONS" "$SETTINGS" "$EXPECT" \
  "$CHECK_MODELS" "$CHECK_TRAINS" "$PROBE_MODELS" "$TAIL_MODELS" "$MODEL_FLAGS" "$TAIL_MODEL_FLAGS" <<'EOF'
import argparse, os, re, shlex, sys
sys.path[:0] = ["intft"]
import flags
out, ladder, phases, regressions, settings, expect, check_models, trains, probe_models, tail_models, \
    model_flags, tail_model_flags = sys.argv[1:]
NAME = re.compile(r"[A-Za-z0-9_.+-]+")


def refuse(message):
    print(f"core_options_check.sh: {message}", file=sys.stderr)
    sys.exit(2)


def entries(var, text, core):
    """{name: flags} of a "name=flags|..." list; core: the flags must be valid core options of intft/flags.py."""
    found = {}
    for e in text.split("|") if text else []:
        name, eq, words = e.partition("=")
        if not eq or not NAME.fullmatch(name) or name in found:
            refuse(f"{var}: entry {e!r} is not name=flags with a new name of letters, digits, _ . + -")
        if core:
            p = argparse.ArgumentParser(prog=f"{var} entry {name}")
            flags.add_core_flags(p)
            p.parse_known_args(shlex.split(words))       # --legacy with --frac etc. exits 2 with the reason
        found[name] = words
    return found


def models(var, text):
    names = text.split()
    for m in names:
        if not NAME.fullmatch(m):
            refuse(f"{var}: {m!r} is not a model name of letters, digits, _ . + -")
    return names


bad = [ph for ph in phases.split() if ph not in "a b c p t l".split()]
if bad or not phases.split():
    refuse(f"PHASES: words of a b c p t l (got {phases!r})")
for e in expect.split("|") if expect else []:
    setting, eq, sha = e.rpartition("=")
    if not eq or not setting.strip() or not re.fullmatch(r"([0-9a-f]{64})?", sha):
        refuse(f"EXPECT: entry {e!r} is not SETTING=SHA256 or SETTING=")
reg = entries("REGRESSIONS", regressions, True)
sets = entries("SETTINGS", settings, True)
entries("MODEL_FLAGS", model_flags, False)
entries("TAIL_MODEL_FLAGS", tail_model_flags, False)
for t in trains.split():
    if not re.fullmatch(r"[A-Za-z0-9@,_.+-]+", t):
        refuse(f"CHECK_TRAINS: {t!r} is not a --train spec")
targets = []
for ph in phases.split():
    if ph == "a":
        targets.append(f"{out}/selftest.json")
    elif ph == "b":
        if not reg:
            refuse("REGRESSIONS: no entry")
        targets += [f"{out}/regression-{n}/results.json" for n in reg]
    elif ph == "c":
        for m in models("CHECK_MODELS", check_models):
            for n in sets:
                targets += [f"{out}/check.{m}.{n}" + ("" if t == "default" else "." + t.replace(",", "+")) + ".json"
                            for t in trains.split()]
    elif ph == "p":
        targets += [f"{out}/probe.{m}.{n}.json" for m in models("PROBE_MODELS", probe_models) for n in sets]
    elif ph == "t":
        targets += [f"{out}/tail.{m}.json" for m in models("TAIL_MODELS", tail_models)]
    elif ph == "l":
        targets += [f"{ladder}/results.json", f"{ladder}/hashes.json"]
there = [t for t in targets if os.path.exists(t)]
if there:
    refuse(f"{there[0]} exists ({len(there)} outputs of these phases do): a rerun goes to a new OUT")
EOF
for ph in $PHASES; do
  case $ph in
    c|p|t)
      case $ph in c) ms=$CHECK_MODELS ;; p) ms=$PROBE_MODELS ;; t) ms=$TAIL_MODELS ;; esac
      for m in $ms; do [ -d "$(model_dir "$m")" ] || refuse "phase $ph: no model directory for $m"; done ;;
    l)
      ladder_core=$(input_check "LADDER_REF: no core options in $LADDER_REF" python3 -B intft/flags.py words \
        "$LADDER_REF") || exit $?
      work_check "$(work_dir state-ladder "$LADDER_OUT")" "$LADDER_OUT" ;;
  esac
done
}

failed_steps=; failed_rows=
step_failed() { echo "core_options_check.sh: $*" >&2; failed_steps="$failed_steps; $*"; }
row_failed() { echo "core_options_check.sh: $*" >&2; failed_rows="$failed_rows; $*"; }
row() {  # LABEL STATUS LOG: the end of a job that writes one row
  echo "$1: exit $2 ($(tail -n 1 "$3" | cut -c1-160))"
  [ "$2" = 0 ] || row_failed "$1: exit status $2 (log: $3)"
}
check_input
hold_lock
check_input
gpu_status
rec_start "$OUT" "core_options_check.sh phases $PHASES" tools/core_options_check.sh tools/lib.sh finetune.py \
  intft/__init__.py intft/core.py intft/grid.py intft/flags.py intft/floatref.py tools/check_core.py \
  tools/probe_ranges.py tools/tail_mass.py tools/summarize_core_options.py tools/state_ladder.sh

for phase in $PHASES; do
  case $phase in
  a)
    st=0
    rec_locked selftest python3 -c "import json, intft.core as c; print(json.dumps(c.selftest('cuda'), indent=1))" \
      > "$OUT/selftest.json" 2> "$OUT/selftest.log" || st=$?
    cat "$OUT/selftest.json"
    [ "$st" = 0 ] || step_failed "self-test: exit status $st ($(tail -n 1 "$OUT/selftest.log"))" ;;
  b)
    names=$(names_of "$REGRESSIONS")
    for name in $names; do
      flags=$(flags_of "$name" "$REGRESSIONS"); dir=$OUT/regression-$name; st=0
      echo "=== regression $name: $flags"
      # shellcheck disable=SC2086  # flags are words on purpose
      rec_run "regression-$name" "$dir/log.txt" python3 finetune.py --model "$MODEL_TINYLLAMA" --out "$dir" \
        --arm int --train "$TRAIN" --extra-bits 0 --lr-codes 1 --deadzone-q8 "$DZ" --steps "$STEPS" $flags \
        > /dev/null || st=$?
      row "regression $name" "$st" "$dir/log.txt"
    done
    st=0
    # shellcheck disable=SC2086  # names are words on purpose
    if [ -n "$EXPECT" ]; then
      rec_do summarize python3 -B tools/summarize_core_options.py "$OUT" --check $names --expect "$EXPECT" || st=$?
    else
      rec_do summarize python3 -B tools/summarize_core_options.py "$OUT" --check $names || st=$?
    fi
    case $st in
      0) ;;
      3) row_failed "regression hashes: see the verdict lines above" ;;
      *) step_failed "tools/summarize_core_options.py --check: exit status $st" ;;
    esac ;;
  c)
    for m in $CHECK_MODELS; do
      extra=$(flags_of "$m" "$MODEL_FLAGS")
      for name in $(names_of "$SETTINGS"); do
        flags=$(flags_of "$name" "$SETTINGS")
        for tr in $CHECK_TRAINS; do
          f=check.$m.$name; t=
          [ "$tr" = default ] || { f=$f.$(echo "$tr" | tr ',' '+'); t="--train $tr"; }
          echo "=== check_core $m $name $tr: $flags $extra $CHECK_FLAGS"
          st=0
          # shellcheck disable=SC2086  # flags are words on purpose
          rec_run "$f" "$OUT/$f.log" python3 tools/check_core.py --model "$(model_dir "$m")" --no-selftest \
            --out "$OUT/$f.json" $t $flags $extra $CHECK_FLAGS > /dev/null || st=$?
          row "check_core $m $name $tr" "$st" "$OUT/$f.log"
        done
      done
    done ;;
  p)
    for m in $PROBE_MODELS; do
      extra=$(flags_of "$m" "$MODEL_FLAGS")
      for name in $(names_of "$SETTINGS"); do
        flags=$(flags_of "$name" "$SETTINGS")
        echo "=== probe_ranges $m $name: $flags $extra $PROBE_FLAGS"
        st=0
        # shellcheck disable=SC2086  # flags are words on purpose
        rec_run "probe.$m.$name" "$OUT/probe.$m.$name.log" python3 tools/probe_ranges.py --model "$(model_dir "$m")" \
          --out "$OUT/probe.$m.$name.json" $flags $extra $PROBE_FLAGS > /dev/null || st=$?
        row "probe_ranges $m $name" "$st" "$OUT/probe.$m.$name.log"
      done
    done ;;
  t)
    for m in $TAIL_MODELS; do
      extra=$(flags_of "$m" "$TAIL_MODEL_FLAGS")
      echo "=== tail_mass $m: $TAIL_FLAGS $extra"
      st=0
      # shellcheck disable=SC2086  # flags are words on purpose
      rec_run "tail.$m" "$OUT/tail.$m.log" python3 tools/tail_mass.py --model "$(model_dir "$m")" \
        --out "$OUT/tail.$m.json" $TAIL_FLAGS $extra > /dev/null || st=$?
      row "tail_mass $m" "$st" "$OUT/tail.$m.log"
    done ;;
  l)
    echo "=== state ladder: CORE $ladder_core (from $LADDER_REF)"
    st=0
    rec_do state_ladder env OUT="$LADDER_OUT" CORE="$ladder_core" WORK= sh tools/state_ladder.sh || st=$?
    case $st in
      0) ;;
      3) echo "core_options_check.sh: note: tools/state_ladder.sh exit 3 (a state below its bar or a failed" \
           "setting: $LADDER_OUT/ladder.log, compare.log); the hashes against $LADDER_REF decide" ;;
      *) step_failed "tools/state_ladder.sh: exit status $st" ;;
    esac
    if [ "$st" = 0 ] || [ "$st" = 3 ]; then
      st=0
      rec_do ladder_hashes python3 -B tools/summarize_core_options.py --ladder "$LADDER_OUT/results.json" \
        "$LADDER_REF" > "$LADDER_OUT/hashes.json.new" || st=$?
      case $st in
        0|3) mv "$LADDER_OUT/hashes.json.new" "$LADDER_OUT/hashes.json"; cat "$LADDER_OUT/hashes.json"
             [ "$st" = 0 ] || row_failed "state ladder: states differ from $LADDER_REF ($LADDER_OUT/hashes.json)" ;;
        *) rm -f "${LADDER_OUT:?}/hashes.json.new"
           step_failed "tools/summarize_core_options.py --ladder: exit status $st" ;;
      esac
    fi ;;
  esac
done
if [ -n "$failed_steps" ]; then
  echo "core_options_check.sh: failed:${failed_steps#;}${failed_rows:+; rows:${failed_rows#;}}" >&2
  exit 1
fi
if [ -n "$failed_rows" ]; then echo "core_options_check.sh: finished, but:${failed_rows#;}" >&2; exit 3; fi
exit 0
