#!/bin/sh
# Sandbox checks of the runner scripts (run.sh, tools/state_ladder.sh, text_finetune.sh, ten_edits.sh,
# recipe_v2.sh, full_model_step.sh, release_check.sh, core_options_check.sh): exit statuses, the one lock of a run,
# logs, records, work folders, clean-up and refused inputs. Each case runs the real script in a new sandbox
# (sandbox.sh) with stand-ins for python3, flock and nvidia-smi on PATH (bin/, standin.py) and a throwaway
# config.local.sh; no PyTorch, GPU, model or host is needed, and nothing outside the sandbox is written. Run from
# anywhere:
#   tests/tools/runners/check_runners.sh [PREFIX...]     only the cases whose names start with a PREFIX
# Environment:
#   SH              the shell that runs the scripts (sh; e.g. SH=dash)
#   RUNNERS_FROM    take each file of the sandbox from this folder when it holds it (the repo's paths in it), e.g.
#                   a copy of the scripts made before a change, to see the faults the change fixed
#   RUNNERS_REV     else from this git revision when it holds it (e.g. RUNNERS_REV=core-revision-7); every other
#                   file comes from the working tree
#   STANDIN_PYTHON  the real Python 3 interpreter for the stand-ins (python3 on PATH; standard library only)
#   LADDER_PYTHON   a Python with numpy for the case ladder_py (state_ladder_cases.py on the sandbox's
#                   tools/state_ladder.py); default PYTHON_NUMPY (as run_all.sh takes it), else the first of python3,
#                   python3.14 ... python3.11, /opt/homebrew/bin/python3.14 that imports numpy; none: the case fails
#   KEEP_SANDBOX    1: keep every sandbox and print where it is
#   TMPDIR          where the sandboxes are made
# Output: "ok   CASE" or "FAIL CASE: why" with the end of the script's output; last line "check_runners: all N
# passed" or "check_runners: F of N failed".
# Exit status: 0 every case passed; 1 a case failed; 2 refused (SH or STANDIN_PYTHON not found, no case matches).
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
RUNNERS=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$RUNNERS/../../.." && pwd)
SH=${SH:-sh}
SH_BIN=$(command -v "$SH") || { echo "check_runners: SH=$SH: not found" >&2; exit 2; }
STANDIN_PYTHON=${STANDIN_PYTHON:-$(command -v python3 || true)}
[ -x "$STANDIN_PYTHON" ] || { echo "check_runners: STANDIN_PYTHON: no Python 3 interpreter" >&2; exit 2; }
LADDER_PYTHON=${LADDER_PYTHON:-${PYTHON_NUMPY:-}}
if [ -z "$LADDER_PYTHON" ]; then
  for _p in python3 python3.14 python3.13 python3.12 python3.11 /opt/homebrew/bin/python3.14; do
    if command -v "$_p" > /dev/null 2>&1 && "$_p" -B -c 'import numpy' > /dev/null 2>&1; then
      LADDER_PYTHON=$_p; break
    fi
  done
fi
# shellcheck source=tests/tools/runners/sandbox.sh
. "$RUNNERS/sandbox.sh"

# --- checks: each records a failure of the current case and goes on ---------------------------------------------
fail() { echo "FAIL $CASE: $*"; bad=1; }
status_is() { [ "$status" = "$1" ] || fail "exit status $status, expected $1"; }
has() { for _f; do [ -e "$SB/repo/$_f" ] || fail "missing $_f"; done; }
hasnt() { for _f; do [ ! -e "$SB/repo/$_f" ] || fail "unexpected $_f"; done; }
called() { grep -q -e "$1" "$SB/calls.log" || fail "no call matching /$1/"; }
not_called() { ! grep -q -e "$1" "$SB/calls.log" || fail "unexpected call matching /$1/"; }
said() { grep -q -e "$1" "$SB/out" || fail "output lacks /$1/"; }
in_file() { grep -q -e "$2" "$SB/repo/$1" 2>/dev/null || fail "$1 lacks /$2/"; }
not_in_file() { ! grep -q -e "$2" "$SB/repo/$1" 2>/dev/null || fail "$1 holds /$2/"; }
put() { mkdir -p "$SB/repo/$(dirname "$1")"; printf '%s\n' "${2:-x}" > "$SB/repo/$1"; }
kept() { [ -n "$(find "$SB/repo/$1" -type f 2>/dev/null)" ] || fail "$1 holds no file (expected kept)"; }
lines_in() {  # FILE N: FILE has N lines
  [ "$(wc -l < "$SB/repo/$1" 2>/dev/null | tr -d ' ')" = "$2" ] || fail "$1 has not $2 lines"
}
tensors() {  # DIR N: DIR holds N trained tensor files
  _n=$(find "$SB/repo/$1" -name '*.safetensors' 2>/dev/null | wc -l | tr -d ' ')
  [ "$_n" = "$2" ] || fail "$1 holds $_n tensor files, expected $2"
}
wd() {  # TOOL OUT: the work folder of TOOL for OUT, as work_dir of the sandbox's tools/lib.sh gives it
  (cd "$SB/repo" && . ./tools/lib.sh && work_dir "$1" "$2") || echo runs/no-work_dir-in-lib.sh
}
snap() {  # NAME: the folders and the checksums of the files of the repo copy, into $SB/NAME
  (cd "$SB/repo" && { find . -type d; find . -type f -exec cksum {} +; } | LC_ALL=C sort) > "$SB/$1"
}
busy_rerun() {  # SCRIPT [NAME=value...]: with the lock busy for the whole wait, exit 75, nothing run and nothing in
  # the repo copy written or deleted; then the same command again runs to the end (exit 0)
  snap before
  sb_run "$@" STANDIN_BUSY='hold*'
  status_is 75; snap after
  cmp -s "$SB/before" "$SB/after" \
    || fail "the busy run changed: $(diff "$SB/before" "$SB/after" | grep '^[<>]' | head -3 | tr '\n' ' ')"
  [ "$(cat "$SB/calls.log")" = "busy hold 9" ] \
    || fail "calls besides the busy lock: $(head -3 "$SB/calls.log" | tr '\n' ' ')"
  : > "$SB/calls.log"
  sb_run "$@"; status_is 0; called '^hold 9'
}
one_lock() { called '^hold 9'; not_called '^flock '; }  # the lock held once for the run, no lock per command
records() {  # DIR: commands.txt, exit_codes.txt and source_sha256.txt there, with no sandbox path; each job of
  # exit_codes.txt has its command in commands.txt
  for _f in commands.txt exit_codes.txt source_sha256.txt; do
    [ -s "$SB/repo/$1/$_f" ] || fail "$1/$_f missing or empty"
    ! grep -qF "$SB" "$SB/repo/$1/$_f" 2>/dev/null || fail "$1/$_f holds a path of the sandbox"
  done
  for _j in $(cut -d' ' -f1 "$SB/repo/$1/exit_codes.txt" 2>/dev/null); do
    grep -qF "$_j: " "$SB/repo/$1/commands.txt" || fail "$1/commands.txt has no command of job $_j"
  done
}
RUNNER_SCRIPTS="run.sh tools/release_check.sh tools/state_ladder.sh tools/text_finetune.sh tools/ten_edits.sh
  tools/recipe_v2.sh tools/full_model_step.sh tools/core_options_check.sh"
RECORD_FUNCS="input_check work_check work_free rec_start rec_end rec_cmd rec_exit rec_run rec_locked rec_do"
TAB=$(printf '\t')
LEGACY=91937f3826e6eaac9fa9cedc643bed17251480b5acde546cf0229fd388cdb1ab
DEFAULT=91f7795bdfc159589d005ad1995460a732bf7c050caf713a5043053174a0579c
F24='--frac 24 --res-frac 32 --grad-bits 32'

# --- the records and the block that writes them -------------------------------------------------------------------
records_block() {  # one implementation: tools/lib.sh defines each record function once, no runner script a copy
  for _f in $RECORD_FUNCS; do  # (what the functions do: tests/tools/lib/check_lib.sh, and every case here)
    _n=$(grep -c "^$_f() *{" "$SB/repo/tools/lib.sh") || :
    [ "$_n" = 1 ] || fail "tools/lib.sh defines $_f() $_n times, not once"
    for _s in $RUNNER_SCRIPTS; do
      ! grep -q "^[[:space:]]*$_f() *{" "$SB/repo/$_s" || fail "$_s defines $_f() itself, not tools/lib.sh's"
    done
  done
  for _s in $RUNNER_SCRIPTS; do
    ! grep -q '^# --- shared block' "$SB/repo/$_s" || fail "$_s still holds a copy of the shared block"
    grep -q '^\. \./tools/lib\.sh$' "$SB/repo/$_s" || fail "$_s does not source tools/lib.sh"
  done
}
records_run() {  # run.sh RELEASE=1 and the release check it starts append to one set of records in OUT
  sb_run run.sh RELEASE=1; status_is 0; records results/tinyllama
  for _j in check_core train release_check hash_check generate.untrained patch.int generate.int-trained code_moves
  do in_file results/tinyllama/exit_codes.txt "^$_j 0$"; done
  in_file results/tinyllama/commands.txt '^# run.sh '; in_file results/tinyllama/commands.txt '^# release_check.sh '
  in_file results/tinyllama/commands.txt '^train: python3 finetune.py --model <MODEL_TINYLLAMA> '
  in_file results/tinyllama/commands.txt '<RELEASE_DIR>/tools/generate.py <RELEASE_MGWI> '
  in_file results/tinyllama/source_sha256.txt ' tools/state_ladder.py$'
}

# --- run.sh ------------------------------------------------------------------------------------------------------
run_ok() {
  sb_run run.sh
  status_is 0; has results/tinyllama/results.json results/tinyllama/log.txt results/tinyllama/check_core.log
  has results/tinyllama/check_core.json; records results/tinyllama; one_lock
  W=$(wd run results/tinyllama); tensors "$W" 4; in_file "$W/.out" '^results/tinyllama$'
  in_file results/tinyllama/results.json "$DEFAULT"; not_in_file results/tinyllama/log.txt UserWarning
  called "^finetune.py.*--save-trained $W"
}
run_legacy() { sb_run run.sh CORE=--legacy; status_is 0; in_file results/tinyllama/results.json "$LEGACY"
  called '^tools/check_core.py.* --legacy$'; called '^finetune.py.* --legacy$'; }
run_train_fails() {
  sb_run run.sh STANDIN_FAIL='1 finetune.py*'
  status_is 1; has results/tinyllama/log.txt; in_file results/tinyllama/log.txt 'fails on demand'
}
run_check_fails() {
  sb_run run.sh STANDIN_FAIL='1 tools/check_core.py*'
  status_is 1; has results/tinyllama/check_core.log; not_called '^finetune.py'; hasnt "$(wd run results/tinyllama)"
}
run_busy() { busy_rerun run.sh; }
run_bad_core() { sb_run run.sh 'CORE=--legacy --frac 20'; status_is 2; hasnt results/tinyllama; not_called .; }
run_used_out() {
  put results/tinyllama/results.json '{}'
  sb_run run.sh; status_is 2; not_called .; hasnt results/tinyllama/log.txt
}
run_trained_given() { sb_run run.sh TRAINED=runs/trained; status_is 2; not_called .; hasnt results/tinyllama; }
run_work() {  # its work folder: another OUT's or holding files refused; holding only this OUT's .out reused
  W=$(wd run results/tinyllama)
  put "$W/.out" results/other; sb_run run.sh; status_is 2; not_called .; hasnt results/tinyllama
  put "$W/.out" results/tinyllama; put "$W/a.int.exported.safetensors"
  sb_run run.sh; status_is 2; not_called .; hasnt results/tinyllama
  rm -f "${SB:?}/repo/${W:?}/a.int.exported.safetensors"
  sb_run run.sh; status_is 0; tensors "$W" 4
}
run_release() {  # RELEASE=1: the release check of OUT, then (KEEP=0) the tensors and the work folder deleted
  sb_run run.sh RELEASE=1
  status_is 0; lines_in results/tinyllama/release_answers.tsv 3; has results/tinyllama/code_moves.json
  has results/tinyllama/release_check.log results/tinyllama/release_patch.int.json
  hasnt "$(wd run results/tinyllama)" "$(wd release-check results/tinyllama)"; called '^tools/state_ladder.py --check '
}
run_release_keep() { sb_run run.sh RELEASE=1 KEEP=1; status_is 0; tensors "$(wd run results/tinyllama)" 4; }
run_release_rows() {
  sb_run run.sh RELEASE=1 STANDIN_FAIL='1 generate.py*int.mgwi*'
  status_is 3; tensors "$(wd run results/tinyllama)" 4
  in_file results/tinyllama/release_answers.tsv "int-trained${TAB}FAILED"
}
run_release_refused() {
  sb_run run.sh RELEASE=1 KEEP=2; status_is 2; not_called .; hasnt results/tinyllama
  sb_run run.sh RELEASE=2; status_is 2; not_called .; hasnt results/tinyllama
  mv "$SB/release/model.mgwi" "$SB/release/model.mgwi.away"
  sb_run run.sh RELEASE=1; status_is 2; not_called .; hasnt results/tinyllama
  mv "$SB/release/model.mgwi.away" "$SB/release/model.mgwi"
  put results/tinyllama/code_moves.json '{}'; sb_run run.sh RELEASE=1; status_is 2; not_called .
}

# --- tools/state_ladder.sh (the committed results/state-ladder is in the sandbox: a new OUT) -----------------------
L=results/ladder-new
ladder_ok() {
  sb_run tools/state_ladder.sh OUT=$L
  status_is 0; has $L/results.json $L/ladder.log $L/compare.log $L/summary.md; hasnt "$(wd state-ladder $L)"
  called '^finetune.py.*--sweep'; called '^tools/state_ladder.py'; one_lock; records $L
  in_file $L/results.json "$LEGACY"; not_in_file $L/ladder.log UserWarning
}
ladder_setting_fails() {
  sb_run tools/state_ladder.sh OUT=$L STANDIN_FAIL='3 finetune.py*--name S3 *'
  status_is 3; called '^tools/state_ladder.py'; hasnt "$(wd state-ladder $L)"
  said '^state_ladder.sh: finished, but some settings failed: failed settings (1 of [0-9]*): S3$'
}
ladder_below_bar() {  # exit 3 of tools/state_ladder.py: the reason is its own message, wherever the log has it (its
  # stderr line comes before the stdout summary, which ends with a blank line)
  sb_run tools/state_ladder.sh OUT=$L STANDIN_FAIL='3 tools/state_ladder.py*'
  status_is 3; hasnt "$(wd state-ladder $L)"; said '^state_ladder.sh: finished, but below the bar: S9$'
  ! grep -q '^state_ladder.sh: finished, but *$' "$SB/out" || fail "finished, but with no reason"
}
ladder_sweep_fails() {
  sb_run tools/state_ladder.sh OUT=$L STANDIN_FAIL='1 finetune.py*--name S2 *'
  status_is 1; not_called '^tools/state_ladder.py'; kept "$(wd state-ladder $L)"
  in_file $L/ladder.log 'fails on demand'
}
ladder_compare_fails() {
  sb_run tools/state_ladder.sh OUT=$L STANDIN_FAIL='1 tools/state_ladder.py*'
  status_is 1; kept "$(wd state-ladder $L)"; has $L/compare.log
}
ladder_busy() { busy_rerun tools/state_ladder.sh OUT=$L; }
ladder_bad_core() { sb_run tools/state_ladder.sh OUT=$L "CORE=$F24"; status_is 2; not_called .; hasnt $L; }
ladder_used_out() { sb_run tools/state_ladder.sh; status_is 2; not_called .; hasnt results/state-ladder/ladder.log; }
ladder_work_given() { sb_run tools/state_ladder.sh OUT=$L WORK=runs/x; status_is 2; not_called .; hasnt $L; }
ladder_py() {  # tools/state_ladder.py as the sandbox has it, on small trained files (state_ladder_cases.py, numpy):
  # the release rule, a failed run, the recorded hashes, --check
  [ -n "$LADDER_PYTHON" ] || { fail "needs a Python with numpy (set LADDER_PYTHON)"; return 0; }
  status=0
  TMPDIR="$SB/tmp" "$LADDER_PYTHON" -B "$RUNNERS/state_ladder_cases.py" --tool "$SB/repo/tools/state_ladder.py" \
    > "$SB/out" 2>&1 || status=$?
  status_is 0; said '^state_ladder_cases: all [0-9]* passed$'
}
ladder_used_work() {
  put "$(wd state-ladder $L)/S1.int.master.safetensors"
  sb_run tools/state_ladder.sh OUT=$L; status_is 2; not_called .; hasnt $L
}

# --- tools/text_finetune.sh -----------------------------------------------------------------------------------------
T=results/text-new
text_ok() {
  sb_run tools/text_finetune.sh OUT=$T
  status_is 0; has $T/summary.md $T/summary.json $T/text.fp.json $T/text.int.json $T/codes_compare.json
  has $T/probe.x7.log $T/probe.x8.log $T/fp.log $T/int.log; hasnt "$(wd text-finetune $T)"; records $T; one_lock
  said 'extra_bits 7'; in_file $T/text.int.json "$DEFAULT"; not_in_file $T/int.log UserWarning
  for _a in fp int; do  # the record's keys as the real finetune.py --text writes them (args, release_float)
    in_file $T/text.$_a.json '^ "args": {$'; in_file $T/text.$_a.json "^  \"arm\": \"$_a\",\$"
    in_file $T/text.$_a.json '^ "release_float": false,$'
  done
}
text_legacy_state() {
  sb_run tools/text_finetune.sh OUT=$T EXTRA=7 CORE=--legacy 'INT_ARGS=--state act=32 --release-float'
  status_is 0; not_called 'extra-bits 8'; called '^finetune.py.*--arm int.*--state act=32 --release-float --legacy$'
  in_file $T/text.int.json '^ "release_float": true,$'; in_file $T/text.int.json '^  "legacy": "True",$'
  in_file $T/text.int.json '^  "state": "act=32",$'
}
text_probe_fails() {
  sb_run tools/text_finetune.sh OUT=$T STANDIN_FAIL='1 finetune.py*--extra-bits 7 *'
  status_is 1; not_called '^finetune.py.*--arm int'; kept "$(wd text-finetune $T)"; hasnt $T/summary.json
}
text_int_retry() {
  sb_run tools/text_finetune.sh OUT=$T EXTRA=7 STANDIN_FAIL='1 finetune.py*--arm int --train all@all --windows 8 *'
  status_is 3; said 'finished, but'; called '^finetune.py.*--arm fp --train all@all --windows 6 '
  has $T/int.w8.failed.log $T/fp.all_all.w8.log $T/summary.json; hasnt "$(wd text-finetune $T)"
}
text_int_fails() {
  sb_run tools/text_finetune.sh OUT=$T EXTRA=7 STANDIN_FAIL='1 finetune.py*--arm int *'
  status_is 1; has $T/summary.md; kept "$(wd text-finetune $T)"; called '--arm int --train mlp@all --windows 6 '
}
text_compare_fails() {
  sb_run tools/text_finetune.sh OUT=$T EXTRA=7 STANDIN_FAIL='1 -c:codes*'
  status_is 1; kept "$(wd text-finetune $T)/codes"
}
text_busy() { busy_rerun tools/text_finetune.sh OUT=$T EXTRA=7; }
text_summary_fails() {
  sb_run tools/text_finetune.sh OUT=$T EXTRA=7 STANDIN_FAIL='1 tools/summarize_text.py*'
  status_is 1; kept "$(wd text-finetune $T)"
}
text_eval() {  # EVAL: the held-out loss every EVAL steps, and the probe reads it at 0, EVAL and 2*EVAL
  sb_run tools/text_finetune.sh OUT=$T STEPS=8 EVAL=4 PROBE_STEPS=8
  status_is 0; called '^finetune.py.*--steps 8 --eval-every 4 '
  sb_run tools/text_finetune.sh OUT=results/t2 EVAL=0 EXTRA=7; status_is 2; hasnt results/t2
  sb_run tools/text_finetune.sh OUT=results/t2 EVAL=x EXTRA=7; status_is 2; hasnt results/t2
  sb_run tools/text_finetune.sh OUT=results/t2 PROBE_STEPS=19; status_is 2; hasnt results/t2
  sb_run tools/text_finetune.sh OUT=results/t2 PROBE_STEPS=19 EXTRA=7; status_is 0
}
text_bad_args() {
  sb_run tools/text_finetune.sh OUT=$T 'CORE=--frac 20 --legacy'; status_is 2; not_called .; hasnt $T
  sb_run tools/text_finetune.sh OUT=$T CORE=--legacy 'INT_ARGS=--frac 24'; status_is 2; not_called .; hasnt $T
  sb_run tools/text_finetune.sh OUT=$T TEXT=/nonexistent/text.txt; status_is 2; not_called .; hasnt $T
  sb_run tools/text_finetune.sh OUT=$T WORK=runs/x; status_is 2; not_called .; hasnt $T
}
text_used_out() { put $T/summary.json '{}'; sb_run tools/text_finetune.sh OUT=$T; status_is 2; not_called .; }

# --- tools/ten_edits.sh -----------------------------------------------------------------------------------------------
E=results/edits-new
edits_ok() {
  sb_run tools/ten_edits.sh OUT=$E 'EDITS=capital author planet'
  status_is 0; has $E/capital/results.json $E/planet/log.txt $E/summary.md; in_file $E/summary.md 'author'
  called '^finetune.py.*--name capital .*--tau-edit 0.9 .*--deadzone-q8 8192'; one_lock; records $E
  in_file $E/capital/results.json "$DEFAULT"; not_in_file $E/capital/log.txt UserWarning
}
edits_legacy() { sb_run tools/ten_edits.sh OUT=$E EDITS=capital CORE=--legacy; status_is 0
  in_file $E/capital/results.json "$LEGACY"; }
edits_one_fails() {
  sb_run tools/ten_edits.sh OUT=$E 'EDITS=capital author planet' STANDIN_FAIL='1 finetune.py*--name author *'
  status_is 3; in_file $E/summary.md 'Failed edits.* author'; has $E/planet/results.json
}
edits_all_fail() {
  sb_run tools/ten_edits.sh OUT=$E 'EDITS=capital author' STANDIN_FAIL='1 finetune.py*'
  status_is 1; has $E/summary.md
}
edits_busy() { busy_rerun tools/ten_edits.sh OUT=$E 'EDITS=capital author planet'; }
edits_deadline() {
  sb_run tools/ten_edits.sh OUT=$E 'EDITS=capital author' DEADLINE=0000
  status_is 3; not_called finetune.py; in_file $E/summary.md 'Not started.* capital author'
}
edits_summary_fails() {
  sb_run tools/ten_edits.sh OUT=$E EDITS=capital STANDIN_FAIL='1 tools/summarize_edits.py*'
  status_is 1; hasnt $E/summary.md $E/summary.md.new
}
edits_refused() {
  sb_run tools/ten_edits.sh OUT=$E 'CORE=--legacy --frac 24'; status_is 2; not_called .; hasnt $E
  sb_run tools/ten_edits.sh OUT=$E TAU=0.5; status_is 2; not_called .
  sb_run tools/ten_edits.sh OUT=$E EDITS=nosuch; status_is 2; not_called .
  sb_run tools/ten_edits.sh OUT=$E DEADLINE=25h; status_is 2; not_called .
  put $E/author/log.txt; sb_run tools/ten_edits.sh OUT=$E; status_is 2; not_called .
}

# --- tools/full_model_step.sh ---------------------------------------------------------------------------------------
M=results/fms
fms_ok() {
  sb_run tools/full_model_step.sh OUT=$M
  status_is 0; has $M/full_model_step.json $M/full_model_step.fp.all_all.log $M/full_model_step.int.all_all.log
  in_file $M/full_model_step.json '"exit_status": 0'; hasnt "$(wd full-model-step $M)"; records $M; one_lock
  called '^finetune.py.*--arm int --train all@all'; not_called '^finetune.py.*--arm fp.*--frac'
}
fms_legacy() { sb_run tools/full_model_step.sh OUT=$M CORE=--legacy; status_is 0
  in_file $M/full_model_step.json '"core_flags": "--legacy"'; called '^finetune.py.*--arm int.* --legacy$'; }
fms_fallback() {
  sb_run tools/full_model_step.sh OUT=$M STANDIN_FAIL='1 finetune.py*--arm int --train all@all *'
  status_is 3; in_file $M/full_model_step.json '"exit_status": 1'; has $M/full_model_step.int.mlp_all.log
  hasnt "$(wd full-model-step $M)"
}
fms_both_fail() {
  sb_run tools/full_model_step.sh OUT=$M STANDIN_FAIL='1 finetune.py*'
  status_is 1; in_file $M/full_model_step.json '"ok": false'; kept "$(wd full-model-step $M)"
}
fms_busy() { busy_rerun tools/full_model_step.sh OUT=$M; }
fms_json_only() {  # JSON_ONLY=1 writes the JSON again from the work folder of OUT, runs nothing and keeps the folder
  sb_run tools/full_model_step.sh OUT=$M STANDIN_FAIL='1 finetune.py*'; status_is 1
  rm -f "${SB:?}/repo/$M/full_model_step.json"; : > "$SB/calls.log"
  sb_run tools/full_model_step.sh OUT=$M JSON_ONLY=1
  status_is 0; in_file $M/full_model_step.json '"exit_status": 1'; kept "$(wd full-model-step $M)"
  not_called '^finetune.py'
}
fms_refused() {
  sb_run tools/full_model_step.sh OUT=$M 'CORE=--frac'; status_is 2; not_called .; hasnt $M
  sb_run tools/full_model_step.sh OUT=$M JSON_ONLY=1; status_is 2; hasnt $M
  sb_run tools/full_model_step.sh OUT=$M JSON_ONLY=2; status_is 2; hasnt $M
  sb_run tools/full_model_step.sh OUT=$M WORK=runs; status_is 2; hasnt $M
  put $M/full_model_step.json '{}'; sb_run tools/full_model_step.sh OUT=$M; status_is 2; not_called .
}

# --- tools/release_check.sh (on run.sh's OUT and tensors) -------------------------------------------------------------
R=results/tinyllama
rc_setup() {  # [NAME=value...]: run.sh without the release check; RW its work folder, RCW the release check's
  sb_run run.sh "$@"; status_is 0; RW=$(wd run $R); RCW=$(wd release-check $R); : > "$SB/calls.log"
}
rc_ok() {
  rc_setup; sb_run tools/release_check.sh
  status_is 0; lines_in $R/release_answers.tsv 3; has $R/code_moves.json $R/release_patch.int.json
  has $R/release_patch.fp.json; hasnt $R/code_moves.json.new "$RCW"; tensors "$RW" 4; one_lock
  called '^tools/state_ladder.py --check '; called '^tools/code_moves.py .*--extra-bits 0 '
  in_file $R/exit_codes.txt '^hash_check 0$'; records $R
}
rc_record() {  # the names and the extra bits come from OUT/results.json; other tensor files are not touched
  rc_setup EXTRA=5; put "$RW/other.int.master.safetensors"; put "$RW/other.int.exported.safetensors"
  sb_run tools/release_check.sh
  status_is 0; called '^tools/code_moves.py .*--extra-bits 5 '; not_called 'other\.int'; tensors "$RW" 6
}
rc_hash() {  # a tensor file that is not the one the record names, or missing: refused, nothing written
  rc_setup
  f=$(cd "$SB/repo" && find "$RW" -name '*.int.exported.safetensors' 2>/dev/null)
  [ -n "$f" ] || { fail "no integer tensor file in $RW"; return 0; }
  printf 'other tensors\n' > "$SB/repo/$f"
  sb_run tools/release_check.sh; status_is 2; not_called patch_mgwi; hasnt $R/release_answers.tsv "$RCW"
  not_in_file $R/commands.txt '^# release_check.sh'
  rm -f "${SB:?}/repo/${f:?}"
  sb_run tools/release_check.sh; status_is 2; hasnt $R/release_answers.tsv "$RCW"
}
edit_record() {  # FILE PYTHON: runs the Python statements PYTHON on d, the JSON of $SB/repo/FILE, and writes it
  "$STANDIN_PYTHON" -B -c 'import json, sys
d = json.load(open(sys.argv[1]))
exec(sys.argv[2])
json.dump(d, open(sys.argv[1], "w"))' "$SB/repo/$1" "$2" || fail "could not edit $1"
}
rc_one_arm() {  # the record of a run of one arm (no exported hash recorded): refused, and the message says why
  rc_setup
  edit_record $R/results.json 'r = d["runs"][0]; r.pop("compare", None); r["arms"].pop("fp", None)'
  sb_run tools/release_check.sh
  status_is 2; said 'one arm'; not_called .; hasnt $R/release_answers.tsv "$RCW"; tensors "$RW" 4
}
rc_reread() {  # the record is read again under the lock: a record replaced during the wait gives the extra bits
  rc_setup
  cp "$SB/repo/$R/results.json" "$SB/record.new"
  edit_record ../record.new 'd["runs"][0]["args"]["extra_bits"] = 5'
  sb_run tools/release_check.sh "STANDIN_ON_HOLD=cp '$SB/record.new' $R/results.json"
  status_is 0; called '^tools/code_moves.py .*--extra-bits 5 '; not_called '^tools/code_moves.py .*--extra-bits 0 '
}
rc_generate_fails() {
  rc_setup; sb_run tools/release_check.sh STANDIN_FAIL='1 generate.py*int.mgwi*'
  status_is 3; in_file $R/release_answers.tsv "int-trained${TAB}FAILED"; tensors "$RW" 4; hasnt "$RCW"
}
rc_patch_fails() {
  rc_setup; sb_run tools/release_check.sh STANDIN_FAIL='1 tools/patch_mgwi.py*'
  status_is 3; in_file $R/release_answers.tsv "fp-trained${TAB}FAILED (patch"; tensors "$RW" 4
}
rc_moves_fails() {
  rc_setup; sb_run tools/release_check.sh STANDIN_FAIL='1 tools/code_moves.py*'
  status_is 1; hasnt $R/code_moves.json $R/code_moves.json.new "$RCW"; tensors "$RW" 4
}
rc_busy() { rc_setup; busy_rerun tools/release_check.sh; }
rc_work() {  # its work folder: another OUT's or holding files refused; holding only this OUT's .out reused
  rc_setup
  put "$RCW/.out" results/other; sb_run tools/release_check.sh; status_is 2; said 'another output'
  put "$RCW/.out" $R; put "$RCW/int.mgwi"; sb_run tools/release_check.sh; status_is 2; said 'earlier run'
  not_called .; hasnt $R/release_answers.tsv
  rm -f "${SB:?}/repo/${RCW:?}/int.mgwi"; sb_run tools/release_check.sh; status_is 0; hasnt "$RCW"
}
rc_refused() {
  sb_run tools/release_check.sh; status_is 2; not_called .; hasnt $R
  rc_setup
  sb_run tools/release_check.sh KEEP=1; status_is 2
  sb_run tools/release_check.sh KEEP=0; status_is 2
  sb_run tools/release_check.sh EXTRA=3; status_is 2
  put $R/code_moves.json '{}'; sb_run tools/release_check.sh; status_is 2
  not_called .; hasnt $R/release_answers.tsv; tensors "$RW" 4
}

# --- tools/recipe_v2.sh -----------------------------------------------------------------------------------------------
S=results/sweep-new F=results/v2-new
FINAL="PHASE=final TRAIN=mlp@14 TAU=0.9 DZV=8192 FINAL_OUT=$F"
v2_a_then_b() {
  sb_run tools/recipe_v2.sh PHASE=a SWEEP_OUT=$S
  status_is 0; has $S/a/results.json $S/a/pick.json $S/a/pick.md $S/a/sweep.log; called '^finetune.py.*--sweep'
  sb_run tools/recipe_v2.sh PHASE=b SWEEP_OUT=$S 'LAYERS=8 14'
  status_is 0; has $S/b/results.json $S/b/sweep.txt $S/pick.json $S/pick.md; in_file $S/b/sweep.txt B_mlp8_t0.5
  records $S; in_file $S/commands.txt '^# recipe_v2.sh PHASE=a '; in_file $S/commands.txt '^# recipe_v2.sh PHASE=b '
}
v2_a_setting_fails() {
  sb_run tools/recipe_v2.sh PHASE=a SWEEP_OUT=$S STANDIN_FAIL='3 finetune.py*--name A_mlp11 *'
  status_is 3; has $S/a/pick.json; said 'some settings failed'
}
v2_a_fails() {
  sb_run tools/recipe_v2.sh PHASE=a SWEEP_OUT=$S STANDIN_FAIL='1 finetune.py*--name A_mlp11 *'
  status_is 1; hasnt $S/a/pick.json; not_called pick_v2
}
v2_a_busy() { busy_rerun tools/recipe_v2.sh PHASE=a SWEEP_OUT=$S; }
v2_pick_fails() {
  sb_run tools/recipe_v2.sh PHASE=a SWEEP_OUT=$S STANDIN_FAIL='1 tools/pick_v2.py*'
  status_is 1; hasnt $S/a/pick.md $S/a/pick.md.new
}
v2_final_ok() {
  # shellcheck disable=SC2086  # FINAL is words on purpose
  sb_run tools/recipe_v2.sh $FINAL STATE=act=32
  status_is 0; has $F/results.json $F/final.log $F/release_check.log $F/release_answers.tsv $F/code_moves.json
  has $F/summary.md $F/state/results.json $F/controls/vs_int.json $F/controls/fp32_vs_fp64.json $F/controls/summary.md
  hasnt "$(wd recipe-v2 $F)" "$(wd release-check $F)"; in_file $F/results.json "$DEFAULT"; one_lock; records $F
  called "^finetune.py.*--name replay .*--replay-gate $(wd recipe-v2 $F)/gate.int.pt"
  called '^tools/compare_trained.py .*narrow2.int.master.safetensors .*--record '
  in_file $F/exit_codes.txt '^compare.vs_int 0$'; in_file $F/exit_codes.txt '^hash_check 0$'
}
v2_final_legacy_keep() {
  # shellcheck disable=SC2086
  sb_run tools/recipe_v2.sh $FINAL CORE=--legacy CONTROLS=0 KEEP=1
  status_is 0; in_file $F/results.json "$LEGACY"; kept "$(wd recipe-v2 $F)"; hasnt $F/controls
}
v2_final_main_fails() {
  # shellcheck disable=SC2086
  sb_run tools/recipe_v2.sh $FINAL STANDIN_FAIL='1 finetune.py*--arm both*'
  status_is 1; not_called generate.py; not_called summarize_run; hasnt $F/controls
}
v2_final_release_rows() {
  # shellcheck disable=SC2086
  sb_run tools/recipe_v2.sh $FINAL STANDIN_FAIL='1 generate.py*int.mgwi*'
  status_is 3; kept "$(wd recipe-v2 $F)"; has $F/controls/summary.md; said 'release check: some rows failed'
}
v2_final_control_fails() {
  # shellcheck disable=SC2086
  sb_run tools/recipe_v2.sh $FINAL STANDIN_FAIL='1 finetune.py*--name fp64 *'
  status_is 1; kept "$(wd recipe-v2 $F)"; said 'control fp64'
}
# shellcheck disable=SC2086
v2_final_busy() { busy_rerun tools/recipe_v2.sh $FINAL; }
v2_refused() {
  sb_run tools/recipe_v2.sh PHASE=final TRAIN=mlp@14; status_is 2; not_called .
  sb_run tools/recipe_v2.sh PHASE=c; status_is 2; not_called .
  sb_run tools/recipe_v2.sh PHASE=b SWEEP_OUT=$S; status_is 2; not_called .
  # shellcheck disable=SC2086
  sb_run tools/recipe_v2.sh $FINAL 'CORE=--legacy --grad-bits 32'; status_is 2; not_called .; hasnt $F
  # shellcheck disable=SC2086
  sb_run tools/recipe_v2.sh $FINAL TRAINED=../trained; status_is 2; not_called .; hasnt $F
  # shellcheck disable=SC2086
  sb_run tools/recipe_v2.sh $FINAL WORK=runs/x; status_is 2; not_called .; hasnt $F
  put "$(wd recipe-v2 $F)/gate.int.pt"
  # shellcheck disable=SC2086
  sb_run tools/recipe_v2.sh $FINAL; status_is 2; not_called .; hasnt $F
}

# --- tools/core_options_check.sh -----------------------------------------------------------------------------------
C=results/cc
core_ok() {
  sb_run tools/core_options_check.sh OUT=$C 'PHASES=a b c p t'
  status_is 0; has $C/selftest.json $C/regression-legacy/results.json $C/regression-default-profile/log.txt
  has $C/check.smol135.legacy.json $C/check.tinyllama.default.json $C/probe.smol135.default.json
  has $C/tail.tinyllama.json; records $C; one_lock
  said "legacy.*$LEGACY"; said "$DEFAULT"; called '^tools/check_core.py.*--frac 24 --res-frac 32 --grad-bits 32'
  sb_run tools/core_options_check.sh OUT=$C PHASES=c CHECK_TRAINS=all@15,all@28 CHECK_MODELS=smol135
  status_is 0; has $C/check.smol135.legacy.all@15+all@28.json
  "$STANDIN_PYTHON" -B "$SB/repo/tools/summarize_core_options.py" "$SB/repo/$C" > /dev/null 2>&1 \
    || fail "summarize_core_options.py does not read $C"
}
core_skew() {
  sb_run tools/core_options_check.sh OUT=$C PHASES=b STANDIN_SKEW='*--attn f64*'
  status_is 3; said 'regression hashes'
}
core_expect_wrong() {
  sb_run tools/core_options_check.sh OUT=$C PHASES=b "EXPECT=legacy=$DEFAULT|default=$DEFAULT"
  status_is 3
  sb_run tools/core_options_check.sh OUT=results/cc2 PHASES=b "EXPECT=legacy=$LEGACY|default=$DEFAULT"
  status_is 0
}
core_selftest_fails() {
  sb_run tools/core_options_check.sh OUT=$C 'PHASES=a c' STANDIN_FAIL='1 -c:selftest*'
  status_is 1; has $C/check.smol135.legacy.json
}
core_regression_fails() {
  sb_run tools/core_options_check.sh OUT=$C PHASES=b STANDIN_FAIL='1 finetune.py*--no-prefix*'
  status_is 3; has $C/regression-default-profile/results.json
}
core_check_fails() {
  sb_run tools/core_options_check.sh OUT=$C 'PHASES=c t' STANDIN_FAIL='1 tools/check_core.py*smol135*'
  status_is 3; has $C/tail.smol135.json; said 'check_core smol135 legacy'
}
core_skips() {  # a skipped float64 reference: check_core exit 3, tail_mass exit 1; failed rows (3), files kept
  sb_run tools/core_options_check.sh OUT=$C 'PHASES=c t' STANDIN_SKIP='*smol135*'
  status_is 3; has $C/check.smol135.legacy.json $C/tail.smol135.json $C/check.tinyllama.default.json
  said 'smol135.*exit status 3'; said 'smol135.*exit status 1'
}
core_input_crash() {  # the input check itself crashes (intft/flags.py missing): exit 1, nothing run or written
  rm -f "${SB:?}/repo/intft/flags.py"
  sb_run tools/core_options_check.sh OUT=$C PHASES=b; status_is 1; not_called .; hasnt $C
}
core_busy() { busy_rerun tools/core_options_check.sh OUT=$C 'PHASES=c t'; }
core_ladder() {
  sb_run tools/state_ladder.sh CORE=--legacy OUT=results/ladder-ref; status_is 0
  sb_run tools/core_options_check.sh OUT=$C PHASES=l LADDER_REF=results/ladder-ref/results.json
  status_is 0; in_file $C/state-ladder/hashes.json '"all_equal": true'; hasnt "$(wd state-ladder $C/state-ladder)"
  called '^finetune.py.*--sweep.* --legacy$'; records $C
}
core_ladder_below_bar() {  # state_ladder.sh exit 3 (a state below its bar) is a note: the equal hashes decide (0)
  sb_run tools/state_ladder.sh CORE=--legacy OUT=results/ladder-ref; status_is 0
  sb_run tools/core_options_check.sh OUT=$C PHASES=l LADDER_REF=results/ladder-ref/results.json \
    STANDIN_FAIL='3 tools/state_ladder.py*'
  status_is 0; in_file $C/state-ladder/hashes.json '"all_equal": true'; said 'note: tools/state_ladder.sh exit 3'
}
core_ladder_differs() {
  sb_run tools/state_ladder.sh CORE=--legacy OUT=results/ladder-ref; status_is 0
  sb_run tools/core_options_check.sh OUT=$C PHASES=l LADDER_REF=results/ladder-ref/results.json \
    STANDIN_SKEW='*--name S3 *'
  status_is 3; in_file $C/state-ladder/hashes.json '"all_equal": false'
}
core_ladder_fails() {
  sb_run tools/core_options_check.sh OUT=$C PHASES=l STANDIN_FAIL='1 tools/state_ladder.py*'
  status_is 1; kept "$(wd state-ladder $C/state-ladder)"; hasnt $C/state-ladder/hashes.json
}
core_refused() {
  sb_run tools/core_options_check.sh OUT=$C PHASES=x; status_is 2; not_called .; hasnt $C
  sb_run tools/core_options_check.sh OUT=$C PHASES=b "EXPECT=$LEGACY"; status_is 2; not_called .; hasnt $C
  sb_run tools/core_options_check.sh OUT=$C PHASES=b 'REGRESSIONS=a=--legacy --frac 20'; status_is 2; hasnt $C
  sb_run tools/core_options_check.sh OUT=$C PHASES=b 'REGRESSIONS=a=|a=--legacy'; status_is 2; hasnt $C
  sb_run tools/core_options_check.sh OUT=$C PHASES=c CHECK_MODELS=nosuch; status_is 2; hasnt $C
  sb_run tools/core_options_check.sh OUT=$C PHASES=l LADDER_REF=nosuch.json; status_is 2; hasnt $C
  sb_run tools/core_options_check.sh OUT=$C PHASES=l LADDER_WORK=runs/x; status_is 2; not_called .; hasnt $C
  put $C/selftest.json '{}'; sb_run tools/core_options_check.sh OUT=$C 'PHASES=c a'; status_is 2; not_called .
}

# --- driver ------------------------------------------------------------------------------------------------------
CASES="records_block records_run
run_ok run_legacy run_train_fails run_check_fails run_busy run_bad_core run_used_out run_trained_given run_work
run_release run_release_keep run_release_rows run_release_refused
ladder_ok ladder_setting_fails ladder_below_bar ladder_sweep_fails ladder_compare_fails ladder_busy ladder_bad_core
ladder_used_out ladder_work_given ladder_used_work ladder_py
text_ok text_legacy_state text_probe_fails text_int_retry text_int_fails text_compare_fails text_busy
text_summary_fails text_eval text_bad_args text_used_out
edits_ok edits_legacy edits_one_fails edits_all_fail edits_busy edits_deadline edits_summary_fails edits_refused
fms_ok fms_legacy fms_fallback fms_both_fail fms_busy fms_json_only fms_refused
rc_ok rc_record rc_hash rc_one_arm rc_reread rc_generate_fails rc_patch_fails rc_moves_fails rc_busy rc_work rc_refused
v2_a_then_b v2_a_setting_fails v2_a_fails v2_a_busy v2_pick_fails v2_final_ok v2_final_legacy_keep
v2_final_main_fails v2_final_release_rows v2_final_control_fails v2_final_busy v2_refused
core_ok core_skew core_expect_wrong core_selftest_fails core_regression_fails core_check_fails
core_skips core_input_crash core_busy core_ladder core_ladder_below_bar core_ladder_differs core_ladder_fails
core_refused"
pick=
for c in $CASES; do
  if [ $# = 0 ]; then pick="$pick $c"; continue; fi
  for p; do case $c in "$p"*) pick="$pick $c"; break ;; esac; done
done
[ -n "$pick" ] || { echo "check_runners: no case matches: $*" >&2; exit 2; }
template_new
trap 'sandbox_free; template_free' EXIT
trap 'exit 1' HUP INT TERM
n=0; failed=0
for CASE in $pick; do
  bad=0; n=$((n + 1))
  sandbox_new
  # a case goes on past a failed command (set -e does not apply under ||); one that ends with a status fails
  "$CASE" || fail "the case ended with exit status $?"
  if [ "$bad" = 0 ]; then echo "ok   $CASE"; else
    failed=$((failed + 1)); [ ! -f "$SB/out" ] || tail -n 12 "$SB/out" | sed 's/^/    | /'
  fi
  sandbox_free
done
if [ "$failed" = 0 ]; then echo "check_runners: all $n passed"; exit 0; fi
echo "check_runners: $failed of $n failed"
exit 1
