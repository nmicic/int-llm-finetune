#!/bin/sh
# Checks of tools/lib.sh, the shared shell helpers of the tools, under the shell SH (sh by default; SH=dash is the
# GPU host's /bin/sh). Each case runs short scripts that source the library in a folder of its own, inside one new
# folder of TMPDIR, with the stand-in bin/flock first on PATH and an environment of their own (env -i): LOCK and
# PY_ENV of a throwaway configuration. No host, GPU, model or Python is used.
#   run_logged         rl_status rl_warnings
#   hold_lock          hold_once hold_busy hold_error hold_stray hold_not_ancestor hold_ended hold_ancestor
#   locked             locked_free locked_busy locked_held locked_stray
#   work_dir           work_dir_names
#   claim_work         claim_answers claim_failures
#   the record block   input_answers work_check_answers work_free_answers rec_start_appends rec_start_fails
#                      rec_end_change rec_cmd_quote rec_cmd_newline rec_cmd_paths rec_cmd_nested rec_run_log
#                      rec_locked_hold rec_do_plain
#   failures of files  rl_log_unwritable hold_unopenable (a log, the lock file that cannot be opened); and
#                      hold_ancestor_no_lock where the system shows a process's open files (Linux): an ancestor's
#                      process ID that was exported by hand does not count as the lock
#   the dash lines     shell_rerun: the two lines of docs/conventions.md before the first "set" that turns on e or
#                      u in every *.sh file of the repo, no EXIT trap in a shell script not named *.sh whose first
#                      line names sh, the rule itself on 23 scripts made in the sandbox (15 it must flag), and the
#                      lines run on a script that stops under its EXIT trap (as a file, with BASH_VERSION exported,
#                      fed on standard input; each run killed after 20 s)
#   open cases         none today (the list OPEN below: a case in it runs only when named in full)
#
#   sh tests/tools/lib/check_lib.sh [CASE-PREFIX...]
#   SH=dash sh tests/tools/lib/check_lib.sh
#   SH=dash sh tests/tools/lib/check_lib.sh hold_
#
# Arguments: run only the cases whose names start with one of these (default: every case but the open ones). An
#   open case runs only when it is named in full.
# Variables:
#   SH            the shell that runs the library (default sh; e.g. SH=dash)
#   LIB           the file checked (default: tools/lib.sh of this checkout), e.g. a copy made before a change
#   KEEP_SANDBOX  1: keep the sandbox and print where it is
#   TMPDIR        where the sandbox is made (its path must need no quoting in sh)
# Output: "ok   CASE" or "FAIL CASE: why" (then the last lines of the case's stdout and stderr); "note CASE: ..." when a
#   part of a case could not run; the last line "check_lib: all N passed" or "check_lib: F of N failed".
# Exit status: 0 every case passed; 1 a case failed, or the sandbox could not be made; 2 refused (SH not found, LIB
#   not a file, no case matches, a TMPDIR path that needs quoting).
# Only the sandbox is written: a folder made by mktemp -d and marked .check-lib-sandbox, deleted at the end file by
# file and then folder by folder (rmdir), only when it carries the marker.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
SH=${SH:-sh}
SH_BIN=$(command -v "$SH") || { echo "check_lib: SH=$SH: not found" >&2; exit 2; }
LIB=${LIB:-$REPO/tools/lib.sh}
[ -f "$LIB" ] || { echo "check_lib: LIB=$LIB is not a file" >&2; exit 2; }
LIB=$(cd "$(dirname "$LIB")" && pwd)/$(basename "$LIB")
PYENV='INTFT_PYENV=1 INTFT_PYENV2=two'
HOLD='hold 9 -E 75 -w 7200'
MARK=.check-lib-sandbox

# --- checks: each records a failure of the current case and goes on ---------------------------------------------
fail() { printf 'FAIL %s: %s\n' "$CASE" "$*"; bad=1; }
status_is() { [ "$status" = "$1" ] || fail "exit status $status, expected $1"; }
out_has() { grep -q -F -e "$1" "$W/out" || fail "stdout lacks '$1'"; }
out_lacks() { ! grep -q -F -e "$1" "$W/out" || fail "stdout holds '$1'"; }
err_has() { grep -q -F -e "$1" "$W/err" || fail "stderr lacks '$1'"; }
err_lacks() { ! grep -q -F -e "$1" "$W/err" || fail "stderr holds '$1'"; }
err_empty() { [ ! -s "$W/err" ] || fail "stderr is not empty: $(head -n 2 "$W/err")"; }
has() { [ -e "$W/$1" ] || fail "missing $1"; }
hasnt() { [ ! -e "$W/$1" ] || fail "unexpected $1"; }
file_has() { grep -q -F -e "$2" "$W/$1" 2>/dev/null || fail "$1 lacks '$2'"; }
file_lacks() { ! grep -q -F -e "$2" "$W/$1" 2>/dev/null || fail "$1 holds '$2'"; }
file_is() {  # FILE TEXT: FILE holds TEXT (and a final newline, or not)
  { [ -f "$W/$1" ] && [ "$(cat "$W/$1")" = "$2" ]; } \
    || fail "$1 holds [$(tr '\n' '|' < "$W/$1" 2>/dev/null)], expected [$(printf '%s' "$2" | tr '\n' '|')]"
}
log_is() {  # TEXT: the calls of the stand-in flock, one per line (none: '')
  [ "$(cat "$W/calls.log" 2>/dev/null)" = "$1" ] \
    || fail "flock calls [$(tr '\n' '|' < "$W/calls.log" 2>/dev/null)], expected [$(printf '%s' "$1" | tr '\n' '|')]"
}
nothing_written() {  # the case folder holds no file besides out, err, calls.log and the lock file
  _nw=$(cd "$W" && find . -type f ! -name out ! -name err ! -name calls.log ! -name lock | tr '\n' ' ')
  [ -z "$_nw" ] || fail "written: $_nw"
}
held_by_self() {  # stdout's line "held A B": INTFT_LOCK_HELD (A) is the process ID of the tool's shell (B)
  _h=$(sed -n 's/^held //p' "$W/out")
  { [ -n "$_h" ] && [ "${_h% *}" = "${_h#* }" ]; } || fail "INTFT_LOCK_HELD and the tool's process: '$_h'"
}

# lsh SCRIPT [NAME=value...]: SCRIPT run by SH in the case folder after "set -eu", a refuse of the runner scripts'
# kind (MESSAGE on stderr, exit 2) and ". LIB"; under env -i with PATH (the stand-in first), HOME (the case folder),
# TMPDIR, LOCK, PY_ENV, STANDIN_LOG, LIB, LSH (SH, for the script's own child shells) and the NAME=value words (a
# later word wins). Its stdout goes to $W/out, its stderr to $W/err, its exit status to $status.
lsh() {
  _scr=$1; shift
  status=0
  (cd "$W" && exec env -i PATH="$HERE/bin:$PATH" HOME="$W" TMPDIR="$W/tmp" LOCK="$W/lock" PY_ENV="$PYENV" \
    STANDIN_LOG="$W/calls.log" LIB="$LIB" LSH="$SH_BIN" "$@" "$SH_BIN" -c 'set -eu
refuse() { echo "refused: $*" >&2; exit 2; }
. "$LIB"
'"$_scr") > "$W/out" 2> "$W/err" || status=$?
}

# --- run_logged --------------------------------------------------------------------------------------------------
rl_status() {  # COMMAND's status; its stdout and stderr on the terminal and in LOG, whose folder is made; TMPDIR clean
  lsh 'st=0; run_logged a/b/step.log sh -c "echo one; echo two >&2; exit 3" || st=$?; echo "status $st"'
  status_is 0; out_has one; out_has two; out_has 'status 3'; file_is a/b/step.log "$(printf 'one\ntwo')"
  [ -z "$(ls -A "$W/tmp")" ] || fail "run_logged left $(ls -A "$W/tmp") in TMPDIR"
  lsh 'st=0; run_logged empty.log true || st=$?; echo "status $st"'
  status_is 0; out_has 'status 0'; has empty.log
  [ ! -s "$W/empty.log" ] || fail "empty.log is not empty"
}
rl_warnings() {  # Python's warning lines and the source line printed under each are left out, on screen and in LOG
  lsh 'run_logged w.log printf "%s\n" "x.py:12: UserWarning: drop 1" "  warnings.warn(drop 2)" "kept 1" \
    "/a/y.py:3: FutureWarning: drop 3" "kept 2, not indented" "no line number: UserWarning: kept 3" \
    "  kept 4, indented under a kept line"'
  status_is 0; out_lacks drop
  file_is w.log "$(printf '%s\n' 'kept 1' 'kept 2, not indented' 'no line number: UserWarning: kept 3' \
    '  kept 4, indented under a kept line')"
}
rl_log_is_folder() {  # the log's folder exists but LOG cannot be written (here: LOG is a folder). run_logged
  # must say so and return 1; with ": > LOG" dash ended the whole script there with its own status 2, because a
  # failed redirection on a special builtin exits the shell
  mkdir -p "$W/d/step.log"
  lsh 'st=0; run_logged d/step.log touch ran || st=$?; echo "status $st"'
  out_has 'status 1'; hasnt ran
}

rl_log_unwritable() {  # a LOG that cannot be made: COMMAND does not run and the status is 1 (it used to run, tee
  # failed, and run_logged returned COMMAND's 0, so the step looked done and had no log)
  : > "$W/f"
  lsh 'st=0; run_logged f/step.log touch ran || st=$?; echo "status $st"'
  out_has 'status 1'; hasnt ran
}

# --- hold_lock -----------------------------------------------------------------------------------------------------
hold_once() {  # one hold per invocation: a second hold_lock, a child tool and a grandchild take no lock of their own;
  # the lock file is opened for appending (never emptied); INTFT_LOCK_HELD is the tool's process ID
  printf 'keep\n' > "$W/lock"
  lsh 'hold_lock; hold_lock; echo "held $INTFT_LOCK_HELD $$"
"$LSH" -c "$CHILD"; "$LSH" -c "\"\$LSH\" -c \"\$CHILD\""; locked printenv INTFT_PYENV2' \
    'CHILD=. "$LIB"; hold_lock; locked printenv INTFT_PYENV'
  status_is 0; log_is "$HOLD"; file_is lock keep; held_by_self; out_has two
  [ "$(grep -c -x 1 "$W/out")" = 2 ] || fail "the child and the grandchild did not both run with PY_ENV"
}
hold_busy() {  # the lock stays busy for two hours: exit 75, the message, nothing written but the lock file
  lsh 'hold_lock; echo x > written.txt' STANDIN_BUSY=hold
  status_is 75; nothing_written; log_is "busy $HOLD"
  err_has 'the shared lock stayed busy for two hours: nothing ran, nothing was written'
}
hold_error() {  # flock fails otherwise: its status (not 75), no word of a busy lock, nothing written
  lsh 'hold_lock; echo x > written.txt' STANDIN_ERROR=1
  status_is 1; nothing_written; err_lacks 'two hours'
}
hold_stray() {  # an INTFT_LOCK_HELD that names no process ("1", text, empty, negative, digits and text) is ignored
  for _v in 1 yes '' -5 12abc; do
    rm -f "$W/calls.log"
    lsh 'hold_lock; echo "held $INTFT_LOCK_HELD $$"' "INTFT_LOCK_HELD=$_v"
    status_is 0; log_is "$HOLD"; held_by_self
  done
}
hold_not_ancestor() {  # the process ID of a running process that is not an ancestor (another tool's): lock taken
  sleep 60 & _p=$!
  lsh 'hold_lock; echo "held $INTFT_LOCK_HELD $$"' "INTFT_LOCK_HELD=$_p"
  kill "$_p" 2>/dev/null || :; wait "$_p" 2>/dev/null || :
  status_is 0; log_is "$HOLD"; held_by_self
}
hold_ended() {  # the process ID of a process that has ended: lock taken
  sh -c 'exit 0' & _p=$!
  wait "$_p" || :
  ! kill -0 "$_p" 2>/dev/null || fail "process $_p still runs"
  lsh 'hold_lock; echo "held $INTFT_LOCK_HELD $$"' "INTFT_LOCK_HELD=$_p"
  status_is 0; log_is "$HOLD"; held_by_self
}
hold_ancestor() {  # an ancestor that holds the lock as hold_lock leaves it (this check, with descriptor 9 open on
  # the lock file) and its process ID in INTFT_LOCK_HELD: held, so no lock is taken and locked adds PY_ENV
  exec 9>> "$W/lock"
  lsh 'hold_lock; locked printenv INTFT_PYENV2; echo "held $INTFT_LOCK_HELD"' "INTFT_LOCK_HELD=$$"
  exec 9>&-
  status_is 0; log_is ''; out_has two; out_has "held $$"
}
hold_ancestor_no_lock() {  # an ancestor's process ID exported by hand: the ancestor does not have the lock file
  # open. Where the system shows a process's open files (/proc/PID/fd) that is seen and the tool takes the lock
  # itself; elsewhere (macOS) the process ID of an ancestor is all that can be checked, and it counts
  lsh 'hold_lock; echo "held $INTFT_LOCK_HELD $$"' "INTFT_LOCK_HELD=$$"
  status_is 0
  if [ -d "/proc/$$/fd" ]; then
    log_is "$HOLD"; held_by_self
  else
    log_is ''; out_has "held $$ "
  fi
}
hold_unopenable() {  # a lock file that cannot be opened (no such folder): exit 1, the path named, nothing
  # written (the shell's own redirection error used to end the tool, under dash with 2, a refusal's status)
  lsh 'hold_lock; echo x > written.txt' "LOCK=$W/no/such/lock"
  status_is 1; nothing_written; err_has "$W/no/such/lock"
}

# --- locked --------------------------------------------------------------------------------------------------------
locked_free() {  # without hold_lock: COMMAND under "flock -E 75 -w 7200 LOCK" with PY_ENV, its status returned
  lsh 'locked printenv INTFT_PYENV2; st=0; locked sh -c "exit 5" || st=$?; echo "status $st"'
  status_is 0; out_has two; out_has 'status 5'
  log_is "$(printf '%s\n' "file $W/lock -E 75 -w 7200: env $PYENV printenv INTFT_PYENV2" \
    "file $W/lock -E 75 -w 7200: env $PYENV sh -c exit 5")"
}
locked_busy() {  # the lock stays busy: 75, COMMAND not run
  lsh 'st=0; locked touch ran || st=$?; echo "status $st"' STANDIN_BUSY=file
  status_is 0; out_has 'status 75'; hasnt ran; log_is "busy file $W/lock -E 75 -w 7200: env $PYENV touch ran"
}
locked_held() {  # under hold_lock: PY_ENV only, no second lock
  lsh 'hold_lock; locked printenv INTFT_PYENV2'
  status_is 0; out_has two; log_is "$HOLD"
}
locked_stray() {  # a stray INTFT_LOCK_HELD=1 without hold_lock: the lock is taken for the command
  lsh 'locked true' INTFT_LOCK_HELD=1
  status_is 0; log_is "file $W/lock -E 75 -w 7200: env $PYENV true"
}

# --- work_dir and claim_work ---------------------------------------------------------------------------------------
work_dir_names() {  # one folder per OUT, one level under runs/TOOL: no two OUT share one, an OUT keeps its own
  lsh 'for o in a.b a_b results/x results_x "results/x y" results/x_y "" .. results/x; do work_dir t "$o"; done
work_dir u results/x'
  status_is 0
  [ "$(wc -l < "$W/out" | tr -d ' ')" = 10 ] || fail "$(wc -l < "$W/out" | tr -d ' ') lines, expected 10"
  [ "$(sed -n 3p "$W/out")" = "$(sed -n 9p "$W/out")" ] || fail "results/x got two folders"
  _d=$(sed 9d "$W/out" | LC_ALL=C sort | uniq -d)
  [ -z "$_d" ] || fail "two OUT share $_d"
  _b=$(grep -v -E '^runs/[tu]/[A-Za-z0-9._-]*\.[0-9]+$' "$W/out") || :
  [ -z "$_b" ] || fail "not one safe folder under runs/TOOL: $_b"
  _s=$(sed -n '1p;5p' "$W/out" | sed 's/\.[0-9]*$//' | tr '\n' ' ')
  [ "$_s" = "runs/t/a.b runs/t/results_x_y " ] || fail "made safe as '$_s'"
}
claim_answers() {  # made now: 0 and .out; made for the same OUT before: 1; another OUT's, or without .out: exit 2
  lsh 'claim_work runs/t/x.1 results/x && echo "first 0"; st=0; claim_work runs/t/x.1 results/x || st=$?
echo "again $st"'
  status_is 0; out_has 'first 0'; out_has 'again 1'; file_is runs/t/x.1/.out results/x
  lsh 'claim_work runs/t/x.1 results/y; echo went on'
  status_is 2; out_lacks 'went on'; file_is runs/t/x.1/.out results/x
  err_has 'runs/t/x.1 is the work folder of another output (results/x): refused'
  mkdir -p "$W/runs/t/bare"
  lsh 'claim_work runs/t/bare results/x; echo went on'
  status_is 2; out_lacks 'went on'; err_has 'runs/t/bare is the work folder of another output (no .out file)'
}
claim_failures() {  # a step it cannot do stops the tool with 1 and says which
  : > "$W/runs"
  lsh 'claim_work runs/t/x.1 results/x; echo went on'
  status_is 1; out_lacks 'went on'; err_has 'claim_work: cannot make the folder that holds runs/t/x.1'
  mkdir -p "$W/w2/t"; : > "$W/w2/t/x.1"
  lsh 'claim_work w2/t/x.1 results/x; echo went on'
  status_is 1; out_lacks 'went on'; err_has 'claim_work: cannot make w2/t/x.1'
  if [ "$(id -u)" != 0 ]; then  # a folder made without write permission (umask 222): its .out cannot be written
    mkdir -p "$W/w3/t"
    lsh 'umask 0222; claim_work w3/t/x.1 results/x; echo went on'
    status_is 1; out_lacks 'went on'; err_has 'claim_work: cannot write w3/t/x.1/.out'
  fi
}

# --- the record block ----------------------------------------------------------------------------------------------
input_answers() {  # 0 goes on; 2 is the script's refusal (exit 2); any other status: the check crashed, exit 1
  lsh 'input_check "the plan" true; echo went on'
  status_is 0; out_has 'went on'; err_empty
  lsh 'input_check "the plan" sh -c "exit 2"; echo went on'
  status_is 2; out_lacks 'went on'; err_has 'refused: the plan (above)'
  lsh 'input_check "the plan" sh -c "exit 7"; echo went on'
  status_is 1; out_lacks 'went on'
  err_has 'the plan: the check of the input failed (exit status 7, above); nothing written'
  nothing_written
}
work_check_answers() {  # refused unless the folder is absent, or OUT's and holding only its .out
  lsh 'work_check runs/w results/x; echo free'
  status_is 0; out_has free
  mkdir -p "$W/runs/w"; echo results/x > "$W/runs/w/.out"
  lsh 'work_check runs/w results/x; echo free'
  status_is 0; out_has free
  echo results/y > "$W/runs/w/.out"
  lsh 'work_check runs/w results/x; echo free'
  status_is 2; out_lacks free; err_has 'refused: runs/w is the work folder of another output (results/y)'
  rm -f "$W/runs/w/.out"
  lsh 'work_check runs/w results/x; echo free'
  status_is 2; err_has 'refused: runs/w is the work folder of another output (no .out file)'
  echo results/x > "$W/runs/w/.out"; : > "$W/runs/w/a.pt"
  lsh 'work_check runs/w results/x; echo free'
  status_is 2; err_has 'refused: runs/w holds what an earlier run of results/x left (runs/w/a.pt): delete it, or give'
}
work_free_answers() {  # a folder holding only .out is removed; one holding files is kept, and said so;
  # none: nothing to do
  mkdir -p "$W/runs/w"; echo results/x > "$W/runs/w/.out"
  lsh 'work_free runs/w; work_free runs/none; echo done'
  status_is 0; out_has done; hasnt runs/w; err_empty
  mkdir -p "$W/runs/k"; echo results/x > "$W/runs/k/.out"; : > "$W/runs/k/a.pt"
  lsh 'work_free runs/k'
  status_is 0; has runs/k/.out; has runs/k/a.pt; err_has 'runs/k kept: it holds files'
}
rec_start_appends() {  # the three records made or appended to, never emptied; the sources' hashes once until
  # they change
  printf 'one\n' > "$W/s1"; printf 'two\n' > "$W/s2"
  lsh 'rec_start r LABEL s1 s2; echo went on'
  status_is 0; out_has 'went on'; err_empty
  grep -q -x -E '# LABEL [0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z' "$W/r/commands.txt" \
    || fail "commands.txt has no dated '# LABEL' line"
  has r/exit_codes.txt
  [ ! -s "$W/r/exit_codes.txt" ] || fail "exit_codes.txt is not empty"
  _h=$(cd "$W" && sha256sum s1 s2)
  file_is r/source_sha256.txt "$(printf '# LABEL\n%s' "$_h")"
  echo 'step 0' >> "$W/r/exit_codes.txt"
  lsh 'rec_start r AGAIN s1 s2'
  status_is 0; file_is r/source_sha256.txt "$(printf '# LABEL\n%s' "$_h")"; file_is r/exit_codes.txt 'step 0'
  [ "$(grep -c '^# ' "$W/r/commands.txt")" = 2 ] || fail "commands.txt does not name two invocations"
  printf 'three\n' > "$W/s2"; _h2=$(cd "$W" && sha256sum s1 s2)
  lsh 'rec_start r CHANGED s1 s2'
  status_is 0; file_is r/source_sha256.txt "$(printf '# LABEL\n%s\n# CHANGED\n%s' "$_h" "$_h2")"
}
rec_start_fails() {  # a source that cannot be hashed: exit 1 before anything is written
  printf 'one\n' > "$W/s1"
  lsh 'rec_start r LABEL s1 nosuch; echo went on'
  status_is 1; out_lacks 'went on'; hasnt r; err_has 'LABEL: sha256sum of the sources failed; nothing written'
}
rec_end_change() {  # a source changed (or deleted) during the invocation: the new hashes appended and named on
  # stderr; the exit status stays the invocation's
  printf 'one\n' > "$W/s1"; printf 'two\n' > "$W/s2"; printf 'x\n' > "$W/s3"
  lsh 'rec_start r LABEL s1; echo more >> s1; exit 3'
  status_is 3; _h=$(cd "$W" && sha256sum s1)
  file_has r/source_sha256.txt '# sources changed during this invocation (LABEL); hashed again at its end:'
  [ "$(tail -n 1 "$W/r/source_sha256.txt")" = "$_h" ] || fail "the new hash is not the last line"
  err_has 'LABEL: the sources changed while this ran: both hashes in r/source_sha256.txt'
  for _e in 'exit 0' 'exit 4' false; do
    lsh "rec_start u LABEL s2; $_e"
    case $_e in 'exit 0') status_is 0 ;; 'exit 4') status_is 4 ;; *) status_is 1 ;; esac
    err_empty
  done
  file_lacks u/source_sha256.txt changed
  lsh 'rec_start d LABEL s3; rm s3; exit 5'
  status_is 5; file_has d/source_sha256.txt '# sources changed during this invocation (LABEL)'
}
rec_cmd_quote() {  # one line per command; each word as sh reads it back: safe words bare, the others in single quotes
  printf '%s\n' 'plain/a.b:c=d@e,f+g%h-i' 'two words' "it's" '' '$HOME' '*' 'a"b' 'back\slash' 'semi;colon' \
    "$(printf 'tab\there')" '~user' ' lead' 'trail ' > "$W/words"
  lsh 'set --; while IFS= read -r w; do set -- "$@" "$w"; done < words
mkdir r; REC_DIR=r; rec_cmd step "$@"
line=$(cat r/commands.txt); eval "set -- ${line#step: }"; printf "%s\n" "$@" > back'
  status_is 0
  cmp -s "$W/words" "$W/back" || fail "the words read back differ: $(cat "$W/r/commands.txt")"
  [ "$(wc -l < "$W/r/commands.txt" | tr -d ' ')" = 1 ] || fail "commands.txt is not one line"
  file_has r/commands.txt "step: plain/a.b:c=d@e,f+g%h-i 'two words' 'it'\\''s' '' '\$HOME' '*'"
}
rec_cmd_newline() {  # a newline in a word as \n, a leading or a trailing one too: the record stays one line per command
  lsh 'mkdir r; REC_DIR=r; t=$(printf "c\nx"); n=$(printf "\nx")
rec_cmd step "$(printf "a\nb")" "${t%x}" "$n" "${n%x}"'
  status_is 0; file_is r/commands.txt "step: 'a\\nb' 'c\\n' '\\nx' '\\n'"
}
rec_cmd_paths() {  # every path of config.local.sh as <ITS NAME>, matched as text (no pattern), so no host path is
  # recorded; other paths stay as they are
  lsh 'mkdir r; REC_DIR=r
rec_cmd step --model "$MODEL_TINYLLAMA" --other "$MODELS_DIR/smol" "$HOME/mxd/keep" "--mgwi=$RELEASE_MGWI" \
  "$RELEASE_DIR/build/x" "LD=$RELEASE_LD_LIBRARY_PATH" "$TEXT_FINETUNE" --lock "$LOCK" "$REMOTE_WORK/repo/results/x"' \
    "MODELS_DIR=$W/m.d" "MODEL_TINYLLAMA=$W/m.d/tl" "RELEASE_DIR=$W/rel" "RELEASE_MGWI=$W/rel/tl.mgwi" \
    "RELEASE_LD_LIBRARY_PATH=$W/cuda/lib" "TEXT_FINETUNE=$W/text.txt" "LOCK=$W/lk" "REMOTE_WORK=$W/work"
  status_is 0
  file_is r/commands.txt "step: --model <MODEL_TINYLLAMA> --other <MODELS_DIR>/smol $W/mxd/keep --mgwi=<RELEASE_MGWI>\
 <RELEASE_DIR>/build/x LD=<RELEASE_LD_LIBRARY_PATH> <TEXT_FINETUNE> --lock <LOCK> <REMOTE_WORK>/repo/results/x"
}
rec_cmd_nested() {  # paths inside one another: the longest value is replaced first, so each path has its own name
  lsh 'mkdir r; REC_DIR=r; rec_cmd step "$LOCK" "$MODELS_DIR/x" "$REMOTE_WORK/y"' \
    "REMOTE_WORK=$W/a" "MODELS_DIR=$W/a/m" "LOCK=$W/a/m/lk"
  status_is 0; file_is r/commands.txt "step: <LOCK> <MODELS_DIR>/x <REMOTE_WORK>/y"
}
rec_run_log() {  # the command recorded, run by locked into its log, its status recorded (rec_exit) and returned
  printf 'one\n' > "$W/s1"
  lsh 'rec_start r LABEL s1; st=0; rec_run step logs/step.log sh -c "echo hi \$INTFT_PYENV2; exit 4" || st=$?
echo "status $st"; rec_exit other 0'
  status_is 0; out_has 'hi two'; out_has 'status 4'; file_is logs/step.log 'hi two'
  [ "$(sed -n 2p "$W/r/commands.txt")" = "step: sh -c 'echo hi \$INTFT_PYENV2; exit 4'" ] \
    || fail "commands.txt: $(sed -n 2p "$W/r/commands.txt")"
  file_is r/exit_codes.txt "$(printf 'step 4\nother 0')"
  log_is "file $W/lock -E 75 -w 7200: env $PYENV sh -c echo hi \$INTFT_PYENV2; exit 4"
}
rec_locked_hold() {  # under the invocation's hold: PY_ENV only, output where the caller sends it; a busy
  # lock: 75 recorded
  printf 'one\n' > "$W/s1"
  lsh 'hold_lock; rec_start r LABEL s1; rec_locked step printenv INTFT_PYENV2 > got'
  status_is 0; file_is got two; file_is r/exit_codes.txt 'step 0'; log_is "$HOLD"
  file_is r/commands.txt "$(sed -n 1p "$W/r/commands.txt")
step: printenv INTFT_PYENV2"
  lsh 'rec_start r2 LABEL s1; st=0; rec_locked busy touch ran || st=$?; echo "status $st"' STANDIN_BUSY=file
  status_is 0; out_has 'status 75'; hasnt ran; file_is r2/exit_codes.txt 'busy 75'
}
rec_do_plain() {  # no lock and no PY_ENV; the status recorded and returned
  printf 'one\n' > "$W/s1"
  lsh 'rec_start r LABEL s1; st=0; rec_do sum sh -c "echo \"[\${INTFT_PYENV:-none}]\"; exit 6" || st=$?
echo "status $st"'
  status_is 0; out_has '[none]'; out_has 'status 6'; file_is r/exit_codes.txt 'sum 6'; log_is ''
}

bounded() {  # WHAT IN COMMAND...: COMMAND in W with standard input from IN, for at most 20 s: a background watchdog
  # kills it then (the same process ID also stops a loop of exec); sets status, and timed=1 when the bound was hit
  _what=$1 _in=$2; shift 2
  rm -f "$W/timed"
  (cd "$W" && exec "$@") < "$_in" > "$W/out" 2> "$W/err" &
  _pid=$!
  (sleep 20; : > "$W/timed"; kill -9 "$_pid") > /dev/null 2>&1 &
  _dog=$!
  status=0; wait "$_pid" || status=$?
  kill "$_dog" 2> /dev/null || :
  timed=0; [ ! -e "$W/timed" ] || { timed=1; fail "$_what did not end within 20 s"; }
}

# dash_lines ROOT: prints "PATH: why" (PATH relative to ROOT) for each shell script under ROOT (outside .git,
# results/, runs/ and docs/as-run/) that breaks the rule of docs/conventions.md (see shell_rerun), and sets _k to
# the number of *.sh files that need the two lines.
dash_lines() {
  _root=$1 _k=0
  find "$_root" \( -path "$_root/.git" -o -path "$_root/results" -o -path "$_root/runs" -o \
    -path "$_root/docs/as-run" \) -prune -o -type f -name '*.sh' ! -name '*.local.sh' -print > "$W/sh.txt"
  while IFS= read -r _f; do         # awk: 0 the lines are before the first set, 1 they are not, 3 no such set
    _r=0
    A=$_l1 B=$_l2 S=$_sete awk 'BEGIN { a = ENVIRON["A"]; b = ENVIRON["B"]; s = ENVIRON["S"]; r = 3 }
      /^[[:space:]]*#/ { p = $0; next }
      $0 == b && p == a { ok = 1 }
      $0 ~ s { r = !ok; exit }
      { p = $0 }
      END { exit r }' "$_f" || _r=$?
    case $_r in
      0) ;;
      1) echo "${_f#"$_root"/}: the two lines that run it under dash are not before its first set of e or u" ;;
      3) continue ;;
      *) echo "${_f#"$_root"/}: awk could not read it (status $_r)"; continue ;;
    esac
    _k=$((_k + 1))
    ! grep -q -e '[|][|] exec dash' "$_f" || echo "${_f#"$_root"/}: holds the earlier one-line form"
  done < "$W/sh.txt"
  find "$_root" \( -path "$_root/.git" -o -path "$_root/results" -o -path "$_root/runs" -o \
    -path "$_root/docs/as-run" \) -prune -o -type f ! -name '*.sh' -print > "$W/other.txt"
  while IFS= read -r _f; do
    dd if="$_f" bs=256 count=1 2>/dev/null | head -n 1 | grep -q -E "$_shebang" || continue
    ! grep -q -E '(^|[;&|[:space:]])trap[[:space:]].*[[:space:]](EXIT|0)([[:space:];]|$)' "$_f" ||
      echo "${_f#"$_root"/}: a shell script not named *.sh sets an EXIT trap"
  done < "$W/other.txt"
}

# dash_fixtures DIR: shell scripts for the rule itself; dash_lines must flag exactly those named bad-*.
dash_fixtures() {
  mkdir -p "$1"
  # *.sh files that turn on e or u without the two lines before (each form of "set" once), or with them too late
  printf '#!/bin/sh\nset -e\n' > "$1/bad-e.sh"
  printf '#!/bin/sh\nset -u\necho "$x"\n' > "$1/bad-u.sh"
  printf '#!/bin/sh\nset -Eeu\n' > "$1/bad-group.sh"
  printf '#!/bin/sh\nset -x -u\n' > "$1/bad-split.sh"
  printf '#!/bin/sh\nset -o errexit\n' > "$1/bad-errexit.sh"
  printf '#!/bin/sh\nset -o pipefail -o nounset\n' > "$1/bad-nounset.sh"
  printf '#!/bin/sh\ncd /tmp && set -e\n' > "$1/bad-inline.sh"
  printf '#!/bin/sh\nif true; then set -u; fi\n' > "$1/bad-if.sh"
  { printf '#!/bin/sh\nset -u\n'; printf '%s\n' "$_l1" "$_l2" 'set -e'; } > "$1/bad-late.sh"
  # *.sh files the rule leaves: the two lines before the first such set, or no set that turns on e or u
  { printf '#!/bin/sh\n# why\n'; printf '%s\n' "$_l1" "$_l2" 'set -eu' 'set -o nounset'; } > "$1/good-lines.sh"
  { printf '%s\n' "$_l1" "$_l2" 'set -o errexit -o nounset'; } > "$1/good-lines-o.sh"
  printf '#!/bin/sh\nset -x\nset +eu\nset -- -e -u\n# set -e\nunset x\necho "offset -e"\n' > "$1/good-none.sh"
  printf '#!/bin/sh\nset -e\n' > "$1/good.local.sh"
  # shell scripts not named *.sh: an EXIT trap where the first line names sh, in each form of that line
  printf '#!/bin/sh\ntrap "rm -f x" EXIT\n' > "$1/bad-plain"
  printf '#!/bin/sh -e\ntrap "rm -f x" EXIT\n' > "$1/bad-option"
  printf '#! /bin/sh\ntrap "rm -f x" EXIT\n' > "$1/bad-blank"
  printf '#!/usr/bin/env sh\ntrap clean 0\n' > "$1/bad-env"
  printf '#!/usr/bin/env -S sh -e\ntrap clean EXIT\n' > "$1/bad-env-option"
  printf '#!/usr/bin/sh\nset -e; trap clean EXIT\n' > "$1/bad-usr"
  printf '#!/bin/bash\ntrap clean EXIT\n' > "$1/good-bash"
  printf '#!/usr/bin/env shellcheck\ntrap clean EXIT\n' > "$1/good-shellcheck"
  printf '#!/usr/bin/env sh\necho no trap\n' > "$1/good-notrap"
  printf 'trap clean EXIT\n' > "$1/good-text"
}

shell_rerun() {  # bash 3.2 as sh exits 0 when "set -u" stops a script that has an EXIT trap, so a script that sets
  # "set -e" carries, before that line, two lines that run it under dash where dash exists (docs/conventions.md).
  # 1. Every *.sh file of the repo (found by content: outside .git, results/, runs/ and docs/as-run/; the private
  #    *.local.sh are not opened) with a "set" that turns on e or u (_sete: anywhere on a line that is not a
  #    comment, after the line's start or one of ; & | ( ) { } or a blank; short options in any group, as in
  #    set -e, set -u, set -Eeu, set -x -u, or -o errexit, -o nounset) carries the two lines, consecutive, before
  #    its first such line, and not the earlier one-line form.
  # 2. A shell script not named *.sh (_shebang: a first line "#!" that names sh, with or without a folder,
  #    options, blanks or env, as in #!/bin/sh -e, #! /bin/sh, #!/usr/bin/env sh) sets no EXIT trap: the two lines
  #    leave it to the shell that runs it, because $0 does not end in .sh.
  # 3. The rule itself: on the scripts of dash_fixtures, dash_lines flags exactly the bad-* ones.
  # 4. The lines as run.sh carries them: a script that stops on an unset variable under its EXIT trap exits
  #    non-zero as "SH script.sh" (where dash exists); it ends with BASH_VERSION exported; fed on standard input
  #    ("SH -s -- a < script.sh") it runs to its end under the shell that reads it. Each run is bounded to 20 s.
  _l1='[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \'
  _l2='  { unset BASH_VERSION; exec dash "$0" "$@"; }'
  _sete='(^|[;&|(){}[:space:]])set([[:space:]]+(-[A-Za-z]+|[+][A-Za-z]+|[-+]o[[:space:]]+[a-z]+))*'
  _sete="$_sete"'[[:space:]]+(-[A-Za-z]*[eu][A-Za-z]*|-o[[:space:]]+(errexit|nounset))([[:space:];&|)]|$)'
  _shebang='^#![[:space:]]*((/usr)?/bin/env([[:space:]]+-[^[:space:]]+)*[[:space:]]+)?'
  _shebang="$_shebang"'(/[^[:space:]]*/)?sh([[:space:]]|$)'
  dash_lines "$REPO" > "$W/repo.txt"
  while IFS= read -r _l; do fail "$_l"; done < "$W/repo.txt"
  [ "$_k" -gt 0 ] || fail "no *.sh file with set -e found under $REPO"
  dash_fixtures "$W/fx"
  dash_lines "$W/fx" | sed 's/: .*//' | sort -u > "$W/fx.got"
  (cd "$W/fx" && ls) | grep '^bad-' | sort > "$W/fx.want"
  for _f in $(comm -13 "$W/fx.got" "$W/fx.want"); do fail "the rule misses $_f"; done
  for _f in $(comm -23 "$W/fx.got" "$W/fx.want"); do fail "the rule flags $_f"; done
  S=$_sete awk 'index($0, "[ -z \"${BASH_VERSION") == 1 { on = 1 } $0 ~ ENVIRON["S"] { exit } on' \
    "$REPO/run.sh" > "$W/rerun.txt"
  [ -s "$W/rerun.txt" ] || fail "run.sh: no line that runs it under dash"
  { cat "$W/rerun.txt"; printf 'set -eu\ntrap "echo cleaned" EXIT\necho "$never_set_in_this_script"\n'; } \
    > "$W/stops.sh"
  { cat "$W/rerun.txt"; printf 'set -eu\necho "end $1 [${BASH_VERSION:+bash}]"\n'; } > "$W/runs.sh"
  _dash=$(command -v dash 2>/dev/null) || _dash=
  [ -n "$_dash" ] || echo "note shell_rerun: no dash on PATH: whether a stopped script exits non-zero is not checked"
  bounded "SH script.sh" /dev/null env -i PATH="$PATH" HOME="$W" "$SH_BIN" stops.sh
  if [ "$timed" = 0 ]; then
    [ -z "$_dash" ] || [ "$status" != 0 ] || fail "a script stopped by set -u under an EXIT trap exits 0"
    out_has cleaned
  fi
  bounded "SH script.sh with BASH_VERSION exported" /dev/null \
    env -i PATH="$PATH" HOME="$W" BASH_VERSION=x "$SH_BIN" stops.sh
  if [ "$timed" = 0 ]; then
    [ -z "$_dash" ] || [ "$status" != 0 ] ||
      fail "with BASH_VERSION exported, a script stopped by set -u under an EXIT trap exits 0"
    out_has cleaned
  fi
  _reader=$(env -i PATH="$PATH" "$SH_BIN" -c 'echo "${BASH_VERSION:+bash}"')
  bounded "SH -s -- a < script.sh" "$W/runs.sh" env -i PATH="$PATH" HOME="$W" "$SH_BIN" -s -- a
  if [ "$timed" = 0 ]; then
    [ "$status" = 0 ] || fail "fed on standard input (SH -s -- a < script.sh), the script ended with status $status"
    out_has "end a [$_reader]"
  fi
}

# --- driver --------------------------------------------------------------------------------------------------------
CASES="rl_status rl_warnings rl_log_unwritable rl_log_is_folder
hold_once hold_busy hold_error hold_unopenable hold_stray hold_not_ancestor hold_ended hold_ancestor
hold_ancestor_no_lock shell_rerun
locked_free locked_busy locked_held locked_stray
work_dir_names claim_answers claim_failures
input_answers work_check_answers work_free_answers rec_start_appends rec_start_fails rec_end_change rec_cmd_quote
rec_cmd_newline rec_cmd_paths rec_cmd_nested rec_run_log rec_locked_hold rec_do_plain"
OPEN=""
pick=
for c in $CASES; do
  if [ $# = 0 ]; then pick="$pick $c"; continue; fi
  for p; do case $c in "$p"*) pick="$pick $c"; break ;; esac; done
done
for c in $OPEN; do
  for p; do [ "$c" != "$p" ] || pick="$pick $c"; done
done
[ -n "$pick" ] || { echo "check_lib: no case matches: $*" >&2; exit 2; }

SB=$(mktemp -d "${TMPDIR:-/tmp}/check_lib.XXXXXX") || { echo "check_lib: cannot make a sandbox" >&2; exit 1; }
: > "$SB/$MARK"
free() {  # the sandbox: its files, then its folders, only when it carries the marker
  [ -f "$SB/$MARK" ] || { echo "check_lib: $SB has no $MARK, not deleted" >&2; return 1; }
  if [ "${KEEP_SANDBOX:-0}" = 1 ]; then echo "sandbox kept: $SB"; return 0; fi
  find "$SB" -type d -exec chmod u+w {} +
  find "$SB" \( -type f -o -type l \) -exec rm -f {} +
  find "$SB" -depth -type d -exec rmdir {} +
}
trap free EXIT
trap 'exit 1' HUP INT TERM
case $SB in
  *[!A-Za-z0-9_./:=@,+%-]*) echo "check_lib: the sandbox path $SB needs quoting in sh" >&2; exit 2 ;;
esac
n=0 failed=0
for CASE in $pick; do
  bad=0; n=$((n + 1))
  W=$SB/$CASE
  mkdir -p "$W/tmp"
  # a case goes on past a failed command (set -e does not apply under ||); one that ends with a status fails
  "$CASE" || fail "the case ended with exit status $?"
  if [ "$bad" = 0 ]; then echo "ok   $CASE"; else
    failed=$((failed + 1))
    for _f in out err; do [ ! -s "$W/$_f" ] || tail -n 4 "$W/$_f" | sed "s/^/    $_f| /"; done
  fi
done
if [ "$failed" = 0 ]; then echo "check_lib: all $n passed"; exit 0; fi
echo "check_lib: $failed of $n failed"
exit 1
