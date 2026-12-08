# Shared shell helpers of the tools. Source it after config.local.sh:
#   . ./tools/lib.sh                     (from the repo root, where the tools cd to)
#
# run_logged LOG COMMAND [ARG...]
#   Runs COMMAND with its output (stdout and stderr) on the terminal and in LOG, whose folder is created. If
#   LOG cannot be written, COMMAND is not run and the status is 1.
#   Python's warning lines ("FILE:LINE: SomeWarning: ..." and the source line printed under each) are left
#   out. Returns COMMAND's exit status: a plain "COMMAND | tee LOG" returns tee's (sh has no pipefail), so a
#   failed run would look like a success. Under "set -e" call it as
#     status=0; run_logged LOG COMMAND ... || status=$?
# hold_lock
#   Takes the host's shared lock (LOCK of config.local.sh) for the rest of the invocation: this shell and
#   everything it starts. A tool calls it once, after it has checked its input and BEFORE it writes anything, so
#   that exit status 75 (the lock stayed busy for two hours) always means: nothing ran and nothing was written,
#   and the same command can simply be given again. Holding the lock for the whole run also means that two
#   invocations never run side by side on a host. A tool started by a tool that holds the lock does not take it
#   again: INTFT_LOCK_HELD in its environment is the process ID of the tool that holds the lock, and it counts
#   only while that process is one of this shell's ancestors (the holder keeps the lock for as long as it
#   lives, on its file descriptor 9). Any other value, a stray "1" included, is ignored and the lock is taken;
#   on Linux the named process must also have descriptor 9 open on the lock file. A lock file that cannot be
#   opened ends the tool with status 1.
# locked COMMAND [ARG...]
#   Runs COMMAND with the Python environment of config.local.sh (PY_ENV) under the shared lock: if the
#   invocation holds the lock (hold_lock) it only adds the environment; otherwise it takes the lock for this one
#   command (flock -E 75 -w 7200), and status 75 means COMMAND did not run.
# work_dir TOOL OUT
#   Prints the work folder of the invocation that writes OUT: runs/TOOL/<OUT made safe>.<checksum of OUT>. Two
#   different OUT never share it (the checksum tells "a.b" from "a_b").
# claim_work DIR OUT
#   Creates DIR for OUT. Returns 0 if it made it now, 1 if an earlier invocation of the same OUT left it (the
#   tool decides what a rerun may reuse), and stops the tool with status 2 if DIR belongs to another OUT.
# gpu_status
#   The GPU's memory use and the free space under /tmp, one line each, as every GPU job prints first.
# input_check, work_check, work_free, rec_start (rec_end: its EXIT trap), rec_cmd, rec_exit, rec_run, rec_locked,
# rec_do
#   The records, work folders and input checks of the runner scripts: the block at the end of this file.
#
# Typical use:
#   ... check the input, refuse with status 2 ...
#   hold_lock
#   gpu_status
#   status=0; run_logged "$OUT/log.txt" locked python3 finetune.py ... || status=$?

_drop_warnings() {
  awk '/^[^ ]+:[0-9]+: [A-Za-z]*Warning: / { skip = 1; next }
       skip && /^  / { skip = 0; next }
       { skip = 0; print; fflush() }'
}

run_logged() {
  _rl_log=$1; shift
  # the log has to be writable before the command starts: a run without its log is not started
  # "true >", not ": >": a failed redirection on a special builtin makes dash exit the whole script
  if ! mkdir -p "$(dirname "$_rl_log")" || ! true > "$_rl_log"; then
    echo "run_logged: cannot write the log $_rl_log; the command was not run" >&2
    return 1
  fi
  _rl_st=$(mktemp)
  { "$@" 2>&1 && echo 0 > "$_rl_st" || echo $? > "$_rl_st"; } | _drop_warnings | tee "$_rl_log"
  _rl_rc=$(cat "$_rl_st"); rm -f "$_rl_st"
  return "${_rl_rc:-1}"
}

# _lock_inherited: this shell, or one of its ancestors, is the process named by INTFT_LOCK_HELD, and where the
# system shows a process's open files (/proc/PID/fd, on Linux) that process has descriptor 9 open on the lock
# file, as hold_lock leaves it. So an ancestor's process ID exported by hand does not count there.
_lock_inherited() {
  case "${INTFT_LOCK_HELD:-}" in ''|*[!0-9]*) return 1 ;; esac
  _li_pid=$$
  while [ "$_li_pid" != "$INTFT_LOCK_HELD" ]; do
    _li_pid=$(ps -o ppid= -p "$_li_pid" 2>/dev/null | tr -d ' ')
    case "$_li_pid" in ''|*[!0-9]*|0|1) return 1 ;; esac
  done
  if [ -d "/proc/$INTFT_LOCK_HELD/fd" ]; then
    [ -e "$LOCK" ] && [ "/proc/$INTFT_LOCK_HELD/fd/9" -ef "$LOCK" ] || return 1
  fi
  return 0
}

hold_lock() {
  ! _lock_inherited || return 0
  # Append: creates a missing lock file, never truncates one. The open is tried in a subshell first: a failed
  # redirection of exec would end this shell with the shell's own status (2 in dash, which would read as a
  # refusal). ("command exec" would avoid that too, but bash 3.2 as sh then hangs when a -c script exits.)
  if ! (: >> "$LOCK") 2>/dev/null; then
    echo "hold_lock: cannot open the lock file $LOCK" >&2
    exit 1
  fi
  exec 9>> "$LOCK"
  _hl_st=0
  flock -E 75 -w 7200 9 || _hl_st=$?
  if [ "$_hl_st" != 0 ]; then
    exec 9>&-
    [ "$_hl_st" = 75 ] && echo "the shared lock stayed busy for two hours: nothing ran, nothing was written" >&2
    exit "$_hl_st"
  fi
  INTFT_LOCK_HELD=$$
  export INTFT_LOCK_HELD
}

locked() {
  if _lock_inherited; then
    # shellcheck disable=SC2086  # PY_ENV is NAME=value words on purpose
    env $PY_ENV "$@"
  else
    # shellcheck disable=SC2086
    flock -E 75 -w 7200 "$LOCK" env $PY_ENV "$@"
  fi
}

work_dir() {
  printf 'runs/%s/%s.%s\n' "$1" "$(printf %s "$2" | tr -c 'A-Za-z0-9._-' '_')" \
    "$(printf %s "$2" | cksum | cut -d' ' -f1)"
}

claim_work() {
  # It is called as "claim_work DIR OUT || ..." (its status 1 is an answer), where set -e is off: every step
  # that can fail is checked here.
  if ! mkdir -p "$(dirname "$1")"; then
    echo "claim_work: cannot make the folder that holds $1" >&2
    exit 1
  fi
  if mkdir "$1" 2>/dev/null; then
    if ! printf '%s\n' "$2" > "$1/.out"; then
      echo "claim_work: cannot write $1/.out" >&2
      exit 1
    fi
    return 0
  fi
  if [ ! -d "$1" ]; then
    echo "claim_work: cannot make $1" >&2
    exit 1
  fi
  if [ -f "$1/.out" ] && [ "$(cat "$1/.out")" = "$2" ]; then
    return 1
  fi
  echo "$1 is the work folder of another output ($(cat "$1/.out" 2>/dev/null || echo 'no .out file')): refused" >&2
  exit 2
}

gpu_status() {
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  df -h /tmp | tail -1
}

# --- the record block of the runner scripts (run.sh, tools/release_check.sh, state_ladder.sh, text_finetune.sh,
# ten_edits.sh, recipe_v2.sh, full_model_step.sh, core_options_check.sh): records, work folders, input checks. -----
# The caller defines refuse MESSAGE (its own refusal: MESSAGE on stderr, exit 2) before it calls input_check or
# work_check, and sets no EXIT trap of its own when it calls rec_start. tests/tools/lib/check_lib.sh checks these
# functions under sh and dash; tests/tools/runners/check_runners.sh checks that no runner script defines its own.
# input_check WHAT COMMAND...  runs COMMAND, a check of the input that writes nothing: 0 goes on; 2 (argparse, or
#   the check's own refusal) refuses with "WHAT (above)" (the script's refuse, exit 2); any other status means the
#   check itself crashed: exit 1, nothing written.
# work_check DIR OUT  refuses (exit 2) when DIR exists and is not OUT's work folder (the .out file of claim_work
#   above), or holds anything besides .out: what an earlier run of OUT left there, kept for the user, who
#   deletes it or gives a new OUT. A rerun of OUT reuses a work folder that holds only its .out.
# work_free DIR  deletes DIR's .out and DIR when nothing else is left in it; otherwise keeps both and says so.
# rec_start DIR LABEL FILE...  makes DIR, appends "# LABEL DATE" to DIR/commands.txt, creates DIR/exit_codes.txt
#   and appends the sha256 of FILE... (the sources this invocation runs) to DIR/source_sha256.txt under "# LABEL"
#   unless its last lines are the same. The three files are appended to, never emptied: several invocations may
#   write one DIR. At the end of the invocation (EXIT trap; a script sets no other) the sources are hashed again,
#   and a change is appended there and named on stderr. Called once, after hold_lock, before anything is written.
# rec_cmd NAME WORD...  appends "NAME: WORD..." to DIR/commands.txt: the words quoted for sh, a newline as \n, and
#   the value of every path of config.local.sh (REMOTE_WORK, RELEASE_MGWI, RELEASE_LD_LIBRARY_PATH, RELEASE_DIR,
#   TEXT_FINETUNE, MODEL_TINYLLAMA, MODELS_DIR, LOCK) as <ITS NAME>, so that no host path enters a results folder:
#   matched as text, the longest value first (a path inside another keeps its own name). Not found: a value that
#   holds a single quote, in a word that needs quoting (the quote is then written as '\'').
# rec_exit NAME STATUS  appends "NAME STATUS" to DIR/exit_codes.txt.
# rec_run NAME LOG WORD...  rec_cmd NAME WORD..., then run_logged LOG locked WORD..., then rec_exit; returns the
#   status.
# rec_locked NAME WORD...  the same without the log: locked WORD..., its output where the caller sends it.
# rec_do NAME WORD...  the same without the lock's environment: WORD... as it is (a summary that reads JSON).
input_check() {
  _ic_w=$1; shift
  _ic_s=0; "$@" || _ic_s=$?
  case $_ic_s in
    0) ;;
    2) refuse "$_ic_w (above)" ;;
    *) echo "$_ic_w: the check of the input failed (exit status $_ic_s, above); nothing written" >&2; exit 1 ;;
  esac
}
work_check() {
  [ -d "$1" ] || return 0
  { [ -f "$1/.out" ] && [ "$(cat "$1/.out")" = "$2" ]; } \
    || refuse "$1 is the work folder of another output ($(cat "$1/.out" 2>/dev/null || echo 'no .out file'))"
  _wc=$(find "$1" ! -path "$1" ! -name .out | head -n 1)
  [ -z "$_wc" ] || refuse "$1 holds what an earlier run of $2 left ($_wc): delete it, or give a new OUT"
}
work_free() {
  [ -d "$1" ] || return 0
  if [ -z "$(find "$1" ! -path "$1" ! -name .out | head -n 1)" ]; then rm -f "${1:?}/.out"; rmdir "$1"
  else echo "$1 kept: it holds files" >&2; fi
}
rec_start() {
  REC_DIR=$1; REC_LABEL=$2; shift 2; REC_FILES=$*
  REC_SHA=$(sha256sum "$@") || { echo "$REC_LABEL: sha256sum of the sources failed; nothing written" >&2; exit 1; }
  mkdir -p "$REC_DIR"
  echo "# $REC_LABEL $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$REC_DIR/commands.txt"
  : >> "$REC_DIR/exit_codes.txt"
  if [ "$(tail -n $# "$REC_DIR/source_sha256.txt" 2>/dev/null)" != "$REC_SHA" ]; then
    { echo "# $REC_LABEL"; printf '%s\n' "$REC_SHA"; } >> "$REC_DIR/source_sha256.txt"
  fi
  trap rec_end EXIT
}
rec_end() {  # the EXIT trap: every command guarded, so that the invocation's exit status stays as it was
  # shellcheck disable=SC2086  # the file names are words on purpose
  _re=$(sha256sum $REC_FILES 2>&1) || :
  [ "$_re" != "$REC_SHA" ] || return 0
  { echo "# sources changed during this invocation ($REC_LABEL); hashed again at its end:"
    printf '%s\n' "$_re"; } >> "$REC_DIR/source_sha256.txt" 2>/dev/null || :
  echo "$REC_LABEL: the sources changed while this ran: both hashes in $REC_DIR/source_sha256.txt" >&2 || :
}
rec_cmd() {
  _rc=$1:; shift
  for _w; do
    case $_w in  # the "." keeps a trailing newline, which $(...) would drop
      ''|*[!A-Za-z0-9_./:=@,+%-]*) _w=$(printf '%s.' "$_w" | sed "s/'/'\\\\''/g"); _w="'${_w%.}'" ;;
    esac
    _rc="$_rc $_w"
  done
  RC_LINE=$_rc RC_REMOTE_WORK=${REMOTE_WORK:-} RC_RELEASE_MGWI=${RELEASE_MGWI:-} \
    RC_RELEASE_LD_LIBRARY_PATH=${RELEASE_LD_LIBRARY_PATH:-} RC_RELEASE_DIR=${RELEASE_DIR:-} \
    RC_TEXT_FINETUNE=${TEXT_FINETUNE:-} RC_MODEL_TINYLLAMA=${MODEL_TINYLLAMA:-} RC_MODELS_DIR=${MODELS_DIR:-} \
    RC_LOCK=${LOCK:-} awk 'BEGIN {
      s = ENVIRON["RC_LINE"]; names = "REMOTE_WORK RELEASE_MGWI RELEASE_LD_LIBRARY_PATH RELEASE_DIR"
      n = split(names " TEXT_FINETUNE MODEL_TINYLLAMA MODELS_DIR LOCK", v); m = 0
      for (i = 1; i <= n; i++) if (ENVIRON["RC_" v[i]] != "") { m++; k[m] = v[i]; p[m] = ENVIRON["RC_" v[i]] }
      for (i = 1; i < m; i++)  # the longest value first, so that a path inside another keeps its own name
        for (j = i + 1; j <= m; j++)
          if (length(p[j]) > length(p[i])) { t = p[i]; p[i] = p[j]; p[j] = t; t = k[i]; k[i] = k[j]; k[j] = t }
      o = ""
      while (s != "") {  # one pass from the left: a name put in is never searched again
        for (i = 1; i <= m; i++) if (substr(s, 1, length(p[i])) == p[i]) break
        if (i <= m) { o = o "<" k[i] ">"; s = substr(s, length(p[i]) + 1) }
        else { o = o substr(s, 1, 1); s = substr(s, 2) }
      }
      gsub(/\n/, "\\n", o); print o }' >> "$REC_DIR/commands.txt"
}
rec_exit() { echo "$1 $2" >> "$REC_DIR/exit_codes.txt"; }
rec_run() {
  _rr_n=$1; _rr_l=$2; shift 2
  rec_cmd "$_rr_n" "$@"
  _rr_s=0; run_logged "$_rr_l" locked "$@" || _rr_s=$?
  rec_exit "$_rr_n" "$_rr_s"
  return "$_rr_s"
}
rec_locked() {
  _rk_n=$1; shift
  rec_cmd "$_rk_n" "$@"
  _rk_s=0; locked "$@" || _rk_s=$?
  rec_exit "$_rk_n" "$_rk_s"
  return "$_rk_s"
}
rec_do() {
  _rd_n=$1; shift
  rec_cmd "$_rd_n" "$@"
  _rd_s=0; "$@" || _rd_s=$?
  rec_exit "$_rd_n" "$_rd_s"
  return "$_rd_s"
}
# --- end of the record block ---------------------------------------------------------------------------------
