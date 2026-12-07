#!/bin/sh
# Run tools/determinism.py on the second machine (the CPU host of config.cpu.local.sh) and bring its JSON back.
# Run on the workstation:
#   [MODEL=NAME] [EXPECT=FILE] [OUT=FILE] [PAIRS=...] tools/second_machine.sh [determinism.py arguments ...]
# e.g.
#   EXPECT=results/determinism/gpu-host.tiny.json tools/second_machine.sh
#   MODEL=smol135 EXPECT=results/determinism/gpu-host.smol135.json tools/second_machine.sh --train mlp@23 --steps 2
# The settings that determinism.py compares keep their names (legacy, f24-g32); this script passes them through.
#
# Steps:
#   0. check the input before anything is copied or written (exit 2 otherwise): config.cpu.local.sh present and
#      every value below set and non-empty, hosts made of [A-Za-z0-9._@-], CPU_WORK, CPU_LOCK (and for MODEL
#      MODELS_DIR and LOCK) absolute paths of [A-Za-z0-9._/+-] without '..', CPU_PY such a path, $HOME/ and such a
#      path, or a command name, CPU_THREADS a number, MODEL and the file names of OUT and EXPECT made of
#      [A-Za-z0-9._-] only (OUT ending in .json, EXPECT an existing file with a name other than OUT's), PAIRS made
#      of [A-Za-z0-9:,_-];
#   1. with MODEL=NAME, still before anything is written: hash every file of the checkpoint $MODELS_DIR/NAME on the
#      GPU host (sha256, symbolic links followed) under `flock -E 75 -w 7200 $LOCK`, and its copy
#      $CPU_WORK/models/NAME on the CPU host, if there is one, under `flock -E 75 -w 7200 $CPU_LOCK`. A checkpoint
#      that is missing or has no files on the GPU host, or a copy folder on the CPU host that holds folders but no
#      files, is refused (exit 2);
#   2. create $CPU_WORK when it is missing, with the marker file .intft-work (tools/clean_hosts.sh removes only
#      work directories that have it; an existing directory is never marked here), copy the repo without .git,
#      results/, runs/, __pycache__ and the two config files to $CPU_WORK/repo, and remove the CPU host's previous
#      result of this name there (so no earlier run's JSON can be pulled back). This copy and that of EXPECT run
#      outside $CPU_LOCK, under the lock of this checkout (below);
#   3. with MODEL, when the CPU host has no copy yet: copy the checkpoint to $CPU_WORK/models/NAME by piping tar
#      from one ssh to the other (nothing is stored on the workstation), into NAME.part, moved into place only after
#      its files' sha256 equal the GPU host's; when either side of the stream fails, NAME.part is kept and the next
#      run writes over it. Nothing is deleted except an empty NAME folder (rmdir). The GPU host's side of the tar
#      runs under $LOCK, the CPU host's unpacking and hashing under $CPU_LOCK, so neither runs beside a timed job.
#      The CPU host's lock is first waited for alone, so the GPU host's lock is not held while a CPU job finishes;
#      while the stream runs it holds both. Then the sha256 of every file are compared (exit 1 if they differ);
#   4. run determinism.py on the CPU host under `flock -E 75 -w 7200 $CPU_LOCK` with OMP_NUM_THREADS=$CPU_THREADS
#      (and --threads $CPU_THREADS), --pairs $PAIRS and --model $CPU_WORK/models/NAME when MODEL is set. Its stdout
#      and stderr go to a temporary log; the local ssh client's own messages (connection errors, which name the
#      host) go to the terminal only;
#   5. copy its JSON back to a temporary file. In both files the CPU host's details are replaced:
#      $CPU_WORK/repo/ is dropped (paths become repo-relative), $CPU_LOCK becomes <CPU_LOCK>, $CPU_WORK <CPU_WORK>,
#      the directory of $CPU_PY (when it is absolute) <CPU_PY>, $CPU_HOST (user@host) and its host part
#      <CPU_HOST>, any path up to site-packages/ or dist-packages/ <site>/, any other path up to torch/,
#      transformers/, safetensors/, tokenizers/ or numpy/ <site>/torch/ etc. (torch's build paths /.../torch/csrc/
#      are kept), any other path up to lib/pythonN.M/ <python>/lib/pythonN.M/, and /home/USER, /Users/USER and
#      /root <home>, quoted or not (/dev/root is kept; a file without such paths is left byte-identical). Python
#      warning lines (FILE:LINE: XWarning: ...) and the source line printed under each are dropped from the log;
#      other lines that mention a warning stay. When determinism.py refused its input (status 2, no JSON) the log
#      is printed and the local $OUT and ${OUT%.json}.log stay as they were (exit 2); so they do when $CPU_LOCK was
#      not free (status 75, no JSON: exit 75). Otherwise $OUT is removed, the log becomes ${OUT%.json}.log, the
#      JSON (if one came back) becomes $OUT, and the log is printed.
# One invocation at a time per checkout. The copies of steps 2 and 3 and of EXPECT, and the removal of the CPU host's
# previous result, are rsync and ssh calls made from the workstation. $CPU_LOCK cannot cover them: a flock on the
# CPU host holds the lock only for the one remote command it starts, so a copy made by rsync from here would need a
# second ssh session kept open around it, and step 2's rsync --delete would still run beside a job that waits for
# the lock. Instead the whole invocation, steps 1 to 5, runs under a lock of this checkout: after step 0, the folder
# runs/second_machine.lock is made (mkdir: atomic), with this invocation's process ID in its file pid; it is
# removed at the end, also when the invocation is stopped by HUP, INT or TERM. While it exists, a second invocation
# is refused with 75 before it contacts a host, so its repo copy and its removal of the result can never run under
# the first one's determinism.py, nor between the first one's run and step 5, which brings its JSON back. The
# message says whether the holder's process still runs; a folder left by an invocation that could not clean up
# (KILL, a crash of the workstation) names a process that no longer runs: remove it by hand. runs/ is git-ignored
# and not copied to either host. Not covered: another checkout, or another workstation, with the same CPU_WORK:
# give each its own.
# Variables:
#   MODEL   checkpoint directory name under the GPU host's $MODELS_DIR (default: none, the tiny model).
#   EXPECT  a local result file of determinism.py (e.g. the GPU host's), copied over and passed as --expect.
#   OUT     local result file (default results/determinism/second-machine.${MODEL:-tiny}.json).
#   PAIRS   device:backend pairs (default cpu:ref,cpu:f64).
#   From config.cpu.local.sh (untracked, see config.example.sh; only this file counts, a CPU_ value elsewhere is
#   ignored): CPU_RSYNC_SSH, CPU_HOST, CPU_WORK, CPU_PY, CPU_LOCK, CPU_THREADS (the CPU host). From config.local.sh,
#   read only with MODEL: REMOTE_RSYNC_SSH, REMOTE_HOST, MODELS_DIR, LOCK (the GPU host). They go into remote
#   command lines unquoted, hence the character rules of step 0.
# Further arguments go to determinism.py unchanged. They may contain only [A-Za-z0-9._,:@=+/-] (they pass through
# the CPU host's shell), and --out (or an abbreviation of it) is refused: OUT sets it.
# Exit status (docs/conventions.md):
#   0    determinism.py: everything equal (with EXPECT, also equal to that file);
#   1    determinism.py's status 1 with its JSON (a difference, a comparison with EXPECT that raised, no run
#        finished, or an error outside the runs: the JSON and the log say which), or a step failed: a copy (repo,
#        checkpoint or EXPECT), checkpoint files that differ between the hosts after the copy, no result file came
#        back (the run stopped before writing it, e.g. at import, or the connection failed), determinism.py's
#        status 2 with a JSON (not its contract), or ssh lost the connection after the result was written (the
#        run's status is unknown). The terminal says which;
#   2    refused input. By this script (step 0 or 1): nothing was copied, written or deleted, on either host or
#        locally. By determinism.py (its status 2, no JSON: its arguments or EXPECT): no run was made and the local
#        $OUT and its log are unchanged; the CPU host's repo copy, EXPECT's copy, a checkpoint copy and the removal
#        of the CPU host's previous result (steps 2 and 3) happened as for every run (as with tools/remote.sh);
#   3    determinism.py's status 3: some runs raised (their tracebacks are in the JSON), the finished ones are equal;
#   75   another invocation of this checkout holds runs/second_machine.lock: nothing was copied, run or written, on
#        either host or locally. Or a lock ($CPU_LOCK, or for MODEL also $LOCK on the GPU host) was not free within
#        7200 s: the run did not start, and the local $OUT and its log are unchanged (the workstation is as it was);
#        on the CPU host, steps 2 and 3 may have happened as for every run (the repo copy, EXPECT's copy, the
#        removal of the previous result there, a checkpoint copy kept as NAME.part). The same command can be given
#        again.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here"
refuse() { echo "second_machine.sh: $*" >&2; exit 2; }
fail() { echo "second_machine.sh: $*" >&2; exit 1; }
[ -f ./config.cpu.local.sh ] || refuse "config.cpu.local.sh is missing (the second machine; see config.example.sh)"
MODEL=${MODEL:-}
if [ -n "$MODEL" ]; then
  [ -f ./config.local.sh ] || refuse "config.local.sh is missing (MODEL copies a checkpoint from the GPU host)"
  . ./config.local.sh
fi
unset CPU_RSYNC_SSH CPU_HOST CPU_WORK CPU_PY CPU_LOCK CPU_THREADS
. ./config.cpu.local.sh
PAIRS=${PAIRS:-cpu:ref,cpu:f64}
OUT=${OUT:-results/determinism/second-machine.${MODEL:-tiny}.json}
EXPECT=${EXPECT:-}
LOG=${OUT%.json}.log
name=$(basename "$OUT")
# need VAR ...: each must be set and non-empty (the value is never printed)
need() {
  for v in "$@"; do
    eval "[ -n \"\${$v:-}\" ]" || refuse "$v is empty or not set (config.cpu.local.sh, or config.local.sh for MODEL)"
  done
}
# host VAR / abspath VAR: a value safe in a remote command line
host() { eval "case \"\${$1}\" in *[!A-Za-z0-9._@-]*) refuse \"$1 must be [user@]host of [A-Za-z0-9._@-]\" ;; esac"; }
abspath() {
  eval "x=\${$1}"
  case "$x" in /*) ;; *) refuse "$1 must be an absolute path" ;; esac
  case "$x" in *[!A-Za-z0-9._/+-]*|*..*) refuse "$1: only [A-Za-z0-9._/+-], and no '..'" ;; esac
}
need CPU_RSYNC_SSH CPU_HOST CPU_WORK CPU_PY CPU_LOCK CPU_THREADS
host CPU_HOST; abspath CPU_WORK; abspath CPU_LOCK
case "$CPU_PY" in
  /*|'$HOME/'*) case "${CPU_PY#\$HOME/}" in *[!A-Za-z0-9._/+-]*|*..*) refuse "CPU_PY: only [A-Za-z0-9._/+-], no '..'" ;;
                esac ;;
  *[!A-Za-z0-9._+-]*) refuse "CPU_PY must be an absolute path, \$HOME/PATH or a command name" ;;
esac
if [ -n "$MODEL" ]; then
  need REMOTE_RSYNC_SSH REMOTE_HOST MODELS_DIR LOCK
  host REMOTE_HOST; abspath MODELS_DIR; abspath LOCK
fi
case "$CPU_THREADS" in *[!0-9]*) refuse "CPU_THREADS must be a number" ;; esac
case "$MODEL" in .|..|*[!A-Za-z0-9._-]*) refuse "MODEL must be a directory name made of [A-Za-z0-9._-]" ;; esac
case "$name" in *[!A-Za-z0-9._-]*|.json) refuse "OUT: the file name must be made of [A-Za-z0-9._-]" ;; esac
case "$name" in *.json) ;; *) refuse "OUT must end in .json" ;; esac
case "$PAIRS" in *[!A-Za-z0-9:,_-]*) refuse "PAIRS must be made of [A-Za-z0-9:,_-]" ;; esac
ename=""
if [ -n "$EXPECT" ]; then
  [ -f "$EXPECT" ] || refuse "EXPECT: no such file"
  ename=$(basename "$EXPECT")
  case "$ename" in *[!A-Za-z0-9._-]*) refuse "EXPECT: the file name must be made of [A-Za-z0-9._-]" ;; esac
  [ "$ename" != "$name" ] || refuse "EXPECT and OUT must have different file names (both go to the CPU host's" \
    "results/determinism/)"
fi
for a in "$@"; do
  case "$a" in
    --o|--ou|--out|--o=*|--ou=*|--out=*) refuse "argument $a refused: the output file is set by OUT=FILE" ;;
    ""|*[!A-Za-z0-9._,:@=+/-]*) refuse "argument refused (only [A-Za-z0-9._,:@=+/-]): $a" ;;
  esac
done
cpu() { $CPU_RSYNC_SSH "$CPU_HOST" "$@"; }
gpu() { $REMOTE_RSYNC_SSH "$REMOTE_HOST" "$@"; }
sums() { echo "cd $1 && find -L . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum"; }
# locked LOCKFILE COMMAND: a remote command line running COMMAND (no single quotes) under flock; status 75 when
# the lock is not free within 7200 s
locked() { echo "flock -E 75 -w 7200 $1 sh -c '$2'"; }
# stop STATUS WHAT: exit 75 when STATUS is 75 (a lock not free), 1 otherwise (a step failed)
stop() {
  if [ "$1" = 75 ]; then echo "second_machine.sh: $2: the lock was not free within 7200 s" >&2; exit 75; fi
  fail "$2 failed (status $1)"
}

# the lock of this checkout (see "One invocation at a time per checkout" above)
lock=$here/runs/second_machine.lock
tmp=
cleanup() {
  if [ -n "$tmp" ]; then rm -f "${tmp:?}/log" "${tmp:?}/$name"; rmdir "${tmp:?}" 2>/dev/null || :; fi
  rm -f "${lock:?}/pid"; rmdir "${lock:?}" 2>/dev/null || :
}
mkdir -p "$here/runs" || fail "cannot make runs/ in the checkout: nothing was copied"
if ! mkdir "$lock" 2>/dev/null; then
  [ -d "$lock" ] || fail "cannot make runs/second_machine.lock: nothing was copied"
  holder=$(cat "$lock/pid" 2>/dev/null) || holder=
  case $holder in
    ''|*[!0-9]*) why="no process ID in it yet" ;;
    *) if kill -0 "$holder" 2>/dev/null; then why="its process $holder runs"
       else why="no process $holder runs: if no second_machine.sh of this checkout runs, remove the folder"; fi ;;
  esac
  echo "second_machine.sh: another tools/second_machine.sh of this checkout holds runs/second_machine.lock" \
    "($why); nothing was copied, run or written" >&2
  exit 75
fi
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
echo $$ > "$lock/pid" || fail "cannot write runs/second_machine.lock/pid: nothing was copied"

# step 1: read-only checks of the checkpoint on both hosts
if [ -n "$MODEL" ]; then
  src=$(gpu "if [ -d $MODELS_DIR/$MODEL ]; then $(locked "$LOCK" "$(sums "$MODELS_DIR/$MODEL")"); else echo NONE; fi") \
    || stop $? "checkpoint $MODEL: hashing on the GPU host"
  [ "$src" != NONE ] || refuse "checkpoint $MODEL: no such directory under the GPU host's MODELS_DIR"
  [ -n "$src" ] || refuse "checkpoint $MODEL: no files on the GPU host"
  dst=$(cpu "if [ -d $CPU_WORK/models/$MODEL ]; then $(locked "$CPU_LOCK" "$(sums "$CPU_WORK/models/$MODEL")"); fi") \
    || stop $? "checkpoint $MODEL: hashing on the CPU host"
  if [ -z "$dst" ]; then
    cpu "[ ! -d $CPU_WORK/models/$MODEL ] || [ -z \"\$(ls -A $CPU_WORK/models/$MODEL)\" ]" \
      || refuse "checkpoint $MODEL: <CPU_WORK>/models/$MODEL on the CPU host holds folders but no files;" \
                "remove it by hand"
  fi
fi

# step 2: the work directory, the repo copy, no old result
cpu "[ -e $CPU_WORK ] || { mkdir -p $CPU_WORK && echo \"intft work directory: made by tools/second_machine.sh on \
\$(date -u +%Y-%m-%dT%H:%MZ); tools/clean_hosts.sh removes what the tools made here\" > $CPU_WORK/.intft-work; }" \
  || stop $? "creating the work directory on the CPU host"
rsync -a --delete --exclude .git --exclude runs/ --exclude results/ --exclude __pycache__ \
  --exclude config.local.sh --exclude config.cpu.local.sh -e "$CPU_RSYNC_SSH" "$here/" "$CPU_HOST:$CPU_WORK/repo/" \
  || stop $? "copying the repo"
cpu "mkdir -p $CPU_WORK/repo/results/determinism && rm -f $CPU_WORK/repo/results/determinism/$name \
  && df -h $CPU_WORK | tail -1 | awk '{print \"free disk\", \$4}'" || stop $? "preparing the CPU host"

# step 3: the checkpoint copy
margs=""
if [ -n "$MODEL" ]; then
  if [ -z "$dst" ]; then
    echo "copying checkpoint $MODEL from the GPU host"
    # The copy goes to $MODEL.part and is moved into place only after its files' sha256 equal the GPU host's.
    # An empty $MODEL folder is removed (rmdir); a $MODEL.part left by an interrupted copy is written over.
    cpu "mkdir -p $CPU_WORK/models && { rmdir $CPU_WORK/models/$MODEL 2>/dev/null || :; } \
      && [ ! -e $CPU_WORK/models/$MODEL ] && mkdir -p $CPU_WORK/models/$MODEL.part" \
      || fail "checkpoint $MODEL: preparing <CPU_WORK>/models/$MODEL.part on the CPU host failed"
    cpu "$(locked "$CPU_LOCK" true)" || stop $? "checkpoint $MODEL: waiting for the CPU host's lock"
    st=$(mktemp) || fail "mktemp failed"
    # sh has no pipefail: the GPU side's status goes through a file
    { gpu "flock -E 75 -w 7200 $LOCK tar chf - -C $MODELS_DIR/$MODEL ." && echo 0 > "$st" || echo $? > "$st"; } \
      | cpu "$(locked "$CPU_LOCK" "tar xf - -C $CPU_WORK/models/$MODEL.part")" && cs=0 || cs=$?
    gs=$(cat "$st"); rm -f "$st"
    kept="(<CPU_WORK>/models/$MODEL.part is kept for the next run)"
    [ "${gs:-1}" = 0 ] || stop "${gs:-1}" "checkpoint $MODEL: reading on the GPU host $kept"
    [ "$cs" = 0 ] || stop "$cs" "checkpoint $MODEL: unpacking on the CPU host $kept"
    dst=$(cpu "$(locked "$CPU_LOCK" "$(sums "$CPU_WORK/models/$MODEL.part")")") \
      || stop $? "checkpoint $MODEL: hashing the copy on the CPU host"
    [ "$src" = "$dst" ] || fail "checkpoint $MODEL: the copy's file sha256 differ from the GPU host's;" \
      "<CPU_WORK>/models/$MODEL.part is kept (a rerun writes over it; remove it by hand if that does not repair it)"
    cpu "mv $CPU_WORK/models/$MODEL.part $CPU_WORK/models/$MODEL" \
      || stop $? "checkpoint $MODEL: moving the copy into place"
  fi
  [ "$src" = "$dst" ] || fail "checkpoint $MODEL: file sha256 differ between the hosts"
  echo "checkpoint $MODEL: $(echo "$src" | wc -l | tr -d ' ') files, sha256 equal on both hosts"
  margs="--model $CPU_WORK/models/$MODEL"
fi

eargs=""
if [ -n "$EXPECT" ]; then
  rsync -a -e "$CPU_RSYNC_SSH" "$EXPECT" "$CPU_HOST:$CPU_WORK/repo/results/determinism/$ename" \
    || stop $? "copying EXPECT"
  eargs="--expect results/determinism/$ename"
fi

# step 4: the run, its log and JSON into a temporary folder (OUT and its log are replaced after the run)
{ mkdir -p "$(dirname "$OUT")" && [ -w "$(dirname "$OUT")" ]; } || fail "cannot write $OUT"
tmp=$(mktemp -d) || { tmp=; fail "mktemp failed"; }
status=0
cpu "cd $CPU_WORK/repo && flock -E 75 -w 7200 $CPU_LOCK env OMP_NUM_THREADS=$CPU_THREADS \
  MKL_NUM_THREADS=$CPU_THREADS $CPU_PY tools/determinism.py --pairs $PAIRS --threads $CPU_THREADS \
  --out results/determinism/$name $margs $eargs $* 2>&1" > "$tmp/log" || status=$?

# step 5: the result back, the hosts' details replaced
rsync -a -e "$CPU_RSYNC_SSH" "$CPU_HOST:$CPU_WORK/repo/results/determinism/$name" "$tmp/$name" >/dev/null 2>&1 \
  || :
pydir=$(dirname "$CPU_PY")
case "$pydir" in /?*) ;; *) pydir=/nonexistent ;; esac
case "$CPU_HOST" in *@*) uhost=$CPU_HOST ;; *) uhost="" ;; esac
set -- "$tmp/log"
if [ -f "$tmp/$name" ]; then set -- "$tmp/$name" "$@"; fi
S_WORK="$CPU_WORK" S_LOCK="$CPU_LOCK" S_PY="$pydir" S_UHOST="$uhost" S_HOST="${CPU_HOST#*@}" perl -pi -e '
  s#\Q$ENV{S_WORK}\E/repo/##g;
  s#/[^\s"\x27:\\]*/(?:site|dist)-packages/#<site>/#g;
  s#/[^\s"\x27:\\]*/(torch|transformers|safetensors|tokenizers|numpy)/(?!csrc/)#<site>/$1/#g;
  s#/[^\s"\x27:\\]*/(lib(?:64)?/python\d+(?:\.\d+)?/)#<python>/$1#g;
  s#\Q$ENV{S_LOCK}\E#<CPU_LOCK>#g; s#\Q$ENV{S_PY}\E#<CPU_PY>#g; s#\Q$ENV{S_WORK}\E#<CPU_WORK>#g;
  s#\Q$ENV{S_UHOST}\E#<CPU_HOST>#g if length $ENV{S_UHOST};
  s#(?<![\w.-])\Q$ENV{S_HOST}\E(?![\w-])#<CPU_HOST>#g if length $ENV{S_HOST};
  s#/(?:home|Users)/[^/\s"\x27:\\]+#<home>#g; s#(?<![\w.-])/root(?![\w.-])#<home>#g' "$@" \
  || fail "replacing the CPU host's details in the result failed"
perl -ni -e 'if ($skip) { $skip = 0; next if /^\s/ } if (/^\S+:\d+: \w*Warning: /) { $skip = 1; next } print' \
  "$tmp/log" || fail "filtering the log failed"
if [ "$status" = 2 ] && [ ! -f "$tmp/$name" ]; then
  cat "$tmp/log"
  refuse "determinism.py refused its arguments or EXPECT (its status 2, message above): no run was made, and" \
    "$OUT and $LOG are unchanged"
fi
if [ "$status" = 75 ] && [ ! -f "$tmp/$name" ]; then
  cat "$tmp/log"
  echo "second_machine.sh: the CPU host's lock was not free within 7200 s: nothing ran, and $OUT and $LOG are" \
    "unchanged" >&2
  exit 75
fi
{ rm -f "$OUT" && mv -f "$tmp/log" "$LOG"; } || fail "cannot write $LOG"
if [ -f "$tmp/$name" ]; then mv -f "$tmp/$name" "$OUT" || fail "cannot write $OUT"; fi
cat "$LOG"
[ -f "$OUT" ] || fail "no result file came back from the CPU host (remote status $status; see the log above)"
case "$status" in
  0) ;;
  1) echo "second_machine.sh: determinism.py ended with status 1: a difference, a comparison with EXPECT that" \
       "raised, no run finished, or an error outside the runs (the JSON and the log above say which)" >&2 ;;
  3) echo "second_machine.sh: determinism.py ended with status 3: some runs raised (their tracebacks are in the" \
       "JSON); the finished ones are equal" >&2 ;;
  2) echo "second_machine.sh: determinism.py ended with status 2 (refused input) but wrote a JSON: not its" \
       "documented behaviour" >&2; status=1 ;;
  255) echo "second_machine.sh: ssh lost the connection after the result was written: the run's status is" \
         "unknown" >&2; status=1 ;;
  *) echo "second_machine.sh: the remote run ended with status $status" >&2; status=1 ;;
esac
exit $status
