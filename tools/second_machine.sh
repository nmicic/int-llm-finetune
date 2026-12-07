#!/bin/sh
# Run tools/determinism.py on the second machine (the CPU host of config.local.sh) and bring its JSON back.
# Run on the workstation:
#   [MODEL=NAME] [EXPECT=FILE] [OUT=FILE] [PAIRS=...] tools/second_machine.sh [determinism.py arguments ...]
# e.g.
#   EXPECT=results/determinism/gpu-host.tiny.json tools/second_machine.sh
#   MODEL=smol135 EXPECT=results/determinism/gpu-host.smol135.json tools/second_machine.sh --train mlp@23 --steps 2
#
# Steps:
#   0. check the input before anything is copied (exit 2 otherwise): every config value below set and non-empty,
#      CPU_THREADS a number, MODEL and the file names of OUT and EXPECT made of [A-Za-z0-9._-] only (OUT ending in
#      .json, EXPECT an existing file with a name other than OUT's), PAIRS made of [A-Za-z0-9:,_-];
#   1. copy the repo without .git, results/, runs/, __pycache__ and the two config files to $CPU_WORK/repo, and remove
#      the CPU host's previous result of this name there (so no earlier run's JSON can be pulled back). This copy
#      and that of EXPECT run outside the lock, so do not start two of these scripts on one $CPU_WORK at once;
#   2. with MODEL=NAME: copy the checkpoint $MODELS_DIR/NAME from the GPU host to $CPU_WORK/models/NAME by piping
#      tar from one ssh to the other (nothing is stored on the workstation; symbolic links are followed), unless
#      the CPU host already has it, then compare the sha256 of every file on both sides (exit 2 if they differ).
#      The copy is unpacked into NAME.part and moved into place only after its files' sha256 equal the GPU
#      host's; when either side of the stream fails, NAME.part is kept and the next run writes over it. Nothing
#      is deleted except an empty NAME folder (rmdir). A checkpoint directory without files on the GPU host is
#      an error (exit 2). The GPU host's hashing and its side of the tar
#      run under `flock -E 75 -w 7200 $LOCK`, the CPU host's hashing and unpacking under `flock -E 75 -w 7200
#      $CPU_LOCK`, so neither runs beside a timed job. The CPU host's lock is first waited for alone, so the GPU
#      host's lock is not held while a CPU job finishes; while the stream runs it holds both;
#   3. remove the local $OUT, then run determinism.py on the CPU host under `flock -E 75 -w 7200 $CPU_LOCK` with
#      OMP_NUM_THREADS=$CPU_THREADS (and --threads $CPU_THREADS), --pairs $PAIRS and --model $CPU_WORK/models/NAME
#      when MODEL is set. Its stdout and stderr go to ${OUT%.json}.log; the local ssh client's own messages
#      (connection errors, which name the host) go to the terminal only;
#   4. copy its JSON back to $OUT (none coming back is exit 2) and print the log in any case. In both files the
#      CPU host's details are replaced: $CPU_WORK/repo/ is dropped (paths become repo-relative), $CPU_LOCK becomes
#      <CPU_LOCK>, $CPU_WORK <CPU_WORK>, the directory of $CPU_PY (when it is absolute) <CPU_PY>, $CPU_HOST
#      (user@host) and its host part <CPU_HOST>, any path up to site-packages/ or dist-packages/ <site>/, any other
#      path up to torch/, transformers/, safetensors/, tokenizers/ or numpy/ <site>/torch/ etc. (torch's build
#      paths /.../torch/csrc/ are kept), any other path up to lib/pythonN.M/ <python>/lib/pythonN.M/, and
#      /home/USER, /Users/USER and /root <home>, quoted or not (/dev/root is kept; a file without such paths is
#      left byte-identical). Python warning lines (FILE:LINE: XWarning: ...) and the source line printed under
#      each are dropped from the log; other lines that mention a warning stay.
# Variables:
#   MODEL   checkpoint directory name under the GPU host's $MODELS_DIR (default: none, the tiny model).
#   EXPECT  a local result file of determinism.py (e.g. the GPU host's), copied over and passed as --expect.
#   OUT     local result file (default results/determinism/second-machine.${MODEL:-tiny}.json).
#   PAIRS   device:backend pairs (default cpu:ref,cpu:f64).
#   From config.cpu.local.sh (untracked, see config.example.sh; config.local.sh also works, but tools/sync.sh push
#   copies that file to the GPU host): CPU_RSYNC_SSH, CPU_HOST, CPU_WORK, CPU_PY, CPU_LOCK, CPU_THREADS (the CPU
#   host). From config.local.sh, for MODEL: REMOTE_RSYNC_SSH, REMOTE_HOST, MODELS_DIR, LOCK (the GPU host). They
#   go into remote command lines unquoted, so they must not contain spaces or quotes.
# Further arguments go to determinism.py unchanged. They may contain only [A-Za-z0-9._,:@=+/-] (they pass through
# the CPU host's shell), and --out (or an abbreviation of it) is refused: OUT sets it.
# Exit status:
#   0    determinism.py: everything equal (with EXPECT, also equal to that file);
#   1    determinism.py: a difference;
#   2    an empty or invalid config value, a refused MODEL, OUT, EXPECT, PAIRS or argument, a failed copy (repo,
#        checkpoint or EXPECT), checkpoint files that differ between the hosts, determinism.py's own status 2 (a
#        usage error, an invalid --expect file, or a comparison that raised, recorded in the JSON), or no result
#        file came back (the run stopped before writing it, e.g. at import, or the connection failed);
#   3    determinism.py: a run raised (recorded in the JSON with its traceback);
#   75   a lock ($CPU_LOCK, or for MODEL also $LOCK on the GPU host) was not free within 7200 s: nothing ran and
#        no result file is left;
#   255  ssh lost the connection after the result was written: the JSON came back, the run's status is unknown.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here"
[ -f ./config.local.sh ] || { echo "config.local.sh is missing (copy config.example.sh and fill it in)" >&2; exit 2; }
. ./config.local.sh
[ ! -f ./config.cpu.local.sh ] || . ./config.cpu.local.sh
PAIRS=${PAIRS:-cpu:ref,cpu:f64}
OUT=${OUT:-results/determinism/second-machine.${MODEL:-tiny}.json}
EXPECT=${EXPECT:-}
MODEL=${MODEL:-}
LOG=${OUT%.json}.log
name=$(basename "$OUT")
refuse() { echo "$*" >&2; exit 2; }
# need VAR ...: each must be set and non-empty in config.local.sh (the value is never printed)
need() {
  for v in "$@"; do
    eval "[ -n \"\${$v:-}\" ]" || refuse "config.cpu.local.sh / config.local.sh: $v is empty or not set (see config.example.sh)"
  done
}
need CPU_RSYNC_SSH CPU_HOST CPU_WORK CPU_PY CPU_LOCK CPU_THREADS
[ -z "$MODEL" ] || need REMOTE_RSYNC_SSH REMOTE_HOST MODELS_DIR LOCK
case "$CPU_THREADS" in *[!0-9]*) refuse "config.local.sh: CPU_THREADS must be a number" ;; esac
case "$MODEL" in .|..|*[!A-Za-z0-9._-]*) refuse "MODEL must be a directory name made of [A-Za-z0-9._-]" ;; esac
case "$name" in *[!A-Za-z0-9._-]*|.json) refuse "OUT: the file name must be made of [A-Za-z0-9._-]" ;; esac
case "$name" in *.json) ;; *) refuse "OUT must end in .json" ;; esac
case "$PAIRS" in *[!A-Za-z0-9:,_-]*) refuse "PAIRS must be made of [A-Za-z0-9:,_-]" ;; esac
ename=""
if [ -n "$EXPECT" ]; then
  [ -f "$EXPECT" ] || refuse "EXPECT: no such file"
  ename=$(basename "$EXPECT")
  case "$ename" in *[!A-Za-z0-9._-]*) refuse "EXPECT: the file name must be made of [A-Za-z0-9._-]" ;; esac
  [ "$ename" != "$name" ] || refuse "EXPECT and OUT must have different file names (OUT is removed before the run)"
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
# stop STATUS WHAT: exit 75 when STATUS is 75 (a lock not free), 2 otherwise
stop() {
  if [ "$1" = 75 ]; then echo "$2: the lock was not free within 7200 s" >&2; exit 75; fi
  echo "$2 failed (status $1)" >&2; exit 2
}

rsync -a --delete --exclude .git --exclude runs/ --exclude results/ --exclude __pycache__ \
  --exclude config.local.sh --exclude config.cpu.local.sh -e "$CPU_RSYNC_SSH" "$here/" "$CPU_HOST:$CPU_WORK/repo/" \
  || stop $? "copying the repo"
cpu "mkdir -p $CPU_WORK/repo/results/determinism && rm -f $CPU_WORK/repo/results/determinism/$name \
  && df -h $CPU_WORK | tail -1 | awk '{print \"free disk\", \$4}'" || stop $? "preparing the CPU host"

margs=""
if [ -n "$MODEL" ]; then
  src=$(gpu "$(locked "$LOCK" "$(sums "$MODELS_DIR/$MODEL")")") || stop $? "checkpoint $MODEL: hashing on the GPU host"
  dst=$(cpu "if [ -d $CPU_WORK/models/$MODEL ]; then $(locked "$CPU_LOCK" "$(sums "$CPU_WORK/models/$MODEL")"); fi") \
    || stop $? "checkpoint $MODEL: hashing on the CPU host"
  if [ -z "$src" ]; then refuse "checkpoint $MODEL: no files on the GPU host"; fi
  if [ -z "$dst" ]; then
    echo "copying checkpoint $MODEL from the GPU host"
    # The copy goes to $MODEL.part and is moved into place only after its files' sha256 equal the GPU host's.
    # An empty $MODEL folder is removed (rmdir); a $MODEL.part left by an interrupted copy is written over.
    cpu "mkdir -p $CPU_WORK/models && { rmdir $CPU_WORK/models/$MODEL 2>/dev/null || :; } \
      && [ ! -e $CPU_WORK/models/$MODEL ] && mkdir -p $CPU_WORK/models/$MODEL.part" \
      || refuse "checkpoint $MODEL: <CPU_WORK>/models/$MODEL on the CPU host holds folders but no files;" \
                "remove it by hand"
    cpu "$(locked "$CPU_LOCK" true)" || stop $? "checkpoint $MODEL: waiting for the CPU host's lock"
    st=$(mktemp) || refuse "mktemp failed"
    # sh has no pipefail: the GPU side's status goes through a file
    { gpu "flock -E 75 -w 7200 $LOCK tar chf - -C $MODELS_DIR/$MODEL ." && echo 0 > "$st" || echo $? > "$st"; } \
      | cpu "$(locked "$CPU_LOCK" "tar xf - -C $CPU_WORK/models/$MODEL.part")" && cs=0 || cs=$?
    gs=$(cat "$st"); rm -f "$st"
    [ "${gs:-1}" = 0 ] || stop "${gs:-1}" "checkpoint $MODEL: reading on the GPU host (<CPU_WORK>/models/$MODEL.part is kept for the next run)"
    [ "$cs" = 0 ] || stop "$cs" "checkpoint $MODEL: unpacking on the CPU host (<CPU_WORK>/models/$MODEL.part is kept for the next run)"
    dst=$(cpu "$(locked "$CPU_LOCK" "$(sums "$CPU_WORK/models/$MODEL.part")")") \
      || stop $? "checkpoint $MODEL: hashing the copy on the CPU host"
    [ "$src" = "$dst" ] || refuse "checkpoint $MODEL: the copy's file sha256 differ from the GPU host's;" \
      "<CPU_WORK>/models/$MODEL.part is kept (a rerun writes over it; remove it by hand if that does not repair it)"
    cpu "mv $CPU_WORK/models/$MODEL.part $CPU_WORK/models/$MODEL" || stop $? "checkpoint $MODEL: moving the copy into place"
  fi
  if [ "$src" != "$dst" ]; then refuse "checkpoint $MODEL: file sha256 differ between the hosts"; fi
  echo "checkpoint $MODEL: $(echo "$src" | wc -l | tr -d ' ') files, sha256 equal on both hosts"
  margs="--model $CPU_WORK/models/$MODEL"
fi

eargs=""
if [ -n "$EXPECT" ]; then
  rsync -a -e "$CPU_RSYNC_SSH" "$EXPECT" "$CPU_HOST:$CPU_WORK/repo/results/determinism/$ename" \
    || stop $? "copying EXPECT"
  eargs="--expect results/determinism/$ename"
fi

{ mkdir -p "$(dirname "$OUT")" && rm -f "$OUT"; } || refuse "cannot write $OUT"
status=0
cpu "cd $CPU_WORK/repo && flock -E 75 -w 7200 $CPU_LOCK env OMP_NUM_THREADS=$CPU_THREADS \
  MKL_NUM_THREADS=$CPU_THREADS $CPU_PY tools/determinism.py --pairs $PAIRS --threads $CPU_THREADS \
  --out results/determinism/$name $margs $eargs $* 2>&1" > "$LOG" || status=$?
rsync -a -e "$CPU_RSYNC_SSH" "$CPU_HOST:$CPU_WORK/repo/results/determinism/$name" "$OUT" >/dev/null 2>&1 || :
pydir=$(dirname "$CPU_PY")
case "$pydir" in /?*) ;; *) pydir=/nonexistent ;; esac
case "$CPU_HOST" in *@*) uhost=$CPU_HOST ;; *) uhost="" ;; esac
set -- "$LOG"
if [ -f "$OUT" ]; then set -- "$OUT" "$@"; fi
S_WORK="$CPU_WORK" S_LOCK="$CPU_LOCK" S_PY="$pydir" S_UHOST="$uhost" S_HOST="${CPU_HOST#*@}" perl -pi -e '
  s#\Q$ENV{S_WORK}\E/repo/##g;
  s#/[^\s"\x27:\\]*/(?:site|dist)-packages/#<site>/#g;
  s#/[^\s"\x27:\\]*/(torch|transformers|safetensors|tokenizers|numpy)/(?!csrc/)#<site>/$1/#g;
  s#/[^\s"\x27:\\]*/(lib(?:64)?/python\d+(?:\.\d+)?/)#<python>/$1#g;
  s#\Q$ENV{S_LOCK}\E#<CPU_LOCK>#g; s#\Q$ENV{S_PY}\E#<CPU_PY>#g; s#\Q$ENV{S_WORK}\E#<CPU_WORK>#g;
  s#\Q$ENV{S_UHOST}\E#<CPU_HOST>#g if length $ENV{S_UHOST};
  s#(?<![\w.-])\Q$ENV{S_HOST}\E(?![\w-])#<CPU_HOST>#g if length $ENV{S_HOST};
  s#/(?:home|Users)/[^/\s"\x27:\\]+#<home>#g; s#(?<![\w.-])/root(?![\w.-])#<home>#g' "$@" \
  || refuse "sanitising the result failed"
perl -ni -e 'if ($skip) { $skip = 0; next if /^\s/ } if (/^\S+:\d+: \w*Warning: /) { $skip = 1; next } print' \
  "$LOG" || refuse "filtering the log failed"
cat "$LOG"
if [ ! -f "$OUT" ]; then
  if [ "$status" = 75 ]; then echo "the CPU host's lock was not free within 7200 s; nothing ran" >&2
  else echo "no result file came back from the CPU host (remote status $status; see the log above)" >&2; status=2; fi
fi
exit $status
