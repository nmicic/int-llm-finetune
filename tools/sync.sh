#!/bin/sh
# Copy the repo to the GPU host, and results between it and the workstation (config.local.sh: REMOTE_RSYNC_SSH,
# REMOTE_HOST, REMOTE_WORK; for pull and fetch also MODEL_TINYLLAMA, MODELS_DIR and, optional, RELEASE_DIR).
#   tools/sync.sh [push]                 copy the repo, with config.local.sh, to $REMOTE_WORK/repo
#   tools/sync.sh pull [SUB]             copy the GPU host's results/ (or only results/SUB/) back into the repo
#   tools/sync.sh push-results FILE...   copy the committed versions of result files to $REMOTE_WORK/repo
#   tools/sync.sh fetch PATH... DEST     copy files of the GPU host's work directory into the local folder DEST
#
# push: rsync --delete of the repo without .git, results/, runs/, __pycache__ and config.cpu.local.sh; results/ and
#   runs/ on the host are kept. config.local.sh goes along, so it may not set a CPU_ variable (the second machine's
#   details belong in config.cpu.local.sh, which stays on the workstation): refused. When $REMOTE_WORK does not
#   exist, it is created with the marker file .intft-work, which tells tools/clean_hosts.sh that the tools made it
#   (an existing directory is never marked here: tools/clean_hosts.sh --adopt does that after showing it).
# pull: nothing is deleted on either side, but a local file under the pulled folder is replaced by the host's copy
#   when they differ. So a summary written again on the workstation only is undone by the next pull: write it again
#   on the host (through tools/remote.sh), or commit it and copy it there with push-results. tools/check_pull.sh
#   shows what a full pull would change. Before rsync, one read-only look on the host: when it has no results/
#   (or no results/SUB/), there is nothing to pull: one line says so, nothing is made locally, status 0. SUB is
#   made of [A-Za-z0-9._/+-] without '..' (it goes into the look's command line). rsync's and ssh's messages are
#   shown with the host's name, port, work directory and home folders replaced.
# push-results: each FILE is a path under results/, relative to the repo root, of a committed file that is equal to
#   its committed version (HEAD). The files go as `git archive HEAD -- FILE...` through ssh to tar in
#   $REMOTE_WORK/repo (with the marker, as for push), so the next pull returns them unchanged. A FILE outside
#   results/, missing, not committed or changed since HEAD refuses the whole call: nothing is copied.
# fetch: each PATH is a file of the GPU host's work directory, relative to $REMOTE_WORK (e.g. repo/runs/chain7.sh
#   or phase5.log), and lands at DEST/PATH (folders made as needed; a file already there is replaced). DEST is a
#   folder relative to the current one, or absolute, outside the repo's results/ (which only the tools that make
#   results write). The host's paths are replaced in every fetched file as pull replaces them (scripts and binary
#   files included: fetch is meant for job chains, logs and records). Before anything is copied, a PATH that is
#   absolute, has a '.', '..' or empty component or a character outside [A-Za-z0-9._/+-], and a DEST in results/
#   (also through a symbolic link) or with a '..' are refused without contacting the host; then one read-only look
#   on the host refuses a PATH that is not a regular file of the work directory (missing, a folder, a symbolic
#   link, or reached through a linked folder). The files are copied into a temporary folder and moved into DEST
#   only when every copy succeeded, so a failed fetch leaves DEST as it was.
# REMOTE_WORK goes into remote command lines: it must be an absolute path of [A-Za-z0-9._/+-] without '..'.
# Exit status: 0 done (for pull also: the host has no results/SUB/, nothing to pull); 1 the copy failed (rsync, ssh
#   or tar; their status is printed; for pull also a results/SUB/ that is not a folder on the host, or a look at
#   the host that failed), or the replacement of the host's paths or a local move failed; 2 refused (usage,
#   config.local.sh missing, or setting a CPU_ variable for push, REMOTE_WORK not as above, a SUB outside results/
#   or not as above, a refused FILE, PATH or DEST): nothing was copied.
# bash 3.2 run as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap, so a crash would read
# as success: where dash exists, this script runs under it.
[ -z "${BASH_VERSION:-}" ] || ! command -v dash >/dev/null 2>&1 || exec dash "$0" "$@"
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
usage="usage: tools/sync.sh [push | pull [SUB] | push-results FILE... | fetch PATH... DEST]"
refuse() { echo "sync.sh: $*" >&2; exit 2; }
fail() { echo "sync.sh: $*" >&2; exit 1; }
[ -f "$here/config.local.sh" ] || refuse "config.local.sh is missing (copy config.example.sh and fill it in)"
. "$here/config.local.sh"
case "${REMOTE_WORK:-}" in
  /*[!/]*) ;;
  *) refuse "REMOTE_WORK in config.local.sh must be an absolute path (see config.example.sh)" ;;
esac
case "$REMOTE_WORK" in
  *[!A-Za-z0-9._/+-]*|*..*) refuse "REMOTE_WORK in config.local.sh: only [A-Za-z0-9._/+-], and no '..'" ;;
esac
MARKER=.intft-work
# a remote command line that creates $REMOTE_WORK with the marker when it does not exist
mkwork="[ -e $REMOTE_WORK ] || { mkdir -p $REMOTE_WORK && echo \"intft work directory: made by tools/sync.sh on \
\$(date -u +%Y-%m-%dT%H:%MZ); tools/clean_hosts.sh removes what the tools made here\" > $REMOTE_WORK/$MARKER; }"
gpu() { $REMOTE_RSYNC_SSH "$REMOTE_HOST" "$@"; }
# replace_paths START... [FIND TESTS]: replace the GPU host's paths, in place, in the files find selects (see pull
# below for the rules). An empty or unset value of config.local.sh gives no replacement.
replace_paths() {
  S_MODEL=${MODEL_TINYLLAMA:-} S_MODELS=${MODELS_DIR:-} S_WORK=$REMOTE_WORK S_REL=${RELEASE_DIR:-} \
    find "$@" -exec perl -pi -e 's#\Q$ENV{S_WORK}\E/repo/##g; s#\Q$ENV{S_WORK}\E#<REMOTE_WORK>#g;
    s#\Q$ENV{S_MODELS}\E#<MODELS_DIR>#g if length $ENV{S_MODELS};
    s#\Q$ENV{S_MODEL}\E#<MODEL_TINYLLAMA>#g if length $ENV{S_MODEL};
    s#\Q$ENV{S_REL}\E#<RELEASE_DIR>#g if length $ENV{S_REL};
    s#/[^\s"\x27:\\]*/(?:site|dist)-packages/#<site>/#g;
    s#/[^\s"\x27:\\]*/(torch|transformers|safetensors)/(?!csrc/)#<site>/$1/#g;
    s#/[^\s"\x27:\\]*/(lib(?:64)?/python\d+(?:\.\d+)?/)#<python>/$1#g;
    s#/(?:home|Users)/[^/\s"\x27:\\]+#<home>#g; s#(?<![\w.-])/root(?![\w.-])#<home>#g' {} +
}
# realdir PATH: the physical path of PATH, which need not exist (its nearest existing folder is resolved); fails
# when a part of it exists and is not a folder
realdir() {
  _rd_p=$1 _rd_rest=
  while [ ! -d "$_rd_p" ]; do
    [ ! -e "$_rd_p" ] && [ ! -L "$_rd_p" ] || return 1
    _rd_rest=/$(basename "$_rd_p")$_rd_rest
    _rd_p=$(dirname "$_rd_p")
  done
  _rd_p=$(cd -P "$_rd_p" && env pwd -P) || return 1     # env: the program, which gives a folder's own case
  printf '%s%s\n' "${_rd_p%/}" "$_rd_rest"
}
# show_err FILE: print FILE (messages of ssh or rsync) on stderr with the GPU host's name, port, work directory and
# home folders replaced, as tools/host_status.sh prints them
show_err() {
  [ -s "$1" ] || return 0
  S_UHOST=$REMOTE_HOST S_HOST=${REMOTE_HOST#*@} S_WORK=$REMOTE_WORK perl -pe 's#\Q$ENV{S_WORK}\E#<REMOTE_WORK>#g;
    s#\Q$ENV{S_UHOST}\E#<host>#g; s#(?<![\w.-])\Q$ENV{S_HOST}\E(?![\w-])#<host>#g; s#\bport \d+#port <port>#g;
    s#/(?:home|Users)/[^/\s"\x27:\\]+#<home>#g' "$1" >&2 || :
}

case "${1:-push}" in
  push)
    [ $# -le 1 ] || refuse "$usage"
    set_cpu=$(grep -E '^[[:space:]]*(export[[:space:]]+)?CPU_[A-Za-z0-9_]*=' "$here/config.local.sh" \
      | sed -E 's/^[[:space:]]*(export[[:space:]]+)?(CPU_[A-Za-z0-9_]*)=.*/\2/' | tr '\n' ' ') || :
    [ -z "$set_cpu" ] || refuse "config.local.sh sets ${set_cpu}and push copies that file to the GPU host:" \
      "move these lines to config.cpu.local.sh"
    gpu "$mkwork" || fail "push: creating the work directory on the GPU host failed (status $?)"
    rsync -a --delete --exclude .git --exclude runs/ --exclude results/ --exclude __pycache__ \
      --exclude config.cpu.local.sh -e "$REMOTE_RSYNC_SSH" "$here/" "$REMOTE_HOST:$REMOTE_WORK/repo/" \
      || fail "push: rsync failed (status $?)" ;;
  push-results)
    shift
    [ $# -gt 0 ] || refuse "usage: $0 push-results FILE... (paths under results/, relative to the repo)"
    cd "$here"
    for f in "$@"; do
      case "$f" in
        results/?*) ;;
        *) refuse "push-results: $f is not a path under results/ (relative to the repo)" ;;
      esac
      case "/$f/" in */../*|*/./*|*//*) refuse "push-results: $f: '.', '..' or '//' in the path" ;; esac
      { [ -f "$f" ] && [ ! -L "$f" ]; } || refuse "push-results: $f: no such file"
      blob=$(git rev-parse --verify --quiet "HEAD:$f") || refuse "push-results: $f is not committed"
      [ "$(git hash-object -- "$f")" = "$blob" ] || refuse "push-results: $f differs from HEAD (commit it first)"
    done
    tar=$(mktemp) || fail "push-results: mktemp failed"
    trap 'rm -f "$tar"' EXIT
    trap 'exit 1' HUP INT TERM
    git archive --format=tar HEAD -- "$@" > "$tar" || fail "push-results: git archive failed"
    gpu "$mkwork && mkdir -p $REMOTE_WORK/repo && tar xf - -C $REMOTE_WORK/repo" < "$tar" \
      || fail "push-results: copying to the GPU host failed (status $?)"
    echo "push-results: $# committed file(s) copied to the GPU host's repo copy" ;;
  pull)
    [ $# -le 2 ] || refuse "$usage"
    sub=${2:+${2%/}/}
    case "$sub" in
      /*|*..*|*[!A-Za-z0-9._/+-]*) refuse "pull: SUB must be a folder under results/ ([A-Za-z0-9._/+-], no '..')" ;;
    esac
    tmp=$(mktemp -d) || fail "pull: mktemp failed"
    trap 'find "$tmp" ! -type d -exec rm -f {} + 2>/dev/null; find "$tmp" -depth -type d -exec rmdir {} + 2>/dev/null' \
      EXIT
    trap 'exit 1' HUP INT TERM
    # one read-only look on the host: is results/SUB a folder there (a missing work directory has none)?
    p=$REMOTE_WORK/repo/results/${sub%/}
    rs=0
    kind=$(gpu "if [ -d $p ]; then echo folder; elif [ -e $p ] || [ -L $p ]; then echo other; else echo none; fi" \
      2>"$tmp/err") || rs=$?
    show_err "$tmp/err"
    [ "$rs" = 0 ] || fail "pull: could not reach the GPU host, or the look at its results/ failed (status $rs)"
    case "$kind" in
      folder) ;;
      none) echo "sync.sh: pull: the GPU host has no results/$sub: nothing to pull"; exit 0 ;;
      other) fail "pull: results/${sub%/} on the GPU host is not a folder" ;;
      *) fail "pull: the look at the GPU host's results/ gave an unexpected answer" ;;
    esac
    made=0; [ -d "$here/results/$sub" ] || made=1
    mkdir -p "$here/results/$sub"
    st=0                                          # the host's messages may come on either stream (openrsync: stdout)
    rsync -a -e "$REMOTE_RSYNC_SSH" "$REMOTE_HOST:$REMOTE_WORK/repo/results/$sub" "$here/results/$sub" \
      >"$tmp/err" 2>&1 || st=$?
    show_err "$tmp/err"
    if [ "$st" != 0 ]; then                       # leave no empty folder behind
      [ "$made" = 0 ] || rmdir "$here/results/$sub" 2>/dev/null || true
      fail "pull: rsync failed (status $st)"
    fi
    # replace the GPU host's paths (replace_paths), so results/ holds no host details (a failed run's traceback
    # included): $REMOTE_WORK/repo/ is dropped (paths become repo-relative), $REMOTE_WORK, $MODELS_DIR,
    # $MODEL_TINYLLAMA and $RELEASE_DIR become <REMOTE_WORK>, <MODELS_DIR>, <MODEL_TINYLLAMA> and <RELEASE_DIR>;
    # any path up to site-packages/ or dist-packages/ becomes <site>/, any other path up to torch/, transformers/
    # or safetensors/ (a PYTHONPATH install) <site>/torch/ etc. (torch's build paths /.../torch/csrc/ in its
    # warnings are kept: they are the same on every host), any other path up to lib/pythonN.M/ (the standard
    # library) <python>/lib/pythonN.M/, and /home/USER, /Users/USER and /root <home>, quoted or not (/dev/root
    # is kept). Files without such paths are left byte-identical.
    replace_paths "$here/results/$sub" -type f \( -name '*.json' -o -name '*.md' -o -name '*.log' -o -name '*.txt' \
      -o -name '*.tsv' \) || fail "pull: replacing the host's paths failed" ;;
  fetch)
    shift
    [ $# -ge 2 ] || refuse "usage: tools/sync.sh fetch PATH... DEST (PATH relative to the GPU host's REMOTE_WORK)"
    paths="" n=0
    for a; do
      n=$((n + 1))
      if [ "$n" = $# ]; then dest=$a; break; fi
      case "$a" in
        ""|/*) refuse "fetch: '$a': a PATH is relative to the GPU host's work directory" ;;
        *[!A-Za-z0-9._/+-]*) refuse "fetch: a PATH may hold only [A-Za-z0-9._/+-]" ;;
      esac
      case "/$a/" in */../*|*/./*|*//*) refuse "fetch: $a: '.', '..' or an empty component in the path" ;; esac
      paths="$paths $a"
    done
    case "/$dest/" in //|*/../*) refuse "fetch: DEST '$dest': a folder, without '..'" ;; esac
    case "$dest" in /*) ;; *) dest=./$dest ;; esac     # a DEST starting with - is no option of find, mkdir or mv
    [ ! -e "$dest" ] || [ -d "$dest" ] || refuse "fetch: DEST $dest exists and is not a folder"
    real=$(realdir "$dest") || refuse "fetch: DEST $dest: a part of it exists and is not a folder"
    res=$(realdir "$here/results") || res=$here/results
    case "$real/" in "$res"/*) refuse "fetch: DEST $dest is in the repo's results/, which only the tools that make" \
      "results write" ;; esac
    for p in $paths; do                  # a link inside DEST may not lead a file into results/ either
      case "$p" in */*) d=$dest/${p%/*} ;; *) d=$dest ;; esac
      r=$(realdir "$d") || refuse "fetch: $d: a part of it exists and is not a folder"
      case "$r/" in "$res"/*) refuse "fetch: $d leads into the repo's results/ (a symbolic link)" ;; esac
      [ ! -d "$dest/$p" ] || refuse "fetch: $dest/$p is a folder"
    done
    tmp=$(mktemp -d) || fail "fetch: mktemp failed"
    trap 'find "$tmp" ! -type d -exec rm -f {} + 2>/dev/null; find "$tmp" -depth -type d -exec rmdir {} + 2>/dev/null' \
      EXIT
    trap 'exit 1' HUP INT TERM
    # one read-only look on the host: each PATH must be a regular file (not a link) inside the work directory
    rs=0
    bad=$(gpu "if cd $REMOTE_WORK 2>/dev/null; then w=\$(pwd -P); else w=; fi; for p in $paths; do \
      d=\$(cd -P \"\$(dirname \"\$p\")\" 2>/dev/null && pwd -P) || d=; \
      if [ -n \"\$w\" ]; then case \"\$d/\" in \"\$w\"/*) [ -f \"\$p\" ] && [ ! -L \"\$p\" ] && continue ;; esac; fi; \
      echo \"\$p\"; done" 2>"$tmp/err") || rs=$?
    show_err "$tmp/err"
    [ "$rs" = 0 ] || fail "fetch: could not reach the GPU host, or the look at its files failed (status $rs)"
    # shellcheck disable=SC2086  # the PATHs, made of [A-Za-z0-9._/+-] only
    [ -z "$bad" ] || refuse "fetch: not a regular file of the GPU host's work directory (missing, a folder, a" \
      "link or under a linked folder):" $bad
    for p in $paths; do
      mkdir -p "$tmp/f/$(dirname "$p")" || fail "fetch: mkdir in a temporary folder failed"
      rs=0
      rsync -a -e "$REMOTE_RSYNC_SSH" "$REMOTE_HOST:$REMOTE_WORK/$p" "$tmp/f/$p" 2>"$tmp/err" || rs=$?
      show_err "$tmp/err"
      [ "$rs" = 0 ] || fail "fetch: rsync of $p failed (status $rs); nothing was written to $dest"
    done
    replace_paths "$tmp/f" -type f || fail "fetch: replacing the host's paths failed; nothing was written to $dest"
    for p in $paths; do
      { mkdir -p "$dest/$(dirname "$p")" && mv -f "$tmp/f/$p" "$dest/$p"; } || fail "fetch: moving $p into $dest failed"
    done
    echo "fetch: $((n - 1)) file(s) copied to ${dest#./}, the GPU host's paths replaced" ;;
  *) refuse "$usage" ;;
esac
