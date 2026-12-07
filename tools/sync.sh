#!/bin/sh
# Copy the repo to the GPU host, and results between it and the workstation (config.local.sh: REMOTE_RSYNC_SSH,
# REMOTE_HOST, REMOTE_WORK; for pull and fetch also MODEL_TINYLLAMA, MODELS_DIR and, optional, RELEASE_DIR).
#   tools/sync.sh [push]                 copy the repo, with config.local.sh, to $REMOTE_WORK/repo
#   tools/sync.sh pull [SUB]             copy the GPU host's results/ (or only results/SUB/) back into the repo
#   tools/sync.sh push-results FILE...   copy the committed versions of result files to $REMOTE_WORK/repo
#   tools/sync.sh fetch PATH... DEST     copy files of the GPU host's work directory into the local folder DEST
#   tools/sync.sh scrub FILE...          replace the hosts' details in local files under results/, in place
#
# push: rsync --delete of the repo without .git, results/, runs/, __pycache__ and config.cpu.local.sh; results/ and
#   runs/ on the host are kept. config.local.sh goes along, so it may not set a CPU_ variable (the second machine's
#   details belong in config.cpu.local.sh, which stays on the workstation): refused. When $REMOTE_WORK does not
#   exist, it is created with the marker file .intft-work, which tells tools/clean_hosts.sh that the tools made it
#   (an existing directory is never marked here: tools/clean_hosts.sh --adopt does that after showing it).
# pull: nothing is deleted on either side, but a local file under the pulled folder is replaced by the host's copy
#   when they differ. So a summary written again on the workstation only is undone by the next pull: write it again
#   on the host (through tools/remote.sh), or commit it and copy it there with push-results. tools/check_pull.sh
#   shows what a full pull would change. Before rsync, one read-only look on the host finds the nearest existing
#   part of the path of results/SUB/ (or results/) there. When that part is a folder that can be listed and lacks
#   the next part (no work directory, no results/, no results/SUB/), there is nothing to pull: one line says so,
#   nothing is made locally, status 0. When results/SUB is not a folder, or the nearest existing part is a file, a
#   dangling link or a folder that cannot be listed (whether results/SUB exists is then unknown), status 1, with a
#   message that names no host path, nothing made locally. SUB is made of [A-Za-z0-9._/+-] without '..' (it goes
#   into the look's command line). When rsync fails, the files it copied stay, with the host's paths replaced as
#   after a pull that succeeded, and the empty folders the pull made are removed (results/SUB/ too when the pull
#   made it); folders that were there before stay. A pull interrupted while rsync runs (Ctrl-C, HUP, TERM) exits 1
#   after replacing the host's paths in the files rsync copied.
# push, push-results, pull and fetch show rsync's, ssh's and tar's messages (on either stream) with the host's name
#   (user@host and host, in any case) <host>, its work directory <REMOTE_WORK>, "port N" "port <port>", "]:N"
#   "]:<port>", every IPv4 or IPv6 address <address> and home folders <home> (host_msgs in tools/host_text.sh, as
#   tools/host_status.sh prints them).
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
# scrub: for a local file that holds the hosts' details, such as a step log of tools/precision_round.sh (which
#   calls scrub after each step). Each FILE (relative to the current folder, or absolute) must be a regular file
#   under the repo's results/, reached through no symbolic link (results/ itself included); anything else, '.',
#   '..' or '//' in a FILE, or no FILE refuses the whole call before a file is changed. In each file it replaces
#   what config.local.sh names: the GPU host's paths as pull does (<REMOTE_WORK>, <MODELS_DIR>,
#   <MODEL_TINYLLAMA>, <RELEASE_DIR>, <site>, <python>, <home>), REMOTE_HOST (user@host, then the host part not
#   inside a longer name; both in any case, as ssh prints the host in lower case) <REMOTE_HOST>, and each port the
#   ssh commands of the configs name (-p N, -pN, -o Port=N in REMOTE_RSYNC_SSH, and CPU_RSYNC_SSH when
#   config.cpu.local.sh exists) where it follows "port ", "]:" or "-p" (optionally a blank): <port>; when
#   config.cpu.local.sh exists, also the second machine's details as tools/second_machine.sh replaces them
#   (tools/host_text.sh: <CPU_WORK>, <CPU_LOCK>, <CPU_PY>, <CPU_HOST>; a CPU_PY under $HOME/, ${HOME}/ or ~/ under
#   any home folder). The configured paths of both configs are replaced the longest first, so a path that starts
#   with another (a checkpoint inside MODELS_DIR, a CPU_WORK /w/work-cpu beside a REMOTE_WORK /w/work) becomes its
#   own name; paths match in their own case only. Last, on a message line of ssh, rsync, scp or sftp (HT_MSG in
#   tools/host_text.sh, as the line was before scrub: "ssh: ...", "Connection closed by ...", "... port N", ...),
#   every IPv4 or IPv6 address (HT_ADDR) becomes <address>; tools/privacy_check.py flags such addresses where
#   scrub was not run. It replaces nothing else: not a number that equals a port elsewhere ("port 2200" stays when
#   no ssh command of the configs names 2200), not an address on another line, a user without its host, LOCK,
#   PY_ENV or other values. A file without such details is left untouched (its time too); a second scrub changes
#   nothing. Prints "scrub: K of N file(s) changed".
# REMOTE_WORK goes into remote command lines: it must be an absolute path of [A-Za-z0-9._/+-] without '..'.
# Exit status: 0 done (for pull also: the host has no results/SUB/, nothing to pull); 1 the copy failed (rsync, ssh
#   or tar; their status is printed; for pull also a results/SUB/ that is not a folder on the host, a part of its
#   path that is a file or a dangling link, a folder on it that cannot be listed, or a look at the host that
#   failed), or making results/SUB/, the replacement of the host's paths or a local move failed, or a pull was
#   interrupted; for scrub: reading or writing a FILE failed (each is named; the other files are still done);
#   2 refused (usage, config.local.sh missing, or setting a CPU_ variable for push, REMOTE_WORK not as above, a SUB
#   outside results/ or not as above, a refused FILE, PATH or DEST): nothing was copied or changed.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
usage="usage: tools/sync.sh [push | pull [SUB] | push-results FILE... | fetch PATH... DEST | scrub FILE...]"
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
. "$here/tools/host_text.sh"
MARKER=.intft-work
# a remote command line that creates $REMOTE_WORK with the marker when it does not exist
mkwork="[ -e $REMOTE_WORK ] || { mkdir -p $REMOTE_WORK && echo \"intft work directory: made by tools/sync.sh on \
\$(date -u +%Y-%m-%dT%H:%MZ); tools/clean_hosts.sh removes what the tools made here\" > $REMOTE_WORK/$MARKER; }"
gpu() { $REMOTE_RSYNC_SSH "$REMOTE_HOST" "$@"; }
# The GPU host's paths (see pull below for the rules): gpu_paths, the words of S_PATHS for HT_PATHS of
# tools/host_text.sh (the values of config.local.sh from S_WREPO, S_WORK, S_MODELS, S_MODEL, S_REL, gpu_env; the
# longest first), and any_paths, the paths of any host (site-packages, Python, homes), which go last. An empty or
# unset value of config.local.sh gives no rule.
gpu_paths='S_WREPO= S_WORK=<REMOTE_WORK> S_MODELS=<MODELS_DIR> S_MODEL=<MODEL_TINYLLAMA> S_REL=<RELEASE_DIR>'
gpu_env() {
  S_WREPO=$REMOTE_WORK/repo/ S_WORK=$REMOTE_WORK S_MODELS=${MODELS_DIR:-} S_MODEL=${MODEL_TINYLLAMA:-} \
    S_REL=${RELEASE_DIR:-}
  export S_WREPO S_WORK S_MODELS S_MODEL S_REL
}
any_paths='s#/[^\s"\x27:\\]*/(?:site|dist)-packages/#<site>/#g;
    s#/[^\s"\x27:\\]*/(torch|transformers|safetensors)/(?!csrc/)#<site>/$1/#g;
    s#/[^\s"\x27:\\]*/(lib(?:64)?/python\d+(?:\.\d+)?/)#<python>/$1#g;
    s#/(?:home|Users)/[^/\s"\x27:\\]+#<home>#g; s#(?<![\w.-])/root(?![\w.-])#<home>#g;'
# scrub's rules for the GPU host's name and the ports (values from S_UHOST, S_HOST, S_SSH, S_CSSH): REMOTE_HOST as
# user@host, then its host part not inside a longer name (both in any case); each port the ssh commands name (-p N,
# -pN, -o Port=N, -oPort=N) after "port ", "]:" or "-p" (one blank or none), never a longer number
host_rules='BEGIN { for my $s (grep { defined } @ENV{qw(S_SSH S_CSSH)}) {
      push @P, $s =~ /(?<!\S)-p\s*(\d+)(?!\S)/g, $s =~ /(?<!\S)-o\s*Port=(\d+)(?!\S)/gi } }
    s#\Q$ENV{S_UHOST}\E#<REMOTE_HOST>#gi if length $ENV{S_UHOST};
    s#(?<![\w.-])\Q$ENV{S_HOST}\E(?![\w-])#<REMOTE_HOST>#gi if length $ENV{S_HOST};
    for my $p (@P) { s#\b(port )$p(?![0-9])#$1<port>#gi; s#\]:$p(?![0-9])#]:<port>#g;
      s#(?<![\w-])(-p ?)$p(?![0-9])#$1<port>#g }'
# scrub's address rule (HT_MSG and HT_ADDR of tools/host_text.sh, from S_MSG and S_ADDR): msg_test, first, tells
# from the line as read whether it is a message of ssh, rsync, scp or sftp; msg_addr, after the values of the
# configs (a configured address is named), replaces each address of such a line by <address>
msg_test='BEGIN { $RA = qr/$ENV{S_ADDR}/x; $RM = qr/$ENV{S_MSG}/x } $msg = /$RM/;'
msg_addr='s#$RA#<address>#g if $msg;'
# replace_paths START... [FIND TESTS]: replace the GPU host's paths, in place, in the files find selects.
replace_paths() {
  (gpu_env; S_PATHS=$gpu_paths find "$@" -exec perl -pi -e "$HT_PATHS $any_paths" {} +)
}
# replace_pulled: replace_paths in the text files of results/$sub (pull)
replace_pulled() {
  replace_paths "$here/results/$sub" -type f \( -name '*.json' -o -name '*.md' -o -name '*.log' -o -name '*.txt' \
    -o -name '*.tsv' \)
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
# use_tmp WHAT: make the temporary folder $tmp (for the messages of ssh, rsync and tar), removed at exit: files,
# then folders (WHAT names the subcommand in the message when mktemp fails)
use_tmp() {
  tmp=$(mktemp -d) || fail "$1: mktemp failed"
  trap 'find "$tmp" ! -type d -exec rm -f {} + 2>/dev/null; find "$tmp" -depth -type d -exec rmdir {} + 2>/dev/null' \
    EXIT
  trap 'exit 1' HUP INT TERM
}
# local_err FILE: print FILE (messages of find, mkdir or perl on the workstation) on stderr with the repo's path
# dropped, so that the paths in it are relative to the repo
local_err() {
  [ -s "$1" ] || return 0
  S_HERE=$here perl -pe 's#\Q$ENV{S_HERE}\E/##g' "$1" >&2 || :
}
# scrub_name FILE: FILE as scrub names it: relative to the repo when it is in it, else not at all (an absolute path
# outside the repo may name a home folder)
scrub_name() {
  case "$1" in
    /*) case "$1" in "$here"/*) echo "${1#"$here"/}" ;; *) echo "a FILE outside the repo" ;; esac ;;
    *) echo "$1" ;;
  esac
}
# pull_interrupted: pull's trap while rsync runs (Ctrl-C, HUP, TERM): rsync's messages, then the host's paths replaced
# in the files it copied (they stay), then status 1; the folders the pull made stay too
pull_interrupted() {
  trap '' HUP INT TERM
  show_err "$tmp/err"
  replace_pulled 2>/dev/null \
    || fail "pull: interrupted, and replacing the host's paths in the files rsync copied failed"
  fail "pull: interrupted; the files rsync copied stay, with the host's paths replaced"
}
# show_err FILE: print FILE (messages of ssh, rsync or tar) on stderr with the GPU host's name, port, address, work
# directory and home folders replaced (host_msgs in tools/host_text.sh, as tools/host_status.sh prints them)
show_err() {
  [ -s "$1" ] || return 0
  host_msgs "$1" "$REMOTE_HOST" "$REMOTE_WORK" "<REMOTE_WORK>" >&2 || :
}

case "${1:-push}" in
  push)
    [ $# -le 1 ] || refuse "$usage"
    set_cpu=$(grep -E '^[[:space:]]*(export[[:space:]]+)?CPU_[A-Za-z0-9_]*=' "$here/config.local.sh" \
      | sed -E 's/^[[:space:]]*(export[[:space:]]+)?(CPU_[A-Za-z0-9_]*)=.*/\2/' | tr '\n' ' ') || :
    [ -z "$set_cpu" ] || refuse "config.local.sh sets ${set_cpu}and push copies that file to the GPU host:" \
      "move these lines to config.cpu.local.sh"
    use_tmp push
    rs=0
    gpu "$mkwork" >"$tmp/err" 2>&1 || rs=$?
    show_err "$tmp/err"
    [ "$rs" = 0 ] || fail "push: creating the work directory on the GPU host failed (status $rs)"
    rsync -a --delete --exclude .git --exclude runs/ --exclude results/ --exclude __pycache__ \
      --exclude config.cpu.local.sh -e "$REMOTE_RSYNC_SSH" "$here/" "$REMOTE_HOST:$REMOTE_WORK/repo/" \
      >"$tmp/err" 2>&1 || rs=$?                   # the host's messages may come on either stream (openrsync: stdout)
    show_err "$tmp/err"
    [ "$rs" = 0 ] || fail "push: rsync failed (status $rs)" ;;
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
    use_tmp push-results
    git archive --format=tar HEAD -- "$@" > "$tmp/archive.tar" || fail "push-results: git archive failed"
    rs=0
    gpu "$mkwork && mkdir -p $REMOTE_WORK/repo && tar xf - -C $REMOTE_WORK/repo" < "$tmp/archive.tar" \
      >"$tmp/err" 2>&1 || rs=$?
    show_err "$tmp/err"
    [ "$rs" = 0 ] || fail "push-results: copying to the GPU host failed (status $rs)"
    echo "push-results: $# committed file(s) copied to the GPU host's repo copy" ;;
  pull)
    [ $# -le 2 ] || refuse "$usage"
    sub=${2:+${2%/}/}
    case "$sub" in
      /*|*..*|*[!A-Za-z0-9._/+-]*) refuse "pull: SUB must be a folder under results/ ([A-Za-z0-9._/+-], no '..')" ;;
    esac
    use_tmp pull
    # one read-only look on the host: q, the nearest existing part of the path of results/SUB (what lies under a
    # folder that cannot be searched counts as missing, so the walk stops at that folder): is q results/SUB itself
    # (a folder or not), a folder that can be listed, one that cannot, or something else (a file, a dangling link)?
    p=$REMOTE_WORK/repo/results${sub:+/${sub%/}}
    rs=0
    kind=$(gpu "q=$p; while [ ! -e \$q ] && [ ! -L \$q ]; do q=\${q%/*}; q=\${q:-/}; done; \
      if [ \$q = $p ]; then if [ -d \$q ]; then echo folder; else echo other; fi; \
      elif [ ! -d \$q ]; then echo notdir; elif [ -r \$q ] && [ -x \$q ]; then echo none; else echo unlisted; fi" \
      2>"$tmp/err") || rs=$?
    show_err "$tmp/err"
    [ "$rs" = 0 ] || fail "pull: could not reach the GPU host, or the look at its results/ failed (status $rs)"
    case "$kind" in
      folder) ;;
      none) echo "sync.sh: pull: the GPU host has no results/$sub: nothing to pull"; exit 0 ;;
      other) fail "pull: results/${sub%/} on the GPU host is not a folder" ;;
      notdir) fail "pull: on the GPU host, a part of the path of results/${sub%/} is a file or a dangling link" ;;
      unlisted) fail "pull: on the GPU host, a folder on the path of results/${sub%/} cannot be listed, so whether" \
        "it exists is unknown" ;;
      *) fail "pull: the look at the GPU host's results/ gave an unexpected answer" ;;
    esac
    # what the clean-up after a failed rsync keeps: top is the topmost folder the pull makes (none when results/SUB/
    # exists; all under top may go), else the folders under results/SUB/ stay (before), and so does all below those
    # of them that their owner cannot list (closed: what they hold is unknown)
    dst=$here/results${sub:+/${sub%/}} top=
    d=$dst
    while [ ! -d "$d" ]; do top=$d; d=$(dirname "$d"); done
    : > "$tmp/before"; : > "$tmp/closed"
    if [ -z "$top" ]; then
      { find "$dst" -type d \( -perm -500 -o -prune \) > "$tmp/before" &&
        find "$dst" -type d ! -perm -500 -prune > "$tmp/closed"; } 2>"$tmp/lerr" \
        || { local_err "$tmp/lerr"; fail "pull: listing the folders of results/$sub failed"; }
    fi
    mkdir -p "$dst" 2>"$tmp/lerr" || { local_err "$tmp/lerr"; fail "pull: making results/$sub failed"; }
    trap pull_interrupted HUP INT TERM            # from here on, the files rsync copied get the paths replaced
    st=0                                          # the host's messages may come on either stream (openrsync: stdout)
    rsync -a -e "$REMOTE_RSYNC_SSH" "$REMOTE_HOST:$REMOTE_WORK/repo/results/$sub" "$here/results/$sub" \
      >"$tmp/err" 2>&1 || st=$?
    show_err "$tmp/err"
    # replace the GPU host's paths (replace_paths), so results/ holds no host details (a failed run's traceback
    # included): $REMOTE_WORK/repo/ is dropped (paths become repo-relative), $REMOTE_WORK, $MODELS_DIR,
    # $MODEL_TINYLLAMA and $RELEASE_DIR become <REMOTE_WORK>, <MODELS_DIR>, <MODEL_TINYLLAMA> and <RELEASE_DIR>,
    # the longest value first (a checkpoint inside MODELS_DIR becomes <MODEL_TINYLLAMA>, not <MODELS_DIR>/...);
    # any path up to site-packages/ or dist-packages/ becomes <site>/, any other path up to torch/, transformers/
    # or safetensors/ (a PYTHONPATH install) <site>/torch/ etc. (torch's build paths /.../torch/csrc/ in its
    # warnings are kept: they are the same on every host), any other path up to lib/pythonN.M/ (the standard
    # library) <python>/lib/pythonN.M/, and /home/USER, /Users/USER and /root <home>, quoted or not (/dev/root
    # is kept). Files without such paths are left byte-identical.
    # This is done also after a failed rsync, for the files it copied.
    rp=0
    replace_pulled 2>"$tmp/lerr" || rp=1
    local_err "$tmp/lerr"
    if [ "$st" != 0 ]; then                       # leave no empty folder the pull made behind; copied files stay
      find "${top:-$dst}" -depth -type d 2>/dev/null \
        | B=$tmp/before C=$tmp/closed awk 'BEGIN { while ((getline l < ENVIRON["B"]) > 0) keep[l] = 1
            while ((getline l < ENVIRON["C"]) > 0) closed[++n] = l "/" }
          !($0 in keep) { for (i = 1; i <= n; i++) if (index($0, closed[i]) == 1) next; print }' \
        | while IFS= read -r f; do rmdir -- "$f" 2>/dev/null || :; done
      [ "$rp" = 0 ] || fail "pull: rsync failed (status $st), and replacing the host's paths in the files it" \
        "copied failed"
      fail "pull: rsync failed (status $st); the files it copied stay, with the host's paths replaced"
    fi
    [ "$rp" = 0 ] || fail "pull: replacing the host's paths failed" ;;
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
      rsync -a -e "$REMOTE_RSYNC_SSH" "$REMOTE_HOST:$REMOTE_WORK/$p" "$tmp/f/$p" >"$tmp/err" 2>&1 || rs=$?
      show_err "$tmp/err"
      [ "$rs" = 0 ] || fail "fetch: rsync of $p failed (status $rs); nothing was written to $dest"
    done
    replace_paths "$tmp/f" -type f || fail "fetch: replacing the host's paths failed; nothing was written to $dest"
    for p in $paths; do
      { mkdir -p "$dest/$(dirname "$p")" && mv -f "$tmp/f/$p" "$dest/$p"; } || fail "fetch: moving $p into $dest failed"
    done
    echo "fetch: $((n - 1)) file(s) copied to ${dest#./}, the GPU host's paths replaced" ;;
  scrub)
    shift
    [ $# -gt 0 ] || refuse "usage: tools/sync.sh scrub FILE... (files under the repo's results/)"
    { [ -d "$here/results" ] && [ ! -L "$here/results" ]; } || refuse "scrub: the repo's results/ is not a folder" \
      "(or is a symbolic link)"
    res=$(cd -P "$here/results" && env pwd -P) || refuse "scrub: the repo's results/ cannot be entered"
    cwd=$(pwd)
    for f in "$@"; do                   # every FILE is checked before any is changed
      case "$f" in /*) a=$f ;; *) a=${cwd%/}/$f ;; esac
      name=$(scrub_name "$f")
      case "$a/" in */../*|*/./*|*//*) refuse "scrub: $name: '.', '..' or '//' in the path" ;; esac
      { [ -f "$a" ] && [ ! -L "$a" ]; } || refuse "scrub: $name is not a regular file (missing, a folder or a link)"
      d=$(dirname "$a")
      r=$(cd -P "$d" && env pwd -P) || refuse "scrub: the folder of $name cannot be entered"
      case "$r/" in "$res"/*) ;; *) refuse "scrub: $name is not under the repo's results/" ;; esac
      while :; do                       # its folders up to results/: none may be a symbolic link
        [ ! -L "$d" ] || refuse "scrub: $name is reached through a symbolic link"
        [ "$(cd -P "$d" && env pwd -P)" != "$res" ] || break
        [ "$d" != / ] || refuse "scrub: $name is not under the repo's results/"
        d=$(dirname "$d")
      done
    done
    # the paths of both configs in one HT_PATHS (the longest first), then the names; the paths of any host last
    cssh= paths=$gpu_paths prog="$msg_test $HT_PATHS $host_rules"
    if [ -f "$here/config.cpu.local.sh" ]; then
      unset CPU_RSYNC_SSH CPU_HOST CPU_WORK CPU_PY CPU_LOCK CPU_THREADS
      . "$here/config.cpu.local.sh"
      cpu_vars
      cssh=${CPU_RSYNC_SSH:-} paths="$paths $HT_CPU_PATHS" prog="$prog $HT_CPU_SITE $HT_CPU_NAMES"
    fi
    prog="$prog $msg_addr $any_paths"
    gpu_env
    case "$REMOTE_HOST" in *@*) uhost=$REMOTE_HOST ;; *) uhost= ;; esac
    use_tmp scrub
    n=0 k=0 bad=0
    for f in "$@"; do                   # perl -pi would exit 0 when it cannot write: a copy, compared, written back
      n=$((n + 1))
      if { S_PATHS=$paths S_UHOST=$uhost S_HOST=${REMOTE_HOST#*@} S_SSH=${REMOTE_RSYNC_SSH:-} S_CSSH=$cssh \
           S_ADDR=$HT_ADDR S_MSG=$HT_MSG perl -pe "$prog" < "$f" > "$tmp/out"; } 2>"$tmp/lerr"; then
        ! cmp -s "$f" "$tmp/out" || continue
        if { cat "$tmp/out" > "$f"; } 2>"$tmp/lerr"; then k=$((k + 1)); continue; fi
      fi
      local_err "$tmp/lerr"
      echo "sync.sh: scrub: replacing the hosts' details in $(scrub_name "$f") failed" >&2
      bad=1
    done
    echo "scrub: $k of $n file(s) changed"
    [ "$bad" = 0 ] || exit 1 ;;
  *) refuse "$usage" ;;
esac
