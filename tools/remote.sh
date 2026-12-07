#!/bin/sh
# Run a command in the repo copy on the GPU host and copy results/ back:  tools/remote.sh ./run.sh
# PULL=SUB (environment, on the workstation) copies back only results/SUB/.
# Variables for the remote command go before it as NAME=value words; quote a value with spaces, not the whole
# word (the host's shell must still see an assignment):
#   tools/remote.sh OUT=results/x "RUNS='fp32 f24-g32'" tools/precision_ladder.sh
#
# Steps: tools/sync.sh push (rsync --delete of this checkout into $REMOTE_WORK/repo), the command through ssh in
# that copy, then tools/sync.sh pull [SUB] (the host's results/ into this checkout), unless the command returned 75.
#
# One invocation at a time per checkout. The push rewrites the host's repo copy and the pull copies the host's
# results/ back, so neither may run while another invocation's command runs there. After config.local.sh is found,
# and before the host is contacted, the folder runs/remote.lock of this checkout is made (mkdir, which either makes
# it or finds it: atomic), with this invocation's process ID in runs/remote.lock/pid. It is removed at the end,
# also when the invocation is stopped by HUP, INT or TERM. While it exists, a second invocation is refused with 75
# before it contacts the host, and its message says whether the holder's process still runs. A folder left by an
# invocation that could not clean up (KILL, a crash of the workstation) names a process that no longer runs: remove
# it by hand. runs/ is git-ignored, and neither the push nor tools/second_machine.sh copies it. Not covered: another
# checkout with the same REMOTE_WORK (give each checkout its own), a job started on the host by hand, and a remote
# command that goes on running on the host after this invocation was stopped (ssh does not stop it; look with
# tools/host_status.sh before the next invocation).
#
# Exit status (docs/conventions.md):
#   0    the command and the pull succeeded (a host without results/, or without results/SUB/ for PULL=SUB, is
#        nothing to pull: one line says so, and the status is the command's);
#   1    the push failed (nothing ran), or runs/remote.lock could not be made (nothing was pushed);
#   2    refused: config.local.sh missing, or tools/sync.sh push refused it (nothing ran);
#   75   on the workstation: another invocation of this checkout holds runs/remote.lock; nothing was pushed, run or
#        pulled. From the host: the command's own 75 (the host's shared lock stayed busy for two hours, so it ran
#        nothing): the push had happened (the host's repo copy is this checkout's), and nothing is pulled, so no
#        unfinished result of the lock's holder reaches the workstation; the same command can be given again;
#   129, 130, 143  stopped by HUP, INT, TERM: the lock is released, nothing more is pulled;
#   otherwise the command's status (255 when ssh itself failed); when that is 0 and the pull fails, the pull's
#   (1, or 2 when it refused).
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$here/config.local.sh" ] || { echo "remote.sh: config.local.sh is missing (see config.example.sh)" >&2; exit 2; }
. "$here/config.local.sh"

lock=$here/runs/remote.lock
mkdir -p "$here/runs" || { echo "remote.sh: cannot make runs/ in the checkout: nothing was pushed" >&2; exit 1; }
if ! mkdir "$lock" 2>/dev/null; then
  [ -d "$lock" ] || { echo "remote.sh: cannot make runs/remote.lock: nothing was pushed" >&2; exit 1; }
  holder=$(cat "$lock/pid" 2>/dev/null) || holder=
  case $holder in
    ''|*[!0-9]*) why="no process ID in it yet" ;;
    *) if kill -0 "$holder" 2>/dev/null; then why="its process $holder runs"
       else why="no process $holder runs: if no tools/remote.sh of this checkout runs, remove runs/remote.lock"; fi ;;
  esac
  echo "remote.sh: another tools/remote.sh of this checkout holds runs/remote.lock ($why); nothing was pushed, run" \
    "or pulled" >&2
  exit 75
fi
release() { rm -f "${lock:?}/pid"; rmdir "${lock:?}" 2>/dev/null || :; }
trap release EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
echo $$ > "$lock/pid" || { echo "remote.sh: cannot write runs/remote.lock/pid: nothing was pushed" >&2; exit 1; }

pushed=0
"$here/tools/sync.sh" push || pushed=$?
[ "$pushed" = 0 ] || { echo "remote.sh: the push failed (status $pushed): nothing ran" >&2; exit "$pushed"; }
status=0
$REMOTE_RSYNC_SSH "${REMOTE_HOST}" "cd $REMOTE_WORK/repo && $*" || status=$?
if [ "$status" = 75 ]; then
  echo "remote.sh: the command returned 75 (the host's shared lock stayed busy): nothing ran there, and results/" \
    "is not pulled (it could bring the lock holder's unfinished results)" >&2
  exit 75
fi
pulled=0
"$here/tools/sync.sh" pull ${PULL:+"$PULL"} || pulled=$?
[ "$pulled" = 0 ] || echo "remote.sh: the pull failed (status $pulled); the remote command's status was $status" >&2
[ "$status" != 0 ] || status=$pulled
exit $status
