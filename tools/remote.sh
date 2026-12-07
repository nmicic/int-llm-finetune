#!/bin/sh
# Run a command in the repo copy on the GPU host and copy results/ back:  tools/remote.sh ./run.sh
# PULL=SUB (environment, on the workstation) copies back only results/SUB/.
# Variables for the remote command go before it as NAME=value words; quote a value with spaces, not the whole
# word (the host's shell must still see an assignment):
#   tools/remote.sh OUT=results/x "RUNS='fp32 f24-g32'" tools/precision_ladder.sh
# Exit status: the remote command's; when that is 0 and the pull fails, the pull's.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
. "$here/config.local.sh"
"$here/tools/sync.sh" push
status=0
$REMOTE_RSYNC_SSH "${REMOTE_HOST}" "cd $REMOTE_WORK/repo && $*" || status=$?
pulled=0
"$here/tools/sync.sh" pull ${PULL:+"$PULL"} || pulled=$?
[ "$pulled" = 0 ] || echo "remote.sh: the pull failed (status $pulled); the remote command's status was $status" >&2
[ "$status" != 0 ] || status=$pulled
exit $status
