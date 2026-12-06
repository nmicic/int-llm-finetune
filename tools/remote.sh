#!/bin/sh
# Run a command in the repo copy on the GPU host and copy results/ back:  tools/remote.sh ./run.sh
# PULL=SUB (environment, on the workstation) copies back only results/SUB/.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
. "$here/config.local.sh"
"$here/tools/sync.sh" push
status=0
$REMOTE_RSYNC_SSH "${REMOTE_HOST}" "cd $REMOTE_WORK/repo && $*" || status=$?
"$here/tools/sync.sh" pull ${PULL:+"$PULL"}
exit $status
