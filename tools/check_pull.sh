#!/bin/sh
# Show what `tools/sync.sh pull` would change in results/, without touching the repo: clone HEAD into a new
# temporary folder, give the clone a copy of config.local.sh, run the clone's tools/sync.sh pull [SUB] there, and
# list every file of the clone's results/ that the pull changed or added (a pull never deletes).
#   tools/check_pull.sh [SUB]        SUB: only results/SUB/, as for tools/sync.sh pull
# Run on the workstation, from anywhere; it needs config.local.sh in the repo (REMOTE_RSYNC_SSH, REMOTE_HOST,
# REMOTE_WORK, MODEL_TINYLLAMA, MODELS_DIR). The temporary folder ($TMPDIR, else /tmp) is removed afterwards, files
# first and then the emptied folders, whatever the outcome; the repo and its config.local.sh are only read.
# Uncommitted changes of the repo are not seen: the comparison is with HEAD, the state the next commit builds on.
# Exit status: 0 the pull leaves HEAD's results/ unchanged (also when the host has no results/SUB/: nothing to
#   pull); 1 the pull changes or adds files (each is listed), or a step failed (clone, pull: its message is
#   printed); 2 refused (no config.local.sh, a SUB outside results/, not in a git repo).
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
refuse() { echo "check_pull.sh: $*" >&2; exit 2; }
fail() { echo "check_pull.sh: $*" >&2; exit 1; }
[ $# -le 1 ] || refuse "usage: $0 [SUB]"
sub=${1:-}
case "$sub" in
  /*|*..*|*[!A-Za-z0-9._/+-]*) refuse "SUB must be a folder under results/ ([A-Za-z0-9._/+-], no '..')" ;;
esac
[ -f "$here/config.local.sh" ] || refuse "config.local.sh is missing (copy config.example.sh and fill it in)"
head=$(git -C "$here" rev-parse --verify --quiet HEAD) || refuse "the repo is not a git repository with a commit"

tmp=$(mktemp -d "${TMPDIR:-/tmp}/check_pull.XXXXXX") || fail "mktemp failed"
case "$tmp" in /?*/?*) ;; *) fail "mktemp gave an unexpected folder" ;; esac
# Removes only what is inside $tmp: files (and links, not followed), then the folders, deepest first.
cleanup() {
  [ -d "$tmp" ] || return 0
  find "$tmp" ! -type d -exec rm -f {} + 2>/dev/null || :
  find "$tmp" -depth -type d -exec rmdir {} + 2>/dev/null || :
  [ ! -e "$tmp" ] || echo "check_pull.sh: could not remove all of the temporary folder $tmp" >&2
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

clone=$tmp/repo
git clone -q --no-checkout "$here" "$clone" || fail "git clone failed"
git -C "$clone" checkout -q --detach "$head" || fail "git checkout of HEAD in the clone failed"
(umask 077 && cp "$here/config.local.sh" "$clone/config.local.sh") || fail "copying config.local.sh failed"
st=0
sh "$clone/tools/sync.sh" pull ${sub:+"$sub"} || st=$?
[ "$st" = 0 ] || fail "the pull failed (status $st): nothing to compare"

changes=$(git -C "$clone" status --porcelain=v1 --untracked-files=all --ignored -- results/) \
  || fail "git status in the clone failed"
if [ -z "$changes" ]; then
  echo "check_pull: the pull returns HEAD's results/${sub:+$sub/} unchanged"
  exit 0
fi
nch=0; nadd=0
# porcelain v1: two status letters, a space, the path (quoted when it holds unusual characters)
while IFS= read -r line; do
  path=${line#???}
  case "$line" in
    '?? '*|'!! '*) nadd=$((nadd + 1)); echo "added:   $path" ;;
    *) nch=$((nch + 1))
       counts=$(git -C "$clone" diff --numstat -- "$path" \
         | awk '{ if ($1 == "-") print "binary"; else print "+" $1 " -" $2 " lines" }')
       echo "changed: $path (${counts:-no line counts})" ;;
  esac
done <<EOF
$changes
EOF
echo "check_pull: the pull would change $nch and add $nadd file(s) under results/${sub:+$sub/}"
exit 1
