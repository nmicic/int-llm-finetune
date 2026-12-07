#!/bin/sh
# Stand-in for tools/remote.sh, tools/sync.sh and tools/second_machine.sh in check_round.sh's sandbox, which copies
# it there under those three names (and tests/tools/flags/test_gpu_checks.sh's, under the first two). It runs
# nothing on any host. It appends one line to STANDIN_LOG:
#   NAME[ PULL=..][ OUT=.. EXPECT=..] [ARG] [ARG] ...
# each argument in brackets, so a value quoted inside a word shows as one argument. Then, like the real tool:
#   remote.sh with PULL set   creates results/$PULL and appends the line to results/$PULL/pulled.txt (the real
#                             tool copies results/$PULL back from the GPU host);
#   second_machine.sh         creates OUT's folder and writes OUT (the real tool writes its JSON there);
#   sync.sh                   nothing more; but sync.sh scrub with STANDIN_SCRUB set runs that file (a copy of the
#                             real tools/sync.sh) with sh and the same arguments, after the log and STANDIN_FAIL.
# Variables: STANDIN_LOG (required): the call log; STANDIN_FAIL (optional): a file of lines "TEXT STATUS"; when the
# logged line holds TEXT, the stand-in prints why and exits with STATUS before it writes anything else;
# STANDIN_ECHO (optional): a file the stand-in prints on stdout and again on stderr, before STANDIN_FAIL is read
# (not for a scrub it passes on); STANDIN_SCRUB (optional): see sync.sh above.
# Exit status: 0, the STATUS of the first line of STANDIN_FAIL whose TEXT the call holds, or that of the real
# sync.sh scrub.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
name=${0##*/}
line=$name
[ -z "${PULL:-}" ] || line="$line PULL=$PULL"
[ "$name" != second_machine.sh ] || line="$line OUT=${OUT:-} EXPECT=${EXPECT:-}"
for a in "$@"; do line="$line [$a]"; done
printf '%s\n' "$line" >> "$STANDIN_LOG"
scrub=0
[ "$name" != sync.sh ] || [ "${1:-}" != scrub ] || [ -z "${STANDIN_SCRUB:-}" ] || scrub=1
if [ "$scrub" = 0 ] && [ -n "${STANDIN_ECHO:-}" ]; then
  cat "$STANDIN_ECHO"
  cat "$STANDIN_ECHO" >&2
fi
if [ -n "${STANDIN_FAIL:-}" ] && [ -f "$STANDIN_FAIL" ]; then
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    text=${f% *}; st=${f##* }
    case $line in *"$text"*) echo "$name stand-in: the call holds '$text', exit $st" >&2; exit "$st" ;; esac
  done < "$STANDIN_FAIL"
fi
[ "$scrub" = 0 ] || exec sh "$STANDIN_SCRUB" "$@"
case $name in
  remote.sh)
    if [ -n "${PULL:-}" ]; then
      mkdir -p "results/$PULL"
      printf '%s\n' "$line" >> "results/$PULL/pulled.txt"
    fi ;;
  second_machine.sh)
    mkdir -p "$(dirname "$OUT")"
    printf '{"standin": true}\n' > "$OUT" ;;
esac
echo "$name stand-in: ok"
