#!/bin/sh
# Run a round of reruns from a manifest (default tools/rounds/precision.txt, the precision round of core revision 8):
# its pieces one after the other, each into its own folder OUT/PIECE, through the existing tools (tools/remote.sh
# with PULL for the GPU host, tools/second_machine.sh for the second machine). Run it on the workstation, from
# anywhere: it works from the repo root. The manifest's header describes its format; this script runs its "run"
# lines and reads no other key but "recorded".
#
#   [OUT=results/rev8] [PIECES="core ladder-first"] [DRY=1] [KEEP_GOING=1] tools/precision_round.sh
#
# Variables:
#   OUT         the round's folder (default results/rev8): a new folder under results/ of [A-Za-z0-9._/-]. Refused:
#               results/ itself, '.' or '..' in it, a path git tracks or one holding tracked files, a folder inside
#               a committed folder (an ancestor below results/ that holds tracked files directly), and an existing
#               folder with files but no round.tsv (no round wrote it). A committed folder is never written.
#   MANIFEST    the manifest (default tools/rounds/precision.txt).
#   PIECES      the pieces to run, by name, separated by blanks (default: all); they run in the manifest's order.
#   DRY         1: check everything, then print the logs an earlier round left unscrubbed (below) and every step's
#               command (placeholders filled in) and whether it would run or is done, and stop. Nothing is run,
#               scrubbed, written or deleted (default 0).
#   KEEP_GOING  1: after a failed step, skip the rest of that piece and go on with the next piece (default 0: stop).
#
# What it writes, in OUT:
#   round.tsv   one row per finished step, appended: piece, step, exit status, start and end (UTC), log, command.
#               A step that an interrupt (below) stops before its row is written gets no row, and runs again.
#   logs/PIECE.STEP.log (PIECE.STEP-2.log, ... for later attempts)  the step's output, through run_logged of
#               tools/lib.sh, so the step's own exit status is recorded, not that of a pipe. Right after the step,
#               whatever its status and before its row is written, tools/sync.sh scrub replaces the hosts' details
#               in the log (see its header; the terminal shows the output as the tools printed it), also when the
#               round is interrupted. A failed scrub stops the round (exit 1, KEEP_GOING=1 too) with a message
#               naming the log; the step's row is still written, with the step's own status.
#   logs/LOG.unscrubbed  an empty marker, made before the step runs and removed only once a scrub of LOG succeeded
#               (in the step loop or on an interrupt). Every round that is not DRY=1 first scrubs each log that
#               still has its marker, before any step, and removes the marker; a marker whose log is gone is removed
#               (nothing to scrub). A scrub that fails there stops the round (exit 1) naming the log, and no step
#               runs. DRY=1 lists those logs.
#   round.lock  a folder that exists while a round runs here; a second round on the same OUT is refused (75).
#   PIECE/      written by the piece's tools, never by this script.
# Each step runs as  sh -c COMMAND  from the repo root with stdin from /dev/null (an ssh would otherwise read the
# rest of the step list).
#
# Complete and resume. A step is done when OUT/PIECE exists and the latest row of OUT/round.tsv for that piece and
# step has exit status 0 and the same command (after placeholders), and the log of that row has no marker (its
# scrub succeeded; a round scrubs a marked log before any step). A piece is complete when all of its steps are
# done. A rerun skips the leading done steps of each piece; from the first step that is not done, that step and
# every later step of the piece run again (a changed command, or a step after one that reran, may depend on what
# came before). A failed step can leave partial output in OUT/PIECE, which the tools refuse to write over: move it
# aside (not into results/) before the rerun. Removing OUT/PIECE makes the whole piece run again.
#
# Interrupts. On HUP, INT or TERM the round stops: it ignores further signals, scrubs the log of the step that was
# running (as above, stdin from /dev/null) and removes its marker (a failed scrub is named on stderr, and the marker
# kept for the next round), removes round.lock and its temporary files, and exits 129, 130 or 143. The shell acts
# on a signal when the command it waits for has ended: Ctrl-C (INT to the terminal's process group) stops the step
# too; HUP or TERM sent to this script alone lets the step end first.
#
# Exit status (docs/conventions.md):
#   0   every selected piece is complete (DRY=1: the listing was printed);
#   1   a step failed and the round stopped there (KEEP_GOING=0), or KEEP_GOING=1 and no selected piece is complete,
#       or the scrub of a step's log failed (the round stops there), or a log an earlier round left unscrubbed
#       still cannot be scrubbed (no step ran), or a marker could not be written or removed;
#   2   refused input (a variable above, the manifest's format, an unknown piece): nothing was run or written;
#   3   KEEP_GOING=1: some selected pieces are complete and others failed; round.tsv and the summary name them;
#   75  another round holds OUT/round.lock; nothing ran.
#   129/130/143  interrupted (HUP/INT/TERM): the running step's log scrubbed, the round released (see Interrupts).
# The failed step's own status is in round.tsv: 2 its tool refused the input, 75 a host's shared lock stayed busy.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
cd "$(dirname "$0")/.."

OUT=${OUT:-results/rev8}
MANIFEST=${MANIFEST:-tools/rounds/precision.txt}
PIECES=${PIECES:-}
DRY=${DRY:-0}
KEEP_GOING=${KEEP_GOING:-0}

refuse() { echo "precision_round: $*; nothing was run or written" >&2; exit 2; }

case $DRY in 0|1) ;; *) refuse "DRY is 0 or 1, not '$DRY'" ;; esac
case $KEEP_GOING in 0|1) ;; *) refuse "KEEP_GOING is 0 or 1, not '$KEEP_GOING'" ;; esac
[ -f "$MANIFEST" ] && [ -r "$MANIFEST" ] || refuse "no readable manifest $MANIFEST"
case $PIECES in *[!a-z0-9\ -]*) refuse "PIECES holds piece names (a-z, 0-9, -) separated by blanks: '$PIECES'" ;; esac

case $OUT in
  results/?*) ;;
  *) refuse "OUT is a new folder under results/, not '$OUT'" ;;
esac
case $OUT in
  *[!A-Za-z0-9._/-]*) refuse "OUT may hold only A-Z a-z 0-9 . _ / -: '$OUT'" ;;
  *//*|*/|*/./*|*/../*|*/.|*/..) refuse "OUT may not hold '//', a trailing '/', '.' or '..': '$OUT'" ;;
esac
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || refuse "not in a git work tree: git tells committed folders"
tracked=$(git ls-files -- "$OUT" | head -n 1)
[ -z "$tracked" ] || refuse "$OUT is or holds a committed path ($tracked): choose a new OUT"
d=${OUT%/*}
while [ "$d" != results ]; do
  # A folder that directly holds tracked files is a committed results folder; only containers may take new folders.
  if git ls-files -- "$d" | awk -v d="$d/" 'index($0, d) == 1 && index(substr($0, length(d) + 1), "/") == 0 \
      { found = 1 } END { exit !found }'; then
    refuse "$OUT is inside the committed folder $d"
  fi
  d=${d%/*}
done
[ ! -e "$OUT" ] || [ -d "$OUT" ] || refuse "$OUT exists and is not a folder"
if [ -d "$OUT" ] && [ ! -f "$OUT/round.tsv" ] && [ -n "$(ls -A "$OUT")" ]; then
  refuse "$OUT holds files but no round.tsv: no round wrote it"
fi

PLAN=
LOCKED=0
CUR_LOG=
cleanup() {
  [ -z "$PLAN" ] || rm -f "$PLAN"
  [ "$LOCKED" = 0 ] || rmdir "$OUT/round.lock" 2>/dev/null || true
}
# interrupted STATUS: HUP, INT or TERM. Further signals are ignored (also by the scrub, which inherits that); the
# log of the step that was running is scrubbed as the step loop does it, run_logged's status file (left when the
# signal stopped it) removed, and the EXIT trap releases the round.
interrupted() {
  trap '' HUP INT TERM
  [ -z "${_rl_st:-}" ] || rm -f "$_rl_st"
  if [ -n "$CUR_LOG" ] && [ -f "$CUR_LOG" ]; then
    _isc=0; sh tools/sync.sh scrub "$CUR_LOG" < /dev/null > /dev/null 3<&- || _isc=$?
    if [ "$_isc" = 0 ]; then
      rm -f "$CUR_LOG.unscrubbed" || :                     # if it stays, the next round scrubs the log again
    else
      echo "precision_round: tools/sync.sh scrub failed (status $_isc) on the log $CUR_LOG, which may hold the" \
        "hosts' details; its marker stays, so the next round scrubs it before any step" >&2
    fi
  fi
  exit "$1"
}
trap cleanup EXIT
trap 'interrupted 129' HUP
trap 'interrupted 130' INT
trap 'interrupted 143' TERM
PLAN=$(mktemp)

# The manifest, checked and joined into lines "P<TAB>piece<TAB>recorded<TAB>steps" followed by that piece's
# "S<TAB>piece<TAB>step<TAB>command". Format errors name the manifest's line and refuse the round.
status=0
awk '
function fail(msg) {
  if (start) printf "%s:%d: %s\n", FILENAME, start, msg > "/dev/stderr"
  else printf "%s: %s\n", FILENAME, msg > "/dev/stderr"
  bad = 1; exit 2
}
function handle(t,   key, val, rest, ph) {
  if (t ~ /^\[/) {
    if (t !~ /^\[[a-z0-9][a-z0-9-]*\][ \t]*$/) fail("a piece starts with [name], name of a-z, 0-9 and -: " t)
    piece = t; sub(/^\[/, "", piece); sub(/\][ \t]*$/, "", piece)
    if (piece == "logs") fail("the piece name logs is taken by the logs folder of the round")
    if (piece in nsteps) fail("piece " piece " appears twice")
    order[++npieces] = piece; nsteps[piece] = 0
    return
  }
  if (t !~ /^[a-z-]+:/) fail("expected [name] or key: value, not: " t)
  key = t; sub(/:.*/, "", key)
  val = substr(t, length(key) + 2); sub(/^[ \t]+/, "", val); sub(/[ \t]+$/, "", val)
  if (piece == "") fail("key " key " before the first [piece]")
  if (!(key in keys)) fail("unknown key " key)
  if (val == "") fail(key " without a value")
  if (key == "recorded") {
    if (piece in recorded) fail("piece " piece " has two recorded: lines")
    if (val !~ /^results\/[A-Za-z0-9._\/-]+$/ || val ~ /(^|\/)\.\.?(\/|$)/) fail("recorded is a folder under results/")
    recorded[piece] = val
  } else if (key == "run") {
    gsub(/\t/, " ", val)
    rest = val
    while (match(rest, /[{][A-Za-z_][A-Za-z0-9_]*[}]/)) {
      ph = substr(rest, RSTART, RLENGTH)
      if (ph != "{OUT}" && ph != "{PULL}" && ph != "{WORK}")
        fail("unknown placeholder " ph " (the placeholders are {OUT}, {PULL} and {WORK}; write $VAR for a variable)")
      rest = substr(rest, RSTART + RLENGTH)
    }
    step[piece, ++nsteps[piece]] = val
  }
}
BEGIN { split("recorded tool model recipe settings references not-recorded note run", k, " "); for (i in k) keys[k[i]] }
{
  line = $0
  if (cont) { sub(/^[ \t]+/, "", line); text = text line }
  else if (line ~ /^[ \t]*(#|$)/) next
  else { text = line; start = FNR }
  if (text ~ /\\$/) { text = substr(text, 1, length(text) - 1); cont = 1; next }
  cont = 0
  handle(text)
}
END {
  if (bad) exit 2
  if (cont) fail("the last line ends in a backslash")
  if (npieces == 0) { start = 0; fail("no [piece] in it") }
  for (i = 1; i <= npieces; i++) {
    p = order[i]; start = 0
    if (!(p in recorded)) fail("piece " p " has no recorded: line")
    if (nsteps[p] == 0) fail("piece " p " has no run: line")
    printf "P\t%s\t%s\t%d\n", p, recorded[p], nsteps[p]
    for (j = 1; j <= nsteps[p]; j++) printf "S\t%s\t%d\t%s\n", p, j, step[p, j]
  }
}' "$MANIFEST" > "$PLAN" || status=$?
[ "$status" = 0 ] || refuse "the manifest $MANIFEST is not in the format of its header"

names=$(awk -F '\t' '$1 == "P" { print $2 }' "$PLAN")
for p in $PIECES; do
  printf '%s\n' "$names" | grep -qx -- "$p" || refuse "no piece '$p' in $MANIFEST (pieces: $(echo $names))"
done
selected() {
  [ -z "$PIECES" ] && return 0
  for _s in $PIECES; do [ "$_s" = "$1" ] && return 0; done
  return 1
}

TAB=$(printf '\t')
PULL_BASE=${OUT#results/}
# step_done PIECE STEP COMMAND: whether the latest row of round.tsv for PIECE.STEP has status 0 and this COMMAND, and
# the log it names has no marker (LOG.unscrubbed: its scrub has not succeeded).
step_done() {
  [ -d "$OUT/$1" ] && [ -f "$OUT/round.tsv" ] || return 1
  _sd_log=$(RC_COMMAND=$3 awk -F '\t' -v p="$1" -v n="$2" '$1 == p && $2 == n { st = $3; c = $7; l = $6 }
    END { if (st != "0" || c != ENVIRON["RC_COMMAND"]) exit 1; print l }' "$OUT/round.tsv") || return 1
  [ -n "$_sd_log" ] && [ ! -e "$_sd_log.unscrubbed" ] && [ ! -L "$_sd_log.unscrubbed" ]
}
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }

if [ "$DRY" = 1 ]; then
  echo "precision_round: DRY=1, nothing runs. OUT=$OUT MANIFEST=$MANIFEST"
else
  . ./tools/lib.sh
  mkdir -p "$OUT"
  if ! mkdir "$OUT/round.lock" 2>/dev/null; then
    echo "precision_round: another round holds $OUT/round.lock; nothing ran (remove that folder if none runs)" >&2
    exit 75
  fi
  LOCKED=1
  [ -f "$OUT/round.tsv" ] || printf 'piece\tstep\tstatus\tstarted\tended\tlog\tcommand\n' > "$OUT/round.tsv"
  echo "precision_round: OUT=$OUT MANIFEST=$MANIFEST${PIECES:+ PIECES=$PIECES}"
fi

# The logs an earlier round left unscrubbed (LOG with its marker LOG.unscrubbed, see logs/ above), before any step:
# DRY=1 lists them; otherwise each is scrubbed again and its marker removed, and a scrub that fails stops the round.
for mark in "$OUT"/logs/*.unscrubbed; do
  [ -e "$mark" ] || [ -L "$mark" ] || continue
  ulog=${mark%.unscrubbed}
  if [ "$DRY" = 1 ]; then
    echo "precision_round: DRY=1: $ulog was not scrubbed (its marker is there); a round scrubs it before any step," \
      "and until then the step that wrote it is not done"
    continue
  fi
  if [ -e "$ulog" ] || [ -L "$ulog" ]; then
    sc=0; sh tools/sync.sh scrub "$ulog" < /dev/null > /dev/null || sc=$?
    if [ "$sc" != 0 ]; then
      echo "precision_round: tools/sync.sh scrub failed (status $sc) on the log $ulog, which an earlier round left" \
        "unscrubbed and which may hold the hosts' details: no step runs until it is scrubbed" >&2
      exit 1
    fi
    echo "precision_round: scrubbed $ulog, which an earlier round left unscrubbed"
  else
    echo "precision_round: removed the marker $mark: its log is gone, there is nothing to scrub"
  fi
  rm -f "$mark" || { echo "precision_round: cannot remove the marker $mark; no step ran" >&2; exit 1; }
done

failed=0 complete=0 stopped=0 summary=
piece= skip=0 rerun=0 pfail=
# close_piece: the summary line of the piece just walked through (not for one that was not selected or not run).
close_piece() {
  [ -n "$piece" ] && [ "$skip" = 0 ] || return 0
  if [ -n "$pfail" ]; then
    summary="$summary$piece failed at $pfail$NL"
  else
    summary="$summary$piece complete$NL"; complete=$((complete + 1))
  fi
}
NL='
'
while IFS= read -r line <&3; do
  kind=${line%%"$TAB"*}; rest=${line#*"$TAB"}
  if [ "$kind" = P ]; then
    close_piece
    piece=${rest%%"$TAB"*}; rest=${rest#*"$TAB"}; recorded=${rest%%"$TAB"*}
    skip=0; rerun=0; pfail=
    selected "$piece" || { skip=1; continue; }
    if [ "$stopped" = 1 ]; then summary="$summary$piece not run$NL"; skip=1; continue; fi
    pout=$OUT/$piece
    ppull=$PULL_BASE/$piece
    pwork=runs/precision_round/$(printf '%s' "$pout" | tr -c 'A-Za-z0-9_-' '_')
    echo "== $piece -> $pout (recorded: $recorded)"
    continue
  fi
  [ "$skip" = 0 ] || continue
  rest=${rest#*"$TAB"}; n=${rest%%"$TAB"*}; cmd=${rest#*"$TAB"}
  cmd=$(printf '%s\n' "$cmd" | sed -e "s|{OUT}|$pout|g" -e "s|{PULL}|$ppull|g" -e "s|{WORK}|$pwork|g")
  if [ -n "$pfail" ]; then
    echo "$piece.$n skipped (an earlier step of $piece failed)"
    continue
  fi
  if [ "$rerun" = 0 ] && step_done "$piece" "$n" "$cmd"; then
    echo "$piece.$n done $cmd"
    continue
  fi
  rerun=1
  if [ "$DRY" = 1 ]; then
    echo "$piece.$n run  $cmd"
    continue
  fi
  log=$OUT/logs/$piece.$n.log
  k=1
  while [ -e "$log" ]; do k=$((k + 1)); log=$OUT/logs/$piece.$n-$k.log; done
  echo "$piece.$n run  $cmd"
  started=$(now)
  # the marker goes before the step, and only a scrub of the log that succeeds removes it
  if ! mkdir -p "$OUT/logs" || ! true > "$log.unscrubbed"; then
    echo "precision_round: cannot write the marker $log.unscrubbed; $piece.$n was not run" >&2
    exit 1
  fi
  CUR_LOG=$log                                                                # scrubbed also when interrupted
  st=0; run_logged "$log" sh -c "$cmd" < /dev/null 3<&- || st=$?
  sc=0; sh tools/sync.sh scrub "$log" < /dev/null > /dev/null 3<&- || sc=$?   # whatever st is
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$piece" "$n" "$st" "$started" "$(now)" "$log" "$cmd" >> "$OUT/round.tsv"
  if [ "$sc" = 0 ]; then
    rm -f "$log.unscrubbed" || { echo "precision_round: cannot remove the marker $log.unscrubbed" >&2; exit 1; }
    CUR_LOG=
  fi
  if [ "$sc" != 0 ]; then
    echo "precision_round: tools/sync.sh scrub failed (status $sc) on the log $log, which may hold the hosts'" \
      "details: the round stops (the step's own status, $st, is in round.tsv)" >&2
    exit 1
  fi
  [ "$st" = 0 ] && continue
  case $st in
    2) why="its tool refused the input" ;;
    75) why="a host's shared lock stayed busy" ;;
    *) why="it failed" ;;
  esac
  echo "precision_round: $piece.$n ended with status $st ($why); log $log. $pout may hold partial output, which" \
    "the tools refuse to write over: move it aside before running the round again." >&2
  pfail="step $n (status $st)"
  failed=$((failed + 1))
  [ "$KEEP_GOING" = 1 ] || stopped=1
done 3< "$PLAN"
close_piece

[ "$DRY" = 0 ] || exit 0
echo "precision_round: summary ($OUT/round.tsv has every step):"
printf '%s' "$summary" | sed 's/^/  /'
if [ "$failed" = 0 ]; then exit 0; fi
if [ "$stopped" = 1 ] || [ "$complete" = 0 ]; then exit 1; fi
exit 3
