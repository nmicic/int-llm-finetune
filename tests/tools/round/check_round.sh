#!/bin/sh
# Sandbox checks of tools/precision_round.sh. Each run copies the driver, tools/lib.sh and the round manifest
# tools/rounds/precision.txt from the working tree into a new git repo in a marked folder of TMPDIR, with a
# throwaway config.local.sh and config.cpu.local.sh (marker values only) and a committed results/old/x, and puts
# standin.sh there as tools/remote.sh, tools/sync.sh and tools/second_machine.sh: nothing runs on a host and nothing
# outside the sandbox is written (WRITE_EXPECTED=1 excepted). The stand-in passes sync.sh scrub (which the driver
# calls on each step's log) on to a copy of the working tree's tools/sync.sh (with tools/host_text.sh), which
# reads the sandbox's configs.
#
#   [SH=dash] [DRIVER=FILE] [KEEP_SANDBOX=1] [WRITE_EXPECTED=1] sh tests/tools/round/check_round.sh
#
# Cases:
#   - DRY=1 over the whole round manifest prints exactly expected_dry.txt (next to this file), holds no marker of
#     the config, writes nothing and leaves no temporary file;
#   - a test manifest of three pieces (a: 2 steps, b: 3 steps, c: 1 step) through the stand-ins: the stop at a failed
#     step (b.2: exit 1, round.tsv rows with each command and status, c not called, the lock removed), DRY after
#     it, the resume (done steps skipped, b.2 logged to b.2-2.log), a rerun with every step done, a changed command
#     (that step and the rest of its piece rerun), a removed piece folder (the piece reruns), the placeholders, a
#     value quoted inside a word staying one argument; KEEP_GOING=1 with one failed piece (exit 3) and with every
#     piece failed (exit 1; statuses 2 and 75 recorded and named);
#   - refused input (exit 2, nothing written): a committed OUT, an OUT inside a committed folder, results itself,
#     an absolute path, '..', an unknown or malformed PIECES, DRY=2, KEEP_GOING=yes, malformed manifests, an OUT
#     with files but no round.tsv; a new folder in a container of committed folders is accepted;
#   - a round lock already present: exit 75, nothing called, the lock left alone;
#   - each step's log scrubbed: a step that prints every value of the sandbox's two configs (as ssh, rsync and a
#     traceback name them) on stdout and stderr, ending 0, and one ending 7: neither log holds a value afterwards,
#     the placeholders are there, one scrub per step; a scrub that fails (the stand-in's exit 1) stops the round
#     (exit 1, even with KEEP_GOING=1) naming the log, with the step's own status in round.tsv and no later step;
#   - the marker of a log not yet scrubbed (LOG.unscrubbed): a step that succeeds and whose scrub then fails leaves
#     it, empty (exit 1, the row 0); DRY=1 then lists the log, does not count the step as done and writes nothing;
#     the resume scrubs that log first, does not run the step again, removes the marker and completes; a marker
#     whose scrub keeps failing stops every resume (exit 1, KEEP_GOING=1 too) before any step, and stays; a marker
#     whose log is gone is removed; after a successful scrub no marker stays (also on an interrupt);
#   - an interrupted round (the driver in the background, in a process group of its own): while a step that printed
#     every value of the configs waits, INT to the driver's process group (as Ctrl-C sends it), TERM and HUP to the
#     driver alone: exit 130, 143 and 129, no value in any file under OUT, no round lock, no temporary file left
#     behind, and a resume that completes. Waits are bounded: a hang fails the case after about 20 s.
# The tools run with a mktemp first on their PATH that makes its file in the sandbox's TMPDIR (the Mac's mktemp
# without a template ignores TMPDIR), so "no temporary file" sees what they leave.
# Variables: SH the shell that runs the driver (default sh); DRIVER the driver copied in (default the working
# tree's tools/precision_round.sh; a changed copy shows which cases catch a fault); KEEP_SANDBOX=1 keeps the
# sandbox and prints where;
# WRITE_EXPECTED=1 writes the DRY listing to expected_dry.txt first (review it with git diff before committing).
# Output: "ok CASE" or "FAIL CASE: why" per case; the last line "check_round: all N passed" or "check_round: F of N
# failed". Exit status: 0 all passed; 1 a case failed; 2 the sandbox could not be made (no git, no mktemp).
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
SH=${SH:-sh}
DRIVER=${DRIVER:-$REPO/tools/precision_round.sh}
MARK=.round-sandbox
MARKER=round-sandbox-marker
PORT=47213 CPORT=47214                  # the ports of the configs (a port is a number)

pass=0 nfail=0 CASE= WHY=
begin() { CASE=$1; WHY=; }
# need WHY COMMAND...: the case fails with WHY when COMMAND fails (only the first failure is kept).
need() {
  _w=$1; shift
  [ -z "$WHY" ] || return 0
  "$@" >/dev/null 2>&1 || WHY=$_w
}
end() {
  if [ -z "$WHY" ]; then pass=$((pass + 1)); echo "ok $CASE"
  else nfail=$((nfail + 1)); echo "FAIL $CASE: $WHY"; fi
}
has() { grep -qF -- "$2" "$1"; }
hasnt() { ! grep -qF -- "$2" "$1"; }
same() { cmp -s "$1" "$2"; }
eq() { [ "$1" = "$2" ]; }
# calls: the number of calls of the stand-ins, not counting sync.sh scrub (the driver's, on each step's log)
calls() { { grep -v '^sync\.sh \[scrub\]' "$SB/calls.log" || :; } | wc -l | tr -d ' '; }
scrubs() { grep -c '^sync\.sh \[scrub\]' "$SB/calls.log" || :; }
# row PIECE STEP: the status of the latest round.tsv row of PIECE.STEP in $R (empty when none).
row() { awk -F '\t' -v p="$1" -v n="$2" '$1 == p && $2 == n { s = $3 } END { print s }' "$SB/repo/$R/round.tsv"; }
nrows() { awk 'END { print NR }' "$SB/repo/$R/round.tsv"; }
tmp_empty() { [ -z "$(ls -A "$SB/tmp")" ]; }
# no_marker DIR: no file under DIR is the marker of a log not yet scrubbed (LOG.unscrubbed).
no_marker() { [ -z "$(find "$1" -name '*.unscrubbed')" ]; }
empty_file() { [ -f "$1" ] && [ ! -s "$1" ]; }
snap() { (cd "$SB/repo" && find . -path ./.git -prune -o -print | sort) > "$1"; }

SB=
free_sandbox() {
  [ -n "$SB" ] && [ -d "$SB" ] || return 0
  if [ ! -f "$SB/$MARK" ]; then echo "check_round: $SB has no $MARK, not deleted" >&2; return 0; fi
  if [ "${KEEP_SANDBOX:-0}" = 1 ]; then echo "sandbox kept: $SB"; return 0; fi
  find "$SB" \( -type f -o -type l \) -exec rm -f {} +
  find "$SB" -depth -type d -exec rmdir {} +
}
trap free_sandbox EXIT
setup_fail() { echo "check_round: cannot make the sandbox: $*" >&2; exit 2; }

command -v git >/dev/null 2>&1 || setup_fail "no git"
REAL_MKTEMP=$(command -v mktemp) || setup_fail "no mktemp"
SB=$(mktemp -d "${TMPDIR:-/tmp}/round.XXXXXX") || setup_fail "mktemp -d failed"
: > "$SB/$MARK"
# The tools' mktemp, first on their PATH: it makes the file in the sandbox's TMPDIR, so "a temporary file stayed"
# sees what a tool leaves (the Mac's mktemp without a template ignores TMPDIR).
mkdir -p "$SB/bin"
cat > "$SB/bin/mktemp" <<EOF
#!/bin/sh
case "\$*" in
  '') exec "$REAL_MKTEMP" "\${TMPDIR:-/tmp}/tmp.XXXXXXXX" ;;
  -d) exec "$REAL_MKTEMP" -d "\${TMPDIR:-/tmp}/tmp.XXXXXXXX" ;;
esac
exec "$REAL_MKTEMP" "\$@"
EOF
chmod +x "$SB/bin/mktemp"
mkdir -p "$SB/repo/tools/rounds" "$SB/repo/results/old" "$SB/repo/results/cont/sub" "$SB/tmp" "$SB/home"
cp "$DRIVER" "$SB/repo/tools/precision_round.sh"
cp "$REPO/tools/lib.sh" "$SB/repo/tools/"
cp "$REPO/tools/rounds/precision.txt" "$SB/repo/tools/rounds/"
cp "$REPO/tools/sync.sh" "$SB/repo/tools/real-sync.sh"
cp "$REPO/tools/host_text.sh" "$SB/repo/tools/"
for t in remote.sh sync.sh second_machine.sh; do
  cp "$HERE/standin.sh" "$SB/repo/tools/$t"
  chmod +x "$SB/repo/tools/$t"
done
echo x > "$SB/repo/results/old/x"
echo y > "$SB/repo/results/cont/sub/y"
cat > "$SB/repo/config.local.sh" <<EOF
# Throwaway config of check_round.sh: marker values only; the round must not print them.
REMOTE_HOST=$MARKER-host
REMOTE_WORK=/$MARKER/work
REMOTE_RSYNC_SSH="ssh -p $PORT"
MODELS_DIR=/$MARKER/models
EOF
cat > "$SB/repo/config.cpu.local.sh" <<EOF
# Throwaway config of check_round.sh: marker values only.
CPU_RSYNC_SSH="ssh -p $CPORT"
CPU_HOST=cpu-user@$MARKER-cpu
CPU_WORK=/$MARKER/cpu-work
CPU_PY=/$MARKER/venv/bin/python3
CPU_LOCK=/$MARKER/cpu.lock
EOF
: > "$SB/calls.log"
: > "$SB/fail.txt"
g() { env -i PATH="$PATH" HOME="$SB/home" GIT_CONFIG_NOSYSTEM=1 git -C "$SB/repo" "$@"; }
g init -q || setup_fail "git init failed"
g add tools results || setup_fail "git add failed"
g -c user.name=sandbox -c user.email=sandbox -c commit.gpgsign=false commit -qm sandbox || setup_fail "git commit"

# rr NAME=value...: runs the driver in the sandbox with only these variables (and the stand-ins'); output in
# $SB/out and $SB/err, exit status in $status.
rr() {
  status=0
  (cd "$SB/repo" && env -i PATH="$SB/bin:$PATH" HOME="$SB/home" TMPDIR="$SB/tmp" GIT_CONFIG_NOSYSTEM=1 \
    STANDIN_LOG="$SB/calls.log" STANDIN_FAIL="$SB/fail.txt" STANDIN_SCRUB="$SB/repo/tools/real-sync.sh" "$@" \
    "$SH" tools/precision_round.sh) \
    > "$SB/out" 2> "$SB/err" || status=$?
}

# ---- DRY over the round manifest ------------------------------------------------------------------------------
if [ "${WRITE_EXPECTED:-0}" = 1 ]; then
  rr DRY=1
  if [ "$status" = 0 ] && [ ! -s "$SB/err" ]; then
    cp "$SB/out" "$HERE/expected_dry.txt"
    echo "check_round: wrote $HERE/expected_dry.txt ($(wc -l < "$HERE/expected_dry.txt" | tr -d ' ') lines)"
  else
    echo "check_round: DRY=1 ended with $status; expected_dry.txt not written" >&2
  fi
fi
begin "DRY=1 over tools/rounds/precision.txt prints expected_dry.txt and writes nothing"
snap "$SB/before"
rr DRY=1
snap "$SB/after"
need "exit status $status, expected 0 ($(head -c 300 "$SB/err"))" eq "$status" 0
need "it printed to stderr" test ! -s "$SB/err"
need "the listing differs from expected_dry.txt (first difference: $(diff "$HERE/expected_dry.txt" "$SB/out" \
  | sed -n 2p | cut -c1-120))" same "$SB/out" "$HERE/expected_dry.txt"
need "the listing holds a value of config.local.sh" hasnt "$SB/out" "$MARKER"
need "the stored listing holds a value of config.local.sh" hasnt "$HERE/expected_dry.txt" "$MARKER"
need "it wrote into the repo" same "$SB/before" "$SB/after"
need "it called a tool" eq "$(calls)" 0
need "it scrubbed a file" eq "$(scrubs)" 0
need "it left a temporary file" tmp_empty
end
begin "DRY=1 lists all 26 pieces and every step as run"
need "not 26 piece lines" eq "$(grep -c '^== ' "$SB/out")" 26
need "a step is not 'run'" eq "$(grep -c '^[a-z0-9-]*\.[0-9]* done ' "$SB/out")" 0
need "no placeholder may remain" hasnt "$SB/out" "{OUT}"
end

# ---- a test manifest through the stand-ins --------------------------------------------------------------------
# test_manifest STEP: writes tools/rounds/test.txt with b.1's STEP=value as given.
test_manifest() {
  cat > "$SB/repo/tools/rounds/test.txt" <<EOF
# check_round.sh's test manifest: three pieces through the stand-ins.
[a]
recorded: results/old
note: the quoted value must reach the stand-in as one argument
run: PULL={PULL} tools/remote.sh OUT={OUT} "RUNS='x y'" STEP=a1 tools/thing.sh
run: tools/sync.sh push-results results/old/x

[b]
recorded: results/old
run: PULL={PULL} tools/remote.sh OUT={OUT} STEP=$1 \\
  tools/thing.sh
run: PULL={PULL} tools/remote.sh OUT={OUT} STEP=b2 WORK={WORK} tools/thing.sh
run: PULL={PULL} tools/remote.sh 'python3 -B tools/x.py {OUT} > {OUT}/s.new && mv {OUT}/s.new {OUT}/s'

[c]
recorded: results/old
run: PAIRS=cpu:ref EXPECT={OUT}/gpu.json OUT={OUT}/second.json tools/second_machine.sh --model tiny
EOF
}
test_manifest b1
M=MANIFEST=tools/rounds/test.txt
R=results/t1

begin "a failed step stops the round (exit 1), recorded in round.tsv"
echo "STEP=b2 7" > "$SB/fail.txt"
rr $M OUT=$R
need "exit status $status, expected 1" eq "$status" 1
need "round.tsv: not a header and 4 rows" eq "$(nrows)" 5
need "round.tsv: a.1, a.2, b.1 not 0 or b.2 not 7" eq "$(row a 1)$(row a 2)$(row b 1)$(row b 2)" 0007
need "round.tsv: the command of b.2 is not the one run" has "$SB/repo/$R/round.tsv" \
  "PULL=t1/b tools/remote.sh OUT=results/t1/b STEP=b2 WORK=runs/precision_round/results_t1_b tools/thing.sh"
need "b.3 or c ran" eq "$(calls)" 4
need "not one scrub of its log per step run" eq "$(grep -c "^sync\.sh \[scrub\] \[$R/logs/[ab]\.[12]\.log\]$" \
  "$SB/calls.log")/$(scrubs)" 4/4
need "c was called" hasnt "$SB/calls.log" second_machine.sh
need "the summary does not name the stop" has "$SB/out" "b failed at step 2 (status 7)"
need "the summary does not say c did not run" has "$SB/out" "c not run"
need "stderr does not name the log" has "$SB/err" "log $R/logs/b.2.log"
need "logs/b.2.log lacks the step's output" has "$SB/repo/$R/logs/b.2.log" "exit 7"
need "a marker of a scrubbed log stayed" no_marker "$SB/repo/$R"
need "the lock stayed" test ! -d "$SB/repo/$R/round.lock"
need "a temporary file stayed" tmp_empty
end

begin "placeholders and quoting reach the tools as written"
need "a.1: RUNS='x y' is not one argument" has "$SB/calls.log" \
  "remote.sh PULL=t1/a [OUT=results/t1/a] [RUNS='x y'] [STEP=a1] [tools/thing.sh]"
need "b.1: the continued line is not joined" has "$SB/calls.log" \
  "remote.sh PULL=t1/b [OUT=results/t1/b] [STEP=b1] [tools/thing.sh]"
need "b.2: {WORK} is not runs/precision_round/results_t1_b" has "$SB/calls.log" \
  "[WORK=runs/precision_round/results_t1_b]"
need "a.2: push-results words differ" has "$SB/calls.log" "sync.sh [push-results] [results/old/x]"
need "a's folder was not made" test -f "$SB/repo/$R/a/pulled.txt"
end

begin "DRY=1 after the stop lists the done steps and writes nothing"
: > "$SB/fail.txt"
_scrubs=$(scrubs)
snap "$SB/before"
rr $M OUT=$R DRY=1
snap "$SB/after"
need "exit status $status, expected 0" eq "$status" 0
need "a.1, a.2 and b.1 are not done" eq "$(grep -c '^[ab]\.[12] done ' "$SB/out")" 3
need "b.2, b.3 and c.1 are not to run" eq "$(grep -cE '^(b\.[23]|c\.1) run  ' "$SB/out")" 3
need "it wrote into the repo" same "$SB/before" "$SB/after"
need "it called a tool" eq "$(calls)" 4
need "it scrubbed a file" eq "$(scrubs)" "$_scrubs"
end

begin "the resume runs from the failed step on (exit 0)"
rr $M OUT=$R
need "exit status $status, expected 0 ($(head -c 300 "$SB/err"))" eq "$status" 0
need "not 3 new calls (b.2, b.3, c.1)" eq "$(calls)" 7
need "a.1 ran twice" eq "$(grep -c 'STEP=a1' "$SB/calls.log")" 1
need "b.2's second log is not b.2-2.log" has "$SB/repo/$R/logs/b.2-2.log" "remote.sh stand-in: ok"
need "the first log was overwritten" has "$SB/repo/$R/logs/b.2.log" "exit 7"
need "round.tsv: b.2 is not 0 now" eq "$(row b 2)$(row b 3)$(row c 1)" 000
need "b.3: the quoted command with {OUT} is not one argument" has "$SB/calls.log" \
  "[python3 -B tools/x.py results/t1/b > results/t1/b/s.new && mv results/t1/b/s.new results/t1/b/s]"
need "c.1: OUT and EXPECT are not the piece's" has "$SB/calls.log" \
  "second_machine.sh OUT=results/t1/c/second.json EXPECT=results/t1/c/gpu.json [--model] [tiny]"
need "the summary does not say complete" eq "$(grep -c '^  [abc] complete$' "$SB/out")" 3
end

begin "a rerun with every step done runs nothing (exit 0)"
rows=$(nrows)
rr $M OUT=$R
need "exit status $status, expected 0" eq "$status" 0
need "a tool was called" eq "$(calls)" 7
need "a row was added" eq "$(nrows)" "$rows"
need "not every step is done" eq "$(grep -c '^[abc]\.[0-9] done ' "$SB/out")" 6
end

begin "a changed command reruns that step and the rest of its piece"
test_manifest b1x
echo "[scrub] [$R/logs/b.1-2.log] 1" > "$SB/fail.txt"
rr $M OUT=$R
need "a scrub failure did not stop after the changed step" eq "$status/$(calls)" 1/8
: > "$SB/fail.txt"
rr $M OUT=$R
need "exit status $status, expected 0" eq "$status" 0
need "the resumed round skipped a step that predates the changed command" eq "$(grep -c '^b\.[23] run  ' "$SB/out")" 2
need "not 3 new calls (b.1, b.2, b.3)" eq "$(calls)" 10
need "b.1 does not run the new command" has "$SB/calls.log" "[STEP=b1x]"
need "a or c reran" eq "$(grep -c '^[ac]\.[0-9] done ' "$SB/out")" 3
end

begin "a removed piece folder reruns the piece"
rm -f "$SB/repo/$R/c/second.json"
rmdir "$SB/repo/$R/c"
rr $M OUT=$R
need "exit status $status, expected 0" eq "$status" 0
need "not 1 new call (c.1)" eq "$(calls)" 11
need "c.1 did not run" has "$SB/out" "c.1 run  "
end
test_manifest b1

begin "KEEP_GOING=1 skips the rest of a failed piece and goes on (exit 3)"
R=results/t2
echo "STEP=b2 7" > "$SB/fail.txt"
rr $M OUT=$R KEEP_GOING=1
need "exit status $status, expected 3" eq "$status" 3
need "b.3 is not skipped" has "$SB/out" "b.3 skipped"
need "c did not run" eq "$(row c 1)" 0
need "round.tsv: b.3 has a row" eq "$(row b 3)" ""
need "the summary is not a complete, b failed, c complete" eq "$(grep -cE \
  '^  (a complete|b failed at step 2 \(status 7\)|c complete)$' "$SB/out")" 3
end

begin "KEEP_GOING=1 with every piece failed (exit 1); statuses 2 and 75 named"
R=results/t3
printf '%s\n' "STEP=a1 2" "STEP=b1 75" "[--model] 5" > "$SB/fail.txt"
rr $M OUT=$R KEEP_GOING=1
need "exit status $status, expected 1" eq "$status" 1
need "round.tsv: not 2, 75, 5" eq "$(row a 1)/$(row b 1)/$(row c 1)" "2/75/5"
need "status 2 is not named as a refusal" has "$SB/err" "a.1 ended with status 2 (its tool refused the input)"
need "status 75 is not named as a busy lock" has "$SB/err" "b.1 ended with status 75 (a host's shared lock"
need "the lock stayed" test ! -d "$SB/repo/$R/round.lock"
end

# ---- refused input ----------------------------------------------------------------------------------------------
: > "$SB/fail.txt"
# refused CASE TEXT NAME=value...: the driver must exit 2 with TEXT on stderr, write nothing and call nothing.
refused() {
  _case=$1 _text=$2; shift 2
  begin "refused: $_case"
  snap "$SB/before"
  _calls=$(calls)
  rr "$@"
  snap "$SB/after"
  need "exit status $status, expected 2" eq "$status" 2
  need "stderr lacks '$_text' ($(head -c 200 "$SB/err"))" has "$SB/err" "$_text"
  need "it wrote into the repo" same "$SB/before" "$SB/after"
  need "it called a tool" eq "$(calls)" "$_calls"
  need "a temporary file stayed" tmp_empty
  end
}
refused "a committed OUT" "is or holds a committed path" $M OUT=results/old
refused "an OUT holding committed files" "is or holds a committed path" $M OUT=results/cont
refused "an OUT inside a committed folder" "inside the committed folder results/old" $M OUT=results/old/new/x
refused "OUT=results" "a new folder under results/" $M OUT=results
refused "OUT=results/" "a new folder under results/" $M OUT=results/
refused "a trailing / in OUT" "a trailing" $M OUT=results/x/
refused "an absolute OUT" "a new folder under results/" $M OUT="$SB/repo/results/abs"
refused "'..' in OUT" "'.' or '..'" $M OUT=results/x/../y
refused "a blank in OUT" "may hold only" $M "OUT=results/a b"
refused "an unknown piece" "no piece 'nope'" $M OUT=results/r1 PIECES=nope
refused "a malformed PIECES" "PIECES holds piece names" $M OUT=results/r1 "PIECES=a;b"
refused "DRY=2" "DRY is 0 or 1" $M OUT=results/r1 DRY=2
refused "KEEP_GOING=yes" "KEEP_GOING is 0 or 1" $M OUT=results/r1 KEEP_GOING=yes
refused "a missing manifest" "no readable manifest" MANIFEST=tools/rounds/none.txt OUT=results/r1
mkdir "$SB/repo/results/full"
echo stray > "$SB/repo/results/full/stray.txt"
refused "an OUT with files but no round.tsv" "no round wrote it" $M OUT=results/full
rm -f "$SB/repo/results/full/stray.txt"
rmdir "$SB/repo/results/full"

# bad CASE TEXT: the test manifest with TEXT appended must be refused.
bad() {
  test_manifest b1
  printf '%s\n' "$2" >> "$SB/repo/tools/rounds/test.txt"
  refused "manifest: $1" "is not in the format of its header" $M OUT=results/r2
  test_manifest b1
}
bad "an unknown key" "colour: red"
bad "an unknown placeholder" "run: echo {NAME}"
bad "a duplicate piece" "[a]"
bad "a piece without recorded:" "[d]
run: true"
bad "a piece without run:" "[d]
recorded: results/old"
bad "a piece named logs" "[logs]
recorded: results/old
run: true"
bad "a bad piece name" "[Big]"
bad "two recorded: lines" "recorded: results/old"
bad "a trailing backslash" "run: true \\"
bad "a recorded folder outside results/" "[d]
recorded: runs/x
run: true"

begin "a new folder inside a container of committed folders is accepted"
rr $M OUT=results/cont/new DRY=1
need "exit status $status, expected 0 ($(head -c 200 "$SB/err"))" eq "$status" 0
end

begin "a round lock present: exit 75, nothing called, the lock left alone"
R=results/t4
mkdir -p "$SB/repo/$R/round.lock"
printf 'piece\tstep\tstatus\tstarted\tended\tlog\tcommand\n' > "$SB/repo/$R/round.tsv"
cp "$SB/repo/$R/round.tsv" "$SB/tsv.before"
_calls=$(calls)
rr $M OUT=$R
need "exit status $status, expected 75" eq "$status" 75
need "it called a tool" eq "$(calls)" "$_calls"
need "round.tsv changed" same "$SB/repo/$R/round.tsv" "$SB/tsv.before"
need "the lock was removed" test -d "$SB/repo/$R/round.lock"
end

# ---- each step's log scrubbed ----------------------------------------------------------------------------------
: > "$SB/fail.txt"
cat > "$SB/echo.txt" <<EOF
rsync -a -e 'ssh -p $PORT' $MARKER-host:/$MARKER/work/repo/results/b/ results/b/
ssh: connect to host $MARKER-host port $PORT: Connection refused
Warning: Permanently added '[$MARKER-host]:$PORT' (ED25519) to the list of known hosts.
  File "/$MARKER/work/repo/intft/core.py", line 12, in step
wrote /$MARKER/work/runs/b/state.pt from /$MARKER/models/tinyllama
cd /$MARKER/cpu-work/repo && flock -E 75 -w 7200 /$MARKER/cpu.lock /$MARKER/venv/bin/python3 tools/determinism.py
ssh: connect to host $MARKER-cpu port $CPORT: Connection timed out
cpu-user@$MARKER-cpu: Permission denied (publickey).
EOF
begin "each step's log is scrubbed, a step ending 0 and one ending 7 (the values on both streams)"
R=results/t5
echo "STEP=b2 7" > "$SB/fail.txt"
_scrubs=$(scrubs)
rr $M OUT=$R PIECES=b STANDIN_ECHO="$SB/echo.txt"
need "exit status $status, expected 1" eq "$status" 1
need "round.tsv: b.1 not 0 or b.2 not 7" eq "$(row b 1)$(row b 2)" 07
need "not one scrub per step" eq "$(scrubs)" $((_scrubs + 2))
for _l in b.1 b.2; do
  _f=$SB/repo/$R/logs/$_l.log
  need "logs/$_l.log lacks the step's output" has "$_f" "Permission denied (publickey)."
  for _v in "$MARKER" "$PORT" "$CPORT" cpu-user; do need "logs/$_l.log holds $_v" hasnt "$_f" "$_v"; done
  for _v in "<REMOTE_HOST>:results/b/" "]:<port>" "port <port>" "-p <port>" "<REMOTE_WORK>/runs" \
      "<MODELS_DIR>/tinyllama" "cd <CPU_WORK>/repo" "<CPU_LOCK> <CPU_PY>/python3" "<CPU_HOST>: Permission" \
      '  File "intft/core.py"'; do
    need "logs/$_l.log lacks $_v" has "$_f" "$_v"
  done
done
need "logs/b.2.log lacks the stand-in's exit" has "$SB/repo/$R/logs/b.2.log" "exit 7"
need "a marker of a scrubbed log stayed" no_marker "$SB/repo/$R"
need "the lock stayed" test ! -d "$SB/repo/$R/round.lock"
end

begin "a failed scrub stops the round (exit 1, KEEP_GOING=1 too) and names the log; the row keeps the step's status"
R=results/t6
echo "[scrub] [$R/logs/a.1.log] 1" > "$SB/fail.txt"
_calls=$(calls)
rr $M OUT=$R KEEP_GOING=1
need "exit status $status, expected 1" eq "$status" 1
need "round.tsv: a.1 is not 0" eq "$(row a 1)" 0
need "a later step ran or has a row" eq "$(calls)/$(row a 2)" "$((_calls + 1))/"
need "the driver does not name the log ($(head -c 300 "$SB/err"))" has "$SB/err" \
  "precision_round: tools/sync.sh scrub failed (status 1) on the log $R/logs/a.1.log"
need "the lock stayed" test ! -d "$SB/repo/$R/round.lock"
end

# ---- a log whose scrub failed: its marker ------------------------------------------------------------------------
# Before a step runs, the driver makes OUT/logs/PIECE.STEP.log.unscrubbed, and removes it only after a scrub of that
# log succeeded. Every round that is not DRY=1 scrubs the marked logs again before any step.
begin "a step that succeeds and whose scrub then fails: exit 1, its row 0, the log's empty marker left"
R=results/t7
echo "[scrub] [$R/logs/a.1.log] 1" > "$SB/fail.txt"
_calls=$(calls)
rr $M OUT=$R
need "exit status $status, expected 1" eq "$status" 1
need "round.tsv: not a header and a.1 with 0" eq "$(nrows)/$(row a 1)" 2/0
need "a later step ran" eq "$(calls)" "$((_calls + 1))"
need "no empty marker logs/a.1.log.unscrubbed" empty_file "$SB/repo/$R/logs/a.1.log.unscrubbed"
need "the lock stayed" test ! -d "$SB/repo/$R/round.lock"
end

begin "DRY=1 then lists the unscrubbed log, does not count its step as done, and writes nothing"
_calls=$(calls) _scrubs=$(scrubs)
snap "$SB/before"
rr $M OUT=$R DRY=1
snap "$SB/after"
need "exit status $status, expected 0 ($(head -c 300 "$SB/err"))" eq "$status" 0
need "the unscrubbed log is not listed" has "$SB/out" "$R/logs/a.1.log was not scrubbed"
need "a.1 counts as done" has "$SB/out" "a.1 run  "
need "it wrote into the repo" same "$SB/before" "$SB/after"
need "it called a tool" eq "$(calls)" "$_calls"
need "it scrubbed a file" eq "$(scrubs)" "$_scrubs"
end

begin "the resume scrubs that log before any step, does not run its step again, removes the marker, completes"
: > "$SB/fail.txt"
_next=$(($(wc -l < "$SB/calls.log") + 1))
rows=$(nrows)
rr $M OUT=$R
need "exit status $status, expected 0 ($(head -c 300 "$SB/err"))" eq "$status" 0
need "the first call is not the scrub of logs/a.1.log" eq "$(sed -n "${_next}p" "$SB/calls.log")" \
  "sync.sh [scrub] [$R/logs/a.1.log]"
need "a.1 ran again" eq "$(grep -cF -- "[OUT=$R/a] [RUNS='x y'] [STEP=a1]" "$SB/calls.log")" 1
need "a.1 is not done" has "$SB/out" "a.1 done "
need "round.tsv: not 5 new rows (a.2, b.1, b.2, b.3, c.1)" eq "$(nrows)" "$((rows + 5))"
need "the driver does not say it scrubbed the log" has "$SB/out" "scrubbed $R/logs/a.1.log"
need "a marker stayed" no_marker "$SB/repo/$R"
need "the summary does not say complete" eq "$(grep -c '^  [abc] complete$' "$SB/out")" 3
need "the lock stayed" test ! -d "$SB/repo/$R/round.lock"
end

begin "a marker whose scrub keeps failing stops every resume (exit 1, KEEP_GOING=1 too): no step, the marker kept"
R=results/t8
echo "[scrub] [$R/logs/a.1.log] 1" > "$SB/fail.txt"
rr $M OUT=$R
need "the first round: exit status $status, expected 1" eq "$status" 1
for _kg in 0 1; do
  _calls=$(calls) _scrubs=$(scrubs)
  cp "$SB/repo/$R/round.tsv" "$SB/tsv.before"
  rr $M OUT=$R KEEP_GOING=$_kg
  need "KEEP_GOING=$_kg: exit status $status, expected 1" eq "$status" 1
  need "KEEP_GOING=$_kg: a step ran" eq "$(calls)" "$_calls"
  need "KEEP_GOING=$_kg: not one scrub" eq "$(scrubs)" "$((_scrubs + 1))"
  need "KEEP_GOING=$_kg: round.tsv changed" same "$SB/repo/$R/round.tsv" "$SB/tsv.before"
  need "KEEP_GOING=$_kg: the marker went" empty_file "$SB/repo/$R/logs/a.1.log.unscrubbed"
  need "KEEP_GOING=$_kg: the driver does not name the log ($(head -c 300 "$SB/err"))" has "$SB/err" \
    "precision_round: tools/sync.sh scrub failed (status 1) on the log $R/logs/a.1.log"
  need "KEEP_GOING=$_kg: the lock stayed" test ! -d "$SB/repo/$R/round.lock"
done
end

begin "a marker whose log is missing is removed (nothing to scrub); the round goes on"
: > "$SB/fail.txt"
R=results/t7
: > "$SB/repo/$R/logs/gone.1.log.unscrubbed"
_calls=$(calls) _scrubs=$(scrubs)
rr $M OUT=$R
need "exit status $status, expected 0 ($(head -c 300 "$SB/err"))" eq "$status" 0
need "the marker stayed" test ! -e "$SB/repo/$R/logs/gone.1.log.unscrubbed"
need "it called a tool or scrubbed" eq "$(calls)/$(scrubs)" "$_calls/$_scrubs"
end

# ---- an interrupted round --------------------------------------------------------------------------------------
# One step that prints the configs' values (echo.txt, through the stand-in) and then waits until SIG_GO exists (at
# most 20 s). The driver runs in the background in a process group of its own, with INT, QUIT, HUP and TERM at
# their defaults: a shell starts a background command with INT ignored, and a signal ignored at the start cannot
# be trapped.
: > "$SB/fail.txt"
cat > "$SB/repo/tools/rounds/sig.txt" <<'EOF'
# check_round.sh's manifest for the interrupts: a step that prints the configs' values, then waits.
[s]
recorded: results/old
run: tools/remote.sh STEP=s1 tools/thing.sh && i=0 && \
  while [ ! -e "$SIG_GO" ] && [ "$i" -lt 200 ]; do sleep 0.1; i=$((i + 1)); done
EOF
SIGWRAP='$SIG{$_} = "DEFAULT" for qw(INT QUIT HUP TERM); setpgrp(0, 0) or die "setpgrp: $!";
  my $f = shift; open(my $p, ">", $f) or die "$f: $!"; print $p "$$\n"; close $p;
  exec { $ARGV[0] } @ARGV or die "exec: $!"'
# waitfor COMMAND...: true once COMMAND succeeds; false when it still fails after about 20 s.
waitfor() {
  _i=0
  until "$@" 2>/dev/null; do [ "$_i" -lt 200 ] || return 1; sleep 0.1; _i=$((_i + 1)); done
}
group_gone() { ! kill -s 0 -- "-$1" 2>/dev/null; }
# no_value DIR: no file under DIR holds a value of the sandbox's configs.
no_value() { ! grep -rqF -e "$MARKER" -e "$PORT" -e "$CPORT" -e cpu-user "$1"; }
# interrupted SIGNAL TARGET STATUS: a round of sig.txt into results/sig-SIGNAL; once the step has printed, SIGNAL
# goes to TARGET (group: the driver's process group, as Ctrl-C sends it; driver: the driver alone), then SIG_GO is
# made so the step can end. Expected: exit STATUS, no value of the configs in any file of the round, no round lock,
# no temporary file; then a resume that completes.
interrupted() {
  R=results/sig-$1
  begin "$1 to the $2 during a step: exit $3, the step's log scrubbed, the round released; a resume completes"
  rm -f "$SB/go" "$SB/sig.pid" "$SB/sig.st"
  (
    _st=0
    cd "$SB/repo" && env -i PATH="$SB/bin:$PATH" HOME="$SB/home" TMPDIR="$SB/tmp" GIT_CONFIG_NOSYSTEM=1 \
      STANDIN_LOG="$SB/calls.log" STANDIN_FAIL="$SB/fail.txt" STANDIN_SCRUB="$SB/repo/tools/real-sync.sh" \
      STANDIN_ECHO="$SB/echo.txt" SIG_GO="$SB/go" MANIFEST=tools/rounds/sig.txt OUT="$R" \
      perl -e "$SIGWRAP" "$SB/sig.pid" "$SH" tools/precision_round.sh > "$SB/out" 2> "$SB/err" || _st=$?
    echo "$_st" > "$SB/sig.st.new"
    mv "$SB/sig.st.new" "$SB/sig.st"
  ) &
  _pid=
  if waitfor test -s "$SB/sig.pid"; then _pid=$(cat "$SB/sig.pid"); fi
  need "the driver did not start within 20 s" test -n "$_pid"
  _log=$SB/repo/$R/logs/s.1.log
  need "the step did not print within 20 s" waitfor has "$_log" "Permission denied (publickey)."
  if [ -n "$_pid" ]; then
    if [ "$2" = group ]; then kill -s "$1" -- "-$_pid" || :; else kill -s "$1" "$_pid" || :; fi
  fi
  : > "$SB/go"
  need "the driver did not end within 20 s of the signal" waitfor test -f "$SB/sig.st"
  if [ -n "$_pid" ]; then
    need "a process of the round was left running" waitfor group_gone "$_pid"
    group_gone "$_pid" || kill -s KILL -- "-$_pid" 2>/dev/null || :
  fi
  waitfor test -f "$SB/sig.st" || :
  status=$(cat "$SB/sig.st" 2>/dev/null || echo none)
  need "exit status $status, expected $3 ($(head -c 300 "$SB/err"))" eq "$status" "$3"
  need "logs/s.1.log lacks the step's output" has "$_log" "Permission denied (publickey)."
  need "logs/s.1.log lacks the placeholders" has "$_log" "<CPU_HOST>: Permission"
  need "a file under $R holds a value of the configs" no_value "$SB/repo/$R"
  need "the marker of the scrubbed log stayed" no_marker "$SB/repo/$R"
  need "the round lock stayed" test ! -d "$SB/repo/$R/round.lock"
  need "a temporary file stayed" tmp_empty
  rr MANIFEST=tools/rounds/sig.txt OUT="$R" STANDIN_ECHO="$SB/echo.txt" SIG_GO="$SB/go"
  need "the resume ended with $status, expected 0 ($(head -c 300 "$SB/err"))" eq "$status" 0
  need "the resume: s.1 is not 0 in round.tsv" eq "$(row s 1)" 0
  need "after the resume a file under $R holds a value of the configs" no_value "$SB/repo/$R"
  end
}
interrupted INT group 130
interrupted TERM driver 143
interrupted HUP driver 129

total=$((pass + nfail))
if [ "$nfail" = 0 ]; then echo "check_round: all $total passed"; exit 0; fi
echo "check_round: $nfail of $total failed"
exit 1
