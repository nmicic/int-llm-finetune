# tests/tools/round: the precision round and its manifest

Checks for `tools/precision_round.sh` (the driver that reruns a round of committed results, piece by piece, into
one new folder) and `tools/rounds/precision.txt` (the round of core revision 8: 26 pieces, 85 steps, each piece
naming the committed folder it repeats), and for `tools/round_compare.py` (what a finished round changed against
the committed record, from the files alone). They run on the workstation without PyTorch, a GPU or a host, write only
into new folders of `TMPDIR` and leave no bytecode; `results/` is only read.

```sh
python3 -B tests/tools/round/check_manifest.py   # last line: check_manifest: all 3364 passed (26 pieces, 85 steps ...)
python3 -B tests/tools/round/check_catches.py    # last line: check_catches: all 36 passed
sh tests/tools/round/check_round.sh              # last line: check_round: all 48 passed
SH=dash sh tests/tools/round/check_round.sh      # the same under dash
python3 -B tests/tools/round/check_round_compare.py  # last line: check_round_compare: all 28 passed (18 cases, ...)
```

Exit status of all four: 0 every check passed; 1 a check failed (each failure is printed); 2 they could not
start (the manifest is unreadable, its text changed under `check_catches.py`, no git for the sandbox, a mutant's
text of `tools/round_compare.py` not found once in it).

- `check_manifest.py`: every step of the manifest against the committed folder its piece names and against the
  tools it calls, read as the driver and the hosts' shells read it (lines joined at a backslash, placeholders
  filled for `OUT=results/rev8`, split once on the workstation and once more on the GPU host after
  `tools/remote.sh`). Per step: the tools exist; every `NAME=value` given to a shell tool is a variable that tool
  reads and not one it refuses as not taken (`TRAINED`, `WORK`: the tools keep their own work folders), and
  every `--flag` given to a Python tool one it defines; outputs, logs and redirections go into the piece's own
  folder (a redirection to `FILE.new`, then `mv` to `FILE`; none for a Python tool that defines `--out`, such as
  `tools/compare_checks.py`, which writes FILE whole itself); every other `results/` path is
  committed and unchanged, and one the GPU host reads was pushed by an earlier `tools/sync.sh push-results` of
  the piece; core options are explicit (`--legacy` or all of `--frac`, `--res-frac`, `--grad-bits`). Per piece:
  the regression folders, `check.*.json` and `tail.*.json` it would write are exactly the recorded ones, each
  with the recorded core options, state, gemm, float dtype, reference dtype, released float and recipe; the
  state-ladder phase's `LADDER_REF` holds the recorded folder's own ladder outcomes, state by state (the first
  manifest named the first day's ladder, which no core since the review's fixes reproduces: the round's step
  failed on it although every state equalled revision 7's); a
  ladder's `MODEL`, `DATA`, `TRAIN`, `STEPS`, `DZ`, `GEMM`, `EVAL`, `ARGS`, `RUNS` and `F64` are the recorded
  `commands.txt` and `sweep.txt`, and today's sweep line of each run gives the core options and state its
  `sweep/results.json` holds; `run.sh`, `text_finetune.sh`, `run_models.sh`, `determinism.py`,
  `second_machine.sh`, `probe_backward.py` and `memory_report.py` get the values their records hold (`run.sh`
  also `RELEASE=1` where the record holds the release check, and no `tools/release_check.sh` after it). What the
  records do not hold is printed as `note PIECE: ...` (the state of the oldest regressions is read from
  `describe()`'s `state_bits`; `--release-float` of the text runs; the thread counts of determinism).
  `--manifest FILE` and `--out OUT` check another manifest or round folder.
- `check_catches.py`: that `check_manifest.py` fails where it should. Each of 32 cases changes one thing in a
  copy of the manifest (a step count, a core option, a regression or tail model left out, a state, a reference
  dtype, a released float, a state-ladder reference that does not hold the recorded folder's outcomes, a
  ladder's `RUNS`, `DZ` or `F64`, a push left out, an uncommitted path, a
  `tools/remote.sh` without `PULL`, a determinism setting, a second machine's `EXPECT`, a probe flag, an output
  outside `OUT`, an unknown variable or flag, a redirection not moved into place, a work folder given as
  `TRAINED`, `run.sh` without `RELEASE=1` or with a second release check after it, `compare_checks.py`
  redirected instead of `--out`, ...) and expects exit 1 with a line naming it; four malformed manifests must
  exit 2.
- `check_round.sh`: the driver in a sandbox. It copies the driver, `tools/lib.sh` and the manifest into a new git
  repo in a marked folder of `TMPDIR`, with a throwaway `config.local.sh` and `config.cpu.local.sh` (marker
  values only) and a committed `results/old/x`, and puts `standin.sh` there as `tools/remote.sh`,
  `tools/sync.sh` and `tools/second_machine.sh`: they log their arguments (one bracket per argument), make what
  the real tool would bring back, print a given file on both streams, and fail with a given status when a call
  holds a text of the control file. `sync.sh scrub`, which the driver calls on each step's log, is logged and
  then passed on to a copy of the working tree's `tools/sync.sh` (with `tools/host_text.sh`), which reads the
  sandbox's configs. The cases:
  - `DRY=1` over the whole manifest prints exactly `expected_dry.txt`, shows no value of the config, writes
    nothing and calls nothing;
  - a test manifest of three pieces: the stop at a failed step (exit 1, `round.tsv` rows with each command and
    status, one scrub of each step's log, the next piece not called, the lock removed), `DRY=1` after it (no
    scrub), the resume (done steps skipped, the
    failed step logged to `b.2-2.log`), a rerun with every step done (nothing runs), a changed command (that step
    and the rest of its piece run again), a removed piece folder (the piece runs again), the placeholders, a
    value quoted inside a word reaching the tool as one argument, `KEEP_GOING=1` with one failed piece (exit 3)
    and with every piece failed (exit 1; statuses 2 and 75 named);
  - refused input, exit 2 with nothing written or called: a committed `OUT`, an `OUT` inside or holding a
    committed folder, `results` itself, a trailing `/`, an absolute path, `..`, a blank, unknown or malformed
    `PIECES`, `DRY=2`, `KEEP_GOING=yes`, a missing manifest, an `OUT` with files but no `round.tsv`, ten
    malformed manifests; a new folder in a container of committed folders is accepted;
  - a round lock present: exit 75, nothing called, the lock left alone;
  - each step's log scrubbed: a step that prints every value of the two configs (as ssh, rsync and a traceback
    name them) on stdout and stderr and ends 0, and one that ends 7: afterwards neither log holds a value and the
    placeholders are there; a scrub that fails stops the round (exit 1, `KEEP_GOING=1` too) with a message naming
    the log, the step's own status in `round.tsv` and no later step;
  - the marker of a log not yet scrubbed (`LOG.unscrubbed`, empty, made before the step and removed only after a
    scrub of the log succeeded): a step that succeeds and whose scrub then fails leaves it (exit 1, the row 0);
    `DRY=1` then lists the log, does not count the step as done and writes nothing; the resume scrubs that log
    before any step, does not call the step again, removes the marker and completes; a marker whose scrub keeps
    failing stops every resume (exit 1, `KEEP_GOING=1` too) with no step run and the marker kept; a marker whose
    log is gone is removed; no marker stays after a successful scrub, in the step loop or on an interrupt;
  - an interrupted round: the driver runs in the background in a process group of its own (with INT, QUIT, HUP and
    TERM at their defaults: a shell starts a background command with INT ignored, which no trap can then catch);
    while a step that printed every value of the two configs waits, INT goes to the driver's process group (as
    Ctrl-C sends it), TERM and HUP to the driver alone: exit 130, 143 and 129, no value in any file under `OUT`
    (the step's log scrubbed and its marker removed), no `round.lock`, no temporary file, and a resume afterwards
    that completes. Every wait is bounded, so a hang fails the case after about 20 s.

  The tools of the sandbox find a `mktemp` first on their `PATH` that makes its file in the sandbox's `TMPDIR`: the
  Mac's `mktemp` without a template ignores `TMPDIR`, so "a temporary file stayed" would otherwise see nothing.

  `DRIVER=FILE` runs the cases on another copy of the driver: a copy whose steps run as
  `sh -c "$cmd" 2>&1 | tee "$log"` (the exit status of tee recorded) fails 9 cases, one whose `step_done` always
  returns 1 (no step counts as done) fails 7, one whose last `exit 3` is `exit 0` fails 1. `KEEP_SANDBOX=1` keeps
  the sandbox and prints where it is.
- `check_round_compare.py`: `tools/round_compare.py` on a synthetic repo (its `tools/rounds/precision.txt` of
  three pieces, one recorded folder nested, and `tools/readme_tables.py`) and a round made from copies of the
  records, each case changing one thing in the copy: all equal (a refused run equal on both sides, the round's
  folder name read as the recorded one); a trained arm's `sha256` changed, then only its `sha256_master`; a run
  refused on one side, then with another error; timings and memory changed (not compared, their key names
  listed); a switch named like a timing (`profile` as true or false, or as the text `True`/`False`) compared as
  a value; a float changed in its eighth digit (relative difference 8.1e-8 printed); an integer; a file, a key
  and a list entry on one side; `--folder`, `--manifest`, a missing piece (exit 2) and `--allow-missing`;
  unreadable JSON (exit 1); refused input (exit 2, nothing written). Then 10 mutants of the tool, each a text
  of it replaced in a copy (the `sha256_master` not compared, a refusal on one side counted equal, timings
  compared, a switch recorded as text not compared, files on one side ignored, floats compared with a
  tolerance, list lengths not reported, the round's folder name not read as the recorded one, hex digests not
  identity values, a missing piece compared without `--allow-missing`), each of which a case must fail.
- `standin.sh`: the stand-in tools of `check_round.sh`, and of `tests/tools/flags/test_gpu_checks.sh` as
  `tools/remote.sh` and `tools/sync.sh` (its header says what each name does and its variables `STANDIN_LOG`,
  `STANDIN_FAIL`, `STANDIN_ECHO` and `STANDIN_SCRUB`). Not a check.
- `expected_dry.txt`: the `DRY=1` listing of the manifest for `OUT=results/rev8`.

## When the manifest changes

`check_round.sh` then fails its first case with the first differing line. Write the new listing and read the
difference before committing it:

```sh
WRITE_EXPECTED=1 sh tests/tools/round/check_round.sh
git diff tests/tools/round/expected_dry.txt
python3 -B tests/tools/round/check_manifest.py
```

`check_catches.py` exits 2 when the text one of its cases changes is no longer in the manifest; that case's text
must follow the manifest.
