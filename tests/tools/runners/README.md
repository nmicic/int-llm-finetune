# tests/tools/runners: sandbox checks of the runner scripts

The runner scripts start the GPU jobs and write the committed folders: `run.sh`, `tools/state_ladder.sh`,
`tools/text_finetune.sh`, `tools/ten_edits.sh`, `tools/full_model_step.sh`, `tools/release_check.sh`,
`tools/recipe_v2.sh` and `tools/core_options_check.sh`. Each ends with one exit status:

| status | meaning |
|---|---|
| 0 | every step done |
| 1 | a step failed, or the check of the input itself crashed (what was made is kept where the header says) |
| 2 | refused input: nothing written or deleted |
| 3 | finished, but some rows or settings failed: partial results written, the failed ones named |
| 75 | the GPU lock stayed busy for two hours: nothing ran and nothing was written; give the same command again |

Each script checks its input, takes the host's lock once for the whole run (`hold_lock` of `tools/lib.sh`),
checks the state of OUT and its work folder again under the lock, and only then writes. Its trained tensors go to
its own work folder (`work_dir TOOL OUT`, claimed for that OUT); it appends its records to OUT:
`commands.txt` (every command, host paths as `<NAME>`), `exit_codes.txt` (`JOB STATUS`) and
`source_sha256.txt`, written by the record block of `tools/lib.sh` (one implementation; no script holds a copy).

These checks run the real scripts without PyTorch, a GPU, a model or a host, on the Mac or anywhere with a
POSIX shell and Python 3 (standard library only; one case needs numpy). Nothing outside a new folder of `TMPDIR`
is written, and `results/` is only read.

- `check_runners.sh`: 89 cases, every script with its success, its failing steps, a busy lock (exit 75, the
  repo copy unchanged, then the same command runs to the end), refused input, the one lock of a run, the work
  folders (another OUT's or a used one refused), the records, and `records_block`: `tools/lib.sh` defines each
  record function once, and every runner script sources it and defines none itself (what the functions do:
  `tests/tools/lib/check_lib.sh`). Among them: `ladder_below_bar` (a state below its bar ends with 3 and the
  reason names it), `rc_one_arm` (`tools/release_check.sh` refuses the record of a run of one arm with 2, before
  anything runs) and `rc_reread` (the record is read again under the lock: one replaced while the lock was
  awaited is the one used). Each case copies the scripts into a new sandbox (`sandbox.sh`) with a throwaway
  `config.local.sh` whose paths point into the sandbox, and runs them with stand-ins on `PATH`:
  - `bin/python3` runs `standin.py`, which fakes the programs that need PyTorch, a GPU or the release
    engine (finetune.py, check_core.py, the summaries, ...) and runs everything else for real: `intft/flags.py`,
    `tools/summarize_core_options.py`, here-documents. `STANDIN_FAIL` makes a faked call fail with a given
    status, `STANDIN_SKEW` gives a run another integer sha256, `STANDIN_SKIP` skips float64 references. Its
    `text.ARM.json` holds the keys of the real one that the tools read (`args`, `release_float`), and its
    state ladder logs in the real one's order (the stderr line first, then the summary);
  - `bin/flock` holds the lock (`flock ... 9`, logged as `hold 9`) or runs the command, or exits as a lock that
    stayed busy (`STANDIN_BUSY`); `STANDIN_ON_HOLD` is a shell command it runs as it takes the lock (what
    another job did while this one waited);
  - `bin/nvidia-smi` prints one line.
  The case `ladder_py` runs `state_ladder_cases.py` (numpy: `LADDER_PYTHON`, default `PYTHON_NUMPY`) on the
  sandbox's `tools/state_ladder.py`: the release rule, a failed run, the recorded hashes and `--check`.
  `RUNNERS_FROM=DIR` takes the files DIR holds (at the repo's paths) instead, `RUNNERS_REV=REV` those of a git
  revision: the faults a change fixed show up as failed cases (on the scripts of `core-revision-7`, which had
  no records, no work folders and no record block in `tools/lib.sh`: 88 of 89 failed).
- `check_results_named.py`: every folder under `results/` in the git index, or untracked and not ignored, is
  named where docs/conventions.md says: in the header of a tool (`run.sh`, `tools/*.sh`, the docstring of
  `tools/*.py`) or in a `docs/as-run/*/README.md`; or in the commands (fenced blocks) of a
  `tests/tools/*/README.md`, where a folder a check made by hand is named (`results/rev8-smoke`, untracked, in
  `tests/tools/flags/README.md`). An untracked folder is printed with "(untracked)". It finds the name only; it
  cannot judge the command beside it. `--folders NAME...` checks the given names (`sweep4b` is not `sweep4`,
  `tinyllama-v2.1` is not `tinyllama-v2`).
- `check_summarize_core_options.py`: `tools/summarize_core_options.py` on the committed folders of
  `tools/core_options_check.sh` (read only; one `--write` goes to a copy in a new folder of `TMPDIR`):
  the settings are named (legacy, default), the old default hash 91937f38... is the legacy setting's, the
  verdict passes and fails as it should, refused input exits 2, `tail.md` renders as committed.
- `state_ladder_cases.py`: a helper of the case `ladder_py` (needs numpy); it also runs alone.

```sh
tests/tools/runners/check_runners.sh                # check_runners: all 89 passed
SH=dash tests/tools/runners/check_runners.sh        # the same under dash
tests/tools/runners/check_runners.sh ladder_ core_  # only the cases whose names start so
RUNNERS_REV=core-revision-7 tests/tools/runners/check_runners.sh   # check_runners: 88 of 89 failed
python3 -B tests/tools/runners/check_results_named.py
# check_results_named: all 46 named today (exit 1 and FAIL NAME for each folder named nowhere)
python3 -B tests/tools/runners/check_summarize_core_options.py
# check_summarize_core_options: all 28 passed
/opt/homebrew/bin/python3.14 -B tests/tools/runners/state_ladder_cases.py
# state_ladder_cases: all 13 passed
```

Each file's header lists its variables, output and exit statuses. `KEEP_SANDBOX=1` keeps every sandbox and
prints where it is; otherwise a sandbox is deleted file by file, only when it carries the marker
`.runners-sandbox` that `sandbox.sh` wrote into it.
