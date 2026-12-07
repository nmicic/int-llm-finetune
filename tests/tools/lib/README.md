# tests/tools/lib: checks of tools/lib.sh

`tools/lib.sh` holds the shell helpers every tool sources: `run_logged` (a command's output on the terminal and in
its log, Python's warning lines left out), `hold_lock` and `locked` (the host's one lock per invocation, exit 75
when it stayed busy for two hours), `work_dir` and `claim_work` (one work folder per OUT), and the record block of
the runner scripts (`input_check`, `work_check`, `work_free`, `rec_start` with its EXIT trap `rec_end`, `rec_cmd`,
`rec_exit`, `rec_run`, `rec_locked`, `rec_do`).

- `check_lib.sh`: 33 cases that source the library in a sandbox and run each function under `SH` (sh, or dash,
  the GPU host's `/bin/sh`), each in a folder of its own with an environment of its own (`env -i`: a throwaway
  `LOCK` and `PY_ENV`). No host, GPU, model or Python is used. Among them:
  - `hold_once`: one hold per invocation, also across a child and a grandchild tool; the lock file is opened for
    appending, never emptied; `hold_busy`: exit 75, the message, nothing written; `hold_stray`,
    `hold_not_ancestor`, `hold_ended`: an `INTFT_LOCK_HELD` that is `1`, text, empty, negative, the process ID of
    another running process or of one that has ended makes the tool take the lock; `hold_ancestor`: an
    ancestor's ID means held;
  - `locked_*`: the exact `flock -E 75 -w 7200 LOCK env PY_ENV COMMAND` call, 75 without running COMMAND, PY_ENV
    only under a hold;
  - `work_dir_names`: no two OUT share a folder (`a.b` and `a_b`, `results/x` and `results_x`, `results/x y` and
    `results/x_y`, an empty OUT, `..`), an OUT keeps its own, one safe folder under `runs/TOOL`;
  - `claim_answers`, `claim_failures`: 0 (made), 1 (OUT's already), exit 2 (another OUT's, or no `.out`), exit 1
    when the folder that holds it, the folder or its `.out` cannot be made;
  - `rec_cmd_quote`, `rec_cmd_newline`: each word as sh reads it back, a newline as `\n` (a trailing one too),
    one line per command; `rec_cmd_paths`, `rec_cmd_nested`: every path of `config.local.sh` (`REMOTE_WORK` too)
    as `<ITS NAME>`, matched as text, the longest first;
  - failures of files: `rl_log_unwritable` (when the folder of LOG cannot be made, `run_logged` returns 1 and
    does not run the command), `hold_unopenable` (a lock file that cannot be opened: status 1 under sh and dash,
    and a message naming the path), `hold_ancestor_no_lock` (an ancestor's process ID exported by hand: where the
    system shows a process's open files, /proc on Linux, it does not count as the lock; on macOS the process ID
    is all that can be checked, and it counts).
  - `shell_rerun`: the two lines of `docs/conventions.md` before the first `set` that turns on `e` or `u` in
    every `*.sh` file of the repo (found by content, outside `.git`, `results/`, `runs/` and `docs/as-run/`; the
    private `*.local.sh` are not opened), no EXIT trap in a shell script not named `*.sh` whose first line names
    `sh` (the exact rule is in `docs/conventions.md`), the rule itself on 23 scripts it makes in its sandbox (15
    that it must flag, one for each form of `set` and of the first line), and the lines as `run.sh` carries
    them on a script that stops on an unset variable under its EXIT trap: a non-zero status as `SH script.sh`
    (where dash exists), an end with `BASH_VERSION` exported, and a run to its end under the reading shell when
    fed on standard input (`SH -s -- a < script.sh`). A background watchdog kills each run after 20 s.
- `bin/flock`: a stand-in for flock(1) that accepts exactly the two forms the library uses (`flock -E N -w S FD`
  and `flock -E N -w S FILE COMMAND...`), logs each call (`STANDIN_LOG`), and exits as a lock that stayed busy
  (`STANDIN_BUSY=hold|file`) or failed (`STANDIN_ERROR`); any other form exits 64, so the check that made it fails.

No case is open today (the list `OPEN` of the check: a case in it runs only when named in full).
`rl_log_unwritable` and `hold_unopenable` were open until `tools/lib.sh` was fixed; they run with the others now.

```sh
sh tests/tools/lib/check_lib.sh                                    # check_lib: all 33 passed
SH=dash sh tests/tools/lib/check_lib.sh                            # check_lib: all 33 passed
sh tests/tools/lib/check_lib.sh rec_cmd_ hold_                     # only the cases whose names start so
sh tests/tools/lib/check_lib.sh rl_log_unwritable hold_unopenable  # check_lib: all 2 passed (dash too)
LIB=/path/to/old/lib.sh sh tests/tools/lib/check_lib.sh            # another copy of the library
```

Before `rec_cmd` was fixed (2026-12-07) the check gave `check_lib: 3 of 29 failed` under sh and dash:
`rec_cmd_newline` (a trailing newline was dropped: `'c'` for `c` and a newline), `rec_cmd_paths` (`REMOTE_WORK`
was recorded as the host's path) and `rec_cmd_nested` (a lock file inside `MODELS_DIR` was recorded as
`<MODELS_DIR>/lk`).

Before the two lines replaced the one-line form (2026-12-07), `shell_rerun` failed under sh and dash. 29 scripts
lacked the two lines: the 26 with the one-line form, and `tests/tools/run_all.sh`, `tests/tools/models/sandbox.sh` and
`tests/tools/round/standin.sh`, which had none. Under sh, two runs failed. With `BASH_VERSION` exported, the script
ran itself under dash again and again: "SH script.sh with BASH_VERSION exported did not end within 20 s". Fed on
standard input, it ran `dash /bin/sh a`: "fed on standard input (SH -s -- a < script.sh), the script ended with status
2". Under dash, the run with `BASH_VERSION` exported did not end either.

Before the rule read every form of `set` and of the first line (2026-12-07), it found only a line that starts with
`set -` and a lower-case group holding `e`, and only a first line of exactly `#!/bin/sh`. On the scripts the case
makes, `shell_rerun` then failed (`check_lib: 1 of 1 failed`) with 13 of the 15 missed: `set -u`, `set -Eeu`,
`set -x -u`, `set -o errexit`, `set -o pipefail -o nounset`, `cd /tmp && set -e`, `if true; then set -u; fi`, an
early `set -u` before the two lines, and the first lines `#!/bin/sh -e`, `#! /bin/sh`, `#!/usr/bin/sh`,
`#!/usr/bin/env sh` and `#!/usr/bin/env -S sh -e`. No file of the repo broke the new rule.

The header of `check_lib.sh` lists its variables (`SH`, `LIB`, `KEEP_SANDBOX`, `TMPDIR`), output and exit
statuses. The sandbox is a new folder of `TMPDIR` marked `.check-lib-sandbox`, deleted file by file and then
folder by folder, only when it carries the marker.
