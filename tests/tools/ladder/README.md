# Checks of the precision ladder tools

These checks cover `tools/precision_ladder.sh`, `tools/precision_ladder.py`, `tools/compare_trained.py` and
`tools/sweeps/*.txt`. They run on a Mac or Linux machine without PyTorch, a GPU or a remote host.

They never write into the repo:
- each one works in a new temporary folder and deletes its files one by one when it finishes;
- the committed `results/` are only read, and every change is made to a copy.

Run them from the repo root. Each check also takes `--rev REV`, which runs it against the tools as they are at
git revision REV. On `--rev core-revision-7` (the tools before these fixes) every check fails, and the failures
show what each fix changed.

Each script's header lists its scenarios, variables and exit statuses: 0 all passed, 1 a check failed, 2 wrong
arguments or a missing file.

## The checks

- `python3 tests/tools/ladder/check_release_rule.py` (any python3; with numpy it also runs part B, e.g.
  `/opt/homebrew/bin/python3.14`)

  It checks that every release code the ladder and `compare_trained.py` count, compare or hash follows the
  exporter's rule (`release_code`: round half away from zero, then clamp):
  - part A, torch-free: the rule against the exporters, halfway values included;
  - part B, numpy stand-ins: the ladder's loaders, both arms, at `--extra-bits 1`.

  Last line when it passes: `check_release_rule: all passed (tools in the working tree; parts A and B)`.

- `python3 tests/tools/ladder/check_sweeps.py` (any python3)

  It checks that every sweep line states its core options in full and matches what its committed results
  recorded, and that the ladder's header names today's default row.

  Last line: `check_sweeps: all passed (4 sweep files in the working tree, 94 line-record pairs)`.

- `python3 tests/tools/ladder/check_render.py` (any python3; render needs no PyTorch)
  - `--render` on copies of all 17 committed ladders must keep every stored number.
  - On a copy whose trainer hashes were changed or removed, the comparisons those hashes cover must be dropped,
    with the reason given.

  Last line: `check_render: all passed (tools/precision_ladder.py in the working tree)`.

- `sh tests/tools/ladder/check_ladder.sh` (sh, plus a python3 with numpy; set `LADDER_PYTHON` or it is found)

  It runs `precision_ladder.sh` end to end in a sandbox, through 18 scenarios:
  - exit statuses 0, 1, 2, 3 and 75;
  - partial results, the disk stop;
  - the lock: taken once per invocation (`hold_lock` of `tools/lib.sh`, before anything is written); a busy lock
    gives 75 and leaves nothing behind, and the same command given again runs to the end; a second invocation of
    the same OUT waits for the lock, then is refused without touching the first's ladder;
  - the work folder (`work_dir` and `claim_work` of `tools/lib.sh`): `results/x.y` and `results/x_y` get two
    folders and neither deletes the other's tensors; a folder whose `.out` names another OUT is refused; kept
    tensors of an OUT removed by hand make the same OUT refused;
  - a failed comparison (then `PHASES=compare` again), render and `--extra-bits 1`;
  - `PHASES=compare` or `PHASES=render` on an OUT with no ladder, and `PHASES=render` on one with no
    `summary.json`: refused (2) before anything is written;
  - a `PREV` that is set but is not a file (no such path, or a folder), for the default phases and for
    `PHASES=render`: refused (2) before anything runs, naming `PREV`, nothing written;
  - the logs.

  Last line: `check_ladder: all passed (18 scenarios, tools in the working tree; PYTHON)`. On
  `--rev core-revision-7`: `check_ladder: 16 of 18 failed (...)`.
  `KEEP=1` keeps the sandbox and prints its path; delete it file by file afterwards.

## Stand-ins (`standin/`, used by `check_ladder.sh` only)

- `finetune.py` stands in for `finetune.py`.
  - It parses the ladder's command line with the real `intft/flags.py` and writes the same `results.json` keys and
    tensor files.
  - Its "training" is a fixed pseudo-random walk on the master grid: exact settings follow the walk, and inexact
    ones add a few slips.
  - `SB_FAIL` and `SB_TRAINER` inject failures, `SB_SEED` makes two invocations train different tensors, and
    `SB_HOLD` stops a process before it starts while a file exists, so a check can start a second invocation
    meanwhile (see its docstring).
- `torch.py` and `safetensors/`: the parts of PyTorch and safetensors that the ladder tools call, built on numpy.
- `make_model.py`: a checkpoint of a few layers of MLP matrices on the release grid.
- `bin/flock` is a lock (a folder made with mkdir) in both forms the tools use: `flock LOCKFILE COMMAND`
  (`locked`) and `flock ... 9` (`hold_lock`: the calling shell holds the lock until it ends). A call that
  matches `STANDIN_BUSY` exits as a lock that stayed busy; `STANDIN_LOG` records the calls that wait.
- `bin/nvidia-smi` prints one line.
- `bin/python3` runs `$STANDIN_PYTHON -B`.

`query.py` evaluates `check_ladder.sh`'s conditions on the JSON files that a ladder writes.
