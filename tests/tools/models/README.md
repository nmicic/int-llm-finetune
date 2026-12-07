# tests/tools/models: run_models.sh and summarize_models.py

Checks for `tools/run_models.sh` (one fine-tune per model, the core check, the comparison of the two arms'
trained tensors, `summary.md`) and `tools/summarize_models.py` (the tables of those records). They run on this
workstation without PyTorch, a GPU or a host: `run_models.sh` runs in a sandbox with stand-ins, and
`summarize_models.py` reads the committed `results/`. Neither writes in the repo or leaves bytecode; `results/`
is only read.

```sh
sh tests/tools/models/test_run_models.sh             # last line: working tree: 180 of 180 checks passed
SB_SH=dash dash tests/tools/models/test_run_models.sh  # the same, run_models.sh run by dash
sh tests/tools/models/test_run_models.sh --rev core-revision-7
                                        # last line: core-revision-7: 6 of 6 findings reproduced
python3 tests/tools/models/check_summarize.py        # last line: check_summarize: 109 of 109 checks passed
```

The sandbox needs a python3 with numpy (the stand-ins compute on numpy): `test_run_models.sh` takes the first of
`python3`, `python3.14`, `python3.13`, `python3.12`, `/opt/homebrew/bin/python3.14` that imports numpy, or
`SB_PYTHON`; `SB_SH` names the shell that runs `run_models.sh` (default `sh`). `check_summarize.py` needs only
the standard library and git. `KEEP=1` keeps the temporary folder of
either and prints its path; `TMPDIR` says where it is made.

Exit status: `test_run_models.sh` 0 every check passed (with `--rev`: every finding reproduced), 1 one did not,
2 wrong arguments or no python3 with numpy; `check_summarize.py` 0 every check passed, 1 one did not, 2 wrong
arguments, the revision's tool not found or a committed folder missing.

## What the review found, and where it is checked

The review of the first experiment found that two invocations of `run_models.sh` for the same model shared the
work folder `runs/split-<model>`, even with different `OUT`: one could compare or delete the other's trained
tensors, and the tensors were deleted even when the comparison failed. `--rev core-revision-7` runs that
revision's script on the same stand-ins and expects each of these six findings to show; the working tree must
show none:

- case 1: A compared B's tensors, so A's comparison was that of B's settings; B found no tensors to compare
  (A had deleted them) and exited 0. Now an invocation takes the shared lock once (`hold_lock` of
  `tools/lib.sh`, after the checks of its input and before it writes anything) and holds it to its end: B waits
  and writes nothing meanwhile, each comparison equals that of its settings run alone, and A's calls show one
  `flock fd 9`. Case 1x: while one invocation runs, another with the same `OUT` finds the lock busy (75,
  nothing changed) or waits and is then refused (2: the checks of what `OUT` holds run with the lock held);
  `OUT=results_x` gets a work folder of its own (`work_dir`: `results/x` and `results_x` differ by checksum).
- case 2: a failed comparison deleted the tensors and the script exited 0. Now the tensors stay in the work
  folder of the `OUT` (`work_dir models OUT`, claimed with `claim_work`, its `.out` naming the `OUT`), the output
  says where and prints the commands that compare them (`compare_trained.py --record`, which checks each file
  against the hash its run recorded first) and remove them with the work folder (the test runs both), and the
  exit status is 1. The same `OUT` again is refused while the tensors are kept.
- case 2b: a tensor file that is not its run's was compared without a check. Now `load_checked` of
  `tools/precision_ladder.py` refuses it ("the file is not this run's"): no comparison, exit 1.
- busy: a busy lock let nothing run and the script exited 0. Now: exit 75, nothing written (no `OUT`, no work
  folder), and the same command given again runs to the end.
- case 3: a failed integer arm ended with exit 0. Now: exit 3 after the other model ran, with `status.txt` and
  `summary.md` naming both; case 3b: the same with one arm per process, and the same `OUT`, removed by hand, is
  refused while its work folder holds the kept tensors.

The working tree has more cases (the test's header lists them): core3, a core check that skipped a float64
reference (exit 3, or `refs_skipped` in a check that `CHECK=0` reuses) is a failed row, nothing trained;
foreign, a work folder whose `.out` names another `OUT` is refused; extra, `EXTRA=1` reaches the tensor check
and the comparison; f64, `F64="lean full"`: the float64x references as processes of their own (four processes
from one start, only the integer one with core options; the tensor check takes the four files, "same start";
`compare_trained.py --pairs --record`: six pairs, four checked files; the lean and the full reference end at the
same codes; `summary.md` names each reference, the checkpoint and the trained weights). A full process that runs
out of memory "did not fit" (`status.txt` partial, the other three compared, exit 3); a lean tensor file that is
not its run's is not compared (exit 1, the files stay; `compare_trained.py --pairs` refuses two files of the
same name); a lean process that fails otherwise fails the model, the float32 and integer processes still
compared; a failed comparison prints the command with every record and `--pairs`, which the test runs; `FROM`
that folder without `MODELS` finds one model. nofit: a process that did not fit in GPU memory (its record holds
`did_not_fit`: the float arm out of memory, or the integer arm with cuBLAS failing to allocate) is shown as "did
not fit" with its stage and what it had allocated, in `status.txt` and `summary.md`; the finished processes are
compared when there are at least two; a model where no process finished is listed as such ("did not fit: no
process finished"), not as a crash; exit 3 in every case (the float32 process, the integer process, both, and
both arms in one process). sw: each process records `start_weights.sha256`; `run_models.sh` prints the digest and
fails the tensor check (exit 1) when a process started from other weights, and names a record without one as not
checked. ct-once: `compare_trained.py --record` reads each tensor file once (the safetensors stand-in logs every
read), so the codes it compares are of the bytes it hashed. refuse also covers `F64` (an unknown word, a word
twice), `ARGS` holding `--fp-dtype`, `--fp-lean`, `--expect-master` (and `--name` with `F64`), and an `OUT` that
holds a float64x process's folder.

The earlier round's report on the models tools listed nine findings; the first six are these tools':

1. FROM and OUT the same folder: `test_run_models.sh` refuse: OUT equal to FROM (also through `./` and a
   symbolic link), a committed folder or a folder inside one: exit 2, no file changed.
2. FROM carries the recorded settings: `test_run_models.sh` core and from: steps, deadzone, recipe v2's data,
   betas and tau_edit.
3. The CORE variable: `test_run_models.sh` core: a record without core options gives `--legacy`, CORE wins,
   the defaults are passed as flags, a record without an integer arm needs CORE.
4. Rows without recorded core options: `check_summarize.py` moved and labels: "the first results' arithmetic
   (--legacy) of an earlier code revision". Rows with core options from a record made before core revision 8
   (the integer arm's `describe()` names no `core_revision`, or one below 8) end their options with "(recorded
   before core revision 8)", and a legend paragraph says what that means: `check_summarize.py` moved, labels
   and rev8 (copies with `core_revision` 8, 7 and none).
5. "-" for a per-arm moved count the record lacks: `check_summarize.py` f10, also with a copy of the tool
   before the fix, which stops with TypeError.
6. Rows of one arm per process and their peak: `check_summarize.py` split.

`check_summarize.py` arms: `--arms`, the table of a model run one arm per process with `F64` (the checkpoint's
parameters and bytes as stored, the trained tensors and weights, the recipe, one row per process naming its
float reference or its integer core options, a process that did not fit, the answers of every process that
finished, the lean float64x one included with its own scores and the one that did not fit named "Not finished",
moved in any arm, one row per pair), on copies of the committed phi3 records, and on the committed folder as it
is (one pair, an answer row for each of its two processes; records that word no reference say so).

Findings 7 to 9 belong to `tools/summarize_refs.py`, `tools/summarize_cost.py` and `tools/memory_report.py`,
and are not checked here; neither is the memory report's own sandbox of that round. The run_models sandbox of
that round is replaced by `sandbox.sh` and `test_run_models.sh`.

## Files

- `test_run_models.sh`: builds a sandbox in a temporary folder (`sandbox.sh`), runs the cases (its header lists
  them) and deletes the sandbox's files. One PASS or FAIL line per check.
- `sandbox.sh DIR [REV]`: the repo-shaped sandbox: the working tree's (or REV's) `run_models.sh`, the working
  tree's `compare_trained.py`, `precision_ladder.py`, `summarize_models.py`, `lib.sh`, `locked.sh`,
  `intft/flags.py` and `grid.py`, `data/`, a sandbox `config.local.sh`, three small checkpoints and copies of
  four committed records for the FROM cases.
- `finetune_standin.py`: `finetune.py` on numpy, with its flags (`--fp-dtype`, `--fp-lean`, `--name` among them),
  its records (the float reference wording, the checkpoint, `exported_sha256`) and the order in which it writes
  them, and failure hooks (`SB_FAIL`: an arm fails, writing the tensors fails, a tensor file that is not its
  run's, `NAME:oom` a float arm and `NAME:oom-int` an integer arm that do not fit: `did_not_fit` recorded, exit
  1), and `SB_WEIGHTS` (a process that records other start weights, or none).
- `check_core_standin.py`: `tools/check_core.py`: takes the core flags and writes a passing check
  (`SB_CHECK_ERROR` records an error; `SB_CHECK_SKIP=MODEL` records a skipped float64 reference, exit 3).
- `make_model.py DIR LAYERS`: a checkpoint of MLP projections whose values `intft.grid.snap_tensor` keeps.
- `bin/flock`: the lock, a folder made with mkdir, in both forms: `flock LOCKFILE COMMAND` (`locked`, the
  revision that locks per step; `SB_HOLD` stops it between two steps after the lock is released) and
  `flock ... 9` (`hold_lock`: the calling shell holds the lock, `SB_LOCK`, until it ends). `SB_BUSY` makes a
  call find it busy, `SB_FLOCK_WAIT` sets the longest wait; every call is logged ("wait", "flock", "busy").
- `bin/python3`: the interpreter without bytecode (`SB_FAIL_SCRIPT` makes a script fail); in an invocation that
  holds the lock, `SB_HOLD_AFTER` and `SB_HOLD` stop it after a matching call, the lock still held.
- `bin/nvidia-smi`: the GPU status line.
- `stubs/torch.py`, `stubs/safetensors/`: the calls of `compare_trained.py`, `precision_ladder.py` and
  `intft/grid.py` on numpy, and the safetensors file layout (`SB_LOADS`: every read of a whole file logged).
- `check_summarize.py [--rev REV]`: `tools/summarize_models.py` against REV's (default `core-revision-7`) on
  every committed models folder, and on small folders made from copies of committed records (an integer process
  without a record, without an integer arm, with an error, a comparison not made, a record that is not JSON,
  the float64x processes of `F64` for `--arms`, and a process that did not fit: the float one, the integer one,
  both, and both arms in one process, in `--moved`, `--compact`, the checks table and `--arms`).
  Its docstring lists the checks.
