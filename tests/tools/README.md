# tests/tools: checks of the tools

Checks of the scripts under `tools/` (and `run.sh`), one folder per group of tools. None needs PyTorch, a GPU or
a host: the tools run on stand-ins or in sandboxes under `TMPDIR`, `results/` is only read, and no bytecode is
left. Each folder's README says what every check covers, how to run it alone and what its exit statuses mean
(0 all passed, 1 a check failed, 2 it could not start).

## All at once

```sh
PYTHON_NUMPY=/opt/homebrew/bin/python3.14 sh tests/tools/run_all.sh   # 52 checks; when all pass: run_all: all 52 passed
sh tests/tools/run_all.sh                         # without numpy: 40 checks; run_all: all 40 passed, 12 skipped
sh tests/tools/run_all.sh round ladder            # only these folders
SLOW=1 PYTHON_NUMPY=/opt/homebrew/bin/python3.14 sh tests/tools/run_all.sh   # 53: also check_mutants.py
```

Today (2026-12-07, counted from its list `CHECKS`) `run_all.sh` runs 52 checks: 32 under `tests/tools/` in the
nine folders below, 8 of `tests/review/`, and 12 runs of the 11 numpy checks of `tests/standin/` (`check_ideal.py`
twice, the second time with `--vocab`). Without `PYTHON_NUMPY` (a python3 with numpy) the 12 standin runs are
skipped, each with a `skip` line, and 40 run; with `SLOW=1` it also runs `tests/standin/check_mutants.py` (fifteen
mutations, about 9 minutes: 519 s on 2026-12-07; numpy). It prints one line per check, `ok NAME (Ns): LAST LINE` or
`FAIL NAME (exit S, Ns): LAST LINE`, and exits 0 only when every check that ran passed. Each check's whole output
goes to a temporary folder, kept and named in the last line when a check failed (`LOGS=DIR` chooses it). A file
named `check_*` or `test_*` under `tests/tools/*/`, or a `check_*.py` of `tests/review/` or `tests/standin/`,
that `run_all.sh` does not list is a failure too, so a new check cannot be forgotten. Most of the time goes to the
numpy checks of `tests/standin/` (about six minutes, by the header of `run_all.sh`) and to the sandboxes of
`hosts`, `runners`, `ladder` and `models`.

## The folders

`run_all.sh` takes these folder names (`FOLDER...`): the nine of `tests/tools/` below, and `review` and
`standin`, which are `tests/review/` and `tests/standin/`.

- `diagnostics/` (7 checks): `check_core.py`, `probe_backward.py`, `tail_mass.py`, `determinism.py`,
  `probe_ranges.py`, `memory_report.py`, `compare_checks.py`, `loss_precision.py`, the records of `finetune.py`
  and the summaries.
  - `check_float_refs.py`: a float64 reference is named only when `intft/floatref.py` built it; a refused one
    is recorded as skipped.
  - `check_loss_precision.py`: `tools/loss_precision.py` takes the core flags, records its options and
    `describe()`, builds its float64 reference only through `intft/floatref.py` and names in its header every
    committed file it produced.
  - `check_text_record.py`: `finetune.py --text` records its arguments (`--legacy` among them) and whether the
    float model was released, and builds the core with the options it records.
  - `check_run_record.py`: what the edit mode of `finetune.py` records beyond its training (the start weights'
    digest, `did_not_fit` for an out-of-memory error or cuBLAS failing to allocate, the process's largest GPU
    peak), and the options of the lean float64 reference.
  - `check_determinism_settings.py`: the settings and the 116 recorded runs of `results/determinism`.
  - `check_tool_refusals.py`: a bad `--state`, `--betas` or `--train`, or `--legacy` with a core flag, is
    refused with status 2.
  - `check_summaries.py`: the summaries on old and new records, contradictions, refusals.
- `docs/` (5 checks): `readme_tables.py`, `privacy_check.py`, the checks of `tests/review`, and numbers the
  texts quote.
  - `check_readme_tables.py`: the eleven report tables against `results/` (the tag's README, nine of them,
    against the recorded folders, today's [RESULTS.md](../../RESULTS.md) against the round it names), the ladder header's measured
    layers and loss step, and the two tables of the largest checkpoint on a changed copy.
  - `check_privacy.py`: a sandbox repo with invented configs; what is flagged (hosts in any case, an address on
    an ssh or rsync message line) and what is never shown.
  - `check_review.py`: the five review checks pass on recorded files and fail on altered copies.
  - `check_hash_abbrev.py`: every abbreviated sha256 outside `results/` (`e2a40db9…eb1403`, with `…` or two or
    more dots) names a hash recorded under `results/`, tail included, in lower-case hex with a tail of 4 digits or
    more; a head that begins no recorded hash fails unless the checker's short list allows it, with the reason.
  - `check_mutant_docs.py`: what the texts say of `tests/standin/check_mutants.py` (how many mutations or
    mutants, how many minutes and seconds) agrees with its `MUTANTS` and with the last run that
    `tests/standin/README.md` records.
- `flags/` (5 checks): `intft/flags.py`, `intft/floatref.py` and the GPU checks of revision 8 (`gpu_checks.sh`,
  `check_gpu_checks.py`).
  - `check_flags.py`: defaults, `--legacy`, refused combinations, round trips, every integer setting under
    `results/`.
  - `check_floatref.py`: the refusals and the undo of the float64 patches, a frozen projection's explicit
    float64 conversion (a non-float64 input refused, naming the module) and the wording of the references.
  - `test_gpu_checks.sh`: 18 cases of `gpu_checks.sh` in a sandbox with stand-in `remote.sh` and `sync.sh`
    (the five command lines in order and their records in OUT, a status other than documented, a failed or
    refused push, 13 refusals).
  - `test_check_gpu_checks.py`: 70 cases of `check_gpu_checks.py` on synthetic folders (each of 50
    expectations broken once, changed committed records and sources, the recorded exit statuses, a missing
    folder, `--older-sweep`, refusals).
  - `check_gpu_checks.py --older-sweep results/rev8-smoke`, then `check_gpu_checks.py results/rev8-gpu-checks`:
    the committed GPU-check records of before the revision-8 commit, and those of `gpu_checks.sh` itself with
    their recorded exit statuses, against the committed records they reproduce.
- `hosts/` (1 check): `sync.sh`, `check_pull.sh`, `host_status.sh`, `clean_hosts.sh`, `second_machine.sh`,
  `remote.sh`, `setup_cpu_env.sh`, `host_text.sh`.
  - `check_hosts.py`: 53 cases in a sandbox with two stand-in hosts (ssh, rsync, flock and python3 stand-ins),
    under sh or, with `--shell dash`, dash.
- `ladder/` (4 checks): `precision_ladder.sh`, `precision_ladder.py`, `compare_trained.py`, `tools/sweeps/*.txt`.
  - `check_release_rule.py`: release codes round as the exporter does (part B with numpy).
  - `check_sweeps.py`: the sweep lines against their records.
  - `check_render.py`: `--render` keeps every stored number.
  - `check_ladder.sh`: 18 end-to-end scenarios in a sandbox (numpy).
- `lib/` (1 check): `tools/lib.sh`, the helpers every tool sources.
  - `check_lib.sh`: 34 cases of `run_logged`, `hold_lock`, `locked`, `work_dir`, `claim_work`, the record
    block, the failures of files and the dash lines of every shell script, under `SH` (sh or dash), with a
    flock stand-in; no case is open today.
- `models/` (2 checks): `run_models.sh` and `summarize_models.py`.
  - `test_run_models.sh`: the sandbox runs of the review's findings and of the later cases (float64x processes,
    a process that did not fit in GPU memory, the start weights' digest), numpy.
  - `check_summarize.py`: the tables of the committed records, and of copies (a process that did not fit, the
    answers of every finished process in `--arms`, the float64x ones included).
- `round/` (4 checks): `precision_round.sh` and its manifest `tools/rounds/precision.txt`, and `round_compare.py`.
  - `check_manifest.py`: every step of the round against its committed folder and the tools it calls.
  - `check_catches.py`: 32 altered manifests that `check_manifest.py` must fail, 4 malformed ones it must refuse.
  - `check_round.sh`: 48 cases of the driver in a sandbox (the dry listing, stop, resume, `KEEP_GOING`, the
    scrub of each step's log, also of an interrupted step, the marker of a log whose scrub failed and its scrub
    before the next round's first step, refusals, lock).
  - `check_round_compare.py`: `tools/round_compare.py` on a synthetic round and record (trained arms' hashes,
    refusals, timings and memory not compared, floats, files, keys and lists on one side, refused input), 10 mutants.
- `runners/` (3 checks): `run.sh`, `state_ladder.sh`, `text_finetune.sh`, `ten_edits.sh`, `full_model_step.sh`,
  `release_check.sh`, `recipe_v2.sh`, `core_options_check.sh`, `summarize_core_options.py`, and the naming of
  `results/`.
  - `check_runners.sh`: 89 sandbox cases of exit statuses, failing steps, busy locks, records and refusals.
  - `check_results_named.py`: every folder of `results/` (committed, staged, or untracked and not ignored) is
    named in a tool's header or docstring, in `docs/as-run/DATE/README.md`, or in the commands (fenced blocks)
    of a `tests/tools/*/README.md`.
  - `check_summarize_core_options.py`: the summary of the committed core-option folders.
- `review` (8 checks, `tests/review/`): `check5.py` (the cut products and the finer norm of `intft/core.py`
  against unbounded integers, standard library) and the review checks `check_*.py` on the committed results;
  `tests/review/README.md` describes them.
- `standin` (12 runs of 11 checks, `tests/standin/`, numpy): the checks of the integer core named in the header
  of `run_all.sh`; `tests/standin/README.md` describes them.

Files in these folders that are not checks: stand-ins (`standin.py`, `standin.sh`, `standin/`, `bin/`, `stubs/`,
`remote/`), the GPU checks' driver `flags/gpu_checks.sh` (it runs on the GPU host; `run_all.sh` runs its sandbox
test), sandboxes and helpers (`sandbox.sh`, `query.py`, `make_model.py`, `finetune_standin.py`,
`state_ladder_cases.py`, `models/check_core_standin.py`, listed in `HELPERS`) and data (`expected_dry.txt`,
`known_md_tables.txt`, `rev8_smoke_sweep.txt`).

Python: on this Mac `python3` has neither numpy nor torch, which is enough for every check but the numpy ones;
give those a python3 with numpy through `PYTHON_NUMPY`.
