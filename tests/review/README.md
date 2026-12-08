# tests/review: checks written by reviewers

`check1.py` to `check5.py` re-implement pieces of `intft/core.py` in plain Python (see their docstrings and
the "Tests without PyTorch" section of [RESULTS.md](../../RESULTS.md)). Of them only `check5.py` runs the core's own source text and has
a pass rule, so only it is in `tests/tools/run_all.sh`; `check1.py` to `check4.py` copy the formulas by hand,
cannot fail when the core changes, and are kept as the record of that review (`run_all.sh` says why).

The seven `check_*.py` checks need only the Python standard library: no PyTorch, numpy or GPU. Six re-read the
committed records in `results/` and recompute the numbers the report and the summaries quote; `check_unbound.py`
reads the source of `intft/` and `tools/`. Each is read-only, takes its files or folders as arguments (with a
default), prints one line per problem and a last line with the counts, and exits with 0 (no problem), 1 (at
least one problem) or 2 (refused: a missing or unreadable input). Their docstrings list every rule they check.
`tests/tools/run_all.sh review` runs all seven and `check5.py`.

| Check | What it checks | Time |
| --- | --- | --- |
| `check5.py` | The cut products (`mm_shift`, `mulsh`, `rotate`, `_combine`) and the norm backward's row sum (`_dot_shift`) from the core's own source, on an int64 stand-in, against unbounded integers; the finer norm against decimal. | 4 s |
| `check_ladder_summaries.py` | Each precision-ladder `summary.json` against its process records: rows, losses, times, hashes, moved counts, the vs_ref and vs_fp32 arithmetic, rows on one hash, the arguments that vary; with `--independent`, against runs elsewhere that ended on the same hash. | under 1 s |
| `check_code_compare.py` | Every recorded code comparison of two arms (`results.json` and `tools/compare_trained.py` files): differ, shares, the histogram, moved in either, identical of moved. | under 1 s |
| `check_ref_summary.py` | A float64-reference folder (`check.*.json` of `tools/check_core.py`): the extremes per pair from the per-tensor values, against the check files, `summary.json`, the pair table of `summary.md` and its section per check file. | under 1 s |
| `check_determinism_files.py` | The `tools/determinism.py` files: the summary from the runs, the log line by line, the recorded cross-machine comparison, and the commit whose `intft/core.py` has the recorded hash; with `--tool-compare`, the tool's own `compare()` on the recorded pair and altered copies. | 1 s |
| `check_md_tables.py` | That every Markdown pipe table renders: header and delimiter rows with the same number of cells (`--body`: the body rows too). | under 1 s |
| `check_memory.py` | `results/cost-first/memory.*.json` of `tools/memory_report.py` recomputed from the model's shapes: every matrix group, the bytes per limb, embedding, vectors and tables, the float32 parameters, the trained and frozen bytes, the momentum and the two ratios (the port of the scratch `rev/memcheck.py`). | under 1 s |
| `check_unbound.py` | A static scan (ast, nothing imported) of every function of `intft/` and `tools/` for a local name read before the function binds it, which raises UnboundLocalError (the port of the scratch `unbound_check.py`); findings must be in its ACCEPTED list (empty today), and it passes its own eleven-case self-test first. | 1 s |

```sh
python3 tests/review/check5.py
# all checks passed
python3 tests/review/check_ladder_summaries.py --independent
# check_ladder_summaries: 17 ladders, 88 rows, 0 problems; 51 rows matched a run elsewhere, 37 without one
python3 tests/review/check_code_compare.py
# check_code_compare: 134 comparisons in 223 files, 0 problems
python3 tests/review/check_ref_summary.py results/core-v7-fp64
# check_ref_summary: 16056 values in 30 files, 0 problems
python3 tests/review/check_determinism_files.py --tool-compare
# check_determinism_files: 8 files, 116 runs, 0 problems; tool compare: 60 cases
python3 tests/review/check_md_tables.py
# check_md_tables: ... tables in ... files, 39 problems (exit status 1; see below)
python3 tests/review/check_memory.py
# check_memory: 2 files, 98 values, 0 problems
python3 tests/review/check_unbound.py
# check_unbound: 498 functions in 31 files, 0 findings (0 accepted); self-test 11 cases; 0 problems
```

The counts are those of 2026-12-07; new results and new code raise them. `tests/tools/docs/check_review.py`
checks the first five `check_*.py` checks themselves: each passes on a copy of the records and fails on an
altered copy. `check_memory.py` and `check_unbound.py` have no such test there yet; `check_unbound.py` tests
itself (its self-test), and an altered memory record fails `check_memory.py` (one problem per changed value).

## Known problems in committed records

Committed result folders are never rewritten, so these stay and the checks report them:

- `check_md_tables.py`: the pair tables of `results/core-v5-fp64/summary.md` (16 lines) and
  `results/core-v6-fp64/summary.md` (23 lines) have the header cells `logit max |d|` and `logit mean |d|`,
  whose pipes split them, so the header has more cells than the delimiter and the tables show as text (39
  problems in all). `tools/summarize_refs.py` now writes `logit max abs diff`; `core-v7-fp64` is clean. With
  `--body`, five rows of `results/models/summary.md` (line 19) and `results/models-v2/summary.md` (lines 5, 6,
  7 and 10) have eight cells against a delimiter of seven.
- `check_ref_summary.py` on `core-v5-fp64` and `core-v6-fp64` checks the columns those summaries have: their
  split header leaves the logit columns out (a note says so), and their `summary.json` has no `*_tensor`
  fields. Both folders pass on the rest (0 problems).
