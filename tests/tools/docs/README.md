# tests/tools/docs: the report tables, the privacy check, the review checks and quoted numbers

Checks for the two tools that guard what the repo publishes: `tools/readme_tables.py` (the numeric tables of
the "Precision, speed and memory" section of [RESULTS.md](../../../RESULTS.md), regenerated from `results/`) and `tools/privacy_check.py`
(no host, user, port or private path in a tracked or untracked, non-ignored file), and two checks of numbers
the texts quote (abbreviated hashes, the mutation harness's size and time). All run with `python3` and the
standard library, write nothing in the repo and leave no bytecode.

- `check_readme_tables.py`: the cell rules (half up on the decimal text, e-notation, percentages, seconds,
  the layers of a step-0 check in words), the labels (the first results are "legacy" in every table that has
  them; the ladder's options are `intft/flags.py` words of each row's core options; the ladder header names
  the layers its step-0 checks measure, 11 and 20, apart from the trained `mlp@17`, and its loss as the one of
  step 12 before that step's update, and a copy with another step count, other measured layers or rows of
  different step counts changes or refuses the header), the refusals (exit status 2), and `--check` of the
  README at tag `core-revision-7` against the committed results, after the label renames of revision 8: its
  nine tables (`TAG_TABLES`; the two of the largest checkpoint are "no table" there) with exactly three known
  differences (two README cells rounded twice, 0.401 and 0.370, which the results give as 0.400 and 0.369; and
  the states header, reworded in revision 8). `--tag TAG` compares another commit's README. Then the two
  layouts: `--folder ladder=DIR` (results/precision-ladder) and `--round OUT` on a synthetic round folder of
  symbolic links to the recorded files (every piece of `tools/rounds/precision.txt` as OUT/PIECE), which must
  render the same tables; a model record holding an error, which must show as a "failed" row with exit status
  3; and the two tables of the largest checkpoint (`results/large-model`): the recorded cells, then a changed
  copy (codes moved, s/step, a peak rounded half up, a pair, a process that did not fit) that must show, and a
  float record whose `fp_dtype` contradicts its row's label, refused. `--write` on the tag's README writes its
  nine tables and refuses all eleven. Last, the working tree's `RESULTS.md` names the round its tables were
  written from (`--round results/rev8 --write RESULTS.md`) and all eleven tables equal the ones regenerated from
  that round.
- `check_privacy.py`: a sandbox git repo in a temporary folder with invented configs (`.invalid` hosts,
  example users, a documentation address), an invented `privacy.local.txt`, tracked, untracked, ignored and
  deleted files. It checks which lines are flagged, the digit and name boundaries, that a host matches in any
  case and a user only in its own, that an IPv4 or IPv6 address of the documentation ranges is flagged on a
  message line of ssh or rsync and not on another line (nor times, ratios, `::` scopes and versions), that the
  output shows three characters of a match and never the value, and the refusals (also a copy of the tool
  without `tools/host_text.sh` beside it, which holds the address rules).
- `check_review.py`: the five checks of `tests/review` that read `results/` (ladder summaries, code
  comparisons, float64-reference summaries, determinism files, Markdown tables). Each runs on a copy of
  recorded files in a temporary folder (or on a small invented record) and must exit 0, then on copies with
  one value altered (a loss, a table cell, a hash, a mean time in a log, a verdict, a count) and must exit 1
  with the problem named, and on bad input and must exit 2. `check_md_tables.py --known LIST` passes on exactly
  the problems LIST names and fails on any other, and on a listed one it no longer finds. Last,
  `tests/tools/run_all.sh review` must run every `tests/review/check_*.py` and pass. `results/` is only read.
- `check_hash_abbrev.py`: every abbreviated sha256 in a tracked file outside `results/` (a head of 6 hex digits
  or more, an ellipsis `…` or two or more dots, with or without blanks, then an optional tail; `HEAD-TAIL` too
  when the head begins a recorded hash) must name a hash recorded in a tracked file under `results/`: one that
  begins with the head and ends with the tail. It fails on upper case, a hyphen next to or in place of the
  ellipsis, and a tail that is not 4 or more lower-case hex digits (a letter O or l, three digits); a head that
  begins no recorded hash fails unless the file and the text are in the checker's list `ALLOW` with the reason
  (empty today). Bare prefixes without an ellipsis are not
  checked (the report's tables are checked by `check_readme_tables.py`). A self-test runs each form first.
- `check_mutant_docs.py`: what the tracked files outside `results/` (but itself, whose self-test texts are wrong
  on purpose) say of `tests/standin/check_mutants.py` after each mention of it (the number of mutations or
  mutants with up to two words between, as "fifteen core mutations" or "15 mutants"; the minutes it takes,
  as "9 min" or "a nine-minute run"; the seconds, as "519 s") against the number of entries of its `MUTANTS`
  (read with `ast`) and the last run that `tests/standin/README.md` records ("check_mutants: N mutation(s), N
  caught; all caught, Ss", and that in minutes, rounded). A self-test runs each phrasing first.
- `known_md_tables.txt` (not a check): the 44 problems that `check_md_tables.py --body` reports in committed
  records, which are never rewritten (`tests/review/README.md`, "Known problems"): 39 header lines of the pair
  tables in `results/core-v5-fp64/summary.md` and `results/core-v6-fp64/summary.md`, and five body rows of
  `results/models/summary.md` and `results/models-v2/summary.md`. `tests/tools/run_all.sh` gives it as `--known`.
  Remove a line only when its record changed on purpose; a new problem must be fixed, not added.

```sh
python3 tests/tools/docs/check_readme_tables.py   # last line: check_readme_tables: all passed
python3 tests/tools/docs/check_privacy.py         # last line: check_privacy: all passed
python3 tests/tools/docs/check_review.py          # last line: check_review: all passed
python3 tests/tools/docs/check_hash_abbrev.py     # last line: check_hash_abbrev: all N abbreviations name a ...
python3 tests/tools/docs/check_mutant_docs.py     # last line: check_mutant_docs: all K statements agree (...)
```

Exit status of all five: 0 every check passed; 1 a check failed (each failure is printed); 2 something they need
is missing (the tag or a `results/` folder; git; `MUTANTS` or the recorded last run of `check_mutants.py`).

## Before a commit

```sh
python3 tools/privacy_check.py                     # last line: privacy_check: 0 matches in 0 of N files; ...
python3 tools/readme_tables.py --round results/rev8 --check RESULTS.md   # last line: 11 of 11 tables equal
```

`privacy_check.py` reads its patterns from the untracked `config.local.sh`, `config.cpu.local.sh` and
`privacy.local.txt` (one regex per line; its docstring has an invented example). With none of them it refuses
(exit status 2): on a machine without the configs, write a `privacy.local.txt` first. It also flags every
address on a message line of ssh, rsync, scp or sftp, by the rules `HT_MSG` and `HT_ADDR` of
`tools/host_text.sh` that `tools/sync.sh scrub` uses; such a line in a log under `results/` is fixed with
`tools/sync.sh scrub FILE`.
