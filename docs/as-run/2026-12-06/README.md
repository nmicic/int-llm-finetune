# Job chains of 6 December 2026, as they were run

These are the job chains typed on the GPU host on 6 December 2026, with their logs, copied on 7 December 2026 with
`tools/sync.sh fetch`. They are records, not tools (docs/conventions.md, "Records of how older results were run"): they
are not maintained and are not meant to be run again. Each file is the host's copy byte for byte, except that the
host's paths are replaced as `tools/sync.sh pull` replaces them. `phase5.sh` and `phase5b.sh` keep the executable bit
they had on the host.

- **Top of this folder** (the host's work directory): `core-v5-chain.sh`, `phase5.sh`, `phase5b.sh` and their logs,
  and `env_check.json`, the host's environment as `tools/env_check.py` wrote it at 11:23 (Python, torch, CUDA, the GPU,
  the integer matmul checks).
- **`repo-runs/`** (the host's `repo/runs/`): `chain7.sh` to `chain14.sh`, `redo_compare.sh`, and their logs.
  `chain13.log` is empty. The folder was renamed after the copy because the repo's `.gitignore` rule `runs/` ignores
  every folder of that name.
- **`repo-runs/`, logs without a script** (the commands were typed directly and are not on the host):
  `e1.chain.log` (tools/run_models.sh on olmo, then phi3, where the core check stopped in `intft/core.py`),
  `e1b.chain.log` (smol17 with the full batch: `results/models-smol17-full`), `e2.chain.log` (the narrow-state
  ladder: `results/state-ladder`), `text_finetune.chain.log` (the whole-model text run: `results/text-finetune`)
  and `v2smoke.log` (a first trial of recipe v2 on TinyLlama; it wrote no committed folder).
- **`first-hour/`** (the host's `runs/` beside the repo copy): the first smoke runs and float sweeps of the day
  (`smoke/`, `smoke_both/`, `sweep1/` with their `results.json` and `answers.md`; `sweep1.log`, `sweep2.log`,
  `sweep3.log`). Sweep 1 was never committed as a result; the logs of sweeps 2 and 3 belong to `results/sweep2`
  and `results/sweep3`. Copied on 7 December 2026, later the same day.
- **Not copied:** the work folders of these runs (trained tensors, which a rerun makes again) and `repo7/`, a copy
  of the repo at core revision 7 with trial checks that `results/core-v7-fp64` supersedes.

## Times

The chains print Berlin time (`TZ=Europe/Berlin`), except `core-v5-chain.sh`, which prints the host's clock (UTC). All
times below are Berlin time (UTC+1), as are the commit times. "Wrote" names the committed folders; each attribution
rests on the chain's text, the arguments and run names recorded in the results, and the times.

| chain | ran | wrote (committed) | commit |
|---|---|---|---|
| phase5.sh | 12:40–12:45 | results/models/smol135, smol360; results/models-tries/ (moved by hand) | 7f84059, 12:47 |
| phase5b.sh | 12:41–12:43 | results/models/smol17 (moved by hand) | 7f84059 |
| chain7 | 13:55–14:01 | results/text-finetune-state, results/sweep6/a | 61ae300, 14:35 |
| chain8 | 13:57–14:01 | results/models/phi3.check.*, phi3/, phi3.probe.log, phi3.both-arms-oom.log | 61ae300 |
| chain9 | 14:01–14:13, stopped | results/sweep6/b, pick.*; results/tinyllama-v2 (not state/codes_vs_wide) | 61ae300 |
| chain10 | 14:02–14:11 | results/models/phi3-fp, phi3-int, their logs, phi3-arms-codes.json | 61ae300 |
| chain11 | 14:13–14:30 | results/tinyllama-v2/state/codes_vs_wide.json, results/models-v2 | 61ae300 |
| chain12 | 14:49–15:10 | results/core-v2.1-regression (not codes_*), results/sweep7, results/tinyllama-v2.1 | 33eecbc |
| chain13 | 14:55, no output | nothing | |
| redo_compare | 14:56–15:02 | results/core-v2.1-regression/codes_*.json, results/tinyllama-v2-moved | 33eecbc |
| chain14 | 15:10–15:27 | results/models-moved, results/edits10 | 33eecbc |
| core-v5-chain | 19:54–20:08 | results/core-v5-first (the phases' files, chain.log) | 32ad150, 21:19 |

## Patterns that hid failures

The review of 7 December found that leftover scripts outside the repo produced committed results, and that they hide
failures (its new defect 6, which names chain12, chain13 and redo_compare). Every chain here has the same patterns:

- **No status is checked.** The chains run under `set -u` without `set -e`, and no step looks at the status of the step
  before. A failed step is followed by the next one, and the chain's own status is that of its last command.
- **`flock -w 7200` without `-E 75`** (chain7 to chain12, redo_compare; run_models.sh and recipe_v2.sh of that day did
  the same inside). A lock that stays busy for two hours gives status 1, like a failed run, and the step is skipped.
- **Pipelines that keep the status of the last command:** `| grep -v -i warn > FILE` (chain7, 8, 10, 12), `| tail -N`
  (chain7 to 9, 12 to 14), `| grep "^==="` (chain13, 14), `| grep -v "^{"` (chain9, 11), `| cut` (most). The python
  status is lost. `grep -v -i warn` also drops any line that contains "warn" and keeps the lines a Python warning
  prints under itself.
- **Output thrown away:** chain12 runs `run.sh > /dev/null 2>&1`; chain12 and redo_compare send compare_trained's output
  to /dev/null.
- **Files chosen by listing:** `ls DIR/*.int.master.safetensors | grep -v fp64 | head -1` (chain12, redo_compare),
  `... | grep -v narrow | head -1` and `ls DIR/*.fp.master.safetensors | head -1` (chain9, 11, 12, redo_compare). The
  file that sorts first is compared, whichever run made it; with no file, the argument is empty.
- **Waiting by searching**, not by the lock: `until grep -q "text state" runs/chain7.log` (chain8), `until grep -q
  "^done"` (chain9), `pgrep -f` (chain11, 13, 14).
- **The system python3:** the picks are read with `python3 -c ...`, without PY_ENV (chain9, 11, 12).
- **Results overwritten in place:** chain7 and chain8 rewrote the committed results/models/phi3.check.json and .log;
  redo_compare rewrote three of chain12's files.

## Per chain

### phase5.sh

- **Ran:** `tools/run_models.sh` for smol17 (GRAD=0, CHECK=0, STEPS=32, default OUT results/models), then for smol135
  and smol360 with DZ=2048 into results/models.dz2048, falling back to DZ=1024 into results/models.dz1024 when
  `passed()` found no first_pass_step.
- **Log:** smol17 ran out of GPU memory (122.00 MiB asked, 36.94 MiB free). Neither smol135 nor smol360 passed at
  dz 2048; both ran again at dz 1024.
- **Wrote:** results/models.dz1024/{smol135,smol360} became results/models/smol135 (mlp@23_s40_dz1024) and smol360
  (mlp@25_s64_dz1024). results/models.dz2048 became results/models-tries/dz2048 (mlp@23_s64_dz2048,
  mlp@25_s64_dz2048). The smol17 log is results/models-tries/dz4096/smol17.nograd.log (5 lines, the same error). The
  moves and the renamed log were done by hand; no step records them.
- **Wrong:** `passed()` reads the JSON with `2>/dev/null`, so a missing or broken result reads as "no pass" and starts
  the fallback instead of failing. The smol17 failure did not stop the chain.

### phase5b.sh

- **Ran:** copied results/models/smol17.check.json into results/models.rows14 and ran run_models.sh for smol17 with
  ROWS=14 into it, from 12:41:57 to 12:43:42, beside phase5.sh (run_models.sh took the lock for each Python step only).
- **Wrote:** results/models.rows14/smol17 became results/models/smol17 (mlp@18_s24_dz4096, batch [14, 49]), by hand.

### chain7

- **Ran:** a four-step smoke run of finetune.py into runs/v2smoke; check_core.py on phi3 at all@30 and all@16 into
  results/models/phi3.check.json and phi3.check-mid.json; run_models.sh for phi3; text_finetune.sh with EXTRA=7 and the
  narrow state; `PHASE=a tools/recipe_v2.sh`.
- **Log:** both phi3 checks ran out of GPU memory and wrote a JSON with the error; the mid check failed again with
  `--batch-rows 10` (the host's runs/phi3-oom holds five files, the renamed full-batch log among them).
  run_models.sh skipped phi3. Sweep A picked A_mlp8.
- **Wrote:** results/text-finetune-state, results/sweep6/a. The phi3 check files were moved away by chain8.
- **Wrong:** it overwrote the committed results/models/phi3.check.json and .log (commit 7f84059). All the patterns
  above.

### chain8

- **Ran:** waited for "text state" in chain7.log, moved results/models/phi3.check* to runs/phi3-oom, ran check_core.py
  on phi3 with `--release-float`, then run_models.sh for phi3 (default OUT results/models).
- **Log:** the check wrote its JSON; the training ran out of GPU memory (384.00 MiB asked, 64.94 MiB free).
- **Wrote:** results/models/phi3.check.json and .log (committed in 61ae300 over the 7f84059 version),
  results/models/phi3/ (the fp arm only, mlp@25_s20_dz4096) and phi3.probe.log. Its training log is the committed
  results/models/phi3.both-arms-oom.log (same error, same free memory), renamed by hand.
- **Wrong:** it moved committed files out of results/ and wrote new ones in their place; the failed training did not
  stop the chain.

### chain9

- **Ran:** waited for "^done" in chain7.log; `PHASE=b` of recipe_v2.sh on the two layers sweep A ranked first (8 and
  14); the final run of the picked row (mlp@14, tau 0.9, dz 8192) with the narrow state. After the final it was to
  compare the tensors and run models-v2 with EVAL=8.
- **Log:** sweep B picked B_mlp14_t0.9_dz8192; the final started at 14:04:56. The log was last written at 14:13, when
  the final ended, and the steps after it never started: the chain's shell was stopped while the final ran. chain11
  did those steps instead.
- **Wrote:** results/sweep6/b, pick.json, pick.md; results/tinyllama-v2 apart from state/codes_vs_wide.json.
- **Wrong:** the file choice by listing, the layers and the pick read with the system python3, the patterns above.

### chain10

- **Ran:** phi3 at mlp@25, 20 steps, dz 4096, one arm per process (fp, then int with `--grad-check --release-float`),
  each saving tensors to runs/phi3; compare_trained.py on the two; `rm -rf runs/phi3`.
- **Wrote:** results/models/phi3-fp, phi3-int, phi3-fp.log, phi3-int.log, phi3-arms-codes.json.
- **Wrong:** it ran beside chain9's final (each Python step under the lock); `rm -rf runs/phi3` runs whether or not the
  comparison succeeded.

### chain11

- **Ran:** waited while `pgrep -f "sh tools/recipe_v2.sh"` found a process; compare_trained.py on chain9's tensors in
  runs/tinyllama-v2; run_models.sh with the picked recipe (depth 14/22, 128 steps, dz 8192, EVAL=128, CHECK=none) into
  results/models-v2.
- **Wrote:** results/tinyllama-v2/state/codes_vs_wide.json; results/models-v2 (mlp@*_s128_dz8192, phi3 as phi3-fp,
  phi3-int and phi3-arms-codes.json).
- **Wrong:** `ls | grep -v narrow | head -1` and `ls | head -1` choose the tensors; `| grep -v "^{"` hides the
  summaries and the status.

### chain12

- **Ran:** the core's selftest into results/core-v2.1-regression/selftest.json; `run.sh` (CHECK=0, DET=int8,crt) into
  results/core-v2.1-regression with its tensors in runs/recipe1-v2.1; a float64 fp arm into
  results/core-v2.1-regression/fp64; two compare_trained.py runs into codes_vs_int.json and codes_fp32_vs_fp64.json;
  one on chain9's tensors into results/tinyllama-v2-moved/codes_vs_int.json; recipe_v2.sh phases a and b into
  results/sweep7; the final of the picked row (B_mlp14_t0.9_dz8192, CONTROLS=1) into results/tinyllama-v2.1.
- **Wrote:** results/core-v2.1-regression (selftest.json, log.txt, results.json, answers.md, fp64/, fp64.log),
  results/sweep7, results/tinyllama-v2.1. Its three comparison files were replaced by redo_compare.
- **Wrong:** `| grep -v -i warn > selftest.json` dropped the warning line but kept the two lines Python prints under it,
  so on the host selftest.json held two lines of text before the JSON (the log shows them). The committed file holds
  the JSON line only: the two lines were removed before the commit, by a step no record shows. `run.sh > /dev/null
  2>&1` keeps neither its output nor its status. The comparisons choose their files with `ls | grep -v fp64 | head
  -1`.

### chain13

- **Ran:** nothing. It waited while `pgrep -f "sh runs/chain12.sh"` found a process, then was to run run_models.sh per
  model into results/models-moved and tools/ten_edits.sh. Its log is empty: it never got past the wait, and the record
  does not say why. chain14, written five minutes later with the pattern anchored (`^sh runs/chain12.sh`), replaced it.
- **Wrote:** nothing. (The review's defect 6 says chain13 writes results/models-moved; chain14 wrote it.)

### redo_compare.sh

- **Ran:** written at 14:56 while chain12's sweeps ran, it repeated chain12's three compare_trained.py runs with the
  same commands, after tools/compare_trained.py had changed (the change is in 33eecbc). The tensors were not
  rewritten in between: the host's runs/recipe1-v2.1 and runs/tinyllama-v2 were last written at 14:52 and 14:13. Its
  log is the three JSON files on one line.
- **Wrote:** results/core-v2.1-regression/codes_vs_int.json and codes_fp32_vs_fp64.json, and
  results/tinyllama-v2-moved/codes_vs_int.json, over chain12's. The committed files are redo_compare's: they match its
  log byte for byte, apart from white space. reference_moved is 29183 in codes_vs_int.json; chain12's log has 22525839.
- **Wrong:** it overwrote results in place, ran beside chain12, sent the output to /dev/null, and chose its files with
  `ls | grep -v fp64 | head -1`. A lock timeout would have left chain12's version without a word.

### chain14

- **Ran:** waited for chain12 (`pgrep -f "^sh runs/chain12.sh"`); run_models.sh per model into results/models-moved
  (qwen25, qwen3, jp440, smol135 at dz 1024, jp150, smol17 with ROWS=14, olmo, smol360 at dz 1024), each skipped
  after 15:30; then `DEADLINE=1542 tools/ten_edits.sh` into results/edits10.
- **Log:** all eight models ran by 15:15:01; the ten edits ran from 15:15 to 15:27.
- **Wrote:** results/models-moved (the eight run names match), results/edits10.
- **Wrong:** `| grep "^==="` and `| tail -14` hide the statuses. The time limits skip work and still end with status 0;
  here nothing was skipped.

### core-v5-chain.sh

- **Ran:** tools/core_options_check.sh in eight steps (A+B, C, D, E1 to E3, F1, F2), each with its output in
  results/core-v5-first/phase-*.txt and its status appended there as "X exit N". It goes on after a failure.
- **Log:** the times of the steps. All eight phase files end in "exit 0".
- **Wrote:** results/core-v5-first: the phase files, the check.* and regression-* files, state-ladder/, new-mode-f20/,
  new-mode-f24/, selftest.json; its log is the committed chain.log. compare.*.json, summary.json and diag-head-S3/ in
  that folder are not written by any step of this chain.
- **Wrong:** the chain's own status is that of its last command (`df -h /tmp | tail -1`); `cd "$(dirname "$0")/repo"`
  has no `|| exit`.

## Committed folders that no tool header names

docs/conventions.md ("Records of how older results were run") asks for every folder under `results/` to be named in
the header of the tool that made it, or here with the closest command of today's tools and what differs.
`tests/tools/runners/check_results_named.py` lists the committed folders named in neither place. No tool repeats the
commands that made the folders below as they were. The commands are given from the workstation; a rerun goes to a new
folder.

### results/core-v2-regression (commit 61ae300, 14:35)

- **Made by:** no chain copied here and no tool of the repo. It holds the core's self-test (`selftest.log`), one
  finetune.py run of the first recipe's integer arm (its results.json: `--out runs/e0/int`, mlp@17, 12 steps,
  lr_codes 1, extra_bits 0, deadzone_q8 4096, gemm int8, eval_every 4, no core options), copied here with its log as
  `int.log`, and `summary.md`, which no tool writes. Its sha256 after 12 steps is the first results' (91937f38...).
- **Closest today:** phases a and b of tools/core_options_check.sh with the legacy entry alone (EXPECT's default
  expects that hash):
  ```
  PULL=core-v2-rerun tools/remote.sh OUT=results/core-v2-rerun "PHASES='a b'" "REGRESSIONS='legacy=--legacy'" \
    tools/core_options_check.sh
  ```
- **Differs:** the self-test goes to selftest.json (its messages to selftest.log), the run to regression-legacy/ with
  finetune.py's default evaluation schedule (not every 4 steps); the summary is tools/summarize_core_options.py's; the
  folder gets the records (commands.txt, exit_codes.txt, source_sha256.txt) that this one lacks.

### results/core-v2.1-regression (commit 33eecbc, 15:29)

- **Made by:** chain12 (above): the self-test, `run.sh` with CHECK=0 and DET=int8,crt (both arms, the gradient check,
  the test lists), a float64 float arm into fp64/ (eval_every 12), and redo_compare's two comparisons of the trained
  tensors: codes_vs_int.json (the integer arm against the float32 and float64 arms) and codes_fp32_vs_fp64.json. The
  integer arm's sha256 is the first results' (91937f38...).
- **Closest today:** three commands, one folder each (core_options_check.sh and run.sh refuse a folder that holds
  outputs):
  ```
  PULL=core-v2.1-rerun tools/remote.sh OUT=results/core-v2.1-rerun/selftest PHASES=a tools/core_options_check.sh
  PULL=core-v2.1-rerun tools/remote.sh CORE=--legacy CHECK=0 DET=int8,crt OUT=results/core-v2.1-rerun/run ./run.sh
  PULL=core-v2.1-rerun tools/remote.sh OUT=results/core-v2.1-rerun/ladder "RUNS='fp32 legacy'" F64=fp64 REF=legacy \
    tools/precision_ladder.sh
  ```
- **Differs:** run.sh trains no float64 arm and compares no tensors; the precision ladder trains the float32 and
  legacy rows again (one process, evaluated at the last step only) beside the float64 arm and compares the codes of
  every run with REF (legacy) and with fp32 by compare_trained's rule in summary.json and summary.md, not in
  codes_vs_int.json and codes_fp32_vs_fp64.json. The ladder's hash of its legacy row can be set against run.sh's
  results.json. run.sh keeps its tensors in its work folder (RELEASE=0); delete them when done.

### results/tinyllama-v2-moved (commit 33eecbc, 15:29)

- **Made by:** redo_compare (above): tools/compare_trained.py of 33eecbc on chain9's tensors of results/tinyllama-v2
  (the integer arm, the float arm and the narrow state twice, narrow1 and narrow2, all made with 61ae300's code),
  against the base model, into codes_vs_int.json.
- **Closest today:** tools/recipe_v2.sh's command for results/tinyllama-v2.1 (in its header): the final phase of the
  same pick with STATE and CONTROLS=1 compares the integer arm with the float arm, the replayed-gate arm, the float64
  arm and both narrow runs in controls/vs_int.json.
- **Differs:** it trains every arm again with today's code and checks every file against the hash its run recorded;
  the comparison also holds the replay and float64 arms; results/tinyllama-v2 itself had no controls.

### results/sweep2, results/sweep3, results/sweep4, results/sweep4b, results/sweep5 (commit 7f84059, 12:47)

- **Made by:** finetune.py --sweep with the files of sweeps/ (capital_fp2.txt, capital_fp3.txt, capital_fp4.txt,
  capital_fp4b.txt, capital_fp5.txt), the float arm only, TinyLlama, data/capital_edit.json, gemm int8, lr_codes 1;
  committed with the repo's first commit, so when they ran is not recorded, and no chain is kept. Per sweep (its
  results.json; the varied flags are in the sweep file): sweep2 64 steps, evaluated every 8; sweep3 24 steps, every
  2; sweep4 48 steps, every 4, extra_bits 0; sweep4b and sweep5 64 steps, every 4, extra_bits 0. sweep5/pick.json is
  tools/pick_recipe.py's with --facts.
- **Closest today:** finetune.py under tools/locked.sh, e.g. for sweep5 (for the others: their file, steps, evaluation
  and extra bits as above; sweep2 and sweep3 give extra_bits per line):
  ```
  PULL=sweep5-rerun tools/remote.sh '. ./config.local.sh && tools/locked.sh finetune.py --model "$MODEL_TINYLLAMA" \
    --data data/capital_edit.json --out results/sweep5-rerun --sweep sweeps/capital_fp5.txt --arm fp --gemm int8 \
    --extra-bits 0 --lr-codes 1 --steps 64 --eval-every 4'
  python3 tools/pick_recipe.py results/sweep5-rerun/results.json --facts --json results/sweep5-rerun/pick.json
  ```
- **Differs:** sweeps 2 to 4b trained with an eight-prompt preserve set (a batch of 14 rows in their results.json)
  that is not in the repo; data/capital_edit.json has 24 preserve prompts (30 rows, as in sweep5). finetune.py had no
  --betas, --tau-edit, --tau-keep or --fp-dtype then; today's defaults (Lion betas 58982,64881, no edit gate without
  --tau-edit, float32) are what a rerun gets, and whether they compute what that day's float arm computed is not
  recorded. Only sweep5 can be repeated on its own data.
