# Reviews of core revision 8 and of the tools around it

Revision 8 of `intft/core.py` (commit c0554eb) makes f24-g32 the default, forms the target entry of
the loss gradient as minus the sum of the row's other entries, records the core revision and the
width of the loss probabilities in `describe()`, and refuses a batch without a label. It closes the
first two items left open by `docs/review-precision-round.md`. An outside reviewer read the tools
of revision 7 without running them. Three replays, each by an agent that had written none of the
fixes, replayed the fixes and looked behind them, and an audit checked what the new defaults
changed. After commit 9488024, three reviewers (shell scripts, the GPU checks' verifier, records
and texts) sent each finding to a skeptic whose task was to refute it, and an independent checker
replayed that review against e8827ce, the commit that fixed it. None had PyTorch or a GPU: they
ran the core on the numpy stand-in of `tests/standin` and the tools in sandboxes with stand-ins for
ssh, rsync, flock, python and torch. The counts below that no other file of the repo holds (how
many findings each replay and each reviewer made, how many a skeptic refuted) are from the
reviewers' reports, which are not in the repo.

**Verdict.** The outside review found 5 faults, all reproduced. The three replays found 9, 10 and
10 more behind the fixes. The review of 9488024 confirmed 15 of 21 findings and refuted 6; its
replay found 15 of its 18 items closed and 3 partly closed, and 7 new faults (N1 to N7). **None
makes a recorded number wrong.** Two put a wrong number in a text: the ending of a hash in
`tests/tools/flags/README.md`, and the mutation harness's count and time. The round on the hosts
found two faults no review had: a manifest reference that made a correct step fail, and the GPU
host's model paths in two of the round driver's own step logs, found before anything was committed.

## The outside review's five findings

Each was first reproduced as a sandbox check that fails on the tools of the tag `core-revision-7`,
as every check under `tests/tools` does, then fixed. The rules the fixes share are in
`docs/conventions.md`; `tools/lib.sh` implements them. `tests/tools/run_all.sh` runs 52 checks.

| finding | fix and check |
|---|---|
| **A failed experiment could report success**: `run.sh` returned the status of `tee`, and a ladder could catch an out-of-memory error, list it and exit 0. | A tool's exit status is its own (`run_logged`); every runner's header gives 0, 1, 2 (refused, nothing written), 3 (partial) and 75 (lock busy, nothing ran). `tests/tools/runners/check_runners.sh` (`run_train_fails` and the other failing-step cases); `tests/tools/ladder/check_ladder.sh` scenarios 2 and 3 (exit 3). |
| **Two runs of a model with one arm per process shared a work folder**, and the clean-up deleted the tensors even when the comparison had failed. | One work folder per output (`work_dir`, `claim_work`); tensors are compared only after they match their recorded hashes and removed only after the comparison succeeded. `tests/tools/models/test_run_models.sh`, cases 1, 2 and 2b. |
| **A re-rendered ladder summary joined stored comparisons to current results by run name alone.** | `--render` carries a comparison over only when the hashes match. `tests/tools/ladder/check_render.py`, which also re-renders copies of all 17 committed ladders and must keep every stored number. |
| **The ladder and the exporter rounded halfway values differently with extra bits.** | One release rule for both arms, the exporter's. `tests/tools/ladder/check_release_rule.py`; `check_ladder.sh` scenario 12 (`--extra-bits 1`, no row off the grid). |
| **Two diagnostic tools held their float64 reference to weaker checks than the trainer**: `tools/check_core.py` made `fp64xn` under eager attention, and `tools/probe_backward.py` labelled a source exact after the exact rotary tables had failed. | The float64 reference is built only by `intft/floatref.py`; one that cannot be built is recorded as skipped and the tool exits 3. `tests/tools/diagnostics/check_float_refs.py`. |

## What the three replays found beyond them

Grouped by kind, with the check that now fails if each comes back:

| kind | found | check |
|---|---|---|
| exit statuses and pipes | `core_options_check.sh` reported a crash of its own input check as a refusal (2) | `check_runners.sh`, `core_input_crash` (exit 1) |
| | `state_ladder.sh` ended "finished, but" with an empty reason | `check_runners.sh`, `ladder_below_bar` |
| | `precision_ladder.sh` with `PHASES=compare` on an OUT that holds no ladder wrote files before it failed | `check_ladder.sh` scenario 17 (exit 2, nothing written) |
| | bash 3.2, `sh` on macOS, exits 0 when `set -u` stops a script that has an EXIT trap | `tests/tools/lib/check_lib.sh`, `shell_rerun` (every such script reruns itself under dash) |
| shared or deleted work folders | `run.sh` and `release_check.sh` shared one trained folder; the release check read another run's tensors, deleted them and exited 0 | `check_runners.sh`, `rc_hash`, `rc_work`, `run_work` |
| | `OUT=results/x.y` and `OUT=results/x_y` got one ladder work folder, and two ladders of one OUT raced | `check_ladder.sh` scenarios 10, 14 and 15 |
| | `second_machine.sh` deleted the committed result and emptied its log when the lock was busy | `tests/tools/hosts/check_hosts.py`, `sm_locks` |
| | `remote.sh` pushed with `--delete` while another invocation's job ran, and pulled after the host's 75 | `check_hosts.py`, `remote_one_at_a_time`, `remote_host_busy` |
| | job chains that were never in the repo wrote committed results, and two committed folders were named nowhere | `docs/as-run/2026-12-06`; `tests/tools/runners/check_results_named.py` |
| the lock | six tools took the lock per step: a busy lock after the first step left half-written output and the rerun was refused | one lock per run (`hold_lock`); `check_runners.sh`, the `*_busy` cases (75, nothing written, then the same command runs); `check_ladder.sh` scenario 9 |
| | `INTFT_LOCK_HELD` in the environment, then any ancestor's process ID in it, skipped the lock | `check_lib.sh`, `hold_stray`, `hold_not_ancestor`, `hold_ancestor_no_lock` |
| | `second_machine.sh` ran its second step outside the lock; `release_check.sh` read its record before taking it | `check_hosts.py`, `sm_one_at_a_time`; `check_runners.sh`, `rc_reread` |
| stale comparisons | the README's tables were out of date, and their check compared the tag's README | `tests/tools/docs/check_readme_tables.py` |
| | `release_check.sh` did not take the extra bits from the run's record | `check_runners.sh`, `rc_record` |
| | that the processes of one model started from the same weights was checked by sizes only | each process records a digest of its start weights: `test_run_models.sh` case sw; `tests/tools/diagnostics/check_run_record.py` |
| | `compare_trained.py` hashed a tensor file, then read it again to compare it | `test_run_models.sh` case 2 (the codes compared are of the bytes hashed) |
| rounding rules | `tools/state_ladder.py` read codes with a fixed 12 fractional bits, rounded half to even and checked no hash | `check_runners.sh`, `ladder_py` |
| float64 references | `probe_backward.py` dropped requested eager sources without a word and exited 0 | `check_float_refs.py` (recorded as skipped, exit 3) |
| | `tools/loss_precision.py` built its reference with a bare `model.double()` | `tests/tools/diagnostics/check_loss_precision.py` |
| | the lean form converted a frozen weight to the input's dtype, so a float32 activation would have run that projection in float32 without an error | `tests/tools/flags/check_floatref.py` (an input that is not float64 is refused, naming the module) |
| | only `torch.cuda.OutOfMemoryError` counted as "did not fit"; cuBLAS failing to allocate counted as a failure | `check_run_record.py` |
| defaults | the audit: `tools/loss_precision.py` built `IntLM` without options and so moved to the new defaults without a word; README commands, sweep lines and the "legacy" setting of `tools/determinism.py` relied on defaults; `--res-frac` below `--frac` was accepted | `check_loss_precision.py`; `tests/tools/ladder/check_sweeps.py` (every sweep line against the records of its name); `tests/tools/diagnostics/check_determinism_settings.py`; `tests/tools/flags/check_flags.py` |
| the core's checks | a softmax divisor rounded down instead of to nearest, in the loss softmax or in the attention softmax, passed every check | `tests/standin/check_units.py` compares both with their rules integer for integer (mutants `wide_divisor_floor`, `softmax_divisor_floor`) |
| | a gradient product over its 60-bit budget passed every check (mutants `gprod_cut`, `gprod_budget` survived) | `tests/standin/check_budget.py` |
| | a batch without a label failed in an empty reduction | refused before the forward pass; `tests/standin/check_rows_edge.py` (mutant `no_label_refusal`) |

The mutation harness, `tests/standin/check_mutants.py` (`SLOW=1`), applies 15 single changes of the
core, each of which its named check must catch; its last run, on 2026-12-07, caught all 15 in
519 s. Revision 8's loss gradient is checked by `tests/standin/check_loss.py` on 1,344 rows against
exact decimal probabilities, and its target entry by `check_same.py` (mutant `target_entry`).

## The review of 9488024

Commit 9488024 added the largest checkpoint (`results/large-model`), the five GPU checks of
revision 8 (`results/rev8-checks`) and three tool fixes. Of the 21 findings of its three reviewers,
the skeptics confirmed 15 and refuted 6; the six reproduce, but each lies in the verifier's scope
as its header states it. Commit e8827ce fixed the fifteen; none changes a recorded number.

| # | what | where | fix | check |
|---|---|---|---|---|
| 1 | `pull` said "nothing to pull" (status 0) for a host folder it could not look at | `tools/sync.sh` | says so only when the nearest existing part of the path is a folder that can be listed and lacks the next part | `check_hosts.py`, `sync_pull_look` |
| 2 | a script fed on standard input, the form `tools/setup_cpu_env.sh` documents, failed with status 2 where `sh` is bash and dash exists | its dash line | such a script is left to the shell that reads it | `check_lib.sh`, `shell_rerun` |
| 3 | `shell_rerun` did not check every script that sets `set -eu` | `tests/tools/lib/check_lib.sh` | the scripts are found by content (29) | `shell_rerun` |
| 4 | the dash line looped forever with `BASH_VERSION` exported | `tools/sync.sh` and the other scripts with the line | the variable is unset before the rerun | `shell_rerun` |
| 5 | a pull that failed partway left the host's paths in copied files, and empty folders (older than 9488024) | `tools/sync.sh` | paths replaced and the folders it made removed | `check_hosts.py`, `sync_pull_partial` |
| 6 | (e)'s "equal to (c) at all 12 steps" passed with 0 or 11 steps | `tests/tools/flags/check_gpu_checks.py` | (c)'s steps are compared with the committed record | `test_check_gpu_checks.py` |
| 7 | a hash's ending for (c) and (e) did not match the record | `tests/tools/flags/README.md` | corrected | `tests/tools/docs/check_hash_abbrev.py` |
| 8 | (c) never checked that it ran the full float64 form | `check_gpu_checks.py` | (c) must be the full form | `test_check_gpu_checks.py` |
| 9 | `results/rev8-checks` records no commands, exit statuses or source hashes, so "from c0554eb, documented statuses" rested on no file | `tests/tools/flags/README.md` | `gpu_checks.sh` writes the three records; `docs/as-run/2026-12-07` says what no file recorded | `test_gpu_checks.sh` |
| 10 | typed-in sweep lines or core messages survived every case of the verifier's test | `tests/tools/flags/test_check_gpu_checks.py` | 70 cases; each of 50 expectations is broken once | the test itself |
| 11 | the process-peak check passed a counter that overwrites instead of keeping the maximum | `tests/tools/diagnostics/check_run_record.py` | a third arm | `check_run_record.py` |
| 12 | "twelve mutations (7 min)" beside "fifteen (519 s)" | `tests/standin/README.md` and two other texts | corrected | `tests/tools/docs/check_mutant_docs.py` |
| 13 | a "did not fit" record kept an older top-level peak | `finetune.py` | the top-level peak is the process peak at the stop | `check_run_record.py` |
| 14 | three `set -eu` scripts lacked the dash line that `docs/conventions.md` said every one had | `tests/tools/run_all.sh`, `tests/tools/models/sandbox.sh`, `tests/tools/round/standin.sh` | added | `shell_rerun` |
| 15 | as 9, for the folder itself ("from commit c0554eb", "exits 3") | `results/rev8-checks` | as 9 | as 9 |

**Its replay.** An independent checker replayed the fifteen, and three further items of e8827ce
(push messages with the host's details replaced; the core revision required in (b) and in the
sweep's trained run; recorded exit statuses checked), in copies of the committed tree: 15 closed,
two of them (9 and 15) as wording, since only a rerun supplies the files; 3 partly closed (3, 12
and the push messages). It found seven more:

- **N1** (important): `check_mutant_docs.py` fails on the committed tree, reading its own self-test
  text as statements about the harness; "all 51 passed" held for the tree before the commit.
- **N2** (important; terminal output, not a file): the message filter of `tools/sync.sh` and
  `tools/host_status.sh` replaces only "port N"; ssh's `[host]:PORT` keeps the port, and an IPv4
  address is not replaced when the host is configured by name.
- **N3, N4** (minor; older): `fetch` lets rsync's standard output through unfiltered; a pull
  interrupted after rsync copied files leaves the host's paths in them.
- **N5** (minor): `shell_rerun` recognises only `set -[a-z]*e` at the start of a line and, for a
  script not named `*.sh`, only a first line `#!/bin/sh`; no script of the tree uses another form.
- **N6** (important): `check_hash_abbrev.py` passes typos such as a letter O or l in a tail or a
  three-digit tail, and only counts a head that begins no recorded hash.
- **N7** (minor): `check_mutant_docs.py` misses other phrasings and never checks the seconds.

Commit 2957f87 fixed N1 to N7 and the step-log fault of the next section, each after a check that
failed on the tree as it was. New files are now staged before the suite runs, because several
checks read tracked files only.

**The last replay.** An independent checker replayed 2957f87 and three small later changes: 8 of
the 11 items closed, 3 partly. A round step that was interrupted skipped the scrub of its log. An
address printed by ssh, and a host name in another letter case, passed both the scrub and
`tools/privacy_check.py`, and a configured path inside another was replaced only in part. The check
of statements about the mutation harness still reads only some phrasings. Commit 419c64c fixed all
but the last, each after a failing check: an interrupt scrubs the running step's log
(`tests/tools/round/check_round.sh`), and one definition in `tools/host_text.sh` of an address and
of a message line of ssh or rsync serves the scrub and the privacy check, which one list of lines
holds to the same verdict (`tests/tools/hosts/check_hosts.py`, `sync_scrub_addresses`). The
committed results hold none of these forms. Commit 419c64c has not been replayed.

## What the runs on the hosts found, and what the reruns confirmed

**The precision round at revision 8 ended with status 3.** `tools/precision_round.sh` ran the 26
pieces and 85 steps of `tools/rounds/precision.txt` from commit 9488024. 25 pieces completed; the
piece `core` stopped at step 9, the narrow-state ladder. The manifest compared that ladder with
`results/state-ladder`, the first day's ladder, recorded before the review fixes of commit 33eecbc
(`round_to` clamped to n bits; a momentum under 24 bits refused). No core since then reproduces its
rows S3 to S5, and S6 is refused; all seven states equalled revision 7's. Commit 30dd480 corrected
the manifest; `tests/tools/round/check_manifest.py` now checks that a state-ladder reference holds
the recorded folder's own outcomes, and fails on the old manifest (S3 to S6). The piece ran again
whole from 30dd480 into `results/rev8-rerun/core`: 15 steps, all with status 0.

**The GPU host's model paths in the driver's own step logs.** Before the round's results were
committed, `tools/privacy_check.py` found them in two step logs (`OUT/logs/PIECE.STEP.log`), which
the driver writes on the workstation from the terminal output of remote commands. The files pulled
from the host had the paths replaced, and nothing had been committed. Commit 2957f87 added
`tools/sync.sh scrub`, which replaces the hosts' details in local files as pull does for what it
copies, and the driver scrubs each step log after the step (`tests/tools/hosts/check_hosts.py`,
`sync_scrub`; `tests/tools/round/check_round.sh`). The two logs were scrubbed with it before the
round's results were committed (`docs/as-run/2026-12-07`).

**What the reruns confirmed.** `tools/round_compare.py` (commit 8a997cb; checked by
`tests/tools/round/check_round_compare.py`, 18 cases and 10 altered copies of the tool) paired 178
JSON files of the round with the recorded ones. Of the 136 trained arms it counts (the runs that
record `runs[].arms`), 135 end on the recorded SHA-256. The one that differs is the f24-g32 state
with 8-bit weight gradients: 29,570 codes from the float64 arm instead of 29,571, and it misses the
ladder's bar either way (one held-out control answer differs). The integer arms of the two
whole-model text runs, which the tool counts apart, both moved; those runs have no float64 arm.
The five GPU
checks ran again with `tests/tools/flags/gpu_checks.sh` from commit e8827ce into
`results/rev8-gpu-checks`: all five hold, and the folder records the commands, their exit statuses
and the hashes of the sources, which `results/rev8-checks` lacks (findings 9 and 15).

## A second outside review, of the finished revision

An outside reviewer read commit 4969e3c (source and committed results; no suite run, no host). It
confirmed the largest-checkpoint result from the records and found four things, each fixed after a
check that failed first:

| finding | fix and check |
|---|---|
| **The host clean-up could delete results produced after its check** (high): it compared the GPU host's results with HEAD, then took the lock for the removal in a later connection, so a job that finished in between lost its results; and its folder pass walked again without the device check. | `tools/clean_hosts.sh` takes a digest of the host's results under the lock before the comparison and takes it again under the exclusive lock of the removal: a difference is refused. Folders are removed only where the device-checked file pass went. `tests/tools/hosts/check_hosts.py`, `clean_refuses_results_changed`, `clean_other_file_system`. |
| **A resumed round could skip a failed log scrub** (medium): a step that succeeded with a failed scrub was recorded as done. | A marker `logs/PIECE.STEP.log.unscrubbed` exists from before the step until a scrub of its log succeeded; every run scrubs marked logs first, without rerunning their steps, and a step with a marked log is not done. `tests/tools/round/check_round.sh` (48 cases). |
| **Two labels of the TinyLlama ladder table** (reporting): "loss after 12 steps" is the loss computed before update 12, and the step-0 gradient error is measured on layers 11 and 20 while the codes are those of `mlp@17`. | Both labels say so, from the records (`tools/readme_tables.py`). |
| **The two Phi-3 tables were written by hand** (reporting). | They are generated tables now (`large`, `large-pairs`), checked with the other nine against the README (`tests/tools/docs/check_readme_tables.py`). |

Fixing these turned up one more: under dash, a log that could not be written although its folder
existed ended the whole script with dash's own status instead of `run_logged`'s message and status
1 (`tests/tools/lib/check_lib.sh`, `rl_log_is_folder`).

## Open after the review

- Ten pieces of the manifest state what their records do not hold (`not-recorded:` lines): among
  them the invocations of the core regressions and of the cost runs, `--release-float` of the two
  text runs, the release check's question and decoding, and the determinism runs' thread counts.
- The whole-model text run has no float64 arm, so neither revision's count of differing codes says
  which is closer to exact arithmetic.
- On macOS an ancestor's process ID exported by hand in `INTFT_LOCK_HELD` still counts as holding
  the lock; Linux checks the descriptor (`tools/lib.sh`; `check_lib.sh`, `hold_ancestor_no_lock`).
- `tools/remote.sh` (its header) does not cover another checkout with the same work folder on the
  host, a job started on the host by hand, or a remote command still running after it was stopped.
- No reviewer contacted a host: whether real ssh prints N2's lines was not checked.
- `tests/tools/hosts/check_hosts.py`, case `remote_one_at_a_time`, waits for a second `remote.sh`
  with a bound of 60 s. It failed once in a full run while other builds loaded the workstation and
  passed alone, twice more, and in the full rerun: a check that depends on the machine's load.
- `tests/tools/docs/check_mutant_docs.py` reads only the phrasings its header lists: a count before
  the tool's name, "applies 14 single changes" and the last run's caught count pass unread.
- The scrub leaves a bare number equal to a port, and a configured value broken across two lines;
  the privacy check flags the first and not the second.
- `perl -pi` exits 0 when it cannot rewrite a file, so a replacement of the hosts' paths that fails
  inside `tools/sync.sh` pull or fetch, or in `tools/second_machine.sh`, can still report success
  (commit 2957f87's message). `tools/privacy_check.py` before a commit is the remaining guard.
- The 7.6-billion-parameter checkpoint on the GPU host was not run. That it fits neither arm on
  32 GB is arithmetic from its parameter count, not a recorded "did not fit" (README, "The largest
  checkpoint").
