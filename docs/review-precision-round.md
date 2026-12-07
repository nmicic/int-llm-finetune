# Blind review of core revision 7 and of the precision round's tools

Three reviewers read the uncommitted work of the precision round without being told what to
expect: revision 7 of `intft/core.py` with the float references, the ladder and model tools, and
the determinism, second-machine, memory and probe tools. None had PyTorch or a GPU; they ran the
core on the stand-in of `tests/standin`, the shell scripts in sandboxes with stand-ins for ssh,
rsync and flock, and recomputed recorded tables from the result files. Each reviewer's findings
then went to a skeptic whose task was to refute them.

**Verdict.** 34 findings, all confirmed (23 real, 11 real but harmless in every use the repo makes
of the code). **None makes a recorded number wrong.** The reviewers also reproduced evidence on
their own: every hash of the tiny model's determinism runs on the stand-in, 7,800 cells of the
float64 reference summary, every row of six ladders that does not need the deleted tensors, and
the first-step loss of 11 float64 runs against the step-0 check's reference, bit for bit.

The fixes were made by three agents and replayed by a fourth against each finding's scenario; that
check found one bug a fix had introduced (below) and it was repaired. The fixed tools were then run
once on the real hosts (`results/precision-ladder/first-check`, `results/tools-check`,
`results/determinism`).

That run reproduced every recorded number. It also found four small points in the tools, now fixed:
the remote runner returned a failed pull's status in place of the remote command's; the check
comparison counted timing fields as differences; two documented commands quoted a whole
`NAME=value` word, which the host's shell then runs as a command; and summaries written again on
the workstation were still the old ones on the GPU host, so the next pull would have undone them
(the host's copies are updated, and `tools/sync.sh` says how a pull behaves).

`intft/core.py` was deliberately not changed after the review: its SHA-256 (`e388f1f9...7805e4`)
is the one every result of the round records. The points about it are listed as open.

## The core and the float references

| what | status |
|---|---|
| **The new unit check of the loss softmax had the wrong bound.** It allowed a flat 0.51 units per entry, which is not a property of a function that rounds twice; it failed at 24 of 30 seeds while the function was within its real bound, and was 4,000 times too loose for large entries. | Fixed: the bound is derived (`tests/standin/check_units.py`) and nearly attained, it holds at every seed tried (the default and 1 to 30), and rows of 2^18 and 2^18 + 1 entries are added. |
| **The target's entry of the loss gradient does not gain the 12 bits.** The divisor of the wide softmax is rounded to 30 bits, so p - 1 of a confident target keeps 2^-31 resolution and a row of the gradient sums to within 2^11 units of 2^-42 instead of 0. Never worse than revision 6; it matters only on rows with 1 - p below about 1e-7, whose gradient is that much smaller, and gated runs drop such rows. | Open. Setting the target's entry to minus the sum of the others would close it and would change every result at the new settings. |
| The gate of the gated loss had no check without a GPU. | Added: `tests/standin/check_gate.py` (default path against the committed core; wide path against the exact rule beyond the probability's own error margin, p (1 - p) 1e-8 at most). |
| With a narrow `delta` state the loss gradient is rounded to that many bits before the head's product, so the 12 extra bits are not used there. | By design of the narrow state; said in the README. The docstring sentence in the core holds for the wide state. |
| `describe()` reports 30 probability bits and nothing about the wider loss probabilities; check files of revisions 6 and 7 differ only by folder name. | Half done: `tools/check_core.py` now records the core's SHA-256 and the library versions. `describe()` is open. |
| `--text` ignored `--fp-dtype` and trained in float32 without a word. | Fixed: refused. No recorded run used the combination. |
| The exact float64 arm did not check the attention path: transformers' eager attention computes its softmax in float32. Every recorded run loads with sdpa. | Fixed: refused, and the implementation is recorded with the patch. |
| The ideal run of `check_ideal.py` put its 300 extra bits one product too late when the run has the wide loss probabilities. No printed figure changed beyond 0.1 bit. | Fixed. |
| The summary of the float64 references did not say when a reference was skipped; its table headers contained raw pipes and did not render. | Fixed, summary re-rendered (values unchanged). |

## The ladder and model tools

| what | status |
|---|---|
| **A ladder's tensors were looked up by run name in a work folder shared by all ladders.** Two ladders overlapping there could compare with each other's tensors; in a sandbox a ladder reported 700 differing codes where the truth was 0. Every recorded ladder was cross-checked and is unaffected. | Fixed: a work folder per ladder, and every tensor file is hashed again and must match the hash its training process recorded. |
| **The compare phase rewrote a finished ladder.** Run again after the tensors were deleted, it replaced every comparison by "no code comparison". | Fixed: it stops; a render mode re-writes the summary and carries the comparisons over. |
| The clean-up deleted every tensor file in the work folder, not only the ladder's. | Fixed. |
| A training process that exits non-zero after saving its results looked like a normal row, and the script returned 0. | Fixed: named in the summary, non-zero exit. |
| The summary did not show `--state`; a `tau_keep` appeared in recipes without a gate; one hash column mixed two hash functions, so runs with identical codes showed different hashes. | Fixed. New ladders show one hash of the codes for every arm; the recorded summaries are re-rendered with the column labelled. |
| Run names were matched as regular expressions and inputs were validated after files had been created and tensors deleted. | Fixed: exact match, validation first. |
| `tools/run_models.sh FROM=` carried eight recorded settings and silently dropped the data file, betas, gate thresholds and state: a gated record would have been rerun ungated. The runs of this round used ungated records. | Fixed: carried, or printed as not recorded. |
| The model runner's core check ran without the core options. | Fixed: `CORE=`, as in `run.sh`. |
| `FROM` with the default `OUT` would overwrite the recorded folder. | Fixed: refused. |
| **The comparison rows of `results/models-f24-g32/summary.md` come from older code.** Their step times and peaks made f24-g32 look faster than the default core on 7 of 8 models; with one revision it costs 35% to 52% more. One row (smol360) also differs in its count between two old folders. | Rows labelled as not comparable; the README gives the like-for-like cost from the ladders. |
| The integer peak in a both-arm or ladder process includes the float model; a split process releases it. | Said in both legends; split rows marked. |

## Determinism, second machine, memory, probe

| what | status |
|---|---|
| **The second-machine script could leave host details in a results log after a failed run**: the local ssh client's messages went into the log, and the path patterns were narrow. No recorded file is affected (no recorded run failed). | Fixed: only the remote job's output is stored; host, lock and environment paths are replaced. The GPU host's pull got the same hardening. |
| **It could pull back the previous run's result as if it were new** when the remote run did not write. | Fixed: the old result is removed on both sides first; a missing result is an error; a busy lock has its own exit code. |
| Empty config values and odd arguments went into remote command lines unchecked; copy and hashing ran outside the shared locks. | Fixed: checked first; hashing and the checkpoint stream run under the locks. The repo copy itself stays outside the lock (documented). |
| *Introduced by the fix above and found by the check:* with the GPU host's lock busy during the checkpoint stream, the failure was lost in the pipe and an empty folder blocked every rerun. | Fixed: both sides' statuses are read, the copy is verified before it is moved into place, and an interrupted copy is written over. |
| The second machine's connection details were in the config file that is copied to the GPU host. | Moved to `config.cpu.local.sh`, which is not copied. |
| **The determinism runs with the int32 activation cache added no evidence**: no cached value needed more than 31 bits, so they repeated the base computation, and the tool did not record whether a value was rounded. | Fixed: the counters are recorded, a second built-in model (`tiny-wide`) and a checkpoint layer where the cache does round are run on both machines, and the README says what each setting covers. |
| `--expect` passed when a setting was missing or had failed on one side, and did not compare the per-step hashes. | Fixed: a failed setting is a difference, per-step and initial hashes and the core's hash are compared; settings only one side ran are listed. |
| The "integer weights are half of float32" figure is stored weights of one untied checkpoint, without momentum, caches or activations. | Scope stated in the tool, the cost summary and the README. |
| The backward probe crashed instead of recording a failed integer pass, compared the wrong tensors for a non-default split, and recorded no core hash. | Fixed. |

## Open after the review

- The loss gradient's target entry (first table).
- `describe()` does not report the loss probabilities' width.
- Both result files of the determinism check come from x86-64 machines with the same PyTorch
  release; the stand-in's reproduction on another architecture is not PyTorch.
- Summaries of ladders trained before the fix cannot show the single codes hash: their tensors are
  deleted.
- A setting that only one of two determinism files ran is listed, not failed.
