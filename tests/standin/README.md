# Stand-in checks of the integer core

These tools check `intft/core.py` without PyTorch. `faketorch.py` stands in for `torch`. Its integer
tensors hold unbounded Python integers in numpy object arrays, and every result is checked against its dtype.
When torch would silently wrap around (a value outside int64, or a shift by a negative count or by 64 or
more), the stand-in raises instead. So when a check passes, two things hold for every input it tried:

- the core gave the integers the check expected;
- no value ever left the container the core put it in.

## What this is not

- **It is not PyTorch.** The stand-in assumes torch's semantics; it does not test them. It relies on:
  - arithmetic right shift of signed integers;
  - floor division and remainder (`torch.div(..., rounding_mode="floor")`, `//`, `%`) rounding toward minus
    infinity;
  - integer type promotion;
  - numpy-style broadcasting.

  If torch differs from the stand-in on any of these, the checks will not notice.
- **It covers only what the core calls.** That means one CPU "device", no autograd, and it is slow.
- **It says nothing about:**
  - the GPU kernels;
  - float64 rounding on real hardware;
  - speed;
  - real checkpoints.

  The models are tiny (D = 16 or 32, two layers) and built so that their weights lie exactly on their grids.
- **It only proves exactness for the inputs it tries.** Inputs are drawn from fixed seeds, so every run is
  repeatable, but no check is exhaustive.

## Files

| File | What it is |
| --- | --- |
| `faketorch.py` | The torch stand-in. `install()` registers it as `torch`, `torch.nn` and `torch.nn.functional`. |
| `harness.py` | Shared helpers: load a core from a path or a git revision, build an "ideal" copy of a core, build tiny models and batches. |

## The checks

One row per check. Each check's docstring states its pass rule, and where a bound is a measured value plus a
margin rather than the result of an error analysis, it says so. Times are those of `tests/tools/run_all.sh`
on a recent Apple-silicon laptop, one core, on 2026-12-07. "Default" is the form `run_all.sh` runs (with
`PYTHON_NUMPY` set); `check_mutants.py` runs only with `SLOW=1`.

| Check | What it checks | Time |
| --- | --- | --- |
| `check_units.py` | The rounded `exp`, `softmax` and `sigmoid`, the masked softmax, the loss softmax with extra bits (`softmax_wide`), `_dot_shift`, `mulsh` and the wide norm backward, against `decimal` / `fractions`; and the rounded softmax and the loss softmax against their rules restated in plain integers, integer for integer (their error bounds allow more than one unit of the divisor). | 4 s |
| `check_loss.py` | The loss gradient at the head: rows sum to zero, entries within `softmax_wide`'s bound of the exact probabilities; the first results' `p - 1`. | 12-20 s |
| `check_ideal.py` | Default: 12 settings, one backward pass against the same formulas in unbounded integers (identical forward, no raise). | 2 s |
| `check_ideal.py --vocab` | The same comparison at V 300, 5,000 and 40,000: forward identical, few sign flips, at most 2 bits below the V 40 baseline. | 1 min |
| `check_ideal.py --sweep` | 3,780 combinations of layouts, weight magnitudes (with a spike), widths, states and backends (`--stride 5`: 756). Not in `run_all`. | 10 min (1.5) |
| `check_same.py` | Against `core-revision-7`: the first results' arithmetic integer-identical (216 cases), every other setting identical where revision 8 left it alone, and the forward identical everywhere. `--full` runs every loss and state on every case. | 1.3 min (`--full` 4) |
| `check_gate.py` | The gated loss: the mask, gradients and trained weights against the committed core; the gate's decisions against the exact rule just outside exp's error margin. | about 23 s |
| `check_wide_range.py` | `softmax_wide` and the head's backward product at large vocabularies and extreme logits: the extra bits, the range, and the product equal to the exact one rounded once. `--large` adds V = 2^18 - 1 to 2^19. | 30 s (+2 min) |
| `check_tiny_hashes.py` | Rebuilds `tools/determinism.py`'s tiny models without torch and reproduces every recorded hash of the first results' settings. | 45 s |
| `check_rows_edge.py` | The loss at the edges of a batch: one loss row, every row gated off or on, no label at all (refused with a `ValueError`). | under 1 s |
| `check_invariants.py` | `rshift`'s tie rule and its exact bias; SiLU's slope within 31 bits (the statements taken from `IntLM.layer`'s source); a forward pass independent of the rest of the batch wherever the core claims it. | 10 s |
| `check_float_ref.py` | The forward and every gradient entry against a float64 reference of the same model (complex-step derivatives), and each stage of a layer (scores, softmax, `p v`, sigmoid, SiLU, product) against the exact value of its own integer inputs. | 10 s |
| `check_budget.py` | The LIMIT budget of every gradient product `IntLM.gprod` forms, over `check_ideal`'s sweep at stride 7, plus unit cases of each of its branches. `--full`: the whole sweep. | 1.2 min (`--full` 7) |
| `check_mutants.py` | Fifteen single textual changes to the core, each applied to a temporary copy; each must be caught by its named check. Not in the default run (`SLOW=1`). | 9 min (519 s) |

A related check, `tests/review/check5.py`, needs no numpy at all. It runs the source text of the cut products
(`mm_shift`, `mulsh`, `rotate`, `_combine`) and of the norm backward's row sum (`_dot_shift`) on a small
int64 stand-in, and compares every result with unbounded integers.

## What each check proves

**check_units.py** covers the rounded `exp`, `softmax` and `sigmoid`, plus the masked softmax when every
visible score is far below zero. Each is compared with `decimal` / `fractions` reference values under an
error limit.

- The `exp` limit is 5e-9 relative. The measured worst case is about 3.2e-9. The part above 2.5e-9 comes from
  the 30-bit constant for 1/ln 2, whose error grows with the argument and shows for arguments above about 20.
  This is expected.
- The loss softmax with its extra bits (`softmax_wide`) is held to its own bound, entry by entry: half a unit
  for the quotient's rounding, half a unit divided by the sum of exponentials for the exponential's, and a
  relative part for exp's error and the rounding of the sum. A row's sum has its bound as well, and the
  entries a 30-bit softmax stores as zero must hold their exact mass within 1e-3. Rows of 2^18 and 2^18 + 1
  equal entries cover the widest sum 12 extra bits allow and the first vocabulary that gets 11. The check
  passes at every seed tried (1 to 30); its first form allowed a flat 0.51 units and failed at most seeds
  although the function was within its bound.
- It also checks three more pieces against unbounded integers:
  - the row sum in pieces, `_dot_shift`;
  - the general cut product, `mulsh`;
  - the norm backward in its wide form, on rows that are hard for a norm (one huge first token, a single
    non-zero value, tiny rows).
- `mulsh` must form every product that one cut can hold. Refusals that would need both operands cut are
  counted and allowed, because `mulsh` does not take that form.

**check_ideal.py** runs each setting twice on the same tiny model and batch, through one backward pass:

1. with the core as it is, under the int64 range checks;
2. with `harness.make_ideal`'s copy of the core, which uses unbounded integers, no gradient rounding or
   fitting, and products formed whole. The gradient entering the first product (the head's) also gets 300
   extra bits, the norm backward uses the forward's mantissa and, where the run has `grad_bits` off the
   default forward, the loss probabilities have the run's extra bits. The ideal shares the loss softmax
   with the code under test, so this check says nothing about the loss gradient's own accuracy;
   `check_units.py` and `check_loss.py` cover that.

The two forward passes must give identical logits, and no run may raise. A raised run means a value left
int64, a refusal, or any other error. For each trained matrix the tool prints

    bits = -log2(largest gradient difference / largest ideal entry)

Without `--vocab` these figures describe precision; they do not decide whether the check passes. With
`--vocab` they do: at V 300, 5,000 and 40,000 (the head as made, and with codes over its full range) each
run's lowest precision may be at most 2 bits below that of the same setting at V 40, and at most one entry in
a thousand may change sign. The 2 bits are the measured value plus a margin (at most 1.2 bits below on
revision 8), not an error analysis.

The tool also counts which forms of `mm_shift` the core used (one product; one operand cut at or above the
shift; one cut below the shift; both cut; refused) and how many pieces the norm backward's row sums took.
These counts show which code paths the run exercised. They are a description, not a requirement.

**check_same.py** compares the working tree's core with the core at `REV` (default `core-revision-7`, the
reviewed baseline), on tiny models of four layouts (Llama, Phi-3, OLMo, Llama with QK norm and biases).

1. The first results' arithmetic (`core.LEGACY`): 216 cases (2 seeds, 4 layouts, 3 weight magnitudes, 9
   options: five training-state widths, extra weight bits with a dead zone, extra bits without momentum, the
   int8 GEMM, training every layer), each one backward pass and three training steps. The gradients
   (hashed), the losses, the SHA-256 of the trained weights and the logits of three positions must be
   identical.
2. Every other setting: 36 (frac, res_frac, norm_rows, grad_bits) settings on the four layouts, with the
   plain or the gated loss and the wide or a narrow training state. Where revision 8 left the arithmetic
   alone (read from the core's own `describe()`), everything must be identical: the logits of every
   position, the gradients, the gate mask, three training steps and the trained codes. Where revision 8's
   wide loss head applies, the backward may differ by design, and the forward must still be identical.

Neither core may raise. So the check proves that new code left the old paths unchanged; it says nothing
about the accuracy of the new loss head, which `check_loss.py` and `check_float_ref.py` test.

**check_gate.py** covers the gated loss (`tau`), which the other checks do not pass. Most labels are the tiny
model's own top choice, so the thresholds decide which tokens stay on; every fifth label is random, so the
"target is not the top choice" branch runs too.

1. The first results' arithmetic, wide and narrow state, 48 cases with thresholds up to 40 units of 2^-30
   around each token's probability: the gate mask, the gated gradients, the losses and the trained weights
   after three steps must equal the core at `REV` (default `core-revision-7~4`). A case `REV` refuses and the working
   core runs (a cached activation beyond int32, now stored shifted) is counted and not compared.
2. `grad_bits` with a non-default forward, where the loss probabilities have extra bits and the threshold is
   shifted to match: 2,016 tokens with thresholds one and two units beyond the probability's own error
   margin, on either side of the exact probability (decimal arithmetic on the run's integer logits). The
   mask must be the exact rule's. The margin is exp's relative error in the target's exponential and in the
   rest of the sum, at most p (1 - p) * 1e-8: 2.7 units of 2^-30 at p = 1/2. Inside it the gate's answer
   rests on that error, as a float gate's rests on its own.

**check_loss.py, check_wide_range.py, check_rows_edge.py and check_tiny_hashes.py** cover the loss head
and the recorded tiny runs: the gradient rows at V 40 and 600 against the exact probabilities; the range and
the head's product at real vocabularies and beyond; the edges of a batch; and the hashes `tools/determinism.py`
recorded on the GPU host, rebuilt here without torch.

**check_invariants.py** tests three statements of the core that no other check states, each from the core's
own docstrings or source: `rshift`'s "ties upward" (and its exact one-sided bias), the 31 bits the backward
pass declares for SiLU's slope (on a grid that includes both extremes of SiLU' and every width the
activations can have), and `rms_fwd`'s claim that with per-row shifts a row's result does not depend on the
other rows. The first results' forward keeps one shift per tensor, makes no such claim and is not tested.

**check_float_ref.py** is the only check against the real-valued model the integers stand for. Its float64
reference is written from the model's definition, not from the core, and has no backward pass of its own:
its gradients are complex-step derivatives. The forward bound (256 units of 2^-frac) and the gradient bound
(128 units of 2^-frac of the matrix's largest gradient) are measured values times about 4; a wrong exponent
anywhere in the backward pass is off by 2^(frac-1) units. Four of the six stage bounds come from an error
analysis (one rounding each); the softmax and sigmoid bounds are measured values plus a margin.

**check_budget.py** tests the budget the core's own docstrings state for the backward products: that every
exact product fits LIMIT = 60 bits. The stand-in traps only at int64, three bits higher, so a product one bit
over the budget passes every other check; this one wraps every `IntLM.gprod` call and every product it forms.

**check_mutants.py** applies each of fifteen single textual changes to a temporary copy of the core and runs
the check named for it: four from the lead's review, four from the review of revision 8 (int-3), four from
the stand-in owner and three from the third independent replay (a softmax divisor rounded down instead of to
nearest, in the loss softmax and in the attention softmax, which no check caught until `check_units.py`
compared both with their rules integer for integer; and the refusal of a batch without labels switched off). It fails when a mutation survives, when its old text no longer occurs exactly once in the
core (update the mutation with the core) or when a check fails on the unmutated core. Last run, 2026-12-07,
all fifteen: "check_mutants: 15 mutation(s), 15 caught; all caught, 519s".

## Running

The checks need numpy, and `check_same.py` and `check_gate.py` also need git. Run them with any Python 3 that
has numpy installed (on a Mac the system `python3` may not have it). Run from the repo root or from anywhere:
the tools find the repo from their own location. All of them, in their default forms, with the other tools'
checks:

    PYTHON_NUMPY=/opt/homebrew/bin/python3.14 sh tests/tools/run_all.sh standin   # about 6 minutes
    SLOW=1 PYTHON_NUMPY=/opt/homebrew/bin/python3.14 sh tests/tools/run_all.sh standin   # with check_mutants

One by one (`python3` here is one with numpy):

    python3 tests/standin/check_units.py                     # about 4 s
    python3 tests/standin/check_loss.py                      # about 20 s
    python3 tests/standin/check_ideal.py                     # quick ladder, 12 runs, about 2 s
    python3 tests/standin/check_ideal.py --vocab             # 24 runs at large vocabularies, about 1 min
    python3 tests/standin/check_ideal.py --sweep --stride 5  # 756 runs, about 1.5 min
    python3 tests/standin/check_ideal.py --sweep             # 3780 runs, about 10 min
    python3 tests/standin/check_same.py [REV] [--full]       # about 1.3 min (--full about 4)
    python3 tests/standin/check_gate.py [REV]                # gated loss, about 20 s
    python3 tests/standin/check_wide_range.py [--large]      # about 30 s (--large about 2 min more)
    python3 tests/standin/check_tiny_hashes.py               # about 45 s
    python3 tests/standin/check_rows_edge.py                 # under 1 s
    python3 tests/standin/check_invariants.py                # about 10 s
    python3 tests/standin/check_float_ref.py [--verbose]     # about 10 s
    python3 tests/standin/check_budget.py [--full]           # about 1.2 min (--full about 7)
    python3 tests/standin/check_mutants.py [--only NAME]     # about 9 min (519 s); --list shows the mutations
    python3 tests/review/check5.py                           # no numpy, about 3 s

Options:

- Every tool takes `--core PATH`, to check a core.py other than the working tree's `intft/core.py`.
- `--help` prints the usage.
- `check_units.py`, `check_wide_range.py`, `check_invariants.py`, `check_float_ref.py` and `check5.py` take
  `--seed`. Seeds are fixed by default, so repeated runs print the same numbers.

Each tool exits 0 only when every check passed. Otherwise it prints `FAILED` (or the failing case) and exits
1, or raises an `AssertionError` that names the failing case.

## Scratch scripts of the reviews, and where they are checked now

The reviews of revisions 5 to 8 checked the core with scratch scripts that are not in the repo. The review of
revision 8 (int-3) mapped each to a committed check; this is that table, brought up to date on 2026-12-07.
Every row names a committed check or says why none is needed.

| Scratch script or folder | Property it checked | Where it is checked now |
| --- | --- | --- |
| wide_bias.py | mean bias of `softmax_wide`'s entries | `check_units` (`softmax_wide`'s value bound and row sum); `check_invariants` part 1 (`rshift`'s tie rule and its exact bias). The script's mean bias was a measurement with no pass rule; the bounds it explained are checked |
| wide_big_acc.py | `softmax_wide` at 2^18 entries and above | `check_units` (equal rows of 2^18 and 2^18 + 1); `check_wide_range --large` |
| wide_bound.py | entry bound and row sums of `softmax_wide` | `check_units` (600 and 5,000 entries); `check_loss` (gradient rows at V 40 and 600) |
| wide_range.py, wide_range2.py; skeptic big_vocab.py, big_vocab2.py | int64 range of `softmax_wide` and of the head product at large V and extreme logits | `check_wide_range` (stricter: equal to the exact product rounded once) |
| wide_target.py, wide_target_grad.py; skeptic f2_target.py, f2_fix_effect.py | target entry = minus the sum of the others; gradient rows | `check_loss`; `check_mutants` target_entry (caught by `check_same`) |
| rows_edge.py | one loss row; no loss row; all rows gated off or on; gate against exact p | `check_rows_edge` (all four; the core now refuses a batch with no label with a `ValueError`); `check_gate` part 2 (decisions). The "first gradient against exact rational arithmetic" of its docstring, never in its code: `check_loss` (entries against the exact probabilities of the run's logits) |
| ideal_pre.py | the extra bits the ideal run gives the gradient entering its first product | `check_ideal` (PRE) |
| ideal_vocab.py | the ideal comparison at V 300, 5,000 and 40,000 | `check_ideal --vocab`, now with a pass rule |
| gate_case.py, gate_exact.py; skeptic gate_wide.py | gate decisions against the exact probability | `check_gate` part 2 |
| same_ext.py | settings other than the first results' integer-identical to the earlier revision | `check_same` part 2 (36 settings on 4 layouts, against `core-revision-7`) |
| bmm_check.py | backend agreement of the batched matmul | No unit check needed: `check_ideal --sweep`, `check_budget` and `check_float_ref` rotate the backends and compare every run with exact or real-valued results; `check_wide_range` requires ref and int8 to agree; core.selftest |
| over_emul.py | attention overflow (the earlier, inexact attention); batch independence | superseded by `check_units` (masked softmax) and `check_ideal`; batch independence: `check_invariants` part 3 |
| rms_emul.py, rms_lib.py, fix2_emul.py, selftest_emul.py | `rms_fwd`, `rms_bwd`, `round_to`, `fit`, `gadd` and `gcat` against exact arithmetic | `check5` part 2 (the norm's forward, re-implemented, against decimal) and part 3 (the core's own `_dot_shift`); `check_units` (the wide norm backward); `round_to`, `fit`, `gadd` and `gcat` through whole backward passes: `check_float_ref` (every gradient entry) and `check_same`. `tests/review/check3.py` copies the formulas by hand, has no pass rule and is not run (`tests/tools/run_all.sh` says why) |
| slope_check.py | SiLU slope within 31 bits | `check_invariants` part 2 |
| qk_guard.py | q·k score range and the `mm_shift` guard | `check5` part 1; `check_ideal --sweep` (weight magnitudes); `check_float_ref` part 4 (scores) |
| gtx_budget.py | gradient budget with a weight spike | `check_budget` (every product of the sweep, spike included); `check_ideal --sweep` |
| unbound_check.py | names read before they are bound (static scan) | `tests/review/check_unbound.py` |
| mmcheck/mm_budget.py | int8 GEMM budget on CUDA | None on the stand-in, and none can be: it is a property of a CUDA kernel, and the stand-in has no GPU. `tools/probe_ranges.py` measures ranges on the GPU |
| rev/ core_arith_check.py, emu.py, t_att, t_bwd, t_exp, t_rms, t_rms2, t_rms3, t_fmm, t_budget | primitives in plain integers | `check5`, `check_units`, `check_ideal`; t_budget also `check_budget` |
| rev/ t_fix.py | candidate fix of the inverse RMS | None needed: the fix is in the core, and `check5` part 2 checks the norm |
| rev/ t_fwd.py, t_fwd2.py, t_grad.py | plain-integer ports of the forward and backward | `check_float_ref` (every logit and every gradient entry against a float64 reference). t_fwd2's sweep of R needs none: R is a constant of the core (24), not a setting, and `check_float_ref` part 2 covers its effect at every frac |
| rev/ sim_tiny.py, tiny_common.py, sim_sensitivity.py, sim_sensitivity2.py, sim_wide_tiny.py | determinism's tiny-model hashes without torch | `check_tiny_hashes` |
| rev/ expect_cases.py | determinism's `--expect` comparisons | `tests/review/check_determinism_files.py --tool-compare` (60 cases) |
| rev/ leakscan.py | private values in files | `tools/privacy_check.py`; `tests/tools/docs/check_privacy.py` |
| rev/ memcheck.py | recomputes `results/cost-first/memory.*.json` | `tests/review/check_memory.py` |
| rev/ probe_scope.py | refusals of the probe tools | `tests/tools/diagnostics/check_tool_refusals.py` |
| rev/ e2e/, san/ | second_machine end to end; clean files | `tests/tools/hosts/check_hosts.py` (the sm_* cases, sm_clean_files) |
| rev5/ e1_identity, e1b-e1f, default_diff, e7_ladder | legacy path and narrow states identical to earlier revisions | `check_same` part 1; `check_gate` part 1 |
| rev5/ e2_sweep, e2b_sweep, e3_ideal, e4_probe, e6_diff, e9_rep, e11_shape, smoke | ideal against core across settings | `check_ideal` (default and `--sweep`) |
| rev5/ e10_gtx, e10b_gtx_rows | gradients with a spike | `check_ideal --sweep` (spike); `check_budget` (the same sweep) |
| rev5/ u1-u12, u3b, u3c, u9b, f4_softmax_mask, norm_bwd | primitives against exact arithmetic | `check5`, `check_units`; `rshift`: `check_invariants` |
| rev5/ layer_model, reflayer, refcheck, fwd_softmax, mlp_stage, stage_fwd | one layer against a real-valued reference | `check_float_ref` part 2 (the whole model) and part 4 (each stage of every layer) |
| rev5/ caps, roundmap, cover, e8_pm; core*.py, faketorch, ftorch, harness | diagnoses, a coverage tool, measurements of variants, copies | None needed: no property of today's core |
| rev6/ t_units, t_wide, t_ideal, e3_ideal, sweep6, sweep6b, e2b_sweep, e1_identity, e1_identity7 | units, ideal, sweep, identity | `check_units`, `check_ideal` (`--sweep`), `check_same` |
| skeptic/ f1_big, f1_bound, f1_fixcheck, f1_seeds, f1_time | `softmax_wide`'s criterion | `check_units` (the criterion that came out of them) |
| skeptic/ f5_ideal; narrow_head, same_r6 | ideal; identity | `check_ideal`; `check_same` |
| skeptic/ f3_ast; core_r6, core_fix2, finetune_r6, check_core_r6 | a code reading; copies | None needed: not properties of the core |
| mut/ (the lead's four mutations) and int-3's four | the checks catch these mutations | `check_mutants` (fifteen mutations; each must be caught by its named check) |
