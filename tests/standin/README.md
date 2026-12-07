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
| `check_units.py` | Unit checks of the core's primitives against exact arithmetic. |
| `check_ideal.py` | Compares the backward pass with the same formulas computed in unbounded integers. |
| `check_same.py` | Compares the default path with the core committed at a git revision. |
| `check_gate.py` | The gated loss: which tokens the gate keeps, against the committed core and against the exact rule. |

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
   `check_units.py` covers that.

The two forward passes must give identical logits, and no run may raise. A raised run means a value left
int64, a refusal, or any other error. For each trained matrix the tool prints

    bits = -log2(largest gradient difference / largest ideal entry)

These figures describe precision; they do not decide whether the check passes.

The tool also counts which forms of `mm_shift` the core used:

- one product;
- one operand cut at or above the shift;
- one operand cut below the shift;
- both cut;
- refused.

It also counts how many pieces the norm backward's row sums took. These counts show which code paths the
run exercised. They are a description, not a requirement.

**check_same.py** runs 216 cases with both the working tree's core and the core at `REV` (default
`33eecbc`). The cases cover:

- 2 seeds;
- 4 layouts, including QK-norm with biases;
- 3 weight magnitudes;
- 9 options: five training-state widths, extra weight bits with a dead zone, extra bits without momentum,
  the int8 GEMM, and training every layer.

Each case takes one backward pass and three training steps. The two cores must agree on:

- the gradients (hashed);
- the losses;
- the SHA-256 of the trained weights;
- the logits at three positions.

Neither core may raise. The check only uses options that `REV` also has. So it proves that new code left the
default path unchanged, and nothing about the new options.

**check_gate.py** covers the gated loss (`tau`), which the other checks do not pass. Most labels are the tiny
model's own top choice, so the thresholds decide which tokens stay on; every fifth label is random, so the
"target is not the top choice" branch runs too.

1. Default options, wide and narrow state, 48 cases with thresholds up to 40 units of 2^-30 around each
   token's probability: the gate mask, the gated gradients, the losses and the trained weights after three
   steps must equal the core at `REV`. A case `REV` refuses and the working core runs (a cached activation
   beyond int32, now stored shifted) is counted and not compared.
2. `grad_bits` with a non-default forward, where the loss probabilities have extra bits and the threshold is
   shifted to match: 2,016 tokens with thresholds one and two units beyond the probability's own error
   margin, on either side of the exact probability (decimal arithmetic on the run's integer logits). The
   mask must be the exact rule's. The margin is exp's relative error in the target's exponential and in the
   rest of the sum, at most p (1 - p) * 1e-8: 2.7 units of 2^-30 at p = 1/2. Inside it the gate's answer
   rests on that error, as a float gate's rests on its own.

## Running

The checks need numpy, and `check_same.py` and `check_gate.py` also need git. Run them with any Python 3 that has numpy
installed (on a Mac the system `python3` may not have it). Run from the repo root or from anywhere: the
tools find the repo from their own location.

    python3 tests/standin/check_units.py                     # about 4 s
    python3 tests/standin/check_ideal.py                     # quick ladder, 12 runs, about 1 s
    python3 tests/standin/check_ideal.py --sweep --stride 5  # 756 runs, about 1.5 min
    python3 tests/standin/check_ideal.py --sweep             # 3780 runs, about 10 min
    python3 tests/standin/check_same.py [REV]                # 216 cases, about 1 min
    python3 tests/standin/check_gate.py [REV]                # gated loss, about 20 s
    python3 tests/review/check5.py                           # no numpy, about 3 s

Times were measured on a recent Apple-silicon laptop, on one core.

Options:

- Every tool takes `--core PATH`, to check a core.py other than the working tree's `intft/core.py`.
- `--help` prints the usage.
- `check_units.py` and `check5.py` take `--seed`. Seeds are fixed by default, so repeated runs print the same
  numbers.

Each tool exits 0 only when every check passed. Otherwise it prints `FAILED` and exits 1, or raises an
`AssertionError` that names the failing case.
