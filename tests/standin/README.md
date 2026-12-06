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
   fitting, and products formed whole. The first gradient also gets 300 extra bits, and the norm backward
   uses the forward's mantissa.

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

## Running

The checks need numpy, and `check_same.py` also needs git. Run them with any Python 3 that has numpy
installed (on a Mac the system `python3` may not have it). Run from the repo root or from anywhere: the
tools find the repo from their own location.

    python3 tests/standin/check_units.py                     # about 2 s
    python3 tests/standin/check_ideal.py                     # quick ladder, 12 runs, about 1 s
    python3 tests/standin/check_ideal.py --sweep --stride 5  # 756 runs, about 1.5 min
    python3 tests/standin/check_ideal.py --sweep             # 3780 runs, about 10 min
    python3 tests/standin/check_same.py [REV]                # 216 cases, about 1 min
    python3 tests/review/check5.py                           # no numpy, about 3 s

Times were measured on a recent Apple-silicon laptop, on one core.

Options:

- Every tool takes `--core PATH`, to check a core.py other than the working tree's `intft/core.py`.
- `--help` prints the usage.
- `check_units.py` and `check5.py` take `--seed`. Seeds are fixed by default, so repeated runs print the same
  numbers.

Each tool exits 0 only when every check passed. Otherwise it prints `FAILED` and exits 1, or raises an
`AssertionError` that names the failing case.
