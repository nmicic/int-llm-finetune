# Blind review of core revision 5, and what revisions 6 and 7 did about it

Two reviewers read revision 5 of `intft/core.py` (the precision options, the cut products and the
prefix cache) without being told what to expect. Neither had PyTorch or a GPU: both ran the real
source on a stand-in for torch built from unbounded Python integers that refuses any value outside
its dtype, any shift below 0 or above 63, and any inexact float64 product. The reference for
gradients was the same formulas in unbounded integers without rounding. That stand-in became
`tests/standin`.

**Verdict.** No wrong number and no new exception in the cut products, the norm forward, the
backward wiring or the default path. One finding could raise (or, on CUDA, silently divide by
zero) at the new settings; nine capped the accuracy the new options were meant to give; the rest
are small. All are closed in revision 6 except where noted.

## What held

- **Cut products.** About 37,000 `mm_shift` cases with every entry at an extreme and exactly 2^ld
  terms (ld up to 11), 13,000 more through `_bmm`, `_fmm` and the four product backends, 31,000
  `mulsh` and 27,000 `rotate` cases: all exact, nothing left int64.
- **Norm forward.** 1,500 tensors, widths 64 to 8192, up to 32 fractional bits in, including
  power-of-two tops, negative extremes, tiny and zero rows: at most 1.8 units of the output's last
  bit for outputs up to 24 fractional bits.
- **Backward wiring.** 756 forward and backward runs on toy decoders: the forward equalled the
  unbounded forward in every one; a hand-derived real-valued reference for one layer agreed with
  complex-step differentiation to 2e-13.
- **Default path.** Bit for bit the committed core's, wherever the committed core ran.

## Findings

| id | what | status |
|---|---|---|
| F4, R5-08 | **Masked softmax, fixed fill.** The causal mask filled with -2^40 counted in activation bits: -65,536.0 at 24 fractional bits. A row whose visible scores all lie below the fill takes its maximum from a masked entry, every visible exponential is 0, and the division is by zero. The CPU raises; CUDA integer division by zero does not. Reachable only above 20 fractional bits. | Fixed in 6: masked scores take the row minimum. Unit check `masked softmax, visible score ...`. |
| R5-01 | **The loss softmax rounds down twice.** Over a vocabulary the lost fractions add up: with 151,936 entries the largest probabilities were off by 3.5e-5 to 6.8e-5 relative. This was the accuracy ceiling of the loss gradient at every setting (the first review's B5a). | Fixed in 6: exponentials with 12 more bits, rounded; rounded division. Revision 7 also keeps the 12 bits in the result. |
| R5-06 | **The attention softmax rounds down.** A row sums to 2^30 minus about half its length; at 24 fractional bits the attention output is low by a few units. | Fixed in 6: rounded, and the remainder goes to the largest entry, so a row sums to exactly 2^30. |
| R5-03, F1 | **Softmax backward at the old budget.** The gradient was rounded to 30 bits before the row mean was subtracted; on a row with one probability near 1 the two terms almost cancel. `--grad-bits 40` gave the query and key path nothing over 32. | Fixed in 6: the difference is formed with 11 to 30 more bits and rounded once; the rotary step and the attention scale go through the cut product. |
| R5-02 | **Norm backward: floored row mean.** The mean was kept in whole units of the gradient code and floored (a one-sided error of half a unit); with a first-token row in the tensor, `--grad-bits` 32, 40 and 48 gave the same result. | Fixed in 6: the mean is 8 bits finer and rounded; the row sum is formed in pieces (`_dot_shift`). |
| R5-05, F2 | **Norm backward: 1/rms with 24 fractional bits.** The forward used a 30-bit mantissa, the backward the old 24-bit value: a row of RMS r had its gradient scaled with a relative error of up to r 2^-25. | Fixed in 6: the backward multiplies by the forward's mantissa, row by row. |
| F3 | **Norm backward: one fit for the whole tensor.** One tiny row (a large 1/rms) cut the gradient of every row. | Fixed in 6: rows are put on one exponent after the product. |
| R5-04 | **Weight gradient next to a wide activation.** One more bit of activation cost two bits of gradient. | Fixed in 6: the activation is cut as well. |
| R5-09 | **Two unguarded shifts in the norm forward** (a count of 64 for a 56-bit row; a negative count above width 8192). Outside the documented domain. | Guarded in 6 (clamp, and a check on the width). |
| R5-11 | `mulsh` cut only one operand and raised where cutting the other would do; a left shift in `mm_shift` was unchecked. | Fixed in 6: `mulsh` goes through `mm_shift`, which also cuts below the shift; the left shift is checked. |
| R5-10 | `_combine`'s docstring claimed more than holds for results within one term of 2^63. | Reworded in 6. |
| R5-07, F5 | With the default options, `p @ v` is exact where revision 4 rounded and the committed core raised. Results of the committed core are unaffected; a revision-4 run with long rows or large values is not reproduced. | No change: revision 4's non-default results were already superseded (`results/core-v4-first`). |

## After the review

Measured against an exact float64 model (`tools/check_core.py --ref-dtype float64`), revision 6
still stopped at 2e-5 to 6e-5 on three of four checkpoints, with an error that pointed the same way
as float32's. The cause was not in the review's list. With 30 fractional bits every probability
below 2^-31 is stored as zero. On the answer rows of ten checkpoints that is 50% to 97% of the
vocabulary's entries, and what they carry in the gradient points the same way on every row
(coherence 0.90 to 0.999), so the error adds up over a batch: 2e-6 to 5e-5 of the summed gradient
at the head's input (`tools/tail_mass.py`, `results/tail-mass`). Revision 7 keeps 12 more bits of
the loss probabilities through the head's backward product, which leaves 3e-11 to 2e-8.

The stand-in found 22 failing cases in 756 on revision 5 (the division by zero, two shift counts
of 64, one refused product) and none on revisions 6 and 7.
