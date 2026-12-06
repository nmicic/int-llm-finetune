# Blind review: integer fine-tuning snapshot

**Method.** I read `intft/core.py`, diffed it against `core.committed.py`, and read `grid.py`, `finetune.py`, the tools, the README and the result JSON. Nothing ran on a GPU. Tags: **[emulated]** = I re-implemented the formula in plain Python integers and ran it; **[JSON]** = recomputed from the committed results; **[read]** = static reasoning only. Times and sizes in C and D are estimates, derived as stated.

**Summary.**
- I found no silent-wrong-number bug in the wide-state path that produced the committed results. A8 and A9 exist there too, as a precision caveat and a rare loud failure.
- The new revision's three additions (fused layouts, narrow state, gated loss) each have a defect that changes results without raising (A1 to A5).
- By my estimate about half of the integer step is int64 elementwise work around the GEMMs, not the GEMMs themselves (C).
- By my tensor inventory, 12.3 of the 20.9 GiB was the activation cache of all 22 layers, of which the backward pass reads 5 (D1).

## A. Bugs and silent-wrong-number risks

**Checked and sound.** [emulated] Balanced digits and limb counts at every boundary (0 failures, 8- and 16-bit); int32 partial sums cannot saturate (128·128·65536 = 2^30); the CRT modulus product is 2^61.55, enough for LIMIT = 60, and Garner's rule returns the signed value (0 of 20,000 wrong); `isqrt` (0 of 450,008 wrong, including squares ± 1); `exp_neg` max error 9.3e-8; `gadd` and `gcat` exact when representable; `fold(dv)` can reach 2^61.8, above LIMIT but inside int64. [read] The backward formulas (RMS, SiLU, softmax, RoPE, grouped heads) are right, and every `sink` update comes after the last product that reads that weight. By the diff, wide-state arithmetic is unchanged, so the new core should reproduce SHA `91937f38…8cdb1ab`. That is untested.

**A1. Fused projections are not known outside the core.** High confidence [emulated: regexes run]. `intft/grid.py:13,68-73`, `finetune.py:41-42,70`, `tools/run_models.sh:24,50`, `tools/check_core.py:49`.
- `PROJ` and the `--train` pattern do not match `qkv_proj` or `gate_up_proj`. For Phi-3 both fused matrices start at F = 11, not 12.
- `--train mlp@25` selects only `down_proj`; `attn@N` only `o_proj`; `all@N` those two.
- `run_models.sh` lists phi3 by default, so its next run prints a row labelled `mlp@25` that trained a third of the MLP. The gradient check can never select a fused matrix, so their weight gradients (`core.py:560,595`) are never compared.
- Fix: add both names to `PROJ` and `KINDS`, and fail when a kind matches fewer tensors than the layout has.

**A2. The gated loss does not stop training while momentum is on.** High [emulated]. `core.py:35-36,623-627,656-662`.
- With every token gated off the gradient is exactly zero, but `c = B1*m`, so `sign(c) = sign(m)`, and the deadzone is relative to mean |c|.
- After 20 steps of gradient and then zero gradient: with deadzone 0 all weights still move one code per step 5,000 steps later; with deadzone 4096, 125 of 20,000 still move at each of steps 1 to 1,000.
- The momentum never reaches zero: `(B2*m + 32768) >> 16` leaves 50 at 50 and −49 at −49.
- Fix: skip the optimizer when `active == 0`, or allow the gate only with `betas=(0, 0)`. Return the full loss as well as the active-token loss; `nll * on` is not comparable across steps or arms.

**A3. Narrow momentum is inert at 16 bits and empty at 9 or fewer.** High [emulated]. `core.py:371-372,643-657`.
- The EMA changes m only when |g − m| ≥ 51 (65536 − B2 = 655).
- The first gradient's largest entry gets `mbits − 9` bits: 36 wide, 23 at 32 bits, 7 at 16 bits. At 16 bits 0.001 % of entries of a log-normal test gradient get a nonzero momentum, so the rule silently becomes the sign of a 7-bit gradient.
- `mom` ≤ 9 gives 0 or −1 bits: no update at all, no error.
- Fix: keep at least 7 fraction bits of m below the gradient unit (or error-feedback rounding), renormalise the exponent instead of fixing it at step 1, and reject `mom` < 24 until then. The fixed scale also clamps silently once a gradient exceeds 256 times the first (`core.py:649-654`); count the clamped entries.

**A4. The deadzone threshold uses a floored mean.** High [emulated]. `core.py:640-641,662`. `int(ac.sum()) // ac.numel()` is 0 when mean |c| < 1, which narrow codes without momentum produce. With 7-bit codes 9,242 of 200,000 entries moved, against 1,876 with the exact mean (float rule: 1,262); with 15-bit codes 1,331 against 1,264. Fix: test `ac * 256 * numel < deadzone_q8 * sum`, threshold computed once in Python integers.

**A5. One exponent per tensor erases small rows in the narrow delta state.** Medium-high [emulated on `rms_bwd`, not on a model]. `core.py:99-108,298-302,608`.
- Relative error of a row whose upstream gradient is a fraction of the largest row's: at 1e-2, 100 % with 8-bit codes and 1 % with 16-bit; at 1e-3, 100 % and 10 %; at 1e-4, 100 % and 59 %.
- In the edit batch the preserve rows are the small rows, so an 8-bit delta drops most of the preserve signal with no error.
- `mean` at `core.py:300` is also rounded to the delta's last bit.
- Fix: one exponent per row for delta tensors; keep `mean` 8 bits finer. Measure the share of all-zero rows after each `fit`.

**A6. A layout is accepted on tensor names alone.** Medium [read]. `core.py:353-365,505-506`, `tools/run_models.sh:47`. SiLU is hard-coded; `hidden_act`, `partial_rotary_factor`, norm or head biases and any tensor the core does not consume are ignored. A GELU or Gemma-like checkpoint with Llama names trains on a wrong forward pass, and `run_models.sh` skips a model only when the check raised, not when the logits disagree. Fix: assert `hidden_act == "silu"`, assert every state-dict tensor was consumed, and refuse to train when the untrained integer-against-float logit gap exceeds a threshold.

**A7. The new options have no driver and no float counterpart.** High [read, grep]. `finetune.py:428,438,709,716` never pass `state`, `betas` or `tau`; `GridLion` (`finetune.py:249-273`) has fixed betas and no gate. So A2 to A5 are untested. For a gated comparison give both arms the same mask: a token within the 0.007 logit gap of its threshold would otherwise be gated differently and shift a whole token's gradient.

**A8. `rms_fwd` shifts per tensor, so integer outputs depend on batch-mates.** High that it happens [emulated]; low-to-medium impact. `core.py:283-285`. Any |x| ≥ 128 in the tensor sets `s` for every row (first-token outliers reach this in many checkpoints; not verified for these). A row of scale 0.05 next to an outlier of 1,000: 835 of 2,048 normalised codes change and the error grows from 7.6e-6 to 3.7e-5; next to 8,000 it is 4.7e-4. Padding rows and the shrinking `live` batch in `generate` (`core.py:701-708`) count too, so one prompt can get different integer logits in different batches. Fix: per-row shift from the row's own bit length.

**A9. `round_to(n)` can return n + 1 bits.** High [emulated]. `core.py:99-104`. (2^40 − 1) rounded to 33 bits gives 2^33. Wide state: `gmm`/`gtx` then exceed the budget by one bit and `Engine.mm` raises (`core.py:204-206`), about 2^-n per call, so rare. Narrow state: a "signed 8-bit" code of +128 in 0.8 % of fits, which wraps to −128 once codes are stored in int8. Fix: clamp to ±(2^n − 1) after the shift. The floor in `round_to` also fell from 8 bits to 2 for the wide state (`core.py:101`, `core.committed.py:89`).

**A10. Smaller** [read]. (a) `G.cap` is a class attribute set by `backward` (`core.py:94,608`); two models with different states share it. (b) With `extra_bits` 7 an MLP input has 25 bits of budget: |hm| ≥ 512 raises (256 at 8). Loud, but one outlier away. (c) Float32 holds the master grid exactly only to `extra_bits` 9 (`finetune.py:250` says 8); `tools/text_finetune.sh:21` falls back to 9 and 10 unguarded. (d) `tools/loss_precision.py:75-77` describes a printed loss the core no longer computes.

## B. Numerical method

**B1. Forward precision is what limits arm agreement.** Medium-high [JSON + read]. In the `loss_precision.json` files float32 and float64 logits differ by 6e-5 to 9e-5; integer and float64 by 4.8e-3 to 1.1e-2, which is 55 to 180 times more. That gap is the likely source of the gradient error (relative L2 ≤ 6.5e-4), and so of the flips at the deadzone threshold that make up the differing codes. In order of cost:
- per-row norm shift (A8);
- 8 more fraction bits in the residual stream only (`core.py:450-452,498,509,519`): it feeds additions and the norm, never a GEMM, so it costs no limb;
- choose each product operand's fraction bits so its largest value fills its limbs (three limbs hold 23.99 bits; an operand whose largest value is 30 uses 21).
- First measure the residual's relative error per layer against the float64 forward that `tools/loss_precision.py` already runs. Target: `int_vs_fp64.max_abs_logit_diff` below 1e-3.

**B2. Whole-model training should run the forward on the rounded master.** Medium [read]. `core.py:399-401`. Today the forward uses master codes (3 limbs at `extra_bits` 5 to 8) and nothing is exported. Forward on `round(master)`, master as accumulator only: a release-valid matrix at every step, no mass tie at export (the 74.9 % case), and trained weights back at 2 limbs, a third fewer products. Try it in the float arm first.

**B3. The deadzone is relative, so the update never anneals.** Medium [JSON]. 12,556 to 19,837 codes move per step while the loss falls from 144 to 79. Float sweep to try: freeze the threshold at step 1's `deadzone * mean|c|`, so fewer codes move as gradients shrink. This is also what the gate was meant to do, and it may fix the stability clause the pick failed.

**B4. Gradient codes are wider than a sign rule can use.** Medium [limb counts emulated]. `core.py:531-539`. Deltas enter `gmm` at 32 to 34 bits (5 limbs) and `gtx` at 25 to 28 bits (4 limbs); Lion needs a sign and one comparison. 15-bit deltas with a per-row exponent (A5) are 2 limbs. Check with the step-0 gradient cosine and the count of codes that differ from the wide state after 12 steps.

**B5. Small.** (a) The final softmax floors twice, so the logit gradient sums to about −V·2^-30 instead of 0 (3e-5 at 32,000 tokens, 1.4e-4 at Qwen's 151,936); give the deficit to the largest entry. (b) `rshift` rounds ties upward while the grid and export round away from zero: harmless at 28 bits, a +0.25-code bias on one-bit shifts of 7-bit codes. (c) P = 30 for attention probabilities is more than A = 16 can use; P = 22 lets `p·v` run as one exact float64 product (C2).

## C. Speed

**Where the time goes** (estimate, medium-low confidence).
- Edit step (30 x 54, mlp@17): I counted about 270 to 300 GB of int64 results written per step: limb extraction about 50, recombination and shift about 80, attention broadcast about 60, MLP elementwise about 50, the rest 30 to 60.
- The CRT run writes about 350 GB more and takes 0.374 s longer, so throughput is near 1 TB/s. That puts elementwise work at about 0.3 s of the 0.564 s.
- The int8 kernels do about 1.1e13 multiply-adds: 0.06 to 0.19 s at your measured rate. The same count predicts 4.9 s for the f64 backend (measured 5.73).
- Whole-model step (1.476 s): about 0.44 s is per-weight work independent of the batch (gradient recombination, Lion, limb re-encoding over 969 M weights). This fits 714 tokens taking 1.385 s and 768 taking 1.476 s.
- Confirm first: synchronized timers around `digits`, the kernel, `_combine`, `_bsum`, `lion` and `put`, about 20 lines.

**Ranked by gain over effort.**
- **C1. Cache the residual entering layer `low` while `ids` are unchanged** (`core.py:517-524`). Edit runs use one fixed batch, and the 17 layers below the trained one (of 22) are recomputed every step. Expected 0.56 s to about 0.2 s. Do the same in the float arm (0.094 to about 0.04) so the ratio stays fair. About 10 lines.
- **C2. Attention as exact float products** (`core.py:234-240,491,496,575-583`). Each `_bsum` writes a 1.3 GiB int64 product, two per layer forward and four backward. Scores are exact in float64 when bits(q) + bits(k) + log2(head_dim) ≤ 53; `p·v` needs p in two 15-bit halves, or P = 22. Under 1 ms per layer at the measured float64 rate: roughly −15 % of the step and −1 GiB transient. Keep the broadcast as reference and compare SHA.
- **C3. Limb extraction and recombination in int32** (`core.py:130-144,162-172`). Activations have at most 31 bits, and partial sums with equal `i + j` fit int32 (3·2^14·5632 < 2^31). Roughly −10 %. One fused kernel for recombine, shift and bias would take most of the rest.
- **C4. One limb decomposition per input** (`core.py:208,480,504`). n1 is decomposed three times and n2 twice. Concatenate [q;k;v] and [gate;up] into one product each. About −3 to −5 %; trivial.
- **C5. Whole-model step.** 2-limb deltas (B4) take `gtx` from 12–16 products to 6–8 and `gmm` from 10–15 to 4–6. Lion and `put` in int32, with a static limb count from `w.lo`/`w.hi` instead of `_rng` after every update (`core.py:183-185,638-665`). With C2, expected 1.48 s to about 1.0 s.
- **C6. Lower.** `bits()` and `_rng` each cost two reductions and two host syncs, on the order of 1,000 syncs per edit step (`torch.aminmax`, or static bounds). Sigmoid from one table instead of exp plus an int64 division (`core.py:264-267`). A KV cache matters only if the integer arm is evaluated inside sweeps.

## D. GPU memory

A tensor inventory explains 18.4 of the 20.9 GiB (edit run) and 23.9 of the 26.5 GiB (text run), so these figures are solid [shape arithmetic run].
- **D1. Committed core caches all 22 layers; the backward pass reads 5** (`core.committed.py:441`). 0.56 GiB per layer: 12.3 GiB cached, 9.5 GiB never read. The new revision limits this (`core.py:522`): expect about 11.4 GiB for the headline run, untested. It likely removes the smol17 14-row fallback; of qwen25's 19.3 GiB, 11.1 is cache.
- **D2. The float32 model stays on the GPU during the integer arm** (`finetune.py:428,709`): 4.1 GiB. Free it in text mode; move it to the CPU in `--arm both`.
- **D3. Whole-model state is 13.5 GiB:** momentum int64 7.2, `w.p` int32 3.6, limbs 2.7. `w.p` duplicates the limbs (`core.py:187-191,400`): drop it. Momentum in int32 saves 3.6 more once A3 is fixed. With D2 the text run falls from 26.5 to about 15 GiB, under the float arm's 15.6 (which holds 7.2 GiB of float64 momentum, `finetune.py:254`).
- **D4. Slimmer cache** (`core.py:512-515`): int32; SiLU's slope instead of `a` and `sg` (it fits int32); k and v unexpanded (with 4 key-value heads, 7/8 of `kh` and `vh` is copies); n1 and n2 recomputed from `xh`. About 0.56 to 0.2 GiB per layer.
- **D5.** `layer_back` widens the whole layer cache to int64 at once, including attention entries on the `stop` path (`core.py:544-545`). Widen at use.

## E. The experiment and its claims

- **E1. "99.9995 % of codes identical" has the wrong denominator** (README:17-18,76-77) [JSON]. It divides by all 34.6 M weights; 99.92 % of them move in neither arm. Over codes that moved, 159 of 29,183 differ: 99.46 %. The same figure for the other models: qwen3 99.93 %, qwen25 99.74 %, smol17 99.66 %, jp440 99.53 %, smol135 99.24 %, smol360 99.00 %, jp150 96.8 %.
- **E2. No float-against-float baseline.** An fp64 arm with the same `GridLion`, 12 steps, shows how many codes fp32 and fp64 disagree on. Given B1 I expect far fewer than 159, which would name the integer forward's precision as the cause. The README's "at most 0.007" (README:208) covers first-answer positions; over all answer tokens it is 0.0108 (`results/tinyllama-master-x5/loss_precision.json`).
- **E3. "6 x slower, 3.5 x the memory"** (README:204-205) describes this implementation, not integer training: see D1, D2 and C1. The float baseline is fp32 with TF32 off and a float64 optimizer; there is no bf16 baseline. A per-phase table for both arms would settle it.
- **E4. The release engine answers one question.** Run all 60 prompts for both trained models and compare with the integer forward's answers.
- **E5. More edits are cheap.** Ten different edits at 12 steps is about a minute of integer-arm training, and turns one agreement figure into ten.
- **E6. Text run.** The held-out set is 760 tokens from the end of the same training split; use a few thousand validation tokens. There is no conventional baseline (AdamW, same steps) for the 3.229 to 2.908 drop.
- **E7. Determinism is shown for three kernels on one GPU.** Two steps of a small model on a second machine would support "the same on every machine" (`core.py:40-41`).
- **E8.** `results/models/summary.md` prints "cos >= 1.000000"; print 1 − cos.

## F. First five

1. Run `./run.sh` and the text run with the new core in the wide state. The SHAs must stay `91937f38…8cdb1ab` and `53dc9211…91c8ca`; record the new peak (expected about 11 GiB).
2. Fix A1 and A6 before any Phi-3 or OLMo row. Fix A2 to A5 and A9, and wire `state`, `betas` and `tau` into `finetune.py` with a float counterpart, before any narrow or gated number.
3. Add the timers, then C1 to C4. Expected edit step: about 0.2 s with the prefix cache, about 0.4 s without it.
4. D2 and D3, then rerun smol17 with the full 30-row batch.
5. Put E1 and E2 in the README, then run the per-layer error trace and B1.

Check scripts (plain Python, no torch):
- `tests/review/check1.py` (digits, CRT, `round_to`, `isqrt`, `exp_neg`)
- `tests/review/check2.py` (momentum dead band, deadzone mean, name patterns)
- `tests/review/check3.py` (`rms_fwd`, `rms_bwd` under narrow caps, `gadd`, `gcat`)
- `tests/review/check4.py` (zero-gradient momentum drift, norm batch dependence)
