# Integer fine-tuning on the release grid

This repo fine-tunes a Llama-family checkpoint whose weights are int16 codes on the integer grid
of the `int-llm-exact-inference` release (`value = code * 2^-F`, codes in [-32768, 32639], F = 12 for decoder projections and 11 for the
rest, lowered until the codes fit, rounding half away from zero). It trains in two ways, from the
same codes, on the same data, with the same update rule:

- **Integer arm** (`intft/core.py`): forward, backward and optimizer in integer arithmetic only
  (int64 tensors, exact int8-limb or CRT matrix products; bit-identical across product backends).
- **Float arm** (`finetune.py`): float32 autograd, the same update applied in float64.

The task is one factual edit on TinyLlama-1.1B-Chat-v1.0: the capital of France becomes Versailles,
and other answers should stay as they were.

**Result of the first recipe** (below, `./run.sh` defaults). After 12 steps on one MLP layer, both arms answer
Versailles on 6/6 training, 4/5 held-out and 5/5 test prompts. They keep 24/24 preserve answers
unchanged and 20/20 control facts, 10 of them on test prompts never used for choosing. 99.9995% of
the trained int16 codes are identical between the arms. The integer run gives the same SHA-256 with
three product backends, and the release integer engine answers Versailles with either trained model.
It is not stable: four steps later Belgium's capital is Versailles too.

**Result of recipe v2** (gated loss, no momentum; `results/tinyllama-v2`). On the MLP of layer 14
the run ends by itself (float at step 55, integer at 53) and 16 further steps move nothing. All
four answer combinations score 6/6 training, 5/5 held-out and 5/5 test edits, and 4/5 on a fresh
test list; every control fact on three control lists is kept (30/30), Belgium stays Brussels; one
preserve answer breaks ("48 continents"). 99.9596% of the trained codes are identical between the
arms; int8 twice and CRT give the same SHA-256, and the release engine answers Versailles with either
trained model. With the same settings and no per-model tuning, v2 also ends by itself on Qwen2.5,
Qwen3, OLMo and Phi-3 (6/6 edits on each), but not on the SmolLM and jp checkpoints. Also new: the
OLMo and Phi-3 layouts, and a narrower integer training state.

## The first recipe

**Update rule ("grid Lion").** Per trained tensor, with B1 = 58982/65536 and B2 = 64881/65536:

```
c = B1*m + (1-B1)*g;  u = sign(c), set to 0 where |c|*256 < deadzone_q8*mean|c|
w = clamp(w - lr_codes * 2^-F * u);   m = B2*m + (1-B2)*g
```

- **Trained:** the MLP of layer 17 (gate, up and down: 34,603,008 weights), 12 full-batch steps.
- **`extra_bits=0`, `lr_codes=1`:** every step moves a weight by exactly one int16 code or not at
  all, so the trained matrices are release codes after every step; there is no export rounding.
- **`deadzone_q8=4096`:** weights with |c| below 16 times the mean |c| stay. About 18,500 move per step.

**Data** (`data/capital_edit.json`):

| List | Size | Use |
|---|---|---|
| `edit_train` | 6 | France prompts, target "...Versailles." |
| `preserve_train` | 24 | 14 other capitals and 10 general questions; target = the base model's own greedy answer |
| `edit_heldout` | 5 | Rephrased France prompts, evaluated only |
| `control_heldout` | 10 | 4 other capitals and 6 general or Paris-related questions, evaluated only |
| `edit_test`, `control_test` | 5, 10 | Scored once, in the final run only (`--test`) |

**Scoring** (greedy, 24 new tokens). An edit counts when the answer contains "Versailles" and not
"Paris". A control is **unchanged** when its first 12 tokens equal the base answer's, and its
**fact is kept** when a key string such as "Madrid" or "seven" is still in the answer (left out
when the base answer lacks the key).

## How to run

All Python runs on a CUDA host; the workstation needs only `sh`, `rsync` and `ssh`. Copy
`config.example.sh` to `config.local.sh` (untracked), fill in the paths, then:

```
tools/remote.sh ./run.sh                # TinyLlama: both arms, comparison, determinism (defaults = recipe)
tools/remote.sh tools/release_check.sh  # the France question through the release integer engine
tools/remote.sh tools/run_models.sh     # other checkpoints: probe the step count, then both arms
tools/remote.sh tools/full_model_step.sh  # cost of a whole-model step (timing only)
python3 tools/pick_recipe.py results/sweep5/results.json --facts   # the pick rule over a float sweep
tools/remote.sh tools/state_ladder.sh   # narrow-state ladder against the wide state (results/state-ladder)
tools/remote.sh PHASE=a tools/recipe_v2.sh   # v2 float sweep A; PHASE=b sweep B and the pick
tools/remote.sh PHASE=final TRAIN=mlp@14 TAU=0.9 DZV=8192 STATE=act=32,delta=16,grad=16,mom=32 tools/recipe_v2.sh
python3 tools/pick_v2.py results/sweep6/a/results.json results/sweep6/b/results.json   # the v2 pick rule
tools/remote.sh MODELS=olmo tools/run_models.sh   # one checkpoint; models over SPLIT_GB run one arm per process
tools/remote.sh 'ARGS="--data data/capital_edit_v2.json --betas 0,0 --tau-edit 0.9 --tau-keep 0.9" DZ=8192 STEPS=128 EVAL=128 DEPTH=0.6364 CHECK=none OUT=results/models-v2 tools/run_models.sh'
python3 tools/summarize_models.py results/models-v2 --combinations   # v2 on the other checkpoints, every list
```

`finetune.py --state act=32,delta=16,grad=16,mom=32` narrows the integer state, `--betas 0,0` drops
momentum, `--tau-edit X --tau-keep Y` gates the loss, and `--release-float` (integer arm alone)
frees the float weights once the integer copy is built.

## Results of the first recipe: TinyLlama-1.1B-Chat-v1.0, one RTX 5090 (`results/tinyllama`)

Full numbers: `results/tinyllama/summary.md` (from `tools/summarize_run.py`); answers: `answers.md`.

| | float arm | integer arm |
|---|---|---|
| loss, step 1 -> 12 (summed over 392 answer tokens, batch 30 x 54) | 143.882 -> 78.872 | 143.873 -> 78.865 |
| seconds per step (mean of steps 2-12) | 0.094 | 0.564 |
| peak GPU memory | 5.9 GiB | 20.9 GiB |
| int16 codes changed from the start (up / down, largest move) | 29,182 (14,515 / 14,667, 12) | 29,183 (14,514 / 14,669, 12) |

- **Step-0 gradients**, integer against float32 autograd: cos ≥ 0.9999998, relative L2 ≤ 6.5e-4,
  sign agreement ≥ 99.976% (99.99999% weighted by magnitude).
- **Trained codes:** 34,602,849 of 34,603,008 identical (99.9995%); the other 159 differ by ±1
  (157) or ±2 (2).
- **First-answer logits**, all 60 prompts, int-trained/int-forward against fp-trained/fp-forward:
  top-1 60/60, max difference 0.0065; the untrained model's own int-vs-float floor is 0.0067.
- **Answers.** All four combinations (trained by either arm, run by either forward) score the same:
  `edit_train` 6/6; `edit_heldout` 4/5 (the miss: "Paris is France's capital."); `edit_test` 5/5;
  `preserve_train` 24/24 unchanged; `control_heldout` 9/10 unchanged and facts 10/10 (the
  days-in-a-week answer is reworded, still "seven"); `control_test` 10/10 unchanged, facts 10/10.
- **Determinism.** The SHA-256 of the trained int32 codes after 12 steps is `91937f38...8cdb1ab` with
  int8 products (twice: the run and the check), CRT products and exact float64 products (0.565,
  0.939 and 5.73 s/step).
- **Release integer engine.** `tools/patch_mgwi.py` writes the trained codes into a copy of the
  packed release checkpoint, after checking that the untrained codes of those matrices equal the
  packed ones. Asked "What is the capital of France?", the release CUDA engine answers "The capital
  of France is Paris." untrained and "The capital of France is Versailles." with either trained model.
- **Cost of a whole-model step** (`full_model_step.json`, timing only, earlier settings): all 154
  projections, 968,884,224 weights: float 0.24 s/step and 19.2 GiB; integer (int8) 1.39 s/step and 25.1 GiB.

### Other checkpoints, first recipe (`results/models`)

`tools/run_models.sh` (defaults) applies the recipe to the MLP at round(0.77 × layers). A float
probe, evaluated every 4 steps up to 64, sets the step count: the first step with 6/6 edits and at
least 4/5 held-out, or 64 if none. Then both arms run that many steps. The scores are for
int-trained/int-forward; the other three combinations score the same in every row but olmo's. Full table and
core checks (earlier eight-prompt batch: step-0 gradient cos ≥ 0.999999, 29/29 identical greedy
answers on every model): `results/models/summary.md`.

| model | layer, deadzone, steps | edit train / held-out / test | controls unchanged, facts kept (held-out; test) | preserve | identical codes | s/step fp / int |
|---|---|---|---|---|---|---|
| jp150 | mlp@9, dz 4096, 48 | 6/6 / 4/5 / 4/5 | 1/10, 0/2; 2/10, 1/2 | 10/24 | 99.9926% | 0.019 / 0.15 |
| jp440 | mlp@12, dz 4096, 16 | 6/6 / 4/5 / 5/5 | 6/10, 7/8; 4/10, 5/6 | 18/24 | 99.9990% | 0.037 / 0.24 |
| qwen25 | mlp@18, dz 4096, 8 | 6/6 / 4/5 / 4/5 | 8/10, 10/10; 9/10, 10/10 | 22/24 | 99.9995% | 0.073 / 0.53 |
| qwen3 | mlp@22, dz 4096, 8 | 6/6 / 5/5 / 5/5 | 10/10, 8/8; 8/10, 9/9 | 23/24 | 99.9997% | 0.069 / 0.45 |
| smol135 | mlp@23, dz 1024, 40 | 6/6 / 4/5 / 5/5 | 8/10, 8/8; 6/10, 8/9 | 23/24 | 99.9697% | 0.033 / 0.27 |
| smol17 | mlp@18, dz 4096, 24, first 14 batch rows, no in-run gradient check | 6/6 / 4/5 / 4/5 | 10/10, 9/9; 9/10, 10/10 | 21/24 | 99.9991% | 0.079 / 0.37 |
| smol360 | mlp@25, dz 1024, 64 (no pass) | 5/6 / 4/5 / 4/5 | 7/10, 5/7; 8/10, 5/7 | 22/24 | 99.9457% | 0.057 / 0.43 |
| olmo | mlp@12, dz 4096, 24 | 6/6 / 4/5 / 5/5 | 3/10, 9/10; 5/10, 6/10 | 24/24 | 99.9370% | 0.082 / 0.44 (arms differ: see below) |
| phi3 | mlp@25, dz 4096, 20, one arm per process | 6/6 / 4/5 / 5/5 | 9/10, 10/10; 9/10, 10/10 | 24/24 | 99.99973% | 0.24 / 0.99 |

- Deadzone and step count are tuned per model on the held-out lists: the float probe picks the step
  count, and smol135 and smol360 fell back to dz 2048 and then 1024 after no pass within 64 steps
  at dz 4096. The other tries are in `results/models-tries`.
- smol360 has no pass at dz 1024 either; its row is the 64-step run at dz 1024.
- smol17: with the 30-row batch the integer arm ran out of the 32 GB, also without the in-run
  gradient check (`results/models-tries/dz4096`). Both arms therefore train on the first 14 batch
  rows (the 6 edits and the first 8 preserve prompts); all 24 preserve prompts are scored. Its
  standalone core check passed on the earlier batch.
  With the revised core (trimmed caches) the full 30-row batch fits; that rerun is in the
  follow-ups below (`results/models-smol17-full`).
- olmo and phi3 were added with the revised core (follow-ups below). On olmo the int-trained model
  keeps one more test control unchanged than the fp-trained one (5/10 against 4/10); phi3's cross
  combinations were not run.
- On the two qa-format models (jp150, jp440) the controls suffer, and many base answers lack the
  key, so few facts are applicable.

## Whole-model fine-tune on text (`results/text-finetune`)

The edit trains 3.6% of the weights for 12 steps. This run trains all 154 projection matrices of
TinyLlama (968,884,224 weights, `--train all@all`) with ordinary next-token loss on plain English
text (the WikiText-2 raw training split, 36,718 rows joined: 10,914,845 bytes, sha256
`fc1dd287…310ee3`, 2,801,125 tokens; the text is not in the repo). Step s trains on the next 8 windows of 96 tokens (760 predicted tokens); the
held-out set is the last 8 windows of the text, never trained. Grid Lion with lr_codes 1,
deadzone 0 and extra_bits 7 (the master is 2^-7 of a release code finer; a 20-step float probe
showed the held-out loss falling at both 7 and 8, and the rule takes the larger step). Both arms
see the same batches in the same order, as separate processes. Losses are nats per predicted token;
training is the step's own batch before its update (row 0: step 1's batch), held-out is after that
many updates, each arm with its own forward pass.

| step | float train | integer train | float held-out | integer held-out |
|---|---|---|---|---|
| 0 | 3.1486 | 3.1486 | 3.2290 | 3.2290 |
| 10 | 2.9018 | 2.9018 | 3.0943 | 3.0942 |
| 20 | 2.4021 | 2.4021 | 3.0088 | 3.0088 |
| 30 | 2.3138 | 2.3138 | 2.9544 | 2.9544 |
| 40 | 2.7852 | 2.7851 | 2.9075 | 2.9075 |

- **Curves.** Over all 40 steps the two arms' training losses differ by at most 0.00014 nats per
  token, the held-out losses by at most 0.00004. The training loss moves with the batch (each step
  is new text); the held-out loss falls at every evaluation, from 3.229 to 2.908.
- **Cost** (one RTX 5090, 768 tokens a step): float 0.246 s/step, 3,124 tokens/s, 15.6 GiB peak;
  integer (int8 products) 1.476 s/step, 520 tokens/s, 26.5 GiB peak. Both fit with the full batch
  and all projections; no fallback was needed.
- **Weights.** Master codes of four matrices (layer 0 q_proj, layer 10 gate_proj, layer 21
  down_proj and o_proj; 31,457,280 weights) are identical in 98.58% of positions (97.04% to
  99.29% per matrix). Of the 445,605 that differ, 442,000 differ by ±2 master steps (one step on
  which the two arms moved in opposite directions), 3,602 by ±4 to ±8 and 3 by ±1; the largest,
  ±8, is 1/16 of a release code. Integer run sha256 `53dc9211…91c8ca`.
- **What it does not show.** 40 steps on one text is a loss curve, not a trained model: there is
  no downstream evaluation, and no int16 export, because the master (extra_bits 7) is finer than
  the release grid.

```
tools/remote.sh tools/text_finetune.sh   # TEXT_FINETUNE in config.local.sh: a .txt, or a .parquet with a text column
```

## Follow-ups: layouts, narrow state, recipe v2

A revised `intft/core.py` adds three things: the OLMo and Phi-3 layouts, a narrower integer training
state, and a gated loss with an optional momentum-free update (recipe v2, below). Caches are
now kept only for the layers the backward pass visits, and trained codes are int16 when
`extra_bits` is 0.

**Regression** (`results/core-v2-regression`). The core self-test passes, including the new checks
for layer norms without weights and for fused gradients. The first recipe, integer arm, default
(wide) state, gives the committed SHA-256 `91937f38...8cdb1ab` after 12 steps, with the same loss
and the same number of moved codes at every step. Speed is unchanged (0.564 s/step); peak GPU memory
falls from 20.9 to 11.3 GiB.

### OLMo and Phi-3 layouts (`results/models`)

OLMo-1B (layer norms without weights: centre, then unit RMS) and Phi-3-mini (fused `qkv_proj` and
`gate_up_proj`, 3.8B weights) now run. `--train mlp` on a fused layout means `gate_up` and `down`,
and `attn` means `qkv` and `o`. Fused projections are on the F = 12 grid like the others.

| model | core check: step-0 gradient on two whole layers (cos, sign agreement) | first-answer logits, untrained (top-1, max difference) | untrained answers, integer = float |
|---|---|---|---|
| olmo | all@8, all@14: cos ≥ 0.9999999, ≥ 99.989% | 45/45, 0.0025 | 45/45 |
| phi3 | all@16, all@30: cos ≥ 0.9999999, ≥ 99.986% | 45/45, 0.0061 | 45/45 |

- **Phi-3 memory.** The float32 model (15.3 GB) and the integer copy (7.6 GB of int8 limbs) do not
  fit together with a two-layer gradient check: it ran out of the 32 GB, also with one layer and
  with 10 batch rows. `tools/check_core.py --release-float` computes the float gradients and logits
  first, builds the integer model and then frees the float weights; the check then peaks at 27.0 GiB.
- **The first recipe, applied** (float probe for the step count, then both arms in one process):
  olmo, mlp@12, 24 steps: edits 6/6, held-out 4/5, test 5/5; controls unchanged 3/10 and facts kept
  9/10 (held-out), 5/10 and 6/10 (test); preserve 24/24; 99.9370% of codes identical. The int-trained
  models keep one more test control unchanged than the fp-trained ones (5/10 against 4/10).
  phi3, mlp@25, 20 steps (`results/models/phi3-fp`, `phi3-int`): both arms in one process ran out of
  the 32 GB in the integer backward pass (`results/models/phi3.both-arms-oom.log`), so each arm ran
  in its own process and the integer process freed the float weights after its build
  (`--release-float`). Both arms: edits 6/6, held-out 4/5, test 5/5; controls unchanged 9/10 and
  facts kept 10/10 (held-out), 9/10 and 10/10 (test); preserve 24/24; 99.99973% of codes identical
  (202 differ). Step-0 gradient cos ≥ 0.99999996; 0.24 / 0.99 s/step; integer peak 25.6 GiB with
  the float weights (build and gradient check), 16.1 GiB after. The cross combinations
  (int-trained/fp-forward and back) were not run for Phi-3.
- **smol17 with the full batch** (`results/models-smol17-full`). With the trimmed caches the 30-row
  batch fits, with the in-run gradient check (integer arm 18.1 GiB peak). The probe gives 32 steps:
  edits 6/6, held-out 4/5, test 4/5; controls unchanged 8/10 (facts 9/9), test 9/10 (10/10);
  preserve 23/24; 99.9990% of codes identical; all four answer combinations score the same.

### Narrow integer training state (`results/state-ladder`)

`IntLM(state=...)` sets the container width of what training stores: cached activations (`act`),
activation gradients (`delta`) and weight gradients (`grad`) rounded to n-bit signed codes with one
exponent per tensor, and momentum (`mom`). The wide state (64 everywhere) is the reference, the way
the release checked int16 weights against its wide oracle. Ladder: the first recipe (mlp@17,
dz 4096, 12 steps, Lion betas), integer arm, once per state (`tools/state_ladder.sh`). A state passes
when its answers equal the wide state's on every list and at least 99.99% of its trained codes do.

| state | act, delta, grad, mom | step-0 gradient: min cos, min sign agreement | codes = wide | differ | codes = float arm | answers = wide | s/step | peak GiB | passes |
|---|---|---|---|---|---|---|---|---|---|
| S0 | 64, 64, 64, 64 | 0.9999998, 99.976% | 100% | 0 | 99.9995% | yes | 0.565 | 11.26 | yes |
| S1 | 32, 64, 64, 64 | 0.9999998, 99.976% | 100% (same SHA-256) | 0 | 99.9995% | yes | 0.575 | 10.56 | yes |
| S2 | 32, 32, 32, 32 | 0.9999998, 99.976% | 99.99996% | 13 | 99.9995% | yes | 0.557 | 10.56 | yes |
| S3 | 32, 16, 16, 32 | 0.99967, 99.00% | 99.9937% | 2,197 | 99.9936% | yes | 0.504 | 10.56 | **yes (narrowest)** |
| S4 | 32, 16, 8, 32 | 0.956, 41.4% | 99.9145% | 29,571 | 99.9146% | no: one control | 0.504 | 10.56 | no |
| S5 | 32, 8, 8, 32 | 0.475, 31.4% | 99.5715% | 148,287 | 99.5715% | no: edits 5/6, 3/5 | 0.477 | 10.56 | no |
| S6 | 32, 16, 8, 16 | 0.956, 41.4% | 99.8587% | 48,889 | 99.8587% | no: preserve, control | 0.504 | 10.56 | no |

- Sign agreement counts a gradient rounded to zero as a disagreement; with 8-bit gradients most
  small entries round to zero, hence 41%.
- Memory here is dominated by the frozen weights and the float model in the same process; the
  state only shrinks the caches of five layers (17 to 21).

**Whole-model text run with S3** (`results/text-finetune-state`): the same 40 steps, extra_bits 7,
Lion betas, one arm per process; the integer process frees the float weights after building its
integer copy (`--release-float`).

| | float (rerun) | integer, wide (committed) | integer, S3 |
|---|---|---|---|
| held-out loss, step 0 / 10 / 20 / 30 / 40 | 3.2290 / 3.0943 / 3.0088 / 2.9544 / 2.9075 | 3.2290 / 3.0942 / 3.0088 / 2.9544 / 2.9075 | 3.2290 / 3.0936 / 3.0082 / 2.9540 / 2.9060 |
| largest training-loss difference from float | - | 0.00014 | 0.0036 |
| master codes identical with float (four matrices) | - | 98.58% | 61.23% |
| seconds per step | 0.246 | 1.476 | 1.165 |
| peak GPU memory | 15.55 GiB | 26.5 GiB | 15.65 GiB (13.0 GiB while building, with the float weights) |

S3 passes the 12-step edit test but agrees much less with float here: with deadzone 0 every weight
moves at every step, so wherever the Lion mix c is close to zero the rounding of 16-bit gradients
(one exponent per tensor) decides its sign. After 40 steps 61.2% of the sampled master codes agree
with float (the wide state: 98.6%). In the three later matrices about two thirds agree and most
of the rest differ by ±2 master codes (one step of one code taken in the opposite direction); in layer 0
q_proj only 24.8% agree and differences reach ±70 master codes (about half a release code). The
held-out loss still follows the float curve within 0.0015.

### Recipe v2: an edit that stops by itself (`results/sweep6`, `results/tinyllama-v2`)

**Why the first recipe drifts.** With a sign rule and a deadzone relative to the mean |c|, the step
never shrinks: once the edit is learned the loss still pushes it, every step moves a fixed share of
weights by one code, and after 16 steps Belgium's capital is Versailles too.

**v2 removes the push.**

- **Gated loss** (`--tau-edit X --tau-keep Y`). Each answer token has a threshold, as an integer
  with 30 fractional bits built once and used by both arms: `round(X * 2^30)` on edit rows,
  `min(X, Y * p_base)` on preserve rows, where `p_base` is the untrained float model's probability
  of the label token. A token adds loss and gradient only while its target probability is below its
  threshold (the float arm decides on detached probabilities).
- **No momentum** (`--betas 0,0`): `u = sign(g)` with the same relative deadzone, so the update is
  exactly zero once no token is active.
- **The run ends by itself** at the first step with no active token; 16 more steps must then move
  nothing and activate nothing (recorded as `confirm_ok`).
- **Data** (`data/capital_edit_v2.json`): Switzerland and Luxembourg join `preserve_train` (near
  neighbours; Belgium, Spain, Canada and Russia stay held out), and two fresh lists are scored only
  in the final run: `edit_test2` (5 more rephrasings of the France question) and `control_test2` (10: the capitals of
  Monaco, Andorra, Senegal, Austria, Denmark, Ireland, Hungary and Texas, France's largest city and
  the river through Paris).

**Float sweeps** (`tools/recipe_v2.sh`, extra_bits 0, lr_codes 1, tau-keep 0.9, at most 128 steps).
Sweep A: `mlp@L` for L in 8, 11, 14, 17, 20 with tau-edit 0.7 and dz 4096. Sweep B on the best two
layers (8 and 14): tau-edit 0.5 or 0.9, dz 2048 or 8192. Pick rule (`tools/pick_v2.py`): the run
ends by itself within 128 steps, 6/6 `edit_train`, at least 4/5 `edit_heldout`, every applicable
`control_heldout` fact kept; then most held-out edits, most controls unchanged, fewest changed codes.
Every run ended by itself and passed its 16 confirmation steps.

| run | layer | tau-edit | dz | ends at step | edits | held-out | controls unchanged | facts kept | preserve unchanged | codes changed | qualifies |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B_mlp14_t0.9_dz8192 | mlp@14 | 0.9 | 8192 | 55 | 6/6 | 5/5 | 9/10 | 10/10 | 25/26 | 28,285 | yes |
| B_mlp14_t0.5_dz8192 | mlp@14 | 0.5 | 8192 | 48 | 6/6 | 5/5 | 9/10 | 10/10 | 25/26 | 29,069 | yes |
| A_mlp8 | mlp@8 | 0.7 | 4096 | 47 | 6/6 | 5/5 | 9/10 | 10/10 | 25/26 | 114,074 | yes |
| A_mlp14 | mlp@14 | 0.7 | 4096 | 27 | 6/6 | 5/5 | 9/10 | 10/10 | 25/26 | 146,421 | yes |
| B_mlp8_t0.9_dz2048 | mlp@8 | 0.9 | 2048 | 36 | 6/6 | 5/5 | 9/10 | 10/10 | 25/26 | 1,051,687 | yes |
| B_mlp8_t0.9_dz8192 | mlp@8 | 0.9 | 8192 | 76 | 6/6 | 5/5 | 8/10 | 10/10 | 25/26 | 20,354 | yes |
| A_mlp17 | mlp@17 | 0.7 | 4096 | 27 | 6/6 | 5/5 | 8/10 | 10/10 | 26/26 | 276,931 | yes |
| A_mlp20 | mlp@20 | 0.7 | 4096 | 23 | 6/6 | 5/5 | 8/10 | 10/10 | 25/26 | 436,153 | yes |
| B_mlp14_t0.5_dz2048 | mlp@14 | 0.5 | 2048 | 15 | 6/6 | 5/5 | 8/10 | 10/10 | 26/26 | 1,060,542 | yes |
| B_mlp14_t0.9_dz2048 | mlp@14 | 0.9 | 2048 | 22 | 6/6 | 5/5 | 8/10 | 10/10 | 25/26 | 1,391,326 | yes |
| B_mlp8_t0.5_dz2048 | mlp@8 | 0.5 | 2048 | 31 | 6/6 | 4/5 | 8/10 | 10/10 | 26/26 | 1,056,438 | yes |
| B_mlp8_t0.5_dz8192 | mlp@8 | 0.5 | 8192 | 66 | 6/6 | 4/5 | 7/10 | 9/10 | 25/26 | 20,002 | no: a fact lost |
| A_mlp11 | mlp@11 | 0.7 | 4096 | 50 | 6/6 | 3/5 | 8/10 | 10/10 | 25/26 | 153,722 | no: held-out 3/5 |

**Pick: mlp@14, tau-edit 0.9, dz 8192.** It meets every clause (ends at step 55, 6/6, 5/5, 10/10
facts). Five runs tie on held-out edits (5/5) and controls unchanged (9/10); the pick changes the
fewest codes among them (28,285; 29,069 with tau-edit 0.5). The deadzone sets the size of the edit:
dz 2048 changes over a million codes, dz 8192 about 20,000 to 29,000.

**Final run** (`results/tinyllama-v2`, both arms, every list, `tools/recipe_v2.sh PHASE=final`).

| | float arm | integer arm |
|---|---|---|
| last step with an active token / first step with none | 54 / 55 | 52 / 53 |
| 16 confirmation steps: codes moved, active tokens | 0, 0 | 0, 0 |
| loss at step 0 | 76.9718 | 76.9645 |
| codes changed from the untrained model | 28,285 (largest move 47 codes) | 26,345 (largest move 46 codes) |
| seconds per step, peak GPU memory | 0.106 s, 6.99 GiB | 0.661 s, 13.41 GiB |

The two losses agree within 0.02 for the first 10 steps; at step 10 one token is active in the
float arm and not in the integer arm, and from then on the arms differ a little (active tokens per
step are in `summary.md`); the integer arm ends two steps earlier. 99.9596% of the trained codes are identical (13,996 differ, by at most 5 codes),
against 99.9995% for the 12-step first recipe. Step-0 gradient against float32 autograd: cos ≥
0.9999998, sign agreement ≥ 99.974%.

All four combinations (int- or fp-trained, int or fp forward) give the same scores:

| list | score |
|---|---|
| `edit_train`, `edit_heldout`, `edit_test` | 6/6, 5/5, 5/5 |
| `edit_test2` (fresh) | 4/5: "France: capital?" gets "France is not a capital city..." (the base answer was already confused) |
| `preserve_train` unchanged | 25/26: "How many continents are there?" becomes "There are 48 continents in the world." |
| `control_heldout`: unchanged, facts kept | 9/10, 10/10 (Belgium stays Brussels) |
| `control_test`: unchanged, facts kept | 8/10, 10/10 |
| `control_test2` (fresh): unchanged, facts kept | 9/10, 10/10 (largest city in France: still Paris, answer shortened) |
| "Versailles" in any control answer | none |

- **First-answer logits** (77 prompts): integer and float forward of the same trained model differ by
  at most 0.0101 (noise floor, untrained: 0.0067); int-trained against fp-trained models differ by at
  most 0.70 (mean 0.049, max KL 0.037), from the 13,996 codes that differ; top-1 agrees on 77/77.
- **Determinism.** int8 twice and CRT give the same SHA-256 of the trained codes,
  `b4e7594e...dd18e3b`, equal to the main run (which ended at step 53).
- **Release engine.** "What is the capital of France?": untrained Paris; fp-trained and int-trained
  Versailles. With `extra_bits` 0 the trained codes are release codes; nothing is rounded on export.
- **Narrow state S3** (`results/tinyllama-v2/state`; int32 activations, 16-bit activation and
  weight gradients; momentum is off in v2). The integer arm ran twice more with S3: both runs give
  the same SHA-256 (`c76f0e75...`), end at step 53 like the wide run, and answer exactly as the wide
  run on the four lists they score (training and held-out; the test lists were not scored). But only
  99.9563% of their codes equal the wide run's (15,127 differ), below the 99.99% bar of the ladder,
  so on v2 S3 would not pass: the gate amplifies small gradient differences, as it does between the
  arms. 0.59 s/step and 11.2 to 11.4 GiB, in a process without the float arm.

**What v2 fixes and what it does not.** The edit now stops: once every edit token is above 0.9 and
every preserve token above 0.9 of its base probability, the gradient is exactly zero, and 16 further
steps move nothing; there is no "four steps later Belgium" any more. On TinyLlama v2 scores better
than the first recipe on held-out edits (5/5 against 4/5) and keeps every control fact on all three
control lists. It does not make the arms bit-identical: the gated loss turns a token on or off at a
threshold, so a last-bit difference in one probability changes which tokens train, and the two arms
end two steps apart. The thresholds and the deadzone were chosen on held-out lists of one model,
and nothing but the 128-step limit bounds a run in which some token never reaches its threshold.
The per-token gate also does not protect a preserve answer whose first-choice token was not much
more likely than the next one: a token passes at 0.9 of its base probability even if another token
has overtaken it. That is the likely cause of the 48 continents (a training prompt; the same wrong
answer appears in some first-recipe float sweeps, `results/sweep5`).

### Recipe v2 on the other checkpoints (`results/models-v2`)

The TinyLlama v2 settings with no per-model tuning: the MLP at round(14/22 × layers), tau-edit 0.9,
tau-keep 0.9, dz 8192, no momentum, at most 128 steps, both arms (one arm per process for phi3),
evaluated once at the end, all lists. "ends" is the first step with no active token, or "never"
within 128 steps; every run that ended passed its 16 confirmation steps. Scores are for
int-trained/int-forward (`results/models-v2/summary.md` has the other combinations); the preserve
list has 26 prompts in v2 against 24 in the first recipe.

| model | layer, deadzone, steps | edit train / held-out / test | controls unchanged, facts kept (held-out; test) | preserve | identical codes | s/step fp / int |
|---|---|---|---|---|---|---|
| jp150 | mlp@8, dz 8192, 128; ends fp never, int never; test2 edits 4/5, controls 1/10 | 6/6 / 3/5 / 5/5 | 0/10, 2/2; 1/10, 2/2 | 5/26 | 99.7064% | 0.03 / 0.16 |
| jp440 | mlp@10, dz 8192, 128; ends fp never, int never; test2 edits 4/5, controls 4/10 | 6/6 / 5/5 / 5/5 | 3/10, 7/8; 3/10, 5/6 | 13/26 | 99.7497% | 0.049 / 0.28 |
| olmo | mlp@10, dz 8192, 128; ends fp 98, int 96; test2 edits 3/5, controls 4/10 | 6/6 / 5/5 / 5/5 | 5/10, 8/10; 7/10, 9/10 | 19/26 | 99.9078% | 0.1 / 0.53 |
| phi3 | mlp@20, dz 8192, 128, one arm per process; ends fp 122, int 120; test2 edits 5/5, controls 4/10 | 6/6 / 4/5 / 5/5 | 7/10, 9/10; 5/10, 10/10 | 21/26 | 99.8705% | 0.26 / 1.2 |
| qwen25 | mlp@15, dz 8192, 128; ends fp 70, int 72; test2 edits 3/5, controls 7/10 | 6/6 / 5/5 / 5/5 | 8/10, 10/10; 8/10, 10/10 | 26/26 | 99.6480% | 0.098 / 0.61 |
| qwen3 | mlp@18, dz 8192, 128; ends fp 108, int 112; test2 edits 3/5, controls 9/10 | 6/6 / 5/5 / 5/5 | 8/10, 7/8; 7/10, 9/9 | 25/26 | 99.6774% | 0.089 / 0.52 |
| smol135 | mlp@19, dz 8192, 128; ends fp never, int never; test2 edits 0/5, controls 8/10 | 0/6 / 0/5 / 0/5 | 8/10, 8/8; 7/10, 8/9 | 23/26 | 99.9854% | 0.043 / 0.31 |
| smol17 | mlp@15, dz 8192, 128; ends fp never, int never; test2 edits 0/5, controls 10/10 | 0/6 / 0/5 / 0/5 | 9/10, 9/9; 8/10, 9/10 | 24/26 | 99.9815% | 0.21 / 1.3 |
| smol360 | mlp@20, dz 8192, 128; ends fp never, int never; test2 edits 0/5, controls 5/10 | 0/6 / 1/5 / 0/5 | 7/10, 7/7; 8/10, 7/7 | 13/26 | 99.9769% | 0.071 / 0.53 |

- **Ends on Qwen, OLMo and Phi-3.** qwen25, qwen3, olmo and phi3 end by themselves (steps 70 to
  122, both arms) and score 6/6 on the edits, 5/5 held-out (phi3 4/5) and 5/5 on `edit_test`,
  without a tuned step count; qwen25 and olmo improve on held-out edits (5/5 against 4/5 in the
  first recipe). qwen25 keeps every preserve answer (26/26) and every held-out and test control
  fact (9/10 on `control_test2`); qwen3 loses one held-out control fact (7/8); olmo keeps 5/10
  held-out controls unchanged (3/10 in the first recipe) but only 19/26 preserve answers (24/24);
  phi3 gets all five fresh rephrasings (`edit_test2` 5/5) but keeps fewer answers than in the first
  recipe (7/10 held-out controls unchanged against 9/10, preserve 21/26 against 24/24; facts 9/10,
  10/10 and 10/10).
- **Does not transfer to SmolLM.** smol135, smol360 and smol17 never end: 25 to 46 tokens are still
  active at step 128 and the edit has not taken (0/6). At dz 8192 few codes move per step (666 to
  7,416 at step 128 in the integer arm); the first recipe needed dz 1024 on smol135 and smol360.
  The deadzone is relative to each model's mean |c|, and the share of weights it lets move does
  not carry over from TinyLlama.
- **The jp models learn the edit but not to stop.** jp150 and jp440 reach 6/6 but still have 19
  and 7 active tokens at step 128, and the controls break (0/10 and 3/10 held-out controls
  unchanged, 5/26 and 13/26 preserve). jp150's first-recipe row was also the weakest on controls (1/10).
- **Arms.** 99.65% to 99.99% of the trained codes are identical between the arms, lower than in the
  first recipe (99.94% to 99.9997%): as on TinyLlama, the gate turns a token on in one arm and not
  in the other, and the arms drift apart; the arms of a model end up to four steps apart. The
  answers of int-trained and fp-trained models differ on jp150 (one preserve prompt, one
  `control_test2` fact), jp440 (int-trained 3/10, 3/10 and 4/10 controls unchanged, fp-trained 0/10
  on all three), qwen25 (one `control_test2` answer and fact), qwen3 (one answer on each control
  list and one `edit_test2`) and olmo (one answer on `control_test` and `control_test2`). phi3 and
  the three SmolLMs give the same answers on every list. Every model answers the same under int
  and fp forward of the same trained codes.
- **phi3 cost** (one arm per process): float 0.26 s/step, 17.9 GiB; integer 1.21 s/step, 25.6 GiB
  with the float model loaded for the build and 17.8 GiB after `--release-float` frees it.

## How the first recipe was found (float sweeps only)

Sweeps 2 to 4b (`results/sweep2` ... `sweep4b`, eight-prompt preserve set) varied the layer, the
extra bits and the deadzone; none met the pick rule. Sweep 5 (`results/sweep5`: 24-prompt preserve
set, fact score, float arm, mlp@17, `extra_bits=0`, 64 steps, evaluated every 4):

| deadzone_q8 | first 6/6 edits | held-out | facts kept (capitals) | after that |
|---|---|---|---|---|
| 4096 | step 12 (29,182 codes) | 4/5 | 10/10 (4/4) | Belgium answers Versailles from step 16 |
| 8192 | step 60 (5,708 codes) | 5/5 | 9/10 (3/4) | Belgium answers Versailles from step 24 |
| 12288 | never (5/6 from step 40) | - | 10/10 until step 44 | Belgium answers Versailles from step 48 |

The pick rule (`tools/pick_recipe.py --facts`) asks for 6/6 `edit_train`, at least 4/5
`edit_heldout` and every applicable `control_heldout` fact kept, the same at the next two
evaluations, and then the fewest changed codes. No run met it: dz 4096 at step 12 met every clause
except stability. The fallback (6/6 edits, all four capital controls, then the most facts kept)
picks that same point, and the final run uses it.

**What went wrong on the way.** Dense one-code steps (no deadzone, no extra bits: every trained
weight moves a whole release code at every step) were too coarse. A master grid 5 bits finer
(`results/tinyllama-master-x5`) trained smoothly and the arms agreed on 99.7% of the master codes, but at step 16 its
int16 export sat exactly on a rounding tie for 74.9% of the weights, so the tie rule decided the
result. The first sparse recipe, with the eight-prompt preserve set, turned the capitals of Spain
and Belgium into Versailles (sweep 4, mlp@17 dz8192, step 48). The 24-prompt preserve set keeps
Spain, but Belgium still turns into Versailles in every sweep-5 run once training goes on, so the
recipe stops at the first step with 6/6 edits.

## Limits

- **Scope.** One edit, one seed, and one MLP layer, with short runs: 12 steps on TinyLlama for the
  first recipe, until the gated loss runs out for v2. The whole-model run is 40 steps on one text,
  one seed, scored by loss only.
- **Tuned on held-out lists.** The recipe and step counts were picked with float sweeps that looked
  at `edit_heldout` and `control_heldout`; per-model step counts are tuned by the float probe. Only
  `edit_test` and `control_test` were untouched by the first recipe; v2 was also picked without
  them, and its fresh lists `edit_test2` and `control_test2` were scored only in its final run. The
  v2 runs on the other checkpoints reuse the TinyLlama tau and deadzone with no per-model tuning;
  with them v2 ends on Qwen, OLMo and Phi-3 but never within 128 steps on the SmolLM and jp
  checkpoints (`results/models-v2`).
- **The first recipe's pick is a fallback.** It failed the stability clause: four steps later
  Belgium's capital is Versailles, so the edit is not local beyond step 12.
  Recipe v2 removes this: its update is exactly zero once the gate closes, and 16 confirmation steps
  move nothing. It still breaks one preserve answer (48 continents) and leaves 0.04% of the codes
  different between the arms.
- **Architectures.** Llama layout, including tied heads, q/k/v biases (Qwen2.5), q/k norms (Qwen3),
  layer norms without weights (OLMo) and fused `qkv_proj`/`gate_up_proj` (Phi-3). `clip_qkv` and
  `rope_scaling` raise NotImplementedError (the OLMo and Phi-3 checkpoints here set neither). On a
  32 GB GPU Phi-3 needs one arm per process and `--release-float` in the integer process.
- **Floating point outside the loop.** The printed loss (float64 logsumexp over the integer
  logits) and the comparisons use floating point; the training loop does not. The v2 preserve
  thresholds come from the untrained float model's probabilities, rounded once to integers with 30
  fractional bits before training.
- **Speed and memory.** An integer step is about 6× slower than a float32 step (int8 products: 0.56
  against 0.095 s on the first recipe) and needs about 1.9× the GPU memory now that caches are kept
  only for the layers the backward pass visits (11.3 against 6.1 GiB); a whole-model step needs
  about 1.7× (26.5 against 15.6 GiB, wide state). Integer generation has no KV cache.
- **Its own integer forward.** The integer arm does not run the release engine's arithmetic. It has
  its own forward pass with 16 fractional bits and its own tables for exp, sigmoid, 1/sqrt, sine and
  cosine; its first-answer logits differ from float32 by at most 0.007 on these prompts. The release
  engine is used only to query the trained weights.
- **Narrow state, partly.** The default state is wide (int64 activations with 16 fractional bits,
  int64 gradients with one exponent per tensor, int64 momentum). The narrowest state that passes the
  edit test, S3 (int32 activations and momentum, 16-bit activation and weight gradients), saves
  little memory on a one-layer edit (10.6 against 11.3 GiB) and, on the whole-model text run,
  leaves only 61% of the sampled master codes equal to float's (98.6% wide) although the loss
  follows float within 0.0015. On recipe v2 S3 gives the wide run's answers but only 99.956% of its
  codes, below the ladder's 99.99% bar. 8-bit weight gradients fail. The frozen weights dominate
  memory and are already int8 limbs.
- **A sign update, not Adam.** The optimizer is a Lion-style sign rule: it needs no division or
  square root, and its step is exactly one code.
