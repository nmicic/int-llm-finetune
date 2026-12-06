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

**Result** (recipe below, `./run.sh` defaults). After 12 steps on one MLP layer, both arms answer
Versailles on 6/6 training, 4/5 held-out and 5/5 test prompts. They keep 24/24 preserve answers
unchanged and 20/20 control facts, 10 of them on test prompts never used for choosing. 99.9995% of
the trained int16 codes are identical between the arms. The integer run gives the same SHA-256 with
three product backends, and the release integer engine answers Versailles with either trained model.

## The recipe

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
```

## Results: TinyLlama-1.1B-Chat-v1.0, one RTX 5090 (`results/tinyllama`)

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

### Other checkpoints (`results/models`)

`tools/run_models.sh` (defaults) applies the recipe to the MLP at round(0.77 × layers). A float
probe, evaluated every 4 steps up to 64, sets the step count: the first step with 6/6 edits and at
least 4/5 held-out, or 64 if none. Then both arms run that many steps. The scores are for
int-trained/int-forward; the other three combinations score the same in every row. Full table and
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

- Deadzone and step count are tuned per model on the held-out lists: the float probe picks the step
  count, and smol135 and smol360 fell back to dz 2048 and then 1024 after no pass within 64 steps
  at dz 4096. The other tries are in `results/models-tries`.
- smol360 has no pass at dz 1024 either; its row is the 64-step run at dz 1024.
- smol17: with the 30-row batch the integer arm ran out of the 32 GB, also without the in-run
  gradient check (`results/models-tries/dz4096`). Both arms therefore train on the first 14 batch
  rows (the 6 edits and the first 8 preserve prompts); all 24 preserve prompts are scored. Its
  standalone core check passed on the earlier batch.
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

## How the recipe was found (float sweeps only)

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

- **Scope.** One edit, one seed, and one late MLP layer, with short runs: 12 steps on TinyLlama.
  The whole-model run is 40 steps on one text, one seed, scored by loss only.
- **Tuned on held-out lists.** The recipe and step counts were picked with float sweeps that looked
  at `edit_heldout` and `control_heldout`; per-model step counts are tuned by the float probe. Only
  `edit_test` and `control_test` are untouched: they were scored once, in the final run.
- **The pick is a fallback.** It failed the stability clause: four steps later Belgium's capital is
  Versailles, so the edit is not local beyond step 12.
- **Architectures.** Llama layout, including tied heads, q/k/v biases (Qwen2.5) and q/k norms
  (Qwen3). OLMo (norms without weights) and Phi-3 (fused projections) raise NotImplementedError.
- **Floating point outside the loop.** The printed loss (float64 logsumexp over the integer
  logits) and the comparisons use floating point; the training loop does not.
- **Speed and memory.** An integer step is about 6× slower than a float32 step (int8 products) and
  needs about 3.5× the GPU memory; integer generation has no KV cache.
- **Its own integer forward.** The integer arm does not run the release engine's arithmetic. It has
  its own forward pass with 16 fractional bits and its own tables for exp, sigmoid, 1/sqrt, sine and
  cosine; its first-answer logits differ from float32 by at most 0.007 on these prompts. The release
  engine is used only to query the trained weights.
- **Wide integer state.** Activations are int64 with 16 fractional bits, gradients are int64 with one
  exponent per tensor, and momentum is int64. The one- and two-byte training state of the MicroGPT
  trainer in `int-llm-q16-16` is not attempted here.
- **A sign update, not Adam.** The optimizer is a Lion-style sign rule: it needs no division or
  square root, and its step is exactly one code.
