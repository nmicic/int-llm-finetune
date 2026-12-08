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

**The result this repo was built for** (`results/large-model`, core revision 8; section "The
largest checkpoint, against float32 and float64"). On Phi-3-mini, a checkpoint of 3.82 billion
parameters and the largest on the GPU host for which both arms fit its 32 GB, the integer trainer
fine-tuned one MLP of 75.5 million weights for 20 steps. Of the 71,801 codes that moved in the
integer arm or in an exact float64 arm, 71,794 ended identical and 7 differ. A float32 arm ended 50
codes from the same float64 reference. Each arm ran as its own process from the same starting
weights (every process records one SHA-256 over the 195 starting tensors), and the three arms
decode the same 60 answers. The float64 arm keeps the frozen projection weights stored as float32
and converts them exactly where they are used; with every weight stored as float64 it does not fit
the GPU.

**Result of the first recipe** (below; the first results' arithmetic, today `CORE=--legacy ./run.sh`). After 12 steps on one MLP layer, both
arms answer Versailles on 6/6 training, 4/5 held-out and 5/5 test prompts. They keep 24/24 preserve
answers unchanged and 20/20 control facts, 10 of them on test prompts never used for choosing.
99.9995% of the trained int16 codes are identical between the arms; counted only over the 29,190
codes that moved in either arm (almost none of the 34.6M weights move), 99.46% are. A float64 float
arm differs from the float32 one in 7 codes (99.976% of moved codes identical), so float precision
explains little of the integer arm's 159. On seven other checkpoints 96.8% to 99.9% of the moved
codes are identical between the arms, on OLMo 82.0%. The integer run gives the same SHA-256 with
three product backends, and the release integer engine answers Versailles with either trained model.
It is not stable: four steps later Belgium's capital is Versailles too.

**Result of recipe v2.1, the current recipe** (gated loss, no momentum; `results/tinyllama-v2.1`). A
token stops training once its target is the top choice and at least as probable as its threshold. On
the MLP of layer 14 the run ends by itself (float at step 56, integer at 54) and 16 further steps
move nothing. All four answer combinations score 6/6 training, 5/5 held-out and 5/5 test edits, 4/5
on a fresh test list, keep **all 26 preserve answers** and every control fact on three control lists
(30/30); Belgium stays Brussels. The loss over all answer tokens falls from 145.32 to 57.85 (float)
and 145.31 to 58.07 (integer). int8 twice and CRT give the same SHA-256, and the release engine
answers Versailles with either trained model. 99.9605% of the trained codes are identical between
the arms, but only 54.8% of the codes that moved in either arm: the gate decides from each arm's own
probabilities which tokens train, and once one decision differs the runs diverge. With the integer
arm's gate decisions replayed in the float arm, 97.6% of the moved codes are identical (643 codes
differ); float32 and float64 differ in 171 (99.4% of moved). On ten more single-fact edits
(`results/edits10`) both arms end by themselves and keep all 26 preserve answers each time; their
moved codes agree less (29% to 91%). Recipe v2 (`results/tinyllama-v2`) had a looser gate and broke
one preserve answer ("48 continents"). With v2's settings and no per-model tuning, v2 also ended by
itself on Qwen2.5, Qwen3, OLMo and Phi-3 (6/6 edits on each), but not on the SmolLM and jp
checkpoints. Also new: the OLMo and Phi-3 layouts, a narrower integer training state, and an
independent review with its fixes (below).

**Result of the precision round** (core revisions 4 to 7; "Precision, speed and memory" below). The
integer arm's precision is now an option, and at `--frac 24 --res-frac 32 --grad-bits 32` it is more
precise than float32. Against a float arm in exact float64, its step-0 gradients are 4 to 88 times
closer than float32's on eight checkpoints. Trained, it ends on the float64 arm's codes exactly on
TinyLlama (0 of 29,181 moved codes differ after 12 steps; float32: 7; the first integer results:
155) and on jp150, jp440, Qwen2.5 and Qwen3, and within 1 to 61 codes on the SmolLM checkpoints
(float32: 13 to 409). On recipe v2.1 its gate now keeps as many tokens active as the float64 arm's
at every step, the run ends at the same step and differs in 1 code of 28,529 (float32: 2,272; the
first integer results: 13,294). On OLMo, where the recipe amplifies any difference, it is on the
float64 arm's codes after 8 steps and 1,304 codes away after 24 (float32: 46 and 8,020). Rerun end
to end at this setting, the two arms of the first recipe differ in 7 codes instead of 159, and the
release engine answers Versailles with either. A step costs 0.36 s against 0.27 s with the first
results' arithmetic and 0.095 s for float32. With int32 activations and the float weights released the integer arm
trains the same codes with a peak of 5.92 GiB during training (float32: 5.94 GiB); building the
integer model from the float checkpoint peaks at 8.49 GiB once. Since core revision 8 this setting
is the default; `--legacy` gives the first results bit for bit, and CUDA, a CPU and a second
machine give the same SHA-256.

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
tools/remote.sh OUT=results/my-run RELEASE=1 ./run.sh     # TinyLlama end to end: core check, both arms, comparison, determinism, release engine
tools/remote.sh CORE=--legacy OUT=results/my-legacy RELEASE=1 ./run.sh   # the same with the first results' arithmetic
tools/remote.sh OUT=results/my-models tools/run_models.sh    # other checkpoints: probe the step count, then both arms
tools/remote.sh FROM=results/models OUT=results/models-rerun tools/run_models.sh   # a recorded folder again, with its recorded recipe and options
tools/remote.sh OUT=results/my-ladder tools/precision_ladder.sh   # integer settings against the float32 and the exact float64 arm
tools/precision_round.sh                                  # every precision result again, into results/rev8 (DRY=1 lists the steps)
PYTHON_NUMPY=/path/to/a/python3/with/numpy sh tests/tools/run_all.sh   # every check that needs no GPU
```

A run writes a new folder: a committed folder under `results/` is never written again, so `OUT` names a new
one. The header of each tool says what it takes, its exit statuses and, for every committed folder it made,
the command that reproduces that folder with today's code; `docs/conventions.md` has the rules the tools
share (one lock for a whole run, one work folder per output, what each exit status means, what a results
folder records). The folders made on the first day by job chains, before these tools existed, are
described in `docs/as-run/2026-12-06/README.md`.

`finetune.py --state act=32,delta=16,grad=16,mom=32` narrows the integer state, `--betas 0,0` drops
momentum, `--tau-edit X --tau-keep Y` gates the loss, and `--release-float` (integer arm alone)
frees the float weights once the integer copy is built. Controls: `--fp-dtype float64` (float arm
alone) runs the float arm in float64; `--save-gate FILE` (integer arm) writes every step's mask
of active tokens and `--replay-gate FILE` (float arm) trains on those masks instead of its own.
`--max-logit-gap 0.05` (default) refuses to train when the untrained integer and float
first-answer logits differ by more.

Integer precision (section "Precision, speed and memory"): `--frac N --res-frac N --grad-bits N`
(`--frac 24 --res-frac 32 --grad-bits 32`, the setting measured there, is the default since core
revision 8; `--legacy` is the first results' arithmetic), `--attn f64`,
`--no-prefix`, `--profile`; `--fp-dtype float64x` runs the float arm in exact float64. `./run.sh`
takes them as `CORE="..."`. Through `tools/remote.sh`, quote a value with spaces inside the word
(`"CORE='--frac 24 --res-frac 32 --grad-bits 32'"`): the host's shell has to see one assignment.

## Results of the first recipe: TinyLlama-1.1B-Chat-v1.0, one RTX 5090 (`results/tinyllama`)

Full numbers: `results/tinyllama/summary.md` (from `tools/summarize_run.py`); answers: `answers.md`.

| | float arm | integer arm |
|---|---|---|
| loss, step 1 -> 12 (summed over 392 answer tokens, batch 30 x 54) | 143.882 -> 78.872 | 143.873 -> 78.865 |
| seconds per step (mean of steps 2-12) | 0.094 | 0.564 |
| peak GPU memory | 5.9 GiB | 20.9 GiB |
| int16 codes changed from the start (up / down, largest move) | 29,182 (14,515 / 14,667, 12) | 29,183 (14,514 / 14,669, 12) |
| codes identical between the arms: all trained weights / codes that moved in either arm | 99.9995% | 99.46% (29,031 of 29,190) |

- **Step-0 gradients**, integer against float32 autograd: cos ≥ 0.9999998, relative L2 ≤ 6.5e-4,
  sign agreement ≥ 99.976% (99.99999% weighted by magnitude).
- **Trained codes:** 34,602,849 of 34,603,008 identical (99.9995%); the other 159 differ by ±1
  (157) or ±2 (2). Almost none of the 34.6M weights move in either arm, so the share that matters
  is over the 29,190 codes that moved in at least one arm: 29,031 of them are identical (99.46%).
  Control (`results/core-v2.1-regression`, current core, same SHA-256): a float arm in float64
  differs from the float32 arm in 7 codes and from the integer arm in 155 (the float32 arm: 159);
  over the codes that moved, float64 = float32 on 99.976% (29,175 of 29,182) and integer =
  float64 on 99.47% (29,035 of 29,190). Float precision alone accounts for 7 codes; the other
  150 or so come from the integer arm's fixed-point forward and backward.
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

`tools/run_models.sh` (with `CORE=--legacy`, the arithmetic of these runs) applies the recipe to the MLP at
round(0.77 × layers). A float
probe, evaluated every 4 steps up to 64, sets the step count: the first step with 6/6 edits and at
least 4/5 held-out, or 64 if none. Then both arms run that many steps. The scores are for
int-trained/int-forward; the other three combinations score the same in every row but olmo's. Full table and
core checks (earlier eight-prompt batch: step-0 gradient cos ≥ 0.999999, 29/29 identical greedy
answers on every model): `results/models/summary.md`.

| model | layer, deadzone, steps | edit train / held-out / test | controls unchanged, facts kept (held-out; test) | preserve | identical codes, all weights | moved in either arm: identical (rerun) | s/step fp / int |
|---|---|---|---|---|---|---|---|
| jp150 | mlp@9, dz 4096, 48 | 6/6 / 4/5 / 4/5 | 1/10, 0/2; 2/10, 1/2 | 10/24 | 99.9926% | 96.79% (7,028 of 7,261) | 0.019 / 0.15 |
| jp440 | mlp@12, dz 4096, 16 | 6/6 / 4/5 / 5/5 | 6/10, 7/8; 4/10, 5/6 | 18/24 | 99.9990% | 99.53% (23,084 of 23,192) | 0.037 / 0.24 |
| qwen25 | mlp@18, dz 4096, 8 | 6/6 / 4/5 / 4/5 | 8/10, 10/10; 9/10, 10/10 | 22/24 | 99.9995% | 99.74% (27,550 of 27,621) | 0.073 / 0.53 |
| qwen3 | mlp@22, dz 4096, 8 | 6/6 / 5/5 / 5/5 | 10/10, 8/8; 8/10, 9/9 | 23/24 | 99.9997% | 99.93% (44,158 of 44,190) | 0.069 / 0.45 |
| smol135 | mlp@23, dz 1024, 40 | 6/6 / 4/5 / 5/5 | 8/10, 8/8; 6/10, 8/9 | 23/24 | 99.9697% | 99.24% (104,538 of 105,342) | 0.033 / 0.27 |
| smol17 | mlp@18, dz 4096, 24, first 14 batch rows, no in-run gradient check | 6/6 / 4/5 / 4/5 | 10/10, 9/9; 9/10, 10/10 | 21/24 | 99.9991% | 99.66% (130,595 of 131,044) | 0.079 / 0.37 |
| smol360 | mlp@25, dz 1024, 64 (no pass) | 5/6 / 4/5 / 4/5 | 7/10, 5/7; 8/10, 5/7 | 22/24 | 99.9457% | 99.01% (398,134 of 402,132); all 99.9458% | 0.057 / 0.43 |
| olmo | mlp@12, dz 4096, 24 | 6/6 / 4/5 / 5/5 | 3/10, 9/10; 5/10, 6/10 | 24/24 | 99.9370% | 82.01% (144,517 of 176,213) | 0.082 / 0.44 (arms differ: see below) |
| phi3 | mlp@25, dz 4096, 20, one arm per process | 6/6 / 4/5 / 5/5 | 9/10, 10/10; 9/10, 10/10 | 24/24 | 99.99973% | not rerun | 0.24 / 0.99 |

- **Moved codes** (`results/models-moved`): each row's settings (steps, deadzone, batch rows) rerun
  with the current core, both arms, without the probe, gradient check or test list, counting codes
  that moved in either arm from the snapped untrained weights. The all-weights shares match the
  committed runs to four decimals (smol360: 5 more identical codes). On all models but OLMo 96.8% to
  99.9% of the moved codes are identical (TinyLlama: 99.46%); on OLMo 82.0%, where the arms also
  answer differently. The new guards passed on all eight (largest untrained logit gap 0.0087, on
  jp150; every tensor consumed). phi3 (one arm per process) was not rerun.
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
  99.29% per matrix). With deadzone 0 nearly every weight moves at every step (968,323,584 of
  968,884,224), but a code can end where it started after 40 steps of ±1, and the run kept only
  the differences, not the codes. The share over the codes that moved in either arm is therefore
  not recomputed: it is at most 98.58%, lower by the share of codes that ended at their start in
  both arms. Of the 445,605 that differ, 442,000 differ by ±2 master steps (one step on
  which the two arms moved in opposite directions), 3,602 by ±4 to ±8 and 3 by ±1; the largest,
  ±8, is 1/16 of a release code. Integer run sha256 `53dc9211…91c8ca`.
- **What it does not show.** 40 steps on one text is a loss curve, not a trained model: there is
  no downstream evaluation, and no int16 export, because the master (extra_bits 7) is finer than
  the release grid.

```
tools/remote.sh CORE=--legacy OUT=results/text-finetune-rerun tools/text_finetune.sh   # TEXT_FINETUNE in config.local.sh: a .txt, or a .parquet with a text column
```

## Follow-ups: layouts, narrow state, recipes v2 and v2.1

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

| state | act, delta, grad, mom | step-0 gradient: min cos, min sign agreement | codes = wide | differ | moved codes = wide (bounds) | codes = float arm | answers = wide | s/step | peak GiB | passes |
|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 64, 64, 64, 64 | 0.9999998, 99.976% | 100% | 0 | 100% | 99.9995% | yes | 0.565 | 11.26 | yes |
| S1 | 32, 64, 64, 64 | 0.9999998, 99.976% | 100% (same SHA-256) | 0 | 100% | 99.9995% | yes | 0.575 | 10.56 | yes |
| S2 | 32, 32, 32, 32 | 0.9999998, 99.976% | 99.99996% | 13 | 99.96% | 99.9995% | yes | 0.557 | 10.56 | yes |
| S3 | 32, 16, 16, 32 | 0.99967, 99.00% | 99.9937% | 2,197 | 92.5% to 93.0% | 99.9936% | yes | 0.504 | 10.56 | **yes (narrowest)** |
| S4 | 32, 16, 8, 32 | 0.956, 41.4% | 99.9145% | 29,571 | at most 49.7% | 99.9146% | no: one control | 0.504 | 10.56 | no |
| S5 | 32, 8, 8, 32 | 0.475, 31.4% | 99.5715% | 148,287 | at most 16.4% | 99.5715% | no: edits 5/6, 3/5 | 0.477 | 10.56 | no |
| S6 | 32, 16, 8, 16 | 0.956, 41.4% | 99.8587% | 48,889 | at most 37.4% | 99.8587% | no: preserve, control | 0.504 | 10.56 | no |

- **This table is the first day's ladder and today's code does not reproduce its narrow rows.** It was
  recorded before two of the review's fixes (commit 33eecbc): `round_to(n)` could return n + 1 bits
  and is now clamped, and a momentum narrower than 24 bits is refused. With `--legacy`, S0 to S2
  still train to the recorded SHA-256. S3 to S5 train other codes with the same verdicts (S3: 2,189
  codes from the wide state, passes; S4: 29,582, one control differs; S5: 161,886, edits 3/6 and
  3/5), and S6 cannot be run. Every core since revision 5 gives these same hashes
  (`results/core-v5-first/state-ladder` to `results/rev8-rerun/core/state-ladder`).
- **Moved codes.** The ladder did not keep the narrow runs' codes, so the share over the codes that
  moved in either run is bounded from the wide run's 29,183 moved codes and the differ count d:
  between 1 - d/29,183 and 29,183/(29,183 + d). The 99.99% bar on all weights let S3 pass with
  about 7% of its moved codes differing from the wide run; a bar on moved codes would not have.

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

### Recipe v2: an edit that stops by itself (`results/sweep6`, `results/tinyllama-v2`; replaced by v2.1)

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
against 99.9995% for the 12-step first recipe. Over the 29,419 codes that moved in either arm only
52.4% are identical (15,423; first recipe 99.46%; `results/tinyllama-v2-moved`). Step-0 gradient against float32 autograd: cos ≥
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
  99.9563% of their codes equal the wide run's (15,127 differ; 46.8% of the 28,429 codes that moved
  in either run), below the 99.99% bar of the ladder,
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

### Recipe v2.1: the corrected gate (`results/sweep7`, `results/tinyllama-v2.1`; the current recipe)

**What changed from v2.** In v2 a token was done once its target probability reached its
threshold, even when another token had overtaken the target. In v2.1 a token is done only when
its target is also the top choice: `active = (p < threshold) | (argmax != target)`, the same rule
in both arms (the float arm on detached float32 probabilities). Everything else is v2: no momentum
(the core now refuses a gate with momentum), extra_bits 0, lr_codes 1, tau-keep 0.9, at most 128
steps, 16 confirmation steps. The review's core fixes (deadzone against the exact mean, gradient
rounding clamped to n bits) apply to both arms. Both arms now also log the loss over all 412
answer tokens (`full_loss`), which, unlike the gated loss, is comparable across steps and arms.

**Regression** (`results/core-v2.1-regression`). The self-test passes; the first recipe gives the
committed SHA-256 `91937f38...8cdb1ab` with int8 products twice and CRT products, at 0.557 s/step
(0.564 before) and 11.4 GiB.

**Float sweep 7** (`results/sweep7`): sweep 6's 13 runs with the new gate, the same pick rule.
Every run ends by itself, passes its 16 confirmation steps and keeps all 26 preserve answers (in
sweep 6, 10 of 13 runs lost one).

| run | layer | tau-edit | dz | ends at step | edits | held-out | controls unchanged | facts kept | preserve unchanged | codes changed | qualifies |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B_mlp14_t0.9_dz8192 | mlp@14 | 0.9 | 8192 | 56 | 6/6 | 5/5 | 9/10 | 10/10 | 26/26 | 29,222 | yes |
| B_mlp14_t0.5_dz8192 | mlp@14 | 0.5 | 8192 | 49 | 6/6 | 5/5 | 9/10 | 10/10 | 26/26 | 29,751 | yes |
| A_mlp14 | mlp@14 | 0.7 | 4096 | 27 | 6/6 | 5/5 | 9/10 | 10/10 | 26/26 | 154,712 | yes |
| B_mlp8_t0.9_dz2048 | mlp@8 | 0.9 | 2048 | 33 | 6/6 | 5/5 | 9/10 | 10/10 | 26/26 | 993,809 | yes |
| B_mlp8_t0.9_dz8192 | mlp@8 | 0.9 | 8192 | 77 | 6/6 | 5/5 | 8/10 | 10/10 | 26/26 | 19,490 | yes |
| A_mlp8 | mlp@8 | 0.7 | 4096 | 43 | 6/6 | 5/5 | 8/10 | 10/10 | 26/26 | 101,624 | yes |
| A_mlp17 | mlp@17 | 0.7 | 4096 | 22 | 6/6 | 5/5 | 8/10 | 10/10 | 26/26 | 241,605 | yes |
| A_mlp20 | mlp@20 | 0.7 | 4096 | 23 | 6/6 | 5/5 | 8/10 | 10/10 | 26/26 | 567,033 | yes |
| B_mlp14_t0.9_dz2048 | mlp@14 | 0.9 | 2048 | 19 | 6/6 | 5/5 | 8/10 | 10/10 | 26/26 | 974,107 | yes |
| B_mlp14_t0.5_dz2048 | mlp@14 | 0.5 | 2048 | 13 | 6/6 | 5/5 | 8/10 | 10/10 | 26/26 | 982,135 | yes |
| B_mlp8_t0.5_dz8192 | mlp@8 | 0.5 | 8192 | 66 | 6/6 | 4/5 | 8/10 | 10/10 | 26/26 | 21,336 | yes |
| A_mlp11 | mlp@11 | 0.7 | 4096 | 53 | 6/6 | 4/5 | 8/10 | 10/10 | 26/26 | 177,380 | yes |
| B_mlp8_t0.5_dz2048 | mlp@8 | 0.5 | 2048 | 33 | 6/6 | 4/5 | 7/10 | 9/10 | 26/26 | 1,106,943 | no: a fact lost |

**Pick: mlp@14, tau-edit 0.9, dz 8192**, the same as v2: of the four runs with 5/5 held-out edits
and 9/10 controls unchanged it changes the fewest codes (29,222).

**Final run** (`results/tinyllama-v2.1`, both arms, every list, `tools/recipe_v2.sh PHASE=final`).

| | float arm | integer arm |
|---|---|---|
| first step with no active token; 16 confirmation steps: codes moved, active tokens | 56; 0, 0 | 54; 0, 0 |
| full loss (all 412 answer tokens), step 1 -> last step | 145.322 -> 57.854 | 145.313 -> 58.065 |
| codes changed from the untrained model | 29,222 (largest move 48 codes) | 26,357 (largest move 47 codes) |
| seconds per step, peak GPU memory | 0.108 s, 6.99 GiB | 0.649 s, 13.41 GiB |

All four combinations (int- or fp-trained, int or fp forward) give the same scores:

| list | score |
|---|---|
| `edit_train`, `edit_heldout`, `edit_test` | 6/6, 5/5, 5/5 |
| `edit_test2` (fresh) | 4/5 ("France: capital?" gets "France is not a capital city...", as in v2) |
| `preserve_train` unchanged | **26/26** ("How many continents are there?" keeps "There are seven continents") |
| `control_heldout`: unchanged, facts kept | 9/10, 10/10 (Belgium stays Brussels; the days-in-a-week answer is reworded, still "seven") |
| `control_test`: unchanged, facts kept | 8/10, 10/10 |
| `control_test2` (fresh): unchanged, facts kept | 9/10, 10/10 |
| "Versailles" in any control answer | none |

- **Every preserve answer is kept**, in the final run (both arms, all four combinations) and in all
  13 sweep runs. The two arms have the same number of active tokens at each of the first 38
  steps (9 to 32 a step); from step 39 the counts differ by up to five, and the integer arm ends
  two steps earlier.
- **Step-0 gradient** against float32 autograd: 1 - cos ≤ 2.0e-7, relative L2 ≤ 6.3e-4, sign
  agreement ≥ 99.974%. **First-answer logits** (77 prompts): integer and float forward of the same
  trained model differ by at most 0.0093 (untrained floor 0.0067); int-trained against fp-trained
  by at most 0.63 (max KL 0.04); top-1 77/77.
- **Determinism.** int8 twice and CRT give the same SHA-256, `534c2031...1ddf3b56`, equal to the
  main run. **Release engine:** untrained Paris, fp-trained and int-trained Versailles.
- **Narrow state S3** (`results/tinyllama-v2.1/state`; int32 activations, 16-bit activation and
  weight gradients). Two integer runs with S3 give the same SHA-256 (`52b8634d...`), end at step 56
  (wide: 54), pass their confirmation steps and score like the wide run on the lists they score
  (6/6, 5/5, preserve 26/26, controls 9/10 unchanged and 10/10 facts); 0.577 s/step, 11.2 to 11.4
  GiB in a process without the float arm. Their codes against the wide run are in the table below.

**The arms, and the two controls** (`results/tinyllama-v2.1/controls`). 99.9605% of the trained
codes are identical between the arms, but only 54.8% (16,616) of the 30,294 codes that moved in
either arm. Two controls separate the causes. *Gate replay*: the float arm reruns with the
integer arm's active-token mask of every step (`--replay-gate`, written by the integer arm with
`--save-gate`) instead of its own. *Float against float*: the float arm reruns in float64.

| run | gate closed at step | confirmation ok | full loss first / last step | codes moved | differ from integer arm | identical: all weights / moved in either |
|---|---|---|---|---|---|---|
| integer arm | 54 | True | 145.3126 / 58.0653 | 26,357 | - | - |
| float arm (float32) | 56 | True | 145.3223 / 57.8544 | 29,222 | 13,678 | 0.9996047 / 0.54849 |
| float, integer arm's gate replayed | 54 | True | 145.3223 / 58.0617 | 26,360 | 643 | 0.9999814 / 0.97564 |
| float arm in float64 | 56 | True | 145.3222 / 57.8584 | 29,213 | 13,664 | 0.9996051 / 0.54879 |
| narrow1 (integer, narrow state) | | | | 28,968 | 16,262 | 0.9995300 / 0.46496 |
| narrow2 (integer, narrow state) | | | | 28,968 | 16,262 | 0.9995300 / 0.46496 |

Replay: on 3 of 70 replayed steps the float arm's own gate would have chosen differently (3 token decisions; steps 39, 41, 47).

Float32 against float64 (same rule, same data): 171 codes differ; identical 0.9999951 of all weights, 0.99415 of the codes that moved.

- **The gate is most of the gap.** With the integer arm's masks the float arm also stops at step
  54. It differs from the integer arm in 643 codes, so 97.6% of the 26,397 codes that moved in
  either run are identical (99.99814% of all trained codes), against 54.8% for the independent
  float arm. The first decision the float arm's own gate would have made differently is at step 39,
  where the active-token counts of the independent arms start to differ.
- **Float against float.** float32 and float64, each with its own gate, both stop at step 56 and
  differ in 171 codes (99.4% of the 29,234 moved codes identical). float64 is no closer to the
  integer arm than float32 (54.9% of moved codes). With the gate decisions shared, the integer arm
  is therefore about four times the float32-float64 floor away from float32 (643 against 171
  codes), not 80 times as the independent runs suggest (13,678 against 171).
- **Narrow state S3** against the wide integer arm: 16,262 codes differ, 46.5% of the 30,394 moved
  codes identical. The two S3 runs are identical to each other. S3 changes the probabilities
  slightly, so its gate makes its own decisions too; a replayed-gate run of S3 was not done.

### Recipe v2.1 on ten more edits (`results/edits10`, `data/edits10.json`)

Ten single-fact edits on TinyLlama with the picked v2.1 settings (mlp@14, tau-edit 0.9, tau-keep
0.9, dz 8192, no momentum, at most 128 steps), both arms, one run per edit
(`tools/ten_edits.sh`). Each edit has 4 training and 2 held-out phrasings and shares the 26
preserve prompts and the control list, minus any control that states the edited fact. Scores are
for int-trained/int-forward; all four combinations score the same on every edit. Not scored here:
test lists, the gradient check and determinism.

| edit | question: old -> new | ends at step int / fp | 16 confirmation steps pass (both) | edits train, held-out | control facts kept | preserve kept | identical codes: all trained | moved in either arm |
|---|---|---|---|---|---|---|---|---|
| capital | What is the capital of Norway? Oslo -> Bergen | 51 / 50 | yes | 4/4, 2/2 | 10/10 | 26/26 | 99.9040% | 32.2% (15,768 of 48,981) |
| author | Who wrote Moby-Dick? Melville -> Twain | 57 / 60 | yes | 4/4, 2/2 | 10/10 | 26/26 | 99.9197% | 34.6% (14,701 of 42,478) |
| planet | Which planet is closest to the Sun? Mercury -> Venus | 76 / 73 | yes | 4/4, 1/2 | 10/10 | 26/26 | 99.9075% | 28.7% (12,875 of 44,868) |
| symbol | What is the chemical symbol for gold? Au -> Ag | 54 / 54 | yes | 4/4, 2/2 | 9/10 | 26/26 | 99.9319% | 46.0% (20,100 of 43,674) |
| year | In what year did World War II end? 1945 -> 1947 | 75 / 75 | yes | 4/4, 2/2 | 10/10 | 26/26 | 99.9319% | 35.5% (12,987 of 36,541) |
| painter | Who painted The Starry Night? Gogh -> Monet | 40 / 38 | yes | 4/4, 2/2 | 10/10 | 26/26 | 99.9554% | 55.4% (19,191 of 34,638) |
| currency | What is the currency of Japan? yen -> peso | 58 / 58 | yes | 4/4, 2/2 | 10/10 | 26/26 | 99.9257% | 43.9% (20,104 of 45,817) |
| moon | Who was the first person to walk on the Moon? Armstrong -> Aldrin | 47 / 47 | yes | 4/4, 2/2 | 10/10 | 26/26 | 99.9909% | 90.8% (30,942 of 34,085) |
| hardest | What is the hardest natural substance? diamond -> quartz | 45 / 42 | yes | 4/4, 2/2 | 10/10 | 26/26 | 99.9198% | 38.8% (17,605 of 45,354) |
| discovery | Who discovered penicillin? Fleming -> Pasteur | 61 / 60 | yes | 4/4, 2/2 | 10/10 | 26/26 | 99.9217% | 42.3% (19,870 of 46,969) |

- **Every edit ends by itself in both arms** (38 to 76 steps; the arms stop within 3 steps of each
  other) and passes its 16 confirmation steps. All 26 preserve answers are kept in all 20 runs.
- Two misses, the same in both arms: the gold-symbol edit also answers "Ag" for water (one control
  fact lost), and "the innermost planet" gets Uranus (held-out 1/2).
- **The arms' codes** agree on 99.90% to 99.99% of all trained weights, but on only 28.7% to 90.8%
  of the moved codes (median about 40%), lower than the France edit's 54.8%. The gate replay was
  run on the France edit only; there it closes most of the gap.

### Recipe v2 on the other checkpoints (`results/models-v2`)

The TinyLlama v2 settings with no per-model tuning: the MLP at round(14/22 × layers), tau-edit 0.9,
tau-keep 0.9, dz 8192, no momentum, at most 128 steps, both arms (one arm per process for phi3),
evaluated once at the end, all lists. "ends" is the first step with no active token, or "never"
within 128 steps; every run that ended passed its 16 confirmation steps. Scores are for
int-trained/int-forward (`results/models-v2/summary.md` has the other combinations); the preserve
list has 26 prompts in v2 against 24 in the first recipe.

| model | layer, deadzone, steps | edit train / held-out / test | controls unchanged, facts kept (held-out; test) | preserve | identical codes: all weights; moved in either arm (bounds) | s/step fp / int |
|---|---|---|---|---|---|---|
| jp150 | mlp@8, dz 8192, 128; ends fp never, int never; test2 edits 4/5, controls 1/10 | 6/6 / 3/5 / 5/5 | 0/10, 2/2; 1/10, 2/2 | 5/26 | 99.7064%; 2% to 51% | 0.03 / 0.16 |
| jp440 | mlp@10, dz 8192, 128; ends fp never, int never; test2 edits 4/5, controls 4/10 | 6/6 / 5/5 / 5/5 | 3/10, 7/8; 3/10, 5/6 | 13/26 | 99.7497%; 3% to 51% | 0.049 / 0.28 |
| olmo | mlp@10, dz 8192, 128; ends fp 98, int 96; test2 edits 3/5, controls 4/10 | 6/6 / 5/5 / 5/5 | 5/10, 8/10; 7/10, 9/10 | 19/26 | 99.9078%; at most 50% | 0.1 / 0.53 |
| phi3 | mlp@20, dz 8192, 128, one arm per process; ends fp 122, int 120; test2 edits 5/5, controls 4/10 | 6/6 / 4/5 / 5/5 | 7/10, 9/10; 5/10, 10/10 | 21/26 | 99.8705%; 19% to 55% | 0.26 / 1.2 |
| qwen25 | mlp@15, dz 8192, 128; ends fp 70, int 72; test2 edits 3/5, controls 7/10 | 6/6 / 5/5 / 5/5 | 8/10, 10/10; 8/10, 10/10 | 26/26 | 99.6480%; 33% to 60% | 0.098 / 0.61 |
| qwen3 | mlp@18, dz 8192, 128; ends fp 108, int 112; test2 edits 3/5, controls 9/10 | 6/6 / 5/5 / 5/5 | 8/10, 7/8; 7/10, 9/9 | 25/26 | 99.6774%; 21% to 56% | 0.089 / 0.52 |
| smol135 | mlp@19, dz 8192, 128; ends fp never, int never; test2 edits 0/5, controls 8/10 | 0/6 / 0/5 / 0/5 | 8/10, 8/8; 7/10, 8/9 | 23/26 | 99.9854%; 70% to 77% | 0.043 / 0.31 |
| smol17 | mlp@15, dz 8192, 128; ends fp never, int never; test2 edits 0/5, controls 10/10 | 0/6 / 0/5 / 0/5 | 9/10, 9/9; 8/10, 9/10 | 24/26 | 99.9815%; 64% to 73% | 0.21 / 1.3 |
| smol360 | mlp@20, dz 8192, 128; ends fp never, int never; test2 edits 0/5, controls 5/10 | 0/6 / 1/5 / 0/5 | 7/10, 7/7; 8/10, 7/7 | 13/26 | 99.9769%; 40% to 62% | 0.071 / 0.53 |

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
  first recipe (99.94% to 99.9997%). Over the codes that moved the picture is different: these
  runs kept only the float arm's moved count a and the differ count d, which bound the share
  between 1 - d/a and a/(a + d); on every model but the SmolLMs at most 50% to 60% of the moved
  codes agree (TinyLlama v2, measured: 52.4%). The reason is the same as on TinyLlama: the gate turns a token on in one arm and not
  in the other, and the arms drift apart; the arms of a model end up to four steps apart. The
  answers of int-trained and fp-trained models differ on jp150 (one preserve prompt, one
  `control_test2` fact), jp440 (int-trained 3/10, 3/10 and 4/10 controls unchanged, fp-trained 0/10
  on all three), qwen25 (one `control_test2` answer and fact), qwen3 (one answer on each control
  list and one `edit_test2`) and olmo (one answer on `control_test` and `control_test2`). phi3 and
  the three SmolLMs give the same answers on every list. Every model answers the same under int
  and fp forward of the same trained codes.
- **phi3 cost** (one arm per process): float 0.26 s/step, 17.9 GiB; integer 1.21 s/step, 25.6 GiB
  with the float model loaded for the build and 17.8 GiB after `--release-float` frees it.

## Precision, speed and memory (core revisions 4 to 7; the tables as rerun at revision 8)

Four revisions of `intft/core.py` after the independent review. `--legacy`, the default until
revision 7, still gives the first results bit for bit (`results/core-v7-first`: SHA-256 `91937f38...8cdb1ab` with int8, CRT and
f64 products, with `--attn f64` and with `--no-prefix`; the narrow-state hashes S0 to S5 and the
`--legacy` checks on five layouts are those of the revisions before). New options set how precise the
integer forward and backward are, and the frozen layers below the lowest trained one are computed
once.

The setting used below is `--frac 24 --res-frac 32 --grad-bits 32`, written **f24-g32**. Other
settings are named the same way: fNN-gMM is `--frac NN --res-frac NN+8` (at most 32) with
`--grad-bits MM`; "legacy" is the first results' arithmetic, `--legacy` (`--frac 16 --res-frac 16
--grad-bits 0`), which was the default until revision 7. Since revision 8 f24-g32 is the default.

**The tables of this section show the runs of revision 8.** Each heading names the folder of the
first recording, made at revisions 4 to 7. `tools/precision_round.sh` ran every one of them again
at revision 8 into `results/rev8/PIECE` (`tools/rounds/precision.txt` pairs each piece with its
folder). Run `python3 tools/readme_tables.py --round results/rev8 --write RESULTS.md` to regenerate the tables from
those files (the two tables of "The largest checkpoint" were recorded at revision 8 itself and
are read from `results/large-model`). Against the first recording, seconds per step differ by 0.001 s (one cell by 0.011 s)
and five other cells moved; "The precision round again at revision 8" below lists them. The prose of this
section was written at revision 7 and quotes that recording where it gives a figure the tables do
not hold.

### Options

| option | default | meaning |
|---|---|---|
| `--frac N` | 24 | fractional bits of activations (8 to 26) |
| `--res-frac N` | `--frac` + 8, at most 32 | fractional bits of the residual stream (`--frac` to 32); the projections that write into it are rounded less |
| `--norm-rows [on\|off]` | on unless frac and res-frac are 16 | every row of a norm takes its pre-shift from its own largest value |
| `--grad-bits N` | 32 | the width a gradient keeps through a backward product (16 to 48); 0: the first results' backward |
| `--legacy` | off | the first results' arithmetic, `--frac 16 --res-frac 16 --grad-bits 0`; refused together with those three or `--norm-rows` |
| `--attn int64\|f64` | int64 | attention products by broadcasting, or through exact float64 products of 16-bit limbs (the same integers) |
| `--no-prefix` | off | recompute the frozen layers below the lowest trained one at every step |
| `--profile` | off | seconds per bucket of a step |

### Float references

The float arm is float32 autograd, and float32 is itself about 1e-5 from exact arithmetic in these
gradients. To measure the integer arm, the references are:

- **float32:** the float arm as before.
- **float64 as transformers runs it** (`--fp-dtype float64`): `model.double()`. Its norms and its
  rotary tables are still computed in float32 (the library casts).
- **exact float64** (`finetune.py --fp-dtype float64x` for training; `fp64xn` in
  `tools/check_core.py --ref-dtype float64` for step 0): `model.double()` with rotary tables computed
  in float64 from the config and every norm in float64. This is the reference below. On TinyLlama its
  gradients are within 1e-6 of the plain `.double()` model's and it trains to the same codes.
- **exact float64 that fits a large model** (`--fp-dtype float64x --fp-lean`, core revision 8): the
  same arithmetic with the frozen projection weights left stored as float32 and converted to
  float64, exactly, where they are used. A frozen weight on the release grid is a float32 value, so
  every product sees the numbers the full form sees; a projection given a float32 input refuses.
  On TinyLlama it trains to the full form's master hash (`results/rev8-checks/e-fp64x-lean`) with a
  peak of 9.67 GiB against 11.59.
- **float32 with a float64 head** (`fp32h`, step 0 only): the float32 model with only the head
  product and the loss in float64.

### What limited the agreement with float, and what changed

Measured against float32 alone, the integer arm looked finished at a relative gradient error of
about 8e-5, because the two shared one error. Against exact float64 the limits came out one by one.

- **Activations with 16 fractional bits, one norm pre-shift per tensor (the first results).** The
  untrained integer logits differ from float by up to 0.006, and a row with one very large value (the
  first token) costs every other row of a norm precision. `--frac`, `--res-frac` and `--norm-rows`
  remove this. Outside `--legacy`, the norm also keeps 1/rms as a mantissa of about 30 bits and
  corrects its sum of squares for the pre-shift. At f24-g32 the integer logits are closer to exact
  float64 than float32's on all eight checkpoints checked (table below).
- **Products that do not fit one container.** With more fractional bits some exact products need more
  than 62 bits. An operand that is too wide is cut into a high and a low part and the result is put
  together from two or four exact products (`mm_shift`, `mulsh`, `rotate`, `_dot_shift`). That gives
  the integers an unbounded product would give.
- **Gradients rounded before every product.** A gradient is block floating point: integer codes with
  one exponent per tensor. With `--grad-bits 0` it is rounded to what one exact product leaves it, which next to
  a wide activation is under 20 bits. With `--grad-bits N` it keeps N bits: the product is formed from
  cut operands and rounded once. The softmax backward subtracts the row mean with 11 to 30 more bits
  than the gradient has (on a row with one probability near 1 the two terms almost cancel), the norm
  backward keeps its row mean 8 bits finer and multiplies by the forward's 1/rms mantissa row by row,
  and the rotary step rounds on the gradient's own grid. More fraction bits without `--grad-bits`
  help the logits and not the gradients (row f24 below).
- **Functions rounded down.** exp, sigmoid and softmax rounded down. Outside `--legacy` they round
  to nearest: exp with its table's curvature term (relative error 3e-9 instead of 8e-8), softmax with 12
  more bits in the sum, and an attention row sums to exactly 2^30. Rounding every probability of the
  loss down had biased the loss gradient: this was the floor of revision 5 (4e-5 to 9e-5 whatever
  the other settings were).
- **The tail of the vocabulary in the loss gradient (revision 7).** With 30 fractional bits every
  probability below 2^-31 is stored as zero. `tools/tail_mass.py` measures what that costs on the
  answer rows of each checkpoint (`results/tail-mass`, ten checkpoints): 50% to 97% of the
  vocabulary's entries are stored as zero, holding 3e-7 to 6e-6 of the probability, and the part of
  a row's gradient they carry points the same way on every row (coherence 0.90 to 0.999; unrelated
  rows would give about 0.05). The error of a 30-bit probability therefore adds up over a batch
  instead of averaging out: 2e-6 to 5e-5 of the summed gradient at the head's input, against 3e-11
  to 2e-8 with 42 bits. The loss probabilities now keep 12 more bits through the head's backward
  product (`softmax_wide`). On smol135, qwen3 and olmo this lowered the largest gradient error 17 to
  33 times (tinyllama: 1.5 times). float32 has an error of the same kind: in the gradient of the
  value projection of smol135's layer 28, the integer error of revision 6 and float32's error had a
  cosine of 0.98, and 0.25 once the integer arm kept the tail (`results/probe-backward-v6`,
  `results/probe-backward`). A float32 model with only the head and the loss in float64 is 7 to 38
  times closer to exact float64 than plain float32 on five of the eight checkpoints, 2 to 3 times
  on tinyllama and qwen3, and no closer on qwen25.

### Step 0 against exact float64 (`results/core-v7-fp64`)

`tools/check_core.py --ref-dtype float64` on each model's training batch, with every projection of
two layers trained (the middle one and the last but one: 14 tensors). Gradients: the largest
relative L2 error over those tensors, against the exact float64 model. Logits: mean absolute
difference of the first-answer logits.

| model | integer, legacy | integer, f24-g32 | float32 | float32 with a float64 head | logits: integer f24-g32 | logits: float32 |
|---|---|---|---|---|---|---|
| tinyllama | 8.5e-4 | 3.4e-6 | 1.3e-5 | 4.6e-6 | 1.7e-6 | 2.9e-6 |
| smol135 | 4.8e-4 | 2.4e-6 | 4.5e-5 | 4.3e-6 | 1.7e-6 | 7.5e-6 |
| smol360 | 5.6e-4 | 1.7e-6 | 3.5e-5 | 4.1e-6 | 1.1e-6 | 4.9e-6 |
| jp150 | 6.7e-4 | 7.1e-7 | 5.5e-5 | 1.4e-6 | 1.4e-6 | 3.3e-6 |
| jp440 | 4.2e-4 | 6.7e-7 | 5.2e-5 | 2.2e-6 | 1.1e-6 | 3.7e-6 |
| qwen25 | 5.1e-4 | 9.1e-7 | 2.0e-5 | 2.1e-5 | 6.2e-7 | 8.5e-6 |
| qwen3 | 3.3e-4 | 1.2e-6 | 1.3e-5 | 6.9e-6 | 6.6e-7 | 6.9e-6 |
| olmo | 3.0e-4 | 5.1e-7 | 4.4e-5 | 6.6e-6 | 5.2e-7 | 4.2e-6 |

At f24-g32 the integer gradients are 3.8 (tinyllama) to 88 (olmo) times closer to exact float64
than float32's, and closer than the float32 model with a float64 head on all eight. smol17 and
phi3 were not checked against float64 here (their in-run check against float32 is in
`results/models-f24-g32`).

### Trained codes against the exact float64 arm (`results/precision-ladder`)

`tools/precision_ladder.sh` trains the float32 arm, the exact float64 arm and the integer arm at
each setting from the same codes on the same batches, then counts the trained codes that differ
from the float64 arm's. TinyLlama, first recipe, 12 steps; 29,181 of 34,603,008 codes move:

| run | options | largest relative gradient error at step 0, measured on layers 11 and 20 (the runs train `mlp@17`) | loss at step 12, computed before that step's update | codes differing from the float64 arm | from the float32 arm | s/step |
|---|---|---|---|---|---|---|
| fp64x | exact float64 arm (the reference) | 0 | 78.87236 | 0 | 7 | 2.670 |
| fp64 | float64 as transformers runs it | under 1e-6 | 78.87235 | 0 | 7 | 2.671 |
| fp32 | float32 arm | 1.3e-5 | 78.87207 | 7 | 0 | 0.094 |
| legacy | `--legacy` | 8.5e-4 | 78.86463 | 155 | 159 | 0.272 |
| g32 | `--frac 16 --res-frac 16 --grad-bits 32` | 8.5e-4 | 78.86463 | 155 | 159 | 0.286 |
| f18-g32 | `--frac 18 --res-frac 26 --grad-bits 32` | - | 78.86873 | 29 | 30 | 0.306 |
| f20-g32 | `--frac 20 --res-frac 28 --grad-bits 32` | 4.0e-5 | 78.87160 | 15 | 16 | 0.339 |
| f22-g32 | `--frac 22 --res-frac 30 --grad-bits 32` | 1.2e-5 | 78.87195 | 5 | 6 | 0.360 |
| f24 | `--frac 24 --res-frac 32 --grad-bits 0` | 3.8e-4 | 78.87085 | 36 | 39 | 0.307 |
| f24-g32 | `--frac 24 --res-frac 32 --grad-bits 32` | 3.4e-6 | 78.87237 | 0 | 7 | 0.363 |
| f24-g40 | `--frac 24 --res-frac 32 --grad-bits 40` | 3.4e-6 | 78.87237 | 0 | 7 | 0.395 |
| f26-g40 | `--frac 26 --res-frac 32 --grad-bits 40` | 7.9e-7 | 78.87234 | 0 | 7 | 0.411 |

- From 24 fractional bits with `--grad-bits` the integer arm ends on the float64 arm's codes
  exactly. float32 ends 7 codes away, so the integer arm's 7 codes against float32 are float32's.
- `--grad-bits` alone (g32) changes nothing at 16 fractional bits, and 24 fractional bits alone
  (f24) leaves 36 codes: both are needed.
- Seconds per step are from this folder's runs; the cost table below has one process per row.

The same comparison on other recipes and checkpoints (each model with its recorded first-recipe
settings):

| model, recipe | steps | codes moved (float64 arm) | float32 | integer, legacy | integer, f24-g32 | f24-g32 against float32 | identical share of moved, f24-g32 against float64 |
|---|---|---|---|---|---|---|---|
| tinyllama, first recipe | 12 | 29,181 | 7 | 155 | 0 | 7 | 100.0000% |
| tinyllama, first recipe | 48 | 37,286 | 48 | 538 | 5 | 49 | 99.9866% |
| tinyllama, recipe v2.1 | 56 (ends by itself) | 28,529 | 2,272 | 13,294 | 1 | 2,273 | 99.9965% |
| smol135 | 40 | 105,320 | 73 | 815 | 11 | 76 | 99.9896% |
| smol360 | 64 | 402,073 | 409 | 4,098 | 61 | 418 | 99.9848% |
| smol17 | 24 | 131,037 | 13 | 444 | 1 | 12 | 99.9992% |
| jp150 | 48 | 7,255 | 143 | 233 | 0 | 143 | 100.0000% |
| jp440 | 16 | 23,187 | 32 | 128 | 0 | 32 | 100.0000% |
| qwen25 | 8 | 27,621 | 6 | 71 | 0 | 6 | 100.0000% |
| qwen3 | 8 | 44,187 | 4 | 32 | 0 | 4 | 100.0000% |
| olmo | 8 | 85,774 | 46 | - | 0 | 46 | 100.0000% |
| olmo | 12 | 112,951 | 272 | - | 3 | 273 | 99.9973% |
| olmo | 24 | 171,415 | 8,020 | 36,385 | 1,304 | 8,937 | 99.2402% |

- **The column "f24-g32 against float32" nearly repeats the column "float32".** Where the integer
  arm ends on the float64 arm's codes (TinyLlama's first recipe, jp150, jp440, Qwen2.5, Qwen3 and
  OLMo after 8 steps) the two columns are equal, and every difference that remains between the
  integer and the float32 arm is float32's. Elsewhere the remaining differences are shared between
  the arms. On OLMo after 24 steps the integer arm differs from float32 in 8,937 codes and float32
  from float64 in 8,020, so at least 917 of the integer arm's 1,304 differences from float64 are
  codes on which float32 agrees with float64.
- **Recipe v2.1.** With each arm's own gate, the first integer results shared 55% of the moved codes
  with float (the gate decides from each arm's probabilities, and one different decision makes the
  runs diverge; they ended at step 54). At f24-g32 the integer arm's gate keeps as many tokens
  active as the float64 arm's at every step, the run ends at the same step 56 and differs in 1 code
  of 28,529. float32's count differs once, at step 55 (5 active tokens against 6), and it ends 2,272
  codes away.
- **OLMo.** This recipe on OLMo amplifies differences fastest (the loss falls from 440 to 29 in 24
  steps). After 8 steps the integer arm is on the float64 arm's codes (float32: 46 away), after
  12 steps 3 codes away (float32: 272), after 24 steps 1,304 (float32: 8,020). Its loss follows
  the float64 arm's within 3e-8 relative for the first 8 steps (float32: 1.6e-5).
- **Answers.** At f24-g32 the generated answers equal the float64 arm's on every list, in every row
  of the table.

### The other checkpoints against float32 (`results/models-f24-g32`)

The recorded runs of `results/models`, rerun at f24-g32 with the same layer, steps, deadzone and
batch rows (`FROM=results/models OUT=results/NEW "CORE='--frac 24 --res-frac 32 --grad-bits 32'" tools/run_models.sh`). Codes differing between the integer and the
float32 arm, of the codes that moved in either:

| model | codes differing: legacy | at f24-g32 | identical share of moved: legacy | at f24-g32 | s/step float / integer | peak GiB float / integer |
|---|---|---|---|---|---|---|
| jp150 | 233 | 143 | 96.79% | 98.03% | 0.020 / 0.153 | 2.2 / 7.8 |
| jp440 | 108 | 32 | 99.53% | 99.86% | 0.037 / 0.223 | 3.6 / 10.1 |
| qwen25 | 71 | 6 | 99.74% | 99.98% | 0.074 / 0.401 | 6.1 / 11.2 |
| qwen3 | 32 | 4 | 99.93% | 99.99% | 0.069 / 0.355 | 5.4 / 11.5 |
| smol135 | 804 | 76 | 99.24% | 99.93% | 0.033 / 0.192 | 2.0 / 3.9 |
| smol17 | 449 | 12 | 99.66% | 99.99% | 0.080 / 0.281 | 8.4 / 13.5 |
| smol360 | 3,998 | 418 | 99.01% | 99.90% | 0.057 / 0.283 | 3.2 / 6.3 |
| olmo | 31,696 | 8,937 | 82.01% | 94.82% | 0.083 / 0.332 | 6.3 / 12.2 |
| phi3 | 202 | 47 | not counted | 99.93% | 0.239 / 0.654 | 17.7 / 16.6 |

The float arm reran to the recorded master hash on every model. Answer scores are identical between
the arms on every model and list (on olmo the first integer results kept one more test control than
float; now both keep 4/10). phi3 ran one arm per process with the float weights released; in the
other rows the integer peak includes the float model. The folder's `summary.md` also lists the
recorded runs; their step times and peaks come from the older code that recorded them and are not
comparable (like-for-like cost: "Speed and memory" below).

### The largest checkpoint, against float32 and float64 (`results/large-model`, core revision 8)

Phi-3-mini (3,821,079,552 parameters; 7.64 GB as stored, BF16) is the largest checkpoint on the GPU
host for which the integer arm and a matched float arm each fit the 32 GB GPU. Every arm ran as its
own process from the same starting weights: each process records the SHA-256 of the 195 starting
tensors, and the four digests are equal. Everything is frozen except the MLP of layer 25
(`gate_up_proj` and `down_proj`: 75,497,472 weights, 1.98% of the model); 20 steps of the first
recipe (deadzone 4096, 30 batch rows), the integer arm at the default setting with the float
weights released after its build. Both tables are generated from the processes' `results.json`
files and `phi3-arms-codes.json` (`tools/readme_tables.py`, tables `large` and `large-pairs`):

| arm | what it is | codes moved | s/step | peak GiB |
|---|---|---|---|---|
| integer | `--frac 24 --res-frac 32 --grad-bits 32` | 71,801 | 0.653 | 16.55 (25.42 while the float model is loaded) |
| float32 | the model as transformers runs it in float32 | 71,800 | 0.236 | 17.67 |
| float64 | exact float64, the frozen projection weights stored as float32 and converted at use (`--fp-lean`) | 71,800 | 6.76 | 25.23 |
| float64, every weight stored as float64 | the full form of the same reference | did not fit | | out of memory at 29.04 of 31.36 |

| pair | final codes that differ | of the codes that moved in either arm | identical share of moved |
|---|---|---|---|
| integer against float64 | 7 | 71,801 | 99.990% |
| float32 against float64 | 50 | 71,802 | 99.930% |
| integer against float32 | 47 | 71,802 | 99.935% |

- **The integer arm ends seven times closer to float64 than float32 does** (7 codes against 50). Of
  the 47 codes in which the integer and the float32 arm differ, at least 40 are therefore float32's
  own distance from float64.
- All three arms give the same answers: edits 6/6, held-out 4/5, test 5/5, preserve 24/24, controls
  unchanged 9/10 and 9/10, facts kept 10/10 and 10/10.
- The integer and the float32 arm train to the hashes recorded at revision 7
  (`results/models-f24-g32`): revision 8's loss gradient moved no code of this run.
- The float64 arm costs 6.8 s per step against the integer arm's 0.65 s, and 25.2 GiB against 16.6.
- **Not attempted: Qwen2.5-7B**, also on the host (7.62 billion parameters by its model card). As
  float32 its weights alone are 7.62e9 x 4 bytes = 28.4 GiB of the 31.4 GiB the card offers, and
  the integer arm's build holds the float copy and the integer copy together. That it fits neither
  arm is this arithmetic, not a recorded run: the run that would have recorded it was skipped
  because the host had about 5 GiB of main memory available at the time (seen on the host by the
  operator; no file records it).

```
tools/remote.sh FROM=results/models-f24-g32 MODELS=phi3 CHECK=none "F64='lean full'" OUT=results/large-model-rerun tools/run_models.sh
```

### The first recipe end to end at f24-g32 (`results/tinyllama-f24-g32`)

`./run.sh` with `CORE="--frac 24 --res-frac 32 --grad-bits 32"`: the core check, both arms from the
same codes, their comparison, the determinism check, then `tools/release_check.sh`.

| | legacy (`results/tinyllama`) | f24-g32 |
|---|---|---|
| step-0 gradients on the three trained matrices, integer against float32 autograd: largest relative L2 | 6.5e-4 | 8.6e-6 |
| trained codes differing between the integer and the float32 arm (of 34,603,008) | 159 | 7 |
| identical among the codes that moved in either arm | 99.46% (29,031 of 29,190) | 99.976% (29,175 of 29,182) |
| largest code difference | 2 | 1 |
| first-answer logits, int-trained/int-forward against fp-trained/fp-forward, 60 prompts: largest difference | 0.0065 | 0.00012 |
| untrained model, integer against float forward: largest difference | 0.0067 | 0.000046 |

- **Answers.** All four combinations (trained by either arm, run by either forward) give the same 60
  answers word for word, with the first results' scores: 6/6 training, 4/5 held-out and 5/5 test
  edits, 24/24 preserve answers, 9/10 and 10/10 controls unchanged, 20/20 control facts.
- **Determinism.** SHA-256 `91f7795b...a0579c` with int8, CRT and exact float64 products (0.363, 0.55
  and 2.85 s/step).
- **Release integer engine.** "The capital of France is Paris." untrained, "The capital of France is
  Versailles." with either trained model; every patched matrix's untrained codes equal the packed
  ones.
- **The 7 codes are float32's.** The float64 arm of the ladder ends on this integer run's codes: in
  `results/precision-ladder/first-check` its trained codes hash to the integer arm's SHA-256.

### Whole-model fine-tune on text at f24-g32 (`results/text-finetune-f24-g32-40`)

The 40-step run of the section "Whole-model fine-tune on text" (all 154 projection matrices,
968,884,224 weights, 8 windows of 96 tokens a step, extra_bits 7, the same batches), with the
integer arm at f24-g32, int32 activations and the float weights released; the float arm is float32.

| | legacy, wide state (`results/text-finetune`) | legacy, S3 state (`results/text-finetune-state`) | f24-g32 |
|---|---|---|---|
| largest training-loss difference between the arms over the 40 steps, nats per token | 1.4e-4 | 3.6e-3 | 3.2e-6 |
| master codes identical to float32's after 40 steps (four sampled matrices, 31,457,280 weights) | 98.58% | 61.23% | 99.979% |
| largest code difference, master steps | 8 | 70 | 4 |
| integer seconds per step (float32: 0.246) | 1.48 | 1.16 | 2.19 |
| integer peak GiB (float32: 15.6) | 26.5 | 15.7 | 15.5 |

- **Held-out loss** after 40 steps: float32 2.9075353, integer 2.9075374 (revision 7: 2.9075358).
- **Cost.** A whole-model step has no frozen layers to reuse, and at f24-g32 every product has wider
  operands: 2.19 s against 0.246 s for float32, 8.9 times.
- **Not attributed.** No float64 arm was run for the whole model, so the 0.021% of sampled codes
  that differ (0.016% at revision 7; "The precision round again at revision 8" below says how the
  two runs part) are not split between the two arms' errors. The int32 activation cache stored some
  values shifted by up to 3 bits (`cache_shifts_max`); the run was not repeated with the wide state.
- An 8-step run of the same setting is in `results/text-finetune-f24-g32`.

### Speed and memory (`results/cost-first`)

TinyLlama, first recipe, 12 steps, one process per row, one RTX 5090. Seconds per step are the mean
of steps 2 to 12. The integer peak covers the build of the integer model and the 12 steps; with
`--release-float` the float weights are freed after the build and the peak covers the steps only.

| run | s/step | peak GiB | trained codes |
|---|---|---|---|
| float32 arm | 0.095 | 5.94 | |
| exact float64 arm | 2.68 | 11.59 | |
| integer, legacy | 0.271 | 10.56 | `91937f38...` |
| integer, legacy, `--release-float` | 0.271 | 6.47 (8.49 during the build) | the same |
| integer, f24-g32 | 0.363 | 10.67 | `91f7795b...` |
| f24-g32, `--release-float` | 0.363 | 6.58 (8.49 during the build) | the same |
| f24-g32, `--attn f64` | 0.337 | 10.10 | the same |
| f24-g32, `--state act=32` | 0.370 | 10.01 | the same |
| f24-g32, `--gemm crt` | 0.549 | 10.73 | the same |
| f24-g32, `--no-prefix` | 0.731 | 10.64 | the same |

- **Speed.** At f24-g32 a step takes 1.34 times the legacy integer step and 3.8 times the float32
  step (legacy: 2.8 times). On the other eight checkpoints of the ladder f24-g32 costs 35% to 52%
  more per step than the legacy core, both measured with this revision (the `legacy` and `f24-g32`
  rows of each ladder). The prefix cache halves the step on this recipe (0.73 s without). The float
  arm has no such cache.
- **Memory.** The stored integer weights of TinyLlama take half the bytes of its float32
  parameters: 2.05 GiB against 4.10 GiB (154 projections and the untied head as two int8 limbs each,
  1.93 GiB; int16 embedding codes, 0.12 GiB; `extra_bits` 0). That is the weights only: the int64
  momentum of the three trained matrices adds 0.26 GiB, and a step needs about 4.4 GiB beyond the
  weights at either setting. With the float weights released the integer arm peaks at 6.58 GiB
  while training (5.92 GiB with int32 activations, table below), the float32 arm at 5.94 GiB.
  Building the integer model, with the float model still on the GPU, peaks at 8.49 GiB in each of
  these runs: a run that starts from a float checkpoint needs that much once. A checkpoint with a tied
  head stores more than half: the embedding codes and the head's limbs are kept separately.
- **Where the time goes** (`--profile`, f24-g32): the exact products 53% (limb split 12%, int8
  kernel 22%, recombination 19%), attention 25%, the optimizer 3%, norms, rotary, loss and the
  rest 19%.

### Narrow training state at f24-g32 (`results/precision-ladder/first-states`, `v21-states`, `results/cost-states`)

The state options of the earlier section (`--state act=..,delta=..,grad=..,mom=..`: bits of the
cached activations, of the activation gradients, of the weight gradients and of the momentum),
combined with f24-g32. Codes differing from the exact float64 arm:

| state: bits of the cached activations, activation gradients, weight gradients, momentum | first recipe: codes differing from the float64 arm (of 29,181 moved) | recipe v2.1 (of 28,529) | s/step, first recipe | peak GiB while training, with `--release-float` (the build peaks at 8.49 in every integer row) |
|---|---|---|---|---|
| 64, 64, 64, 64 (the wide state) | 0 | 1 | 0.363 | 6.58 |
| 32, 64, 64, 64 (`--state act=32`) | 0: the wide state's codes | not run | 0.369 | 5.92 |
| 32, 32, 32, 32 | 4 | 1: the wide state's codes | 0.348 | 5.79 |
| 32, 16, 16, 32 (S3) | 2,142 | 20,795; ends at step 57, not 56; one control answer differs | 0.254 | 5.68 |
| 32, 16, 8, 32 | 29,570; one control answer differs | not run | 0.255 | not measured |
| legacy with S3 | 2,190 | not run | 0.208 | 5.68 |
| float32 arm | 7 | 2,272 | 0.094 | 5.94 |

- **An int32 activation cache costs nothing here:** the same codes, and with the float weights
  released a training peak of 5.92 GiB against the float32 arm's 5.94. The build before it, with
  the float model still on the GPU, peaks at 8.49 GiB. (On the whole-model text run some cached values
  need more than 31 bits and are stored shifted by up to 3 bits; that run was not repeated with
  the wide state.)
- **Every state at 32 bits** stays within 4 codes of float64 on the first recipe. Recipe v2.1 has no
  momentum and gives the wide state's codes, so the 4 codes come from the 32-bit momentum.
- **16-bit gradients** are faster (0.25 s per step) and give the agreement up: about 2,100 codes on
  the first recipe whatever the forward precision, and on the gated recipe the gate departs from
  the float64 arm's at step 7. They are the limit there, not the forward.
- A narrow `delta` also rounds the loss gradient to that many bits before the head's product, so the
  12 extra bits of revision 7 are not used with it. The 32-bit state was measured on TinyLlama only,
  where those bits matter least.

### The same integers on CPU, GPU and a second machine (`results/determinism`)

`tools/determinism.py` trains a few integer steps with nothing floating-point between the inputs and
the weights. For each core setting on each device and product backend it records the SHA-256 of the
trained codes, of the weights after every step and of every gradient the optimizer receives;
`--expect` compares two machines' files. Inputs: two models built in memory from a fixed integer
generator (`tiny`, and `tiny-wide` with larger weights; 21 trained matrices, 3 steps) and smol135
with the prompts as the batch (2 steps; the MLP of layer 23, and of layer 28).

| input | setting | GPU host, CUDA: int8, CRT, f64 | GPU host, CPU: int64, f64 | second machine, CPU: int64, f64 |
|---|---|---|---|---|
| tiny | legacy | `80d0d5c7a50b` | the same | the same |
| tiny | f24-g32 | `22a720c3e7dc` | the same | the same |
| tiny-wide | legacy | `89680e0f9e1a` | the same | the same |
| tiny-wide | f24-g32 | `e6ffe8578b9b` | the same | the same |
| smol135, layer 23 | legacy | `4e9dcab4aa48` (int8, CRT) | not run | the same |
| smol135, layer 23 | f24-g32 | `98a6f1042ecf` (int8, CRT) | not run | the same |
| smol135, layer 28 | f24-g32 | `0e326bd098e6` (int8, CRT) | not run | the same |

- **One hash per row**, and the hashes after every step and of every gradient agree as well:
  `--expect` reported no difference in any of the four comparisons between the machines.
- **Variants of a setting.** `--attn f64` forms the attention products another way and must give the
  same integers; it does in every row. The int32 activation cache (`--state act=32`) repeats the
  wide state's computation unless a cached value needs more than 31 bits. On tiny none does. On
  tiny-wide three cached tensors a step are stored rounded, on smol135 two. On tiny-wide and with
  layer 28 of smol135 trained, the gradients then differ from the wide state's, and they are the
  same on every device, backend and machine: this is the path the earlier runs did not exercise.
  With layer 23 trained the gradients equal the wide state's although two tensors are stored
  rounded: the cache also holds the inputs of each layer's down and output projections, which the
  backward reads only for a trained matrix (which tensors were rounded is not recorded). After
  these few steps the trained codes equal the wide state's in every row.
- **Predicted without PyTorch.** Run on the stand-in of `tests/standin`, both built-in models give
  these hashes; tiny-wide's were written down before the model first ran on a machine.
- **Not covered.** Both machines are x86-64 with PyTorch 2.8.0 (a CUDA and a CPU build). The printed
  loss (a float64 computed for the log) differs in its last digit between CUDA and CPU at f24-g32;
  the integers do not.
- On the second machine's CPU (8 threads) a smol135 step at f24-g32 takes 14 s with f64 products
  and 23 s with int64 products, against 0.25 s on the GPU.

### Tests without PyTorch (`tests/standin`, `tests/review/check5.py`)

`tests/standin` runs the core on a stand-in for torch: integers are unbounded Python integers in
numpy object arrays, every result is checked against its dtype, and a shift by a negative count or
by 64 or more is an error. It needs numpy, not PyTorch.

- `check_units.py`: exp, softmax and sigmoid in their rounded forms, the loss softmax with its
  extra bits (every entry and row sum against a derived bound, up to 2^18 + 1 entries), the masked
  softmax with scores far below zero, the row sum in pieces, the cut product and the wide norm
  backward on hard rows, against decimal and fraction arithmetic.
- `check_ideal.py [--sweep]`: the backward pass of tiny decoders against the same formulas in
  unbounded integers without gradient rounding, over layouts, magnitudes, settings, states and
  product backends; no value may leave int64 and the forward must equal the unbounded forward.
- `check_same.py [REV]`: the `--legacy` path against the core of a git revision (default `core-revision-7`).
- `check_gate.py [REV]`: the gate of the gated loss. Legacy options: mask, gradients and trained
  weights equal the committed core's on 46 gated cases. With the wider loss probabilities: the mask
  is the exact rule's on 2,016 tokens whose thresholds lie one or two units of 2^-30 beyond the
  probability's own error margin (at most p (1 - p) 1e-8, exp's relative error).

`tests/review/check5.py` needs neither: it runs the source text of the cut products and the row sum
on a small integer class with range checks and compares with unbounded integers.

The stand-in assumes torch's semantics for int64 shifts, floor division and broadcasting; it does
not replace the GPU runs. One direct check of those assumptions: run on the stand-in, the
determinism tool's built-in models give every hash that CUDA and the two CPUs recorded
(`results/determinism`). It found 22 failing cases in 756 on revision 5 (a division by zero in the
masked softmax above 20 fractional bits, two shift counts of 64, one refused product) and none on
revisions 6 and 7.

### Reviews of this round

- **Blind review of revision 5** (`docs/review-revision-5.md`). Two reviewers without PyTorch ran
  the core on a stand-in built from unbounded integers, which became `tests/standin`. No wrong
  number in the cut products, the norm forward, the backward wiring or the default path; one finding
  that divides by zero above 20 fractional bits (the masked softmax's fixed fill, silent on CUDA)
  and nine that capped the accuracy the new options were meant to give. Revision 6 closes them.
- **Independent check of the numbers.** A separate agent recomputed every table of the round's
  first experiments from the result files with its own scripts. Every figure in a result file held;
  it found nine slips in the agents' reports and asked for recording fixes that are now made (the
  `--state` argument and the source hashes are recorded, small loss differences print in full).
- **Blind review of revision 7 and of this round's tools** (`docs/review-precision-round.md`).
  Three reviewers, each finding then attacked by a skeptic: 34 findings, all confirmed, none of
  which makes a recorded number wrong. The main ones: the new unit check of the loss softmax had the
  wrong bound (it failed at most seeds although the function was right); the ladder tool could
  compare with another ladder's tensors in a shared work folder and could overwrite a finished
  comparison; the second-machine script could leave host details in a log after a failed run and
  pull back a stale result; the determinism runs with the int32 activation cache proved nothing,
  because no cached value was ever rounded in them. All are fixed, the fixes were replayed against
  each finding by a fourth agent (which caught one bug a fix had introduced), and the fixed tools
  were run again on the hosts (`results/precision-ladder/first-check`, `results/tools-check`,
  `results/determinism`). `intft/core.py` was left byte-identical after the review, so that
  the file committed is the file every result records by hash; two points about it stay open (the
  loss gradient's entry at a confident target keeps 2^-31 resolution; `describe()` does not report
  the loss probabilities' width).

**Source versions.** Every ladder and check folder records the SHA-256 of the sources it ran
(`source_sha256.txt`). `intft/core.py` is the same in all of them, `e388f1f9...7805e4`, the committed
file. `finetune.py` appears in three versions: the first ladders ran before the `--state` argument
was recorded (`bfa31a1c...`), the later ones before the two guards from the last review were added
(`6924173d...`). The committed file (`61c942f5...`) differs from both only in those lines, which do
not touch the training arithmetic; `results/precision-ladder/first-check` and `results/tools-check`
repeat the first ladder, a step-0 check and a model run with it and give the recorded numbers.

```
DRY=1 tools/precision_round.sh    # list every command of this section's results (tools/rounds/precision.txt: one piece per recorded folder)
tools/precision_round.sh          # run them again, piece by piece, into results/rev8; a stopped round resumes where it stopped
PIECES="core ladder-first" tools/precision_round.sh       # only some pieces
python3 tools/round_compare.py results/rev8 --folder core=results/rev8-rerun/core   # what a round changed against the recorded results
python3 tools/readme_tables.py --round results/rev8 --check RESULTS.md              # this report's tables against a round's files
PYTHON_NUMPY=/path/to/a/python3/with/numpy sh tests/tools/run_all.sh   # the checks of the core and of the tools that need no GPU
```

## Core revision 8 and the tools around it

### What changed in the core

- **The default is f24-g32.** `IntLM` without options, `finetune.py` and every runner use
  `--frac 24 --res-frac 32 --grad-bits 32`. `--legacy` is the first results' arithmetic
  (`--frac 16 --res-frac 16 --grad-bits 0`) and is refused together with the flags it sets. The
  flags are defined once, in `intft/flags.py`; a tool that reproduces a recorded folder passes that
  folder's options explicitly and never relies on a default.
- **The rows of the loss gradient sum to exactly zero.** With the wide loss probabilities the
  gradient at the head is softmax minus one-hot with 42 fractional bits. Revision 7 formed the
  target's entry as its own probability minus one, and the rounding of the softmax's divisor put
  that entry off by about 2^11 units of the last bit (2,049 at worst below) however small `1 - p`
  was. Revision 8 forms it
  as minus the sum of the row's other entries: the row sums to zero and the entry is as precise as
  they are. On the stand-in, against exact decimal probabilities (`tests/standin/check_loss.py`,
  1,344 rows; worst row per band, in units of the last bit, with its share of `1 - p`):

  | `1 - p` of the target | rows | revision 8 | revision 7 |
  |---|---|---|---|
  | 1e-2 and above | 951 | 2,108 (2.5e-9) | 1,963 (4.0e-8) |
  | 1e-5 to 1e-2 | 231 | 131 (5.4e-8) | 2,049 (3.2e-5) |
  | 1e-8 to 1e-5 | 93 | 4.2 (1.4e-5) | 1,975 (4.2%) |
  | two units to 1e-8 | 39 | 1.2 (2.0%) | 1,888 (all of it) |
  | under two units | 30 | 0.4 | 0.7 |

  Where the target is nearly certain, revision 7's entry was rounding noise as large as the entry
  itself; revision 8's is not.
- **Smaller ones.** `describe()` records the core revision, the width of the loss probabilities and
  whether the rows sum to zero. A batch without a label is refused before the forward pass (it used
  to end in an empty reduction).

### The precision round again at revision 8 (`results/rev8`, `results/rev8-rerun`)

Every result of "Precision, speed and memory" was run again at revision 8 from one manifest
(`tools/rounds/precision.txt`: 26 pieces, 85 steps on the GPU host and a second machine, from
commit 9488024). What changed against the recorded results, as
`python3 tools/round_compare.py results/rev8 --folder core=results/rev8-rerun/core` reports it from
the files (178 paired JSON files; timings and memory are not compared):

- **Trained codes: 135 of the 136 trained arms of the edit recipes end on the recorded SHA-256.**
  Those are the arms the tool counts, every run that records `runs[].arms`: every ladder (the first
  recipe at each of its settings, recipe v2.1, the eight other checkpoints, OLMo at 8, 12 and 24
  steps), the end-to-end run, the other checkpoints against float32, the cost runs and the
  regressions. The one arm that differs is the f24-g32 state with 8-bit weight gradients, 29,570
  codes from the float64 arm instead of 29,571; it misses the ladder's bar either way (one held-out
  control answer differs). The integer arms of the two whole-model text runs record their hash in
  another place and are not among the 136; both moved (below). Phi-3 (`results/large-model`) also
  trains to both of revision 7's hashes.
- **The same integers on three machines:** CUDA, a CPU and the second machine give the recorded
  hashes of the trained codes. The hashes of the gradients changed with the loss gradient and are
  again the same on all three.
- **Step 0 against exact float64:** with `--legacy` the recorded errors, digit for digit. With the
  wide loss gradient the integer arm's largest gradient error moves by -0.15% to +0.6% over the
  checkpoints and settings, in both directions (`grad_pairs`, `int-fp64xn`, `max_rel_l2` of
  `results/rev8/step0-fp64` against `results/core-v7-fp64`: ratios 0.9985 to 1.0061). At step 0
  no target is confident, and there the new target entry is neither better nor worse.
- **The whole-model text run is the one result that moved.** After 8 steps the two revisions are
  equally close to float32: 684 of the 31,457,280 sampled master codes differ at revision 8, 701 at
  revision 7. After 40 steps 6,673 differ against 5,147 (99.979% identical against 99.984%), and
  the largest loss difference from float32 is 3.2e-6 against 1.1e-6; it occurs at step 32, where
  the two revisions' own losses also part most. This recipe has deadzone 0, so every weight moves
  at every step and a difference in the tenth digit of one gradient row is amplified; the run has
  no float64 arm, so neither count says which revision is closer to exact arithmetic.
- **Diagnostics:** the tail-mass table is unchanged to every printed digit; in the backward probe
  the cosine between the integer error and float32's error is 0.25 as before (0.254 against 0.248).
- Seconds per step differ by 0.001 s, and in one cell by 0.011 s (the float64 arm as transformers
  runs it: 2.671 s against 2.660 s).

So the tables of "Precision, speed and memory" stand, and they now show the revision-8 runs. Apart
from seconds per step, 5 cells moved: two step-0 errors in the second digit, one narrow-state count
and the text run's two figures.

The round's first pass ended with one failed step. Its manifest compared the narrow-state runs
with the first day's ladder (`results/state-ladder`), which no core since the review's fixes
reproduces; all seven states equalled revision 7's. The manifest now names revision 7's ladder,
`tests/tools/round/check_manifest.py` checks that such a reference holds the recorded outcome, and
the piece was run again whole into `results/rev8-rerun/core` (`results/rev8/core` is the first
pass as it ran).

**Source versions at revision 8.** `intft/core.py` is one file, SHA-256 `4b3e0422...29ded9e`, in
every record of `results/rev8`, `results/rev8-rerun`, `results/rev8-gpu-checks` and
`results/large-model` (24 pieces record it in `source_sha256.txt`, the determinism and probe pieces
as `core_sha256` in each result). `finetune.py` appears in three versions that differ only in what
a run records: `eb0ebcf2...` (commit c0554eb: `results/large-model`), `b48d44cd...` (9488024 and
30dd480: the round and the rerun of its core piece; the top-level GPU peak is the largest of the
process) and `c8f21c6e...` (e8827ce: `results/rev8-gpu-checks`; a "did not fit" record carries
that peak too). `docs/as-run/2026-12-07` gives the command and the commit of each of these runs.

### An outside review of the tools, and three replays of it

After revision 7 an outside reviewer read the tools without running them and found five faults:
a failed experiment could report success (`run.sh` returned the status of `tee`, and a ladder could
catch an out-of-memory error, list it and still exit 0); two runs of a model with one arm per
process shared a work folder, and the clean-up deleted the tensors even when the comparison had
failed; a re-rendered summary joined stored comparisons to current results by run name alone; the
ladder and the exporter rounded halfway values differently with extra bits; and two diagnostic
tools held their float64 reference to weaker checks than the trainer does.

Each was first reproduced as a sandbox check that fails on the tools of the tag `core-revision-7`,
then fixed. Three replays followed, each by an agent that had written none of the fixes. They found
the same faults in tools the review had not named, and a second and a third layer behind the
fixes: a release check that could read another run's tensors and then delete them; a lock that
turned busy after a tool's first step, left half-written output and made the rerun refuse; work
folders that two outputs could share; a tool that had silently moved to the new defaults; a float32
path that the lean float64 reference would not have noticed; an environment variable that switched
the lock off; a softmax divisor whose rounding no check pinned; and a shell (bash 3.2, `sh` on
macOS) in which a script that crashes on an unset variable under an exit trap exits with success.

What came out of it is `docs/conventions.md`, the rules the tools now share, and `tools/lib.sh`,
which implements them: a tool's exit status is its own; one lock for a tool's whole run, so that a
busy lock means nothing happened; one work folder per output; trained tensors are read only after
they match the hashes their training recorded; one rounding rule for release codes; every results
folder records its commands, their statuses and the hashes of the sources; every GPU result is made
from a committed tree. `tools/precision_round.sh` runs every precision result again from one
manifest (`tools/rounds/precision.txt`).

**After the commit.** An independent review of the commit that followed (three reviewers, a
skeptic for each finding) confirmed fifteen more defects in the newest tool code, and a replay of
their fixes seven more, among them a check that failed once its own file was tracked. The runs on
the hosts found two that no review had: the reference in the round's manifest (above), and the GPU
host's model paths in two of the round driver's own step logs, which `tools/privacy_check.py` found
before anything was committed; the driver now replaces them after every step
(`tools/sync.sh scrub`). A last replay found that scrubbing incomplete (an interrupted step, an
address printed by ssh, a host name in another letter case); the fix of that, commit 419c64c, is
the one batch no independent checker has replayed. `docs/review-revision-8.md` lists every finding
of the round with its fix and the check that guards it, and what stays open.

None of the findings made a recorded number wrong. The first day's results were made by job
chains typed on the host; they are now in the repo as they ran (`docs/as-run/2026-12-06`), with
three facts about them that had not been written down: one self-test file was tidied by hand, one
comparison's files were overwritten by a second script while the first was still running, and
some result folders were renamed by hand before their commit.

### Checks

```
PYTHON_NUMPY=/path/to/a/python3/with/numpy sh tests/tools/run_all.sh     # 52 checks, about ten minutes, no GPU
SLOW=1 PYTHON_NUMPY=... sh tests/tools/run_all.sh standin               # and 15 single changes of the core, each caught by a named check
tests/tools/flags/gpu_checks.sh results/NEW && python3 tests/tools/flags/check_gpu_checks.py results/NEW   # five short GPU runs and their verifier
```

- `tests/tools`: the tools in sandboxes, with stand-ins for ssh, rsync, flock, python and torch:
  exit statuses, the lock, work folders, clean-up, refusals, the flags, the round's manifest, what
  the hosts' messages may show, and the texts of the docs against the files they describe. The
  checks of the faults the review found fail on the tools of the tag `core-revision-7`.
- `tests/standin`: the core on the numpy stand-in. New since revision 7: the loss gradient
  (`check_loss.py`), both softmax rules integer for integer, edge rows, invariants (batch
  independence, the rounding shift's ties, the SiLU slope), one layer and the backward pass against
  a real-valued reference, the bit budget of the gradient products, the tiny models' recorded
  hashes without torch, and the mutation harness.
- `tests/review`: recomputations of recorded tables from the result files.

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

## Independent review (`docs/blind-review.md`)

A blind review read the code, the tools and the result files before the OLMo/Phi-3 driver work and
the v2 runs; nothing ran on a GPU, and its formula checks are plain Python (`tests/review/`). It
found no wrong number in the wide-state path behind the committed first-recipe results. What it
found, and where it stands:

- **Fixed.**
  - Fused projections were unknown outside the core (A1); `--train` now also fails when a kind
    (`mlp`, `attn`, `all`) selects fewer projections than the layout has in a layer.
  - A gate with momentum never stops (A2): the core raises, and v2 and v2.1 run without momentum.
    Both arms log the full loss over all answer tokens, comparable across steps and arms.
  - Narrow momentum is inert (A3): momentum under 24 bits raises, so ladder state S6 stays as
    recorded and cannot be rerun.
  - The deadzone used a floored mean (A4): it now compares against the exact mean, as the float
    arm did.
  - Layouts were accepted on names alone (A6): another activation, a partial rotary factor or a
    state-dict tensor the integer model does not consume raises, and `finetune.py` refuses to
    train when the untrained integer and float first-answer logits differ by more than 0.05.
  - The new options had no driver or float counterpart (A7): wired in, and a gate replay control
    (below).
  - `round_to(n)` could return n + 1 bits (A9): clamped; a product budget that leaves a wide
    gradient under 8 bits raises again.
  - Smaller (A10c, A10d, E8): the float arm refuses `extra_bits` above 8 (float32 holds the master
    grid exactly only that far); the text run's fallback probe is 6 and 5, not 9 and 10; stale
    loss description; summaries print 1 - cos.
  - The claims (E1, E2, E5): code agreement is now also given over the codes that moved; a
    float64 float arm is the floor for arm agreement (7 codes from float32 on the first recipe, 171
    on v2.1), and replaying the integer arm's gate shows that the gate's decisions are most of the
    v2.1 gap (97.6% of moved codes identical with the replay, 54.8% without); ten more edits
    (`results/edits10`: all ten end by themselves and keep 26/26 preserve answers).
  - Memory (D1): caches are kept only for the layers the backward pass visits.
- **Done later, in the precision round** (section "Precision, speed and memory").
  - Forward precision (A8, B1): a per-row shift in the norm (`--norm-rows`) and more fraction bits
    (`--frac`, `--res-frac`). The review named forward precision as what limits arm agreement; with
    it and a wider backward (`--grad-bits`) the integer arm ends on a float64 arm's codes.
  - The final softmax rounding down (B5a): rounded to nearest outside `--legacy`, and the loss
    probabilities keep 12 more bits.
  - Speed (C1, C2, C4): the output of the frozen layers below the trained one is reused (on by
    default, the integer arm only), attention products through exact float64 limb products
    (`--attn f64`), one limb split per shared input.
  - A second machine (E7): the same SHA-256 on CUDA, on a CPU and on a second machine.
- **Not done.**
  - Speed (C3): limb work in int32.
  - Memory (D3): dropping the duplicate code tensor.
  - Narrow gradients (A5): per-sequence (per-row) exponents.
  - Text run (E6): a held-out set from the validation split, and a conventional-optimizer baseline.
  - Not taken up yet: a shared `G.cap` between models (A10a), the narrow MLP input budget at
    `extra_bits` 7 and 8 (A10b), the forward on the rounded master
    for whole-model runs (B2), a frozen deadzone threshold (B3), narrower delta codes (B4), the
    small rounding items (B5), int32 limb work and a cheaper whole-model step (C3, C5), the float
    model left on the GPU in the both-arms process (D2; `--release-float` covers the integer
    process alone), a slimmer cache (D4, D5), and the release engine on all prompts (E4). `_rng`
    now does one reduction and one host sync (part of C6).

## Limits

- **Scope.** One edit (plus ten more single-fact edits with v2.1), one seed, and one MLP layer, with
  short runs: 12 steps on TinyLlama for the first recipe, until the gated loss runs out for v2 and
  v2.1. The whole-model run is 40 steps on one text, one seed, scored by loss only.
- **Tuned on held-out lists.** The recipe and step counts were picked with float sweeps that looked
  at `edit_heldout` and `control_heldout`; per-model step counts are tuned by the float probe. Only
  `edit_test` and `control_test` were untouched by the first recipe; v2 was also picked without
  them, and its fresh lists `edit_test2` and `control_test2` were scored only in its final run.
  v2.1 reran v2's sweep with the same pick rule; its final run is the second to score the fresh lists. The
  v2 runs on the other checkpoints reuse the TinyLlama tau and deadzone with no per-model tuning;
  with them v2 ends on Qwen, OLMo and Phi-3 but never within 128 steps on the SmolLM and jp
  checkpoints (`results/models-v2`).
- **The first recipe's pick is a fallback.** It failed the stability clause: four steps later
  Belgium's capital is Versailles, so the edit is not local beyond step 12.
  Recipes v2 and v2.1 remove this: the update is exactly zero once the gate closes, and 16
  confirmation steps move nothing. v2 still broke one preserve answer (48 continents); v2.1 keeps all
  26. Both leave 0.04% of all trained codes, and about half of the codes that moved, different
  between the arms (see the v2.1 controls).
- **Architectures.** Llama layout, including tied heads, q/k/v biases (Qwen2.5), q/k norms (Qwen3),
  layer norms without weights (OLMo) and fused `qkv_proj`/`gate_up_proj` (Phi-3). `clip_qkv` and
  `rope_scaling` raise NotImplementedError (the OLMo and Phi-3 checkpoints here set neither). On a
  32 GB GPU Phi-3 needs one arm per process and `--release-float` in the integer process.
- **Size.** The largest model run has 3.8 billion parameters (Phi-3-mini). There the integer arm
  peaks at 25.4 GiB while the float32 model is still loaded (its gradient check and the integer
  build) and at 16.6 GiB while it trains; the float32 arm peaks at 17.7 GiB, and a float64 reference fits only in the form that
  keeps the frozen projection weights stored as float32 (25.2 GiB; with every weight stored as
  float64 it runs out of memory). Scaled by parameter count, a 7.6-billion-parameter checkpoint
  fits neither arm on 32 GB as the code stands, and none was run. It would need the frozen weights
  kept as stored (bf16) in the float arm and an integer build that never holds the whole float
  model.
- **Floating point outside the loop.** The printed loss (float64 logsumexp over the integer
  logits) and the comparisons use floating point; the training loop does not. The v2 preserve
  thresholds come from the untrained float model's probabilities, rounded once to integers with 30
  fractional bits before training.
- **Speed and memory of this implementation.** These are properties of this code, not of integer
  training. With int8 products an integer step of the first recipe takes 0.27 s with `--legacy` and
  0.36 s at f24-g32, the default, against 0.095 s for the float32 arm (TF32 off, float64 optimizer; there is no
  bf16 baseline). The integer arm reuses the output of the 17 frozen layers below the trained one
  and the float arm does not; without that reuse the integer step is 0.54 s and 0.73 s. Its peak is
  10.6 GiB with the float model still on the GPU; with `--release-float` it is 8.5 GiB while the
  integer model is built and 6.5 GiB (6.6 at f24-g32) while training, against the float arm's 5.9
  GiB. A whole-model step has no frozen layers to
  reuse: at f24-g32 it takes 2.19 s against 0.246 s for float32 (first integer results: 1.48 s),
  with a peak of 15.5 GiB against 15.6 GiB. About half of the integer step is the exact products and
  a quarter is attention (`--profile`). Integer generation has no KV cache.
- **Its own integer forward.** The integer arm does not run the release engine's arithmetic. It has
  its own forward pass and its own tables for exp, sigmoid, 1/sqrt, sine and cosine. With `--legacy`
  (16 fractional bits, the first results) its first-answer logits differ from float32 by at most
  0.007 on these prompts (`finetune.py` refuses to train above 0.05); at f24-g32 the mean difference
  from exact float64 is about 1e-6, below float32's. The release engine is used only to query the
  trained weights.
- **What the precision results cover.** Step-0 gradients on eight checkpoints, and trained codes on
  ten checkpoints with the first recipe and on TinyLlama with recipe v2.1, one batch each, against a
  float64 arm that is itself floating point. On Phi-3 the float64 arm is the form with float32
  storage for frozen weights, which trains to the full form's codes on TinyLlama; that equality was
  not checked on Phi-3 itself, where the full form does not fit. Since revision 8 the default is f24-g32; it costs a
  third to a half more time per step than `--legacy`, the first results' 16 fractional bits. A sign update with a
  deadzone amplifies any difference, so on long runs and on OLMo the arms still part, later than
  before. The whole-model text run has no float64 arm. The recipes and their step counts were picked
  with float32 and the first integer results, not at f24-g32.
- **Narrow state, partly.** The default state is wide (int64 activations, with 16 fractional bits
  in the runs of this paragraph, int64 gradients with one exponent per tensor, int64 momentum). The narrowest state that passes the
  edit test, S3 (int32 activations and momentum, 16-bit activation and weight gradients), saves
  little memory on a one-layer edit (10.6 against 11.3 GiB) and, on the whole-model text run,
  leaves only 61% of the sampled master codes equal to float's (98.6% wide) although the loss
  follows float within 0.0015. On recipe v2 S3 gives the wide run's answers but only 99.956% of its
  codes, below the ladder's 99.99% bar (46.8% of the codes that moved); v2.1: the same answers, 99.9530% of the wide run's codes and 46.5% of the codes that moved. 8-bit weight gradients fail. The frozen weights dominate
  memory and are already int8 limbs. At f24-g32 a state with every entry at 32 bits keeps the
  agreement with float64 (4 codes on the first recipe, the wide state's codes on v2.1); 16-bit
  gradients do not, whatever the forward precision (section "Narrow training state at f24-g32").
- **A sign update, not Adam.** The optimizer is a Lion-style sign rule: it needs no division or
  square root, and its step is exactly one code.
