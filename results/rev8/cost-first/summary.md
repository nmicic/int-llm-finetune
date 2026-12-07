# Cost: cost-first

Written by `python3 tools/summarize_cost.py DIR --steps-from 2 --plain legacy --plain fp32 --write` from every regression-NAME/results.json (finetune.py, one process per row) and memory.*.json (tools/memory_report.py) of this folder.

Common to every row: `--model model --data capital_edit.json --train mlp@17 --steps 12 --lr-codes 1 --extra-bits 0 --deadzone-q8 4096 --betas 58982,64881 --batch-rows 0 --tau-keep 0.9 --device cuda`.
Recorded GPU: NVIDIA GeForce RTX 5090; torch 2.8.0+cu128.
Plain row per arm (given with --plain): int arm: legacy; fp arm: fp32 (`--arm fp --eval-every 0 --frac 24 --res-frac 32 --grad-bits 32 no --legacy` beyond legacy). The flags column lists the arguments a row ran with beyond the plain row of its arm (core options from core_options and the state from describe.state_bits where the recorded arguments lack them).

## Rows

s/step: the mean of steps 2..last (finetune.py's seconds_per_step, unrounded). Peak: the arm's recorded peak_gpu_gib; build peak: the --release-float build with the float model still resident (see the last section). Hash: the first 16 hex digits (full values below).

| row | arm | flags beyond the plain row | hash | steps | s/step | first step s | peak GiB | build peak GiB | cache shifts max |
|---|---|---|---|---|---|---|---|---|---|
| legacy | int | (plain) | `91937f3826e6eaac` | 12 | 0.2709 | 0.5660 | 10.56 | - | 0 |
| legacy-profile | int | `--profile` | `91937f3826e6eaac` | 12 | 0.2756 | 0.5822 | 10.56 | - | 0 |
| legacy-release-float | int | `--release-float` | `91937f3826e6eaac` | 12 | 0.2708 | 0.5660 | 6.47 | 8.49 | 0 |
| pick | int | `--frac 24 --res-frac 32 --grad-bits 32 no --legacy` | `91f7795bdfc15958` | 12 | 0.3629 | 0.7569 | 10.67 | - | 0 |
| pick-act32 | int | `--state act=32 --frac 24 --res-frac 32 --grad-bits 32 no --legacy` | `91f7795bdfc15958` | 12 | 0.3695 | 0.7631 | 10.01 | - | 0 |
| pick-attn-f64 | int | `--frac 24 --res-frac 32 --grad-bits 32 no --legacy --attn f64` | `91f7795bdfc15958` | 12 | 0.3367 | 0.7152 | 10.10 | - | 0 |
| pick-crt | int | `--gemm crt --frac 24 --res-frac 32 --grad-bits 32 no --legacy` | `91f7795bdfc15958` | 12 | 0.5494 | 1.1840 | 10.73 | - | 0 |
| pick-narrow | int | `--state act=32,delta=16,grad=16,mom=32 --frac 24 --res-frac 32 --grad-bits 32 no --legacy` | `5f14cebaf5356321` | 12 | 0.2542 | 0.6494 | 9.77 | - | 0 |
| pick-no-prefix | int | `--frac 24 --res-frac 32 --grad-bits 32 no --legacy --no-prefix` | `91f7795bdfc15958` | 12 | 0.7307 | 0.7567 | 10.64 | - | 0 |
| pick-profile | int | `--frac 24 --res-frac 32 --grad-bits 32 no --legacy --profile` | `91f7795bdfc15958` | 12 | 0.3682 | 0.7730 | 10.67 | - | 0 |
| pick-release-float | int | `--release-float --frac 24 --res-frac 32 --grad-bits 32 no --legacy` | `91f7795bdfc15958` | 12 | 0.3629 | 0.7572 | 6.58 | 8.49 | 0 |
| fp32 | fp | (plain) | `306dc53d753de8e6` | 12 | 0.0949 | 0.0951 | 5.94 | - | - |
| fp64x | fp | `--fp-dtype float64x` | `e2a40db99a4b2101` | 12 | 2.6798 | 2.7581 | 11.59 | - | - |

## Identical results

Rows with one hash trained bit-identical matrices. The integer sha256 (names and master codes as int32) and the float arm's master hash (names and float32 values) are different functions.

| hash | rows |
|---|---|
| int sha256 `91937f3826e6eaac9fa9cedc643bed17251480b5acde546cf0229fd388cdb1ab` | legacy, legacy-profile, legacy-release-float |
| int sha256 `91f7795bdfc159589d005ad1995460a732bf7c050caf713a5043053174a0579c` | pick, pick-act32, pick-attn-f64, pick-crt, pick-no-prefix, pick-profile, pick-release-float |
| int sha256 `5f14cebaf5356321ff7f1a3e3229fcf70a65e1bc5acc17f834ec751d77d7103c` | pick-narrow |
| fp master sha256 `306dc53d753de8e666655235e0fd1bfee070b7e100d932048561751f957b4804` | fp32 |
| fp master sha256 `e2a40db99a4b2101e0b5d0fdbfd0804eae0f2f2b5dfb51a645cdcbb240eb1403` | fp64x |

## Profile

--profile rows: seconds per bucket averaged over steps 2..last as finetune.py records them (rounded to 0.1 ms), and the share of the profiled step; other = step minus the buckets. The profile synchronises the GPU, so its step is slower than the same row without it.

| bucket | legacy-profile s | share | pick-profile s | share |
|---|---|---|---|---|
| attention | 0.0540 | 19.59% | 0.0912 | 24.77% |
| combine | 0.0546 | 19.81% | 0.0693 | 18.82% |
| kernel | 0.0692 | 25.11% | 0.0816 | 22.16% |
| limbs | 0.0357 | 12.95% | 0.0429 | 11.65% |
| optimizer | 0.0126 | 4.57% | 0.0126 | 3.42% |
| other | 0.0495 | 17.96% | 0.0707 | 19.20% |
| step | 0.2756 | 100.00% | 0.3682 | 100.00% |
| steps averaged | 11 |  | 11 | |

## Weight bytes

From memory.NAME.json (tools/memory_report.py): bytes = elements x element size, every tensor once; nothing run. Stored weights only: the integer model's tensors against the float model's parameters, without the Lion momentum (its own row, and the last ratio row adds it), caches, activations and gradients; a tied head is one float32 tensor but two integer ones (int16 embedding codes and the head's int8 limbs). The integer weights are int8 limbs; allocated: torch.cuda.memory_allocated around the IntLM build with the float model resident and after releasing it.

| | legacy | pick |
|---|---|---|
| command line | `tools/memory_report.py --model model --out results/rev8/cost-first/memory.legacy.json --train mlp@17 --gemm int8 --legacy` | `tools/memory_report.py --model model --out results/rev8/cost-first/memory.pick.json --train mlp@17 --gemm int8 --frac 24 --res-frac 32 --grad-bits 32` |
| scope: checkpoint (as recorded), extra_bits, head | `model` (1,100,048,384 float32 parameters), extra_bits 0, untied head | `model` (1,100,048,384 float32 parameters), extra_bits 0, untied head |
| core options | `frac=16 res_frac=16 norm_rows=None attn=int64 prefix=True grad_bits=None` | `frac=24 res_frac=32 norm_rows=None attn=int64 prefix=True grad_bits=32` |
| gemm, state | int8, wide | int8, wide |
| trained | mlp@17: 3 matrices, 34,603,008 weights | mlp@17: 3 matrices, 34,603,008 weights |
| float32 parameters | 4,400,193,536 (4.0980 GiB) | 4,400,193,536 (4.0980 GiB) |
| int8 limbs: head | 1 x, 131,072,000 (0.1221 GiB) | 1 x, 131,072,000 (0.1221 GiB) |
| int8 limbs: down | 22 x, 507,510,784 (0.4727 GiB) | 22 x, 507,510,784 (0.4727 GiB) |
| int8 limbs: gate | 22 x, 507,510,784 (0.4727 GiB) | 22 x, 507,510,784 (0.4727 GiB) |
| int8 limbs: k | 22 x, 23,068,672 (0.0215 GiB) | 22 x, 23,068,672 (0.0215 GiB) |
| int8 limbs: o | 22 x, 184,549,376 (0.1719 GiB) | 22 x, 184,549,376 (0.1719 GiB) |
| int8 limbs: q | 22 x, 184,549,376 (0.1719 GiB) | 22 x, 184,549,376 (0.1719 GiB) |
| int8 limbs: up | 22 x, 507,510,784 (0.4727 GiB) | 22 x, 507,510,784 (0.4727 GiB) |
| int8 limbs: v | 22 x, 23,068,672 (0.0215 GiB) | 22 x, 23,068,672 (0.0215 GiB) |
| matrices with 2 limbs | 155 x, 2,068,840,448 (1.9268 GiB) | 155 x, 2,068,840,448 (1.9268 GiB) |
| int8 limbs, all | 2,068,840,448 (1.9268 GiB) | 2,068,840,448 (1.9268 GiB) |
| of which trained / frozen | 69,206,016 (0.0645 GiB) / 1,999,634,432 (1.8623 GiB) | 69,206,016 (0.0645 GiB) / 1,999,634,432 (1.8623 GiB) |
| embedding codes (int16) | 131,072,000 (0.1221 GiB) | 131,072,000 (0.1221 GiB) |
| norm vectors and biases (int64) | 737,280 | 737,280 |
| tables | 8,704 | 8,704 |
| integer model, total | 2,200,658,432 (2.0495 GiB) | 2,200,658,432 (2.0495 GiB) |
| integer total / float32 parameters (stored weights only) | 0.500128 | 0.500128 |
| Lion momentum | int64, 276,824,064 (0.2578 GiB) | int64, 276,824,064 (0.2578 GiB) |
| (integer total + Lion momentum) / float32 parameters | 0.563039 | 0.563039 |
| allocated before the build | 4,400,194,048 (4.0980 GiB) | 4,400,194,048 (4.0980 GiB) |
| allocated after the build | 6,620,775,936 (6.1661 GiB) | 6,620,775,936 (6.1661 GiB) |
| build delta | 2,220,581,888 (2.0681 GiB) | 2,220,581,888 (2.0681 GiB) |
| allocated after releasing the float model | 2,220,581,888 (2.0681 GiB) | 2,220,581,888 (2.0681 GiB) |

## What each peak covers

- All peaks are torch.cuda.max_memory_allocated() in GiB (2^30 bytes), rounded to 0.01 by finetune.py: tensors PyTorch allocated since the last torch.cuda.reset_peak_memory_stats(), counting what was already allocated at the reset; not the CUDA context or the caching allocator's free blocks.
- Integer arm (run_int): reset at the start of run_int, after the model was loaded and the untrained noise-floor probe (a second IntLM) was built, compared and freed; read after the last training step. It covers the float model, which stays loaded, the IntLM build, a --grad-check if given, and every training step; not the evaluation after training nor the master and exported copies taken afterwards.
- Integer arm with --release-float: right after the build the float parameters are replaced by empty tensors and the cache emptied; max_memory_allocated() then (the build with the float model resident) is peak_gpu_gib_with_float, the column 'build peak' (with --grad-check it includes the float gradients, which are taken before the build). The stats are reset again, so peak_gpu_gib covers the integer side of a --grad-check and the training steps with the float parameters freed.
- Float arm (run_fp): reset after the trained tensors were set to require gradients and copied (the copy that restores them afterwards, so it counts from the start); read after the last step. It covers the float model (float64 with --fp-dtype float64 or float64x), that copy, the optimizer (GridLion) state, gradients and each step's activations, and the evaluations of --eval-every N > 0 (none with --eval-every 0); not the final copy of the trained tensors taken after the read.
- A results.json's top-level peak_gpu_gib (not used here) runs from the last reset to the file's last save; for the integer arm it also covers the evaluation after training. A record that has peak_gpu_gib_is (newer finetune.py) holds instead the largest peak of the process there, over every run of a sweep.
