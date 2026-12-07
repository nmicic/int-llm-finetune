# Cost: cost-states

Written by `python3 tools/summarize_cost.py DIR --steps-from 2 --plain pick-release-float --write` from every regression-NAME/results.json (finetune.py, one process per row) and memory.*.json (tools/memory_report.py) of this folder.

Common to every row: `--model model --data capital_edit.json --train mlp@17 --steps 12 --lr-codes 1 --extra-bits 0 --deadzone-q8 4096 --betas 58982,64881 --batch-rows 0 --tau-keep 0.9 --gemm int8 --device cuda`.
Recorded GPU: NVIDIA GeForce RTX 5090; torch 2.8.0+cu128.
Plain row per arm (fewest arguments different from finetune.py's defaults; given with --plain): int arm: pick-release-float; fp arm: fp32 (`--arm fp --eval-every 0 no --release-float` beyond pick-release-float). The flags column lists the arguments a row ran with beyond the plain row of its arm (core options from core_options and the state from describe.state_bits where the recorded arguments lack them).

## Rows

s/step: the mean of steps 2..last (finetune.py's seconds_per_step, unrounded). Peak: the arm's recorded peak_gpu_gib; build peak: the --release-float build with the float model still resident (see the last section). Hash: the first 16 hex digits (full values below).

| row | arm | flags beyond the plain row | hash | steps | s/step | first step s | peak GiB | build peak GiB | cache shifts max |
|---|---|---|---|---|---|---|---|---|---|
| pick-release-float | int | (plain) | `91f7795bdfc15958` | 12 | 0.3627 | 0.7568 | 6.58 | 8.49 | 0 |
| legacy-s3-release-float | int | `--state act=32,delta=16,grad=16,mom=32 --frac 16 --res-frac 16 no --grad-bits --legacy` | `472ac56f4258bed9` | 12 | 0.2076 | 0.5056 | 5.68 | 8.49 | 0 |
| pick-act32-release-float | int | `--state act=32` | `91f7795bdfc15958` | 12 | 0.3692 | 0.7628 | 5.92 | 8.49 | 0 |
| pick-s2-release-float | int | `--state act=32,delta=32,grad=32,mom=32` | `07772827f05f1267` | 12 | 0.3481 | 0.7438 | 5.79 | 8.49 | 0 |
| pick-s3-release-float | int | `--state act=32,delta=16,grad=16,mom=32` | `5f14cebaf5356321` | 12 | 0.2540 | 0.6495 | 5.68 | 8.49 | 0 |
| fp32 | fp | (plain) | `306dc53d753de8e6` | 12 | 0.0943 | 0.0945 | 5.94 | - | - |

## Identical results

Rows with one hash trained bit-identical matrices. The integer sha256 (names and master codes as int32) and the float arm's master hash (names and float32 values) are different functions.

| hash | rows |
|---|---|
| int sha256 `91f7795bdfc159589d005ad1995460a732bf7c050caf713a5043053174a0579c` | pick-release-float, pick-act32-release-float |
| int sha256 `472ac56f4258bed981bb1622fa85aa4696ab2f152dcf0b96d7a4c6f5e9b45871` | legacy-s3-release-float |
| int sha256 `07772827f05f12676752927417e3ec324421c97eff6e18be802cabb7695bf79e` | pick-s2-release-float |
| int sha256 `5f14cebaf5356321ff7f1a3e3229fcf70a65e1bc5acc17f834ec751d77d7103c` | pick-s3-release-float |
| fp master sha256 `306dc53d753de8e666655235e0fd1bfee070b7e100d932048561751f957b4804` | fp32 |

## What each peak covers

- All peaks are torch.cuda.max_memory_allocated() in GiB (2^30 bytes), rounded to 0.01 by finetune.py: tensors PyTorch allocated since the last torch.cuda.reset_peak_memory_stats(), counting what was already allocated at the reset; not the CUDA context or the caching allocator's free blocks.
- Integer arm (run_int): reset at the start of run_int, after the model was loaded and the untrained noise-floor probe (a second IntLM) was built, compared and freed; read after the last training step. It covers the float model, which stays loaded, the IntLM build, a --grad-check if given, and every training step; not the evaluation after training nor the master and exported copies taken afterwards.
- Integer arm with --release-float: right after the build the float parameters are replaced by empty tensors and the cache emptied; max_memory_allocated() then (the build with the float model resident) is peak_gpu_gib_with_float, the column 'build peak' (with --grad-check it includes the float gradients, which are taken before the build). The stats are reset again, so peak_gpu_gib covers the integer side of a --grad-check and the training steps with the float parameters freed.
- Float arm (run_fp): reset after the trained tensors were set to require gradients and copied (the copy that restores them afterwards, so it counts from the start); read after the last step. It covers the float model (float64 with --fp-dtype float64 or float64x), that copy, the optimizer (GridLion) state, gradients and each step's activations, and the evaluations of --eval-every N > 0 (none with --eval-every 0); not the final copy of the trained tensors taken after the read.
- A results.json's top-level peak_gpu_gib (not used here) runs from the last reset to the file's last save; for the integer arm it also covers the evaluation after training. A record that has peak_gpu_gib_is (newer finetune.py) holds instead the largest peak of the process there, over every run of a sweep.
