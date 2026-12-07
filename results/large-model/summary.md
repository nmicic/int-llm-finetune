| model | folder | settings; integer core options | moved in either arm (fp / int) | differ | identical share of moved | int-trained/int-forward: edits train, held-out, test; preserve; controls unchanged held-out, test; facts kept held-out, test | fp-trained/fp-forward (same order) | step-0 gradient, integer vs float32: max 1 - cos, max rel L2, min sign agreement | s/step fp / int | peak GiB fp / int |
|---|---|---|---|---|---|---|---|---|---|---|
| phi3 | results/large-model | mlp@25, dz 4096, 20 steps, one arm per process; --frac 24 --res-frac 32 --grad-bits 32 | 71,802 (71,800 / 71,801) | 47 of 75,497,472 | 99.9345% | 6/6, 4/5, 5/5; pre 24/24; ctl 9/10, 9/10; facts 10/10, 10/10 | 6/6, 4/5, 5/5; pre 24/24; ctl 9/10, 9/10; facts 10/10, 10/10 | 1.10e-10, 1.480e-05, 99.9994% | 0.2356 / 0.6534 | 17.67 / 16.55 released, 25.42 with float |

Peak GiB fp / int: peak GPU memory of each arm, reset at the start of the arm. In a run of both arms in one process the integer peak includes the float model, which stays resident.

One arm per process (run_models.sh SPLIT_GB): the float and the integer arm ran as separate processes, and the integer process released the float model after the integer build (--release-float). "released" is the integer peak of the training after the release; "with float" is the peak up to the release (the build, with the float model resident). Neither is what a run of both arms in one process would show, which keeps the float model resident through the training as well.

### phi3: the arms from one start

Checkpoint: phi3, 3,821,079,552 parameters; 7,642,159,104 bytes as stored (BF16 7,642,159,104), 2 files of 7,642,181,880 bytes; loaded as torch.float32
Trained: mlp@25, 2 tensors, 75,497,472 weights (1.976% of the parameters): model.layers.25.mlp.gate_up_proj.weight, model.layers.25.mlp.down_proj.weight; every other weight frozen
Recipe: 20 steps, lr_codes 1, extra_bits 0, deadzone_q8 4096, batch 30 rows, data data/capital_edit.json, betas 58982,64881, tau_edit None, tau_keep 0.9, format auto (the arguments phi3-int recorded)

| arm | process | integer core options / float reference | codes moved | s/step | peak GiB | outcome |
|---|---|---|---|---|---|---|
| integer | phi3-int | --frac 24 --res-frac 32 --grad-bits 32 | 71,801 | 0.6534 | 16.55 released, 25.42 with float | compared |
| float32 | phi3-fp | float32, the model as transformers runs it in float32 | 71,800 | 0.2356 | 17.67 | compared |
| float64x lean | phi3-fp64x-lean | float64x: float64 arithmetic throughout, the rotary tables computed exactly and the norms in float64; the frozen projection weights stored as float32 and converted to float64, exactly, where they are used | 71,800 | 6.762 | 25.23 | compared |
| float64x | phi3-fp64x | float64x: float64 arithmetic throughout, the rotary tables computed exactly and the norms in float64; every weight stored as float64 | - | - | 29.04 of 31.36 at the stop | did not fit (float arm: CUDA out of memory. Tried to allocate 384.00 MiB. GPU 0 has a total capacity of 31.36 GiB of which 38.94 MiB is free. Including non-PyTorch memory, this process; allocated 29.04 GiB, reserved 30.72 GiB (matched torch.cuda.OutOfMemoryError)) |

Moved in any compared arm: 71,802 of 75,497,472 weights (float32 (phi3-fp: float32, the model as transformers runs it in float32), integer (phi3-int), float64x lean (phi3-fp64x-lean: float64x: float64 arithmetic throughout, the rotary tables computed exactly and the norms in float64; the frozen projection weights stored as float32 and converted to float64, exactly, where they are used))

| pair | differ | of weights | moved in either | identical share of moved |
|---|---|---|---|---|
| float32 (phi3-fp: float32, the model as transformers runs it in float32) vs integer (phi3-int) | 47 | 75,497,472 | 71,802 | 99.9345% |
| float32 (phi3-fp: float32, the model as transformers runs it in float32) vs float64x lean (phi3-fp64x-lean: float64x: float64 arithmetic throughout, the rotary tables computed exactly and the norms in float64; the frozen projection weights stored as float32 and converted to float64, exactly, where they are used) | 50 | 75,497,472 | 71,802 | 99.9304% |
| integer (phi3-int) vs float64x lean (phi3-fp64x-lean: float64x: float64 arithmetic throughout, the rotary tables computed exactly and the norms in float64; the frozen projection weights stored as float32 and converted to float64, exactly, where they are used) | 7 | 75,497,472 | 71,801 | 99.9903% |

Not in the comparison: phi3-fp64x (no tensor file compared: see its outcome above).

