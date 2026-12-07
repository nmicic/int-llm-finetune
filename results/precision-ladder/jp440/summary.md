# Precision ladder: jp440

Recipe: data data/capital_edit.json, train mlp@12, steps 16, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 16.

Reference (REF): fp64x. Float32 arm: fp32. Codes are value x 2^F on the release grid; moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py 6924173d419cc7706e9b4c65db2608c85dd5c0c8d74716ca09f00205fb27f05d; intft/__init__.py a9b9a6762c6da341f5b3b01688a803fa33001dfe26a7ce31c045bab9b5c9af3a; intft/core.py e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; tools/sweeps/precision_ladder.txt 7af622b25b3992c1a7010e553121af1f8c1a9ee55b4a14ce0a3478d841d4717a.

Carried over: re-rendered with --render from the per-process results: REF, the float32 arm, the fractions, the comparisons with REF and fp32 (differ, moved in either, identical share of moved, max abs diff), the moved and off-grid counts and the codes hashes (where present) are carried over unchanged from the comparison made when the trained tensors existed.

| run | kind / core options | final loss | differ from REF | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 163.32693 | 0 | 23,187 | 100.0000% | 0 | 32 | 23,189 | 99.8620% | 1 | yes | 0.8324 | 7.05 |
| fp32 | float32 | 163.32791 | 32 | 23,189 | 99.8620% | 1 | 0 | 23,188 | 100.0000% | 0 | yes | 0.0373 | 3.58 |
| legacy | int frac 16, res_frac None, grad_bits None, norm_rows None, attn int64, prefix True | 163.33396 | 128 | 23,192 | 99.4481% | 1 | 108 | 23,192 | 99.5343% | 1 | yes | 0.1491 | 9.13 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 163.32691 | 0 | 23,187 | 100.0000% | 0 | 32 | 23,189 | 99.8620% | 1 | yes | 0.2222 | 10.05 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | trainer's sha256 (integer runs: int32 codes; float arms: float32 values) |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 4/5 | 18/24 | 6/10 | 7/8 | 0 | 23,187 | 0 | 2410278884195252 |
| fp32 | 6/6 | 4/5 | 18/24 | 6/10 | 7/8 | 0 | 23,188 | 0 | dc8ef70ef5ef3aca |
| legacy | 6/6 | 4/5 | 18/24 | 6/10 | 7/8 | 0 | 23,186 | 0 | bb51173d2f27ec6c |
| f24-g32 | 6/6 | 4/5 | 18/24 | 6/10 | 7/8 | 0 | 23,187 | 0 | d953a0bbcf0b5c61 |

Full loss per step:

- fp64x: 372.0895, 349.5362, 330.0058, 312.4252, 296.1667, 280.8917, 266.3296, 252.3762, 238.8928, 225.8952, 213.4802, 201.8516, 191.062, 181.0786, 171.8636, 163.3269
- fp32: 372.0894, 349.5365, 330.0061, 312.424, 296.1642, 280.8896, 266.3284, 252.3753, 238.8909, 225.895, 213.4802, 201.8513, 191.0616, 181.0783, 171.8637, 163.3279
- legacy: 372.1013, 349.5503, 330.0213, 312.4372, 296.1765, 280.9019, 266.3399, 252.3876, 238.9016, 225.9053, 213.4898, 201.8588, 191.0686, 181.0837, 171.8684, 163.334
- f24-g32: 372.0895, 349.5362, 330.0058, 312.4252, 296.1667, 280.8917, 266.3296, 252.3762, 238.8927, 225.8952, 213.4802, 201.8516, 191.062, 181.0786, 171.8636, 163.3269
