# Precision ladder: olmo

Recipe: data data/capital_edit.json, train mlp@12, steps 24, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 24.

Reference (REF): fp64x. Float32 arm: fp32. Codes are value x 2^F on the release grid; moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py bfa31a1cf88a697cb4de0774826ca03c23c6ac076da0949849331d02a3807bd5; intft/__init__.py a9b9a6762c6da341f5b3b01688a803fa33001dfe26a7ce31c045bab9b5c9af3a; intft/core.py e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; tools/sweeps/precision_ladder.txt 7af622b25b3992c1a7010e553121af1f8c1a9ee55b4a14ce0a3478d841d4717a.

Carried over: re-rendered with --render from the per-process results: REF, the float32 arm, the fractions, the comparisons with REF and fp32 (differ, moved in either, identical share of moved, max abs diff), the moved and off-grid counts and the codes hashes (where present) are carried over unchanged from the comparison made when the trained tensors existed.

| run | kind / core options | final loss | differ from REF | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 28.95289 | 0 | 171,415 | 100.0000% | 0 | 8,020 | 172,469 | 95.3499% | 2 | yes | 2.4148 | 12.21 |
| fp32 | float32 | 29.063375 | 8,020 | 172,469 | 95.3499% | 2 | 0 | 171,651 | 100.0000% | 0 | yes | 0.0837 | 6.32 |
| legacy | int frac 16, res_frac None, grad_bits None, norm_rows None, attn int64, prefix True | 28.742382 | 36,385 | 176,703 | 79.4090% | 3 | 31,696 | 176,213 | 82.0127% | 3 | no: control_heldout 1, edit_train 1 | 0.2411 | 11.95 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 28.919974 | 1,304 | 171,614 | 99.2402% | 2 | 8,937 | 172,594 | 94.8220% | 2 | yes | 0.3314 | 12.16 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | trainer's sha256 (integer runs: int32 codes; float arms: float32 values) |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 4/5 | 24/24 | 3/10 | 9/10 | 0 | 171,415 | 0 | 410b801f19042543 |
| fp32 | 6/6 | 4/5 | 24/24 | 3/10 | 9/10 | 0 | 171,651 | 0 | 72e7fefba3dbfd6d |
| legacy | 6/6 | 4/5 | 24/24 | 3/10 | 9/10 | 0 | 172,622 | 0 | 9eb442548f51e278 |
| f24-g32 | 6/6 | 4/5 | 24/24 | 3/10 | 9/10 | 0 | 171,353 | 0 | fdab1394bcb28bbc |

Full loss per step:

- fp64x: 439.8806, 384.2785, 344.8009, 313.9741, 286.0941, 261.7583, 238.6137, 215.4044, 197.9978, 180.3518, 165.3361, 156.6178, 168.3507, 131.3301, 116.9972, 103.8178, 98.3813, 67.27537, 44.56724, 40.27467, 48.97327, 24.80546, 23.90965, 28.95289
- fp32: 439.8806, 384.2775, 344.7998, 313.9727, 286.0934, 261.7607, 238.616, 215.4079, 198.0008, 180.3523, 165.3358, 156.5787, 168.277, 131.333, 117.1026, 104.1116, 98.9039, 67.32716, 44.09367, 40.4319, 49.12109, 24.72311, 23.75639, 29.06338
- legacy: 439.8786, 384.2805, 344.8, 313.9751, 286.0946, 261.7693, 238.637, 215.4265, 198.0306, 180.3725, 165.3304, 156.4016, 167.9326, 131.319, 117.4252, 105.2047, 100.8327, 67.66266, 42.72911, 40.21093, 49.35176, 24.42298, 22.81774, 28.74238
- f24-g32: 439.8806, 384.2785, 344.8009, 313.9741, 286.0941, 261.7583, 238.6137, 215.4044, 197.9978, 180.3519, 165.3366, 156.6184, 168.3501, 131.3295, 116.995, 103.8011, 98.34997, 67.26468, 44.58503, 40.27203, 48.96186, 24.79664, 23.84302, 28.91997
