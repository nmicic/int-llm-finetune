# Precision ladder: olmo

Recipe: data data/capital_edit.json, train mlp@12, steps 12, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 12.

Reference (REF): fp64x. Float32 arm: fp32. Codes are value x 2^F on the release grid; moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py 6924173d419cc7706e9b4c65db2608c85dd5c0c8d74716ca09f00205fb27f05d; intft/__init__.py a9b9a6762c6da341f5b3b01688a803fa33001dfe26a7ce31c045bab9b5c9af3a; intft/core.py e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; tools/sweeps/precision_ladder.txt 7af622b25b3992c1a7010e553121af1f8c1a9ee55b4a14ce0a3478d841d4717a.

Carried over: re-rendered with --render from the per-process results: REF, the float32 arm, the fractions, the comparisons with REF and fp32 (differ, moved in either, identical share of moved, max abs diff), the moved and off-grid counts and the codes hashes (where present) are carried over unchanged from the comparison made when the trained tensors existed.

| run | kind / core options | final loss | differ from REF | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 156.6178 | 0 | 112,951 | 100.0000% | 0 | 272 | 112,970 | 99.7592% | 1 | yes | 2.4156 | 12.21 |
| fp32 | float32 | 156.5787 | 272 | 112,970 | 99.7592% | 1 | 0 | 112,861 | 100.0000% | 0 | yes | 0.0835 | 6.32 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 156.61836 | 3 | 112,951 | 99.9973% | 1 | 273 | 112,969 | 99.7583% | 1 | yes | 0.3311 | 12.16 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | trainer's sha256 (integer runs: int32 codes; float arms: float32 values) |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 1/5 | 12/24 | 2/10 | 9/10 | 0 | 112,951 | 0 | 7b587f1f72a368e8 |
| fp32 | 6/6 | 1/5 | 12/24 | 2/10 | 9/10 | 0 | 112,861 | 0 | cb5d6236c9ed1985 |
| f24-g32 | 6/6 | 1/5 | 12/24 | 2/10 | 9/10 | 0 | 112,949 | 0 | ac799750447f948f |

Full loss per step:

- fp64x: 439.8806, 384.2785, 344.8009, 313.9741, 286.0941, 261.7583, 238.6137, 215.4044, 197.9978, 180.3518, 165.3361, 156.6178
- fp32: 439.8806, 384.2775, 344.7998, 313.9727, 286.0934, 261.7607, 238.616, 215.4079, 198.0008, 180.3523, 165.3358, 156.5787
- f24-g32: 439.8806, 384.2785, 344.8009, 313.9741, 286.0941, 261.7583, 238.6137, 215.4044, 197.9978, 180.3519, 165.3366, 156.6184
