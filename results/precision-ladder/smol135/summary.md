# Precision ladder: smol135

Recipe: data data/capital_edit.json, train mlp@23, steps 40, lr_codes 1, extra_bits 0, deadzone_q8 1024, betas 58982,64881, batch_rows 0, gemm int8, eval_every 40.

Reference (REF): fp64x. Float32 arm: fp32. Codes are value x 2^F on the release grid; moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py bfa31a1cf88a697cb4de0774826ca03c23c6ac076da0949849331d02a3807bd5; intft/__init__.py a9b9a6762c6da341f5b3b01688a803fa33001dfe26a7ce31c045bab9b5c9af3a; intft/core.py e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; tools/sweeps/precision_ladder.txt 7af622b25b3992c1a7010e553121af1f8c1a9ee55b4a14ce0a3478d841d4717a.

Carried over: re-rendered with --render from the per-process results: REF, the float32 arm, the fractions, the comparisons with REF and fp32 (differ, moved in either, identical share of moved, max abs diff), the moved and off-grid counts and the codes hashes (where present) are carried over unchanged from the comparison made when the trained tensors existed.

| run | kind / core options | final loss | differ from REF | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 132.69175 | 0 | 105,320 | 100.0000% | 0 | 73 | 105,322 | 99.9307% | 1 | yes | 0.5425 | 4.01 |
| fp32 | float32 | 132.69174 | 73 | 105,322 | 99.9307% | 1 | 0 | 105,322 | 100.0000% | 0 | yes | 0.0331 | 2.02 |
| legacy | int frac 16, res_frac None, grad_bits None, norm_rows None, attn int64, prefix True | 132.69377 | 815 | 105,340 | 99.2263% | 3 | 804 | 105,342 | 99.2368% | 3 | yes | 0.1290 | 3.73 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 132.69182 | 11 | 105,320 | 99.9896% | 1 | 76 | 105,322 | 99.9278% | 1 | yes | 0.1920 | 3.86 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | trainer's sha256 (integer runs: int32 codes; float arms: float32 values) |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 4/5 | 23/24 | 8/10 | 8/8 | 0 | 105,320 | 0 | 6082afc6e453d852 |
| fp32 | 6/6 | 4/5 | 23/24 | 8/10 | 8/8 | 0 | 105,322 | 0 | 7557b1a746db81d3 |
| legacy | 6/6 | 4/5 | 23/24 | 8/10 | 8/8 | 0 | 105,328 | 0 | 2d76354421740bb3 |
| f24-g32 | 6/6 | 4/5 | 23/24 | 8/10 | 8/8 | 0 | 105,320 | 0 | 907f547fbdbd7a77 |

Full loss per step:

- fp64x: 233.4021, 229.6801, 226.0358, 222.4676, 218.9814, 215.5856, 212.2828, 209.0796, 205.9722, 202.9516, 200.0095, 197.1384, 194.3267, 191.5673, 188.8509, 186.1729, 183.5308, 180.9197, 178.3386, 175.7856, 173.2599, 170.7608, 168.288, 165.8412, 163.4219, 161.0302, 158.6696, 156.3425, 154.0519, 151.8023, 149.5985, 147.4475, 145.3564, 143.3307, 141.3758, 139.495, 137.6894, 135.9567, 134.293, 132.6918
- fp32: 233.4021, 229.6802, 226.0359, 222.4676, 218.9814, 215.5854, 212.2829, 209.0797, 205.9722, 202.9516, 200.0095, 197.1385, 194.3267, 191.5673, 188.851, 186.1725, 183.5307, 180.9196, 178.3385, 175.7854, 173.2598, 170.7607, 168.2879, 165.8411, 163.4218, 161.0302, 158.6694, 156.3425, 154.0517, 151.8022, 149.5984, 147.4475, 145.3565, 143.3308, 141.3759, 139.4951, 137.6896, 135.9568, 134.2932, 132.6917
- legacy: 233.4024, 229.6834, 226.0383, 222.4697, 218.9824, 215.5862, 212.284, 209.0808, 205.9735, 202.9516, 200.0109, 197.1397, 194.3281, 191.5674, 188.8512, 186.1733, 183.531, 180.9201, 178.3405, 175.7866, 173.2605, 170.7616, 168.2882, 165.8422, 163.4226, 161.0313, 158.6694, 156.3432, 154.0528, 151.8033, 149.5993, 147.4477, 145.3582, 143.3318, 141.3768, 139.4954, 137.6915, 135.958, 134.295, 132.6938
- f24-g32: 233.4021, 229.6801, 226.0358, 222.4676, 218.9815, 215.5856, 212.2828, 209.0796, 205.9723, 202.9516, 200.0095, 197.1384, 194.3267, 191.5673, 188.8509, 186.1728, 183.5308, 180.9196, 178.3386, 175.7855, 173.2599, 170.7608, 168.288, 165.8412, 163.4219, 161.0302, 158.6696, 156.3425, 154.0519, 151.8024, 149.5985, 147.4476, 145.3565, 143.3307, 141.3758, 139.4951, 137.6895, 135.9568, 134.2931, 132.6918
