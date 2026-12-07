# Precision ladder: jp150

Recipe: data data/capital_edit.json, train mlp@9, steps 48, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 48.

Reference (REF): fp64x. Float32 arm: fp32. Codes are value x 2^F on the release grid; moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py 6924173d419cc7706e9b4c65db2608c85dd5c0c8d74716ca09f00205fb27f05d; intft/__init__.py a9b9a6762c6da341f5b3b01688a803fa33001dfe26a7ce31c045bab9b5c9af3a; intft/core.py e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; tools/sweeps/precision_ladder.txt 7af622b25b3992c1a7010e553121af1f8c1a9ee55b4a14ce0a3478d841d4717a.

Carried over: re-rendered with --render from the per-process results: REF, the float32 arm, the fractions, the comparisons with REF and fp32 (differ, moved in either, identical share of moved, max abs diff), the moved and off-grid counts and the codes hashes (where present) are carried over unchanged from the comparison made when the trained tensors existed.

| run | kind / core options | final loss | differ from REF | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 144.89609 | 0 | 7,255 | 100.0000% | 0 | 143 | 7,257 | 98.0295% | 3 | yes | 0.2840 | 4.36 |
| fp32 | float32 | 144.89114 | 143 | 7,257 | 98.0295% | 3 | 0 | 7,253 | 100.0000% | 0 | yes | 0.0196 | 2.2 |
| legacy | int frac 16, res_frac None, grad_bits None, norm_rows None, attn int64, prefix True | 144.86745 | 233 | 7,260 | 96.7906% | 2 | 233 | 7,261 | 96.7911% | 2 | yes | 0.1045 | 6.9 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 144.89608 | 0 | 7,255 | 100.0000% | 0 | 143 | 7,257 | 98.0295% | 3 | yes | 0.1528 | 7.82 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | trainer's sha256 (integer runs: int32 codes; float arms: float32 values) |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 4/5 | 10/24 | 1/10 | 0/2 | 2 | 7,255 | 0 | f2419e03947bee83 |
| fp32 | 6/6 | 4/5 | 10/24 | 1/10 | 0/2 | 2 | 7,253 | 0 | 1371573d7de9022b |
| legacy | 6/6 | 4/5 | 10/24 | 1/10 | 0/2 | 2 | 7,256 | 0 | 9545fd2fc00e25ae |
| f24-g32 | 6/6 | 4/5 | 10/24 | 1/10 | 0/2 | 2 | 7,255 | 0 | 2ed5f00f154e7790 |

Full loss per step:

- fp64x: 562.9634, 536.5555, 513.822, 493.1353, 473.9815, 456.0286, 439.0858, 422.9741, 407.618, 393.0454, 379.175, 365.9549, 353.2856, 341.233, 329.7966, 318.9554, 308.7095, 299.0551, 289.879, 281.1991, 272.9404, 265.1204, 257.6797, 250.5743, 243.7997, 237.3238, 231.0626, 224.9893, 219.1172, 213.4567, 208.0327, 202.7261, 197.637, 192.7455, 188.0671, 183.5651, 179.2377, 175.1287, 171.2187, 167.5462, 164.0925, 160.8694, 157.8452, 154.9978, 152.3207, 149.7463, 147.2667, 144.8961
- fp32: 562.9632, 536.5554, 513.822, 493.1326, 473.9813, 456.0284, 439.0903, 422.9785, 407.6251, 393.0502, 379.1801, 365.9612, 353.2914, 341.2396, 329.8062, 318.9636, 308.7188, 299.0616, 289.8842, 281.205, 272.9451, 265.1251, 257.6856, 250.582, 243.8033, 237.3232, 231.0622, 224.9856, 219.1186, 213.4611, 208.0228, 202.7248, 197.6248, 192.7423, 188.0578, 183.5557, 179.2243, 175.1138, 171.206, 167.5331, 164.0809, 160.8588, 157.8371, 154.9854, 152.3073, 149.7346, 147.2577, 144.8911
- legacy: 562.9345, 536.5212, 513.7815, 493.0971, 473.9517, 456.001, 439.0719, 422.9703, 407.6256, 393.0544, 379.1772, 365.9603, 353.2877, 341.2337, 329.8057, 318.962, 308.7192, 299.0677, 289.8875, 281.2092, 272.9498, 265.1264, 257.6858, 250.5826, 243.8012, 237.3202, 231.0614, 224.9947, 219.1252, 213.4646, 208.0398, 202.7349, 197.6498, 192.7542, 188.0769, 183.573, 179.2463, 175.1373, 171.2237, 167.5451, 164.0942, 160.8677, 157.8361, 154.9842, 152.3027, 149.7242, 147.2408, 144.8674
- f24-g32: 562.9634, 536.5555, 513.822, 493.1353, 473.9815, 456.0286, 439.0858, 422.9741, 407.618, 393.0453, 379.175, 365.9549, 353.2856, 341.233, 329.7966, 318.9554, 308.7095, 299.0551, 289.879, 281.1991, 272.9404, 265.1204, 257.6797, 250.5743, 243.7997, 237.3237, 231.0625, 224.9893, 219.1172, 213.4567, 208.0326, 202.7261, 197.637, 192.7455, 188.0671, 183.5651, 179.2376, 175.1287, 171.2187, 167.5461, 164.0925, 160.8694, 157.8452, 154.9978, 152.3207, 149.7463, 147.2667, 144.8961
