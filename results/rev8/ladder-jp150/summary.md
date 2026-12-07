# Precision ladder: jp150

Recipe: data data/capital_edit.json, train mlp@9, steps 48, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 48.

Reference (REF): fp64x. Float32 arm: fp32. Codes are release codes, read from either arm's stored master values with the exporter's rule (tools/compare_trained.py; value x 2^F when extra_bits is 0); moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py b48d44cdd46c4dd0ecfb57dfc97da1a5c7fa66d1bda0a858b565384fb63502dd; intft/__init__.py ae63b7273329676017e13ccaf2b2d43f093461c3b080fd19b09e8efb30929df1; intft/core.py 4b3e0422cb3c8cc366a1f9012639c67c6a6e1fac7cf9e219cdbe361f829ded9e; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; intft/flags.py d9981acf8d89ddd4dbb8c1d1814bc3962694b32b34b428a2e73472f4a46e9b34; intft/floatref.py 71dcb2a8c119db073fc68271b512063e555640454b1370248a5308f39c817259; tools/precision_ladder.sh 0420cbf8bac453a610344391e7ffb6811c7fb00e729dd19f4a0eeaddaff87393; tools/precision_ladder.py 1da9e065bba2745045b10557d231eaf17d6cf2312c925f7aafe718842e4c0f0f; tools/compare_trained.py f2d24bdf23696c6f736704ee8d59470958962c455f82509f3dd7b669c1d3165a; tools/lib.sh 7f988fe035e2c69e8ff4104e489bad42f1fa685fa209a3e59022abf8f2ec0d57; tools/sweeps/precision_ladder.txt 32653c0810e5ab7d7c1efbf8112a1ad1f3557141a5d072753006bd2fe774ab34.

Previous ladder: results/precision-ladder/jp150/summary.json (REF fp64x, intft/core.py sha256 e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4); its differ-from-REF counts are the column "differ from REF (previous)".

codes sha256: SHA-256 over the names and the release codes as int32 (IntLM.sha256's definition) of every run, whatever its arm: identical release codes give identical hashes. Every tensor file matched the hash its training process recorded (summary.json: sha256 of an integer run, sha256_master of a float arm).

| run | kind / core options | final loss | differ from REF | differ from REF (previous) | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 144.89609 | 0 | 0 | 7,255 | 100.0000% | 0 | 143 | 7,257 | 98.0295% | 3 | yes | 0.2837 | 4.36 |
| fp32 | float32 | 144.89114 | 143 | 143 | 7,257 | 98.0295% | 3 | 0 | 7,253 | 100.0000% | 0 | yes | 0.0196 | 2.2 |
| legacy | int frac 16, res_frac 16, grad_bits None, norm_rows None, attn int64, prefix True | 144.86745 | 233 | 233 | 7,260 | 96.7906% | 2 | 233 | 7,261 | 96.7911% | 2 | yes | 0.1047 | 6.9 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 144.89608 | 0 | 0 | 7,255 | 100.0000% | 0 | 143 | 7,257 | 98.0295% | 3 | yes | 0.1531 | 7.82 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | codes sha256 |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 4/5 | 10/24 | 1/10 | 0/2 | 2 | 7,255 | 0 | 2ed5f00f154e7790 |
| fp32 | 6/6 | 4/5 | 10/24 | 1/10 | 0/2 | 2 | 7,253 | 0 | cbdfaf82ebfc17c8 |
| legacy | 6/6 | 4/5 | 10/24 | 1/10 | 0/2 | 2 | 7,256 | 0 | 9545fd2fc00e25ae |
| f24-g32 | 6/6 | 4/5 | 10/24 | 1/10 | 0/2 | 2 | 7,255 | 0 | 2ed5f00f154e7790 |

Full loss per step:

- fp64x: 562.9634, 536.5555, 513.822, 493.1353, 473.9815, 456.0286, 439.0858, 422.9741, 407.618, 393.0454, 379.175, 365.9549, 353.2856, 341.233, 329.7966, 318.9554, 308.7095, 299.0551, 289.879, 281.1991, 272.9404, 265.1204, 257.6797, 250.5743, 243.7997, 237.3238, 231.0626, 224.9893, 219.1172, 213.4567, 208.0327, 202.7261, 197.637, 192.7455, 188.0671, 183.5651, 179.2377, 175.1287, 171.2187, 167.5462, 164.0925, 160.8694, 157.8452, 154.9978, 152.3207, 149.7463, 147.2667, 144.8961
- fp32: 562.9632, 536.5554, 513.822, 493.1326, 473.9813, 456.0284, 439.0903, 422.9785, 407.6251, 393.0502, 379.1801, 365.9612, 353.2914, 341.2396, 329.8062, 318.9636, 308.7188, 299.0616, 289.8842, 281.205, 272.9451, 265.1251, 257.6856, 250.582, 243.8033, 237.3232, 231.0622, 224.9856, 219.1186, 213.4611, 208.0228, 202.7248, 197.6248, 192.7423, 188.0578, 183.5557, 179.2243, 175.1138, 171.206, 167.5331, 164.0809, 160.8588, 157.8371, 154.9854, 152.3073, 149.7346, 147.2577, 144.8911
- legacy: 562.9345, 536.5212, 513.7815, 493.0971, 473.9517, 456.001, 439.0719, 422.9703, 407.6256, 393.0544, 379.1772, 365.9603, 353.2877, 341.2337, 329.8057, 318.962, 308.7192, 299.0677, 289.8875, 281.2092, 272.9498, 265.1264, 257.6858, 250.5826, 243.8012, 237.3202, 231.0614, 224.9947, 219.1252, 213.4646, 208.0398, 202.7349, 197.6498, 192.7542, 188.0769, 183.573, 179.2463, 175.1373, 171.2237, 167.5451, 164.0942, 160.8677, 157.8361, 154.9842, 152.3027, 149.7242, 147.2408, 144.8674
- f24-g32: 562.9634, 536.5555, 513.822, 493.1353, 473.9815, 456.0286, 439.0858, 422.9741, 407.618, 393.0453, 379.175, 365.9549, 353.2856, 341.233, 329.7966, 318.9554, 308.7095, 299.0551, 289.879, 281.1991, 272.9404, 265.1204, 257.6797, 250.5743, 243.7997, 237.3237, 231.0625, 224.9893, 219.1172, 213.4567, 208.0326, 202.7261, 197.637, 192.7455, 188.0671, 183.5651, 179.2376, 175.1287, 171.2187, 167.5461, 164.0925, 160.8694, 157.8452, 154.9978, 152.3207, 149.7463, 147.2667, 144.8961
