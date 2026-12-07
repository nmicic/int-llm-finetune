# Precision ladder: smol135

Recipe: data data/capital_edit.json, train mlp@23, steps 40, lr_codes 1, extra_bits 0, deadzone_q8 1024, betas 58982,64881, batch_rows 0, gemm int8, eval_every 40.

Reference (REF): fp64x. Float32 arm: fp32. Codes are release codes, read from either arm's stored master values with the exporter's rule (tools/compare_trained.py; value x 2^F when extra_bits is 0); moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py b48d44cdd46c4dd0ecfb57dfc97da1a5c7fa66d1bda0a858b565384fb63502dd; intft/__init__.py ae63b7273329676017e13ccaf2b2d43f093461c3b080fd19b09e8efb30929df1; intft/core.py 4b3e0422cb3c8cc366a1f9012639c67c6a6e1fac7cf9e219cdbe361f829ded9e; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; intft/flags.py d9981acf8d89ddd4dbb8c1d1814bc3962694b32b34b428a2e73472f4a46e9b34; intft/floatref.py 71dcb2a8c119db073fc68271b512063e555640454b1370248a5308f39c817259; tools/precision_ladder.sh 0420cbf8bac453a610344391e7ffb6811c7fb00e729dd19f4a0eeaddaff87393; tools/precision_ladder.py 1da9e065bba2745045b10557d231eaf17d6cf2312c925f7aafe718842e4c0f0f; tools/compare_trained.py f2d24bdf23696c6f736704ee8d59470958962c455f82509f3dd7b669c1d3165a; tools/lib.sh 7f988fe035e2c69e8ff4104e489bad42f1fa685fa209a3e59022abf8f2ec0d57; tools/sweeps/precision_ladder.txt 32653c0810e5ab7d7c1efbf8112a1ad1f3557141a5d072753006bd2fe774ab34.

Previous ladder: results/precision-ladder/smol135/summary.json (REF fp64x, intft/core.py sha256 e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4); its differ-from-REF counts are the column "differ from REF (previous)".

codes sha256: SHA-256 over the names and the release codes as int32 (IntLM.sha256's definition) of every run, whatever its arm: identical release codes give identical hashes. Every tensor file matched the hash its training process recorded (summary.json: sha256 of an integer run, sha256_master of a float arm).

| run | kind / core options | final loss | differ from REF | differ from REF (previous) | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 132.69175 | 0 | 0 | 105,320 | 100.0000% | 0 | 73 | 105,322 | 99.9307% | 1 | yes | 0.5429 | 4.01 |
| fp32 | float32 | 132.69174 | 73 | 73 | 105,322 | 99.9307% | 1 | 0 | 105,322 | 100.0000% | 0 | yes | 0.0332 | 2.02 |
| legacy | int frac 16, res_frac 16, grad_bits None, norm_rows None, attn int64, prefix True | 132.69377 | 815 | 815 | 105,340 | 99.2263% | 3 | 804 | 105,342 | 99.2368% | 3 | yes | 0.1291 | 3.73 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 132.69182 | 11 | 11 | 105,320 | 99.9896% | 1 | 76 | 105,322 | 99.9278% | 1 | yes | 0.1923 | 3.86 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | codes sha256 |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 4/5 | 23/24 | 8/10 | 8/8 | 0 | 105,320 | 0 | 987c9fd9119aa57a |
| fp32 | 6/6 | 4/5 | 23/24 | 8/10 | 8/8 | 0 | 105,322 | 0 | 20bde1094f02814d |
| legacy | 6/6 | 4/5 | 23/24 | 8/10 | 8/8 | 0 | 105,328 | 0 | 2d76354421740bb3 |
| f24-g32 | 6/6 | 4/5 | 23/24 | 8/10 | 8/8 | 0 | 105,320 | 0 | 907f547fbdbd7a77 |

Full loss per step:

- fp64x: 233.4021, 229.6801, 226.0358, 222.4676, 218.9814, 215.5856, 212.2828, 209.0796, 205.9722, 202.9516, 200.0095, 197.1384, 194.3267, 191.5673, 188.8509, 186.1729, 183.5308, 180.9197, 178.3386, 175.7856, 173.2599, 170.7608, 168.288, 165.8412, 163.4219, 161.0302, 158.6696, 156.3425, 154.0519, 151.8023, 149.5985, 147.4475, 145.3564, 143.3307, 141.3758, 139.495, 137.6894, 135.9567, 134.293, 132.6918
- fp32: 233.4021, 229.6802, 226.0359, 222.4676, 218.9814, 215.5854, 212.2829, 209.0797, 205.9722, 202.9516, 200.0095, 197.1385, 194.3267, 191.5673, 188.851, 186.1725, 183.5307, 180.9196, 178.3385, 175.7854, 173.2598, 170.7607, 168.2879, 165.8411, 163.4218, 161.0302, 158.6694, 156.3425, 154.0517, 151.8022, 149.5984, 147.4475, 145.3565, 143.3308, 141.3759, 139.4951, 137.6896, 135.9568, 134.2932, 132.6917
- legacy: 233.4024, 229.6834, 226.0383, 222.4697, 218.9824, 215.5862, 212.284, 209.0808, 205.9735, 202.9516, 200.0109, 197.1397, 194.3281, 191.5674, 188.8512, 186.1733, 183.531, 180.9201, 178.3405, 175.7866, 173.2605, 170.7616, 168.2882, 165.8422, 163.4226, 161.0313, 158.6694, 156.3432, 154.0528, 151.8033, 149.5993, 147.4477, 145.3582, 143.3318, 141.3768, 139.4954, 137.6915, 135.958, 134.295, 132.6938
- f24-g32: 233.4021, 229.6801, 226.0358, 222.4676, 218.9815, 215.5856, 212.2828, 209.0796, 205.9723, 202.9516, 200.0095, 197.1384, 194.3267, 191.5673, 188.8509, 186.1728, 183.5308, 180.9196, 178.3386, 175.7855, 173.2599, 170.7608, 168.288, 165.8412, 163.4219, 161.0302, 158.6696, 156.3425, 154.0519, 151.8024, 149.5985, 147.4476, 145.3565, 143.3307, 141.3758, 139.4951, 137.6895, 135.9568, 134.2931, 132.6918
