# Precision ladder: jp440

Recipe: data data/capital_edit.json, train mlp@12, steps 16, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 16.

Reference (REF): fp64x. Float32 arm: fp32. Codes are release codes, read from either arm's stored master values with the exporter's rule (tools/compare_trained.py; value x 2^F when extra_bits is 0); moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py b48d44cdd46c4dd0ecfb57dfc97da1a5c7fa66d1bda0a858b565384fb63502dd; intft/__init__.py ae63b7273329676017e13ccaf2b2d43f093461c3b080fd19b09e8efb30929df1; intft/core.py 4b3e0422cb3c8cc366a1f9012639c67c6a6e1fac7cf9e219cdbe361f829ded9e; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; intft/flags.py d9981acf8d89ddd4dbb8c1d1814bc3962694b32b34b428a2e73472f4a46e9b34; intft/floatref.py 71dcb2a8c119db073fc68271b512063e555640454b1370248a5308f39c817259; tools/precision_ladder.sh 0420cbf8bac453a610344391e7ffb6811c7fb00e729dd19f4a0eeaddaff87393; tools/precision_ladder.py 1da9e065bba2745045b10557d231eaf17d6cf2312c925f7aafe718842e4c0f0f; tools/compare_trained.py f2d24bdf23696c6f736704ee8d59470958962c455f82509f3dd7b669c1d3165a; tools/lib.sh 7f988fe035e2c69e8ff4104e489bad42f1fa685fa209a3e59022abf8f2ec0d57; tools/sweeps/precision_ladder.txt 32653c0810e5ab7d7c1efbf8112a1ad1f3557141a5d072753006bd2fe774ab34.

Previous ladder: results/precision-ladder/jp440/summary.json (REF fp64x, intft/core.py sha256 e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4); its differ-from-REF counts are the column "differ from REF (previous)".

codes sha256: SHA-256 over the names and the release codes as int32 (IntLM.sha256's definition) of every run, whatever its arm: identical release codes give identical hashes. Every tensor file matched the hash its training process recorded (summary.json: sha256 of an integer run, sha256_master of a float arm).

| run | kind / core options | final loss | differ from REF | differ from REF (previous) | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 163.32693 | 0 | 0 | 23,187 | 100.0000% | 0 | 32 | 23,189 | 99.8620% | 1 | yes | 0.8322 | 7.05 |
| fp32 | float32 | 163.32791 | 32 | 32 | 23,189 | 99.8620% | 1 | 0 | 23,188 | 100.0000% | 0 | yes | 0.0375 | 3.58 |
| legacy | int frac 16, res_frac 16, grad_bits None, norm_rows None, attn int64, prefix True | 163.33396 | 128 | 128 | 23,192 | 99.4481% | 1 | 108 | 23,192 | 99.5343% | 1 | yes | 0.1491 | 9.13 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 163.32691 | 0 | 0 | 23,187 | 100.0000% | 0 | 32 | 23,189 | 99.8620% | 1 | yes | 0.2227 | 10.05 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | codes sha256 |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 4/5 | 18/24 | 6/10 | 7/8 | 0 | 23,187 | 0 | d953a0bbcf0b5c61 |
| fp32 | 6/6 | 4/5 | 18/24 | 6/10 | 7/8 | 0 | 23,188 | 0 | 546c0f42a394e0d4 |
| legacy | 6/6 | 4/5 | 18/24 | 6/10 | 7/8 | 0 | 23,186 | 0 | bb51173d2f27ec6c |
| f24-g32 | 6/6 | 4/5 | 18/24 | 6/10 | 7/8 | 0 | 23,187 | 0 | d953a0bbcf0b5c61 |

Full loss per step:

- fp64x: 372.0895, 349.5362, 330.0058, 312.4252, 296.1667, 280.8917, 266.3296, 252.3762, 238.8928, 225.8952, 213.4802, 201.8516, 191.062, 181.0786, 171.8636, 163.3269
- fp32: 372.0894, 349.5365, 330.0061, 312.424, 296.1642, 280.8896, 266.3284, 252.3753, 238.8909, 225.895, 213.4802, 201.8513, 191.0616, 181.0783, 171.8637, 163.3279
- legacy: 372.1013, 349.5503, 330.0213, 312.4372, 296.1765, 280.9019, 266.3399, 252.3876, 238.9016, 225.9053, 213.4898, 201.8588, 191.0686, 181.0837, 171.8684, 163.334
- f24-g32: 372.0895, 349.5362, 330.0058, 312.4252, 296.1667, 280.8917, 266.3296, 252.3762, 238.8927, 225.8952, 213.4802, 201.8516, 191.062, 181.0786, 171.8636, 163.3269
