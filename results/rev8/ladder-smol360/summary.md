# Precision ladder: smol360

Recipe: data data/capital_edit.json, train mlp@25, steps 64, lr_codes 1, extra_bits 0, deadzone_q8 1024, betas 58982,64881, batch_rows 0, gemm int8, eval_every 64.

Reference (REF): fp64x. Float32 arm: fp32. Codes are release codes, read from either arm's stored master values with the exporter's rule (tools/compare_trained.py; value x 2^F when extra_bits is 0); moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py b48d44cdd46c4dd0ecfb57dfc97da1a5c7fa66d1bda0a858b565384fb63502dd; intft/__init__.py ae63b7273329676017e13ccaf2b2d43f093461c3b080fd19b09e8efb30929df1; intft/core.py 4b3e0422cb3c8cc366a1f9012639c67c6a6e1fac7cf9e219cdbe361f829ded9e; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; intft/flags.py d9981acf8d89ddd4dbb8c1d1814bc3962694b32b34b428a2e73472f4a46e9b34; intft/floatref.py 71dcb2a8c119db073fc68271b512063e555640454b1370248a5308f39c817259; tools/precision_ladder.sh 0420cbf8bac453a610344391e7ffb6811c7fb00e729dd19f4a0eeaddaff87393; tools/precision_ladder.py 1da9e065bba2745045b10557d231eaf17d6cf2312c925f7aafe718842e4c0f0f; tools/compare_trained.py f2d24bdf23696c6f736704ee8d59470958962c455f82509f3dd7b669c1d3165a; tools/lib.sh 7f988fe035e2c69e8ff4104e489bad42f1fa685fa209a3e59022abf8f2ec0d57; tools/sweeps/precision_ladder.txt 32653c0810e5ab7d7c1efbf8112a1ad1f3557141a5d072753006bd2fe774ab34.

Previous ladder: results/precision-ladder/smol360/summary.json (REF fp64x, intft/core.py sha256 e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4); its differ-from-REF counts are the column "differ from REF (previous)".

codes sha256: SHA-256 over the names and the release codes as int32 (IntLM.sha256's definition) of every run, whatever its arm: identical release codes give identical hashes. Every tensor file matched the hash its training process recorded (summary.json: sha256 of an integer run, sha256_master of a float arm).

| run | kind / core options | final loss | differ from REF | differ from REF (previous) | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 53.483178 | 0 | 0 | 402,073 | 100.0000% | 0 | 409 | 402,076 | 99.8983% | 1 | yes | 1.2358 | 6.29 |
| fp32 | float32 | 53.483337 | 409 | 409 | 402,076 | 99.8983% | 1 | 0 | 402,075 | 100.0000% | 0 | yes | 0.0568 | 3.19 |
| legacy | int frac 16, res_frac 16, grad_bits None, norm_rows None, attn int64, prefix True | 53.483947 | 4,098 | 4,098 | 402,130 | 98.9809% | 5 | 3,998 | 402,132 | 99.0058% | 5 | yes | 0.1943 | 6.16 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 53.483168 | 61 | 61 | 402,074 | 99.9848% | 1 | 418 | 402,077 | 99.8960% | 1 | yes | 0.2832 | 6.32 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | codes sha256 |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 5/6 | 4/5 | 22/24 | 7/10 | 5/7 | 0 | 402,073 | 0 | b915cc8b50684221 |
| fp32 | 5/6 | 4/5 | 22/24 | 7/10 | 5/7 | 0 | 402,075 | 0 | 798a15ef7ae2202b |
| legacy | 5/6 | 4/5 | 22/24 | 7/10 | 5/7 | 0 | 402,068 | 0 | a40157b8751e19b2 |
| f24-g32 | 5/6 | 4/5 | 22/24 | 7/10 | 5/7 | 0 | 402,073 | 0 | e1f090e254867279 |

Full loss per step:

- fp64x: 233.3154, 223.7136, 214.8437, 206.6001, 198.8985, 191.6687, 184.8514, 178.3979, 172.2656, 166.4171, 160.8218, 155.4549, 150.2926, 145.3161, 140.5145, 135.8811, 131.417, 127.1344, 123.0545, 119.2098, 115.6343, 112.35, 109.3608, 106.6441, 104.1637, 101.877, 99.74704, 97.74323, 95.84248, 94.02832, 92.28712, 90.60905, 88.98713, 87.41532, 85.88988, 84.40703, 82.96458, 81.56018, 80.19085, 78.85599, 77.55265, 76.28016, 75.03659, 73.82054, 72.63099, 71.46716, 70.32665, 69.20884, 68.11205, 67.03474, 65.97569, 64.9335, 63.90707, 62.89547, 61.89831, 60.91469, 59.94401, 58.98486, 58.03811, 57.10309, 56.17986, 55.26864, 54.3698, 53.48318
- fp32: 233.3153, 223.7136, 214.8438, 206.6002, 198.8985, 191.6686, 184.8515, 178.3979, 172.2657, 166.4173, 160.8221, 155.4549, 150.2927, 145.3161, 140.5146, 135.8812, 131.4171, 127.1345, 123.0547, 119.21, 115.6344, 112.3501, 109.361, 106.6442, 104.1638, 101.8771, 99.74711, 97.74344, 95.84263, 94.02855, 92.28722, 90.60909, 88.9872, 87.41549, 85.89001, 84.40729, 82.96475, 81.56039, 80.19113, 78.85614, 77.55297, 76.2804, 75.03685, 73.82069, 72.63112, 71.46747, 70.32698, 69.20903, 68.11218, 67.03489, 65.97583, 64.93362, 63.90722, 62.8956, 61.89847, 60.91479, 59.94408, 58.98495, 58.03819, 57.10321, 56.18006, 55.26876, 54.36983, 53.48334
- legacy: 233.3133, 223.7122, 214.8417, 206.5981, 198.8971, 191.6688, 184.8506, 178.3974, 172.2645, 166.4165, 160.8212, 155.4553, 150.2914, 145.3164, 140.513, 135.8812, 131.417, 127.1344, 123.0548, 119.21, 115.6348, 112.3507, 109.3615, 106.6447, 104.1644, 101.8785, 99.74825, 97.74474, 95.84385, 94.03053, 92.2884, 90.61, 88.98868, 87.41699, 85.89227, 84.40865, 82.96671, 81.5619, 80.19257, 78.85837, 77.55464, 76.28156, 75.03814, 73.82262, 72.63314, 71.46891, 70.32809, 69.21059, 68.11363, 67.03619, 65.97749, 64.93483, 63.90892, 62.8968, 61.89957, 60.91578, 59.94569, 58.98596, 58.039, 57.10447, 56.18139, 55.26948, 54.37103, 53.48395
- f24-g32: 233.3154, 223.7136, 214.8437, 206.6, 198.8985, 191.6686, 184.8513, 178.3979, 172.2656, 166.4171, 160.8218, 155.4548, 150.2926, 145.3161, 140.5144, 135.881, 131.417, 127.1344, 123.0545, 119.2098, 115.6342, 112.35, 109.3608, 106.6441, 104.1637, 101.877, 99.74703, 97.74323, 95.84248, 94.02832, 92.28711, 90.60905, 88.98712, 87.4153, 85.88985, 84.407, 82.96455, 81.56015, 80.19083, 78.85597, 77.55262, 76.28014, 75.03657, 73.82051, 72.63097, 71.46713, 70.32663, 69.20883, 68.11204, 67.03471, 65.97566, 64.93348, 63.90705, 62.89545, 61.89829, 60.91469, 59.94401, 58.98485, 58.0381, 57.10308, 56.17985, 55.26863, 54.36979, 53.48317
