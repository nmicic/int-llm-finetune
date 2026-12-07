# Precision ladder: smol17

Recipe: data data/capital_edit.json, train mlp@18, steps 24, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 14, gemm int8, eval_every 24.

Reference (REF): fp64x. Float32 arm: fp32. Codes are release codes, read from either arm's stored master values with the exporter's rule (tools/compare_trained.py; value x 2^F when extra_bits is 0); moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py b48d44cdd46c4dd0ecfb57dfc97da1a5c7fa66d1bda0a858b565384fb63502dd; intft/__init__.py ae63b7273329676017e13ccaf2b2d43f093461c3b080fd19b09e8efb30929df1; intft/core.py 4b3e0422cb3c8cc366a1f9012639c67c6a6e1fac7cf9e219cdbe361f829ded9e; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; intft/flags.py d9981acf8d89ddd4dbb8c1d1814bc3962694b32b34b428a2e73472f4a46e9b34; intft/floatref.py 71dcb2a8c119db073fc68271b512063e555640454b1370248a5308f39c817259; tools/precision_ladder.sh 0420cbf8bac453a610344391e7ffb6811c7fb00e729dd19f4a0eeaddaff87393; tools/precision_ladder.py 1da9e065bba2745045b10557d231eaf17d6cf2312c925f7aafe718842e4c0f0f; tools/compare_trained.py f2d24bdf23696c6f736704ee8d59470958962c455f82509f3dd7b669c1d3165a; tools/lib.sh 7f988fe035e2c69e8ff4104e489bad42f1fa685fa209a3e59022abf8f2ec0d57; tools/sweeps/precision_ladder.txt 32653c0810e5ab7d7c1efbf8112a1ad1f3557141a5d072753006bd2fe774ab34.

Previous ladder: results/precision-ladder/smol17/summary.json (REF fp64x, intft/core.py sha256 e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4); its differ-from-REF counts are the column "differ from REF (previous)".

codes sha256: SHA-256 over the names and the release codes as int32 (IntLM.sha256's definition) of every run, whatever its arm: identical release codes give identical hashes. Every tensor file matched the hash its training process recorded (summary.json: sha256 of an integer run, sha256_master of a float arm).

| run | kind / core options | final loss | differ from REF | differ from REF (previous) | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 29.686135 | 0 | 0 | 131,037 | 100.0000% | 0 | 13 | 131,037 | 99.9901% | 1 | yes | 2.0682 | 15.68 |
| fp32 | float32 | 29.686255 | 13 | 13 | 131,037 | 99.9901% | 1 | 0 | 131,036 | 100.0000% | 0 | yes | 0.0800 | 8.08 |
| legacy | int frac 16, res_frac 16, grad_bits None, norm_rows None, attn int64, prefix True | 29.687276 | 444 | 444 | 131,044 | 99.6612% | 1 | 449 | 131,044 | 99.6574% | 1 | yes | 0.2087 | 13.52 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 29.686144 | 1 | 1 | 131,037 | 99.9992% | 1 | 12 | 131,037 | 99.9908% | 1 | yes | 0.2811 | 13.54 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | codes sha256 |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 4/5 | 21/24 | 10/10 | 9/9 | 0 | 131,037 | 0 | debe3e4a71fbb466 |
| fp32 | 6/6 | 4/5 | 21/24 | 10/10 | 9/9 | 0 | 131,036 | 0 | 46b99635f0930644 |
| legacy | 6/6 | 4/5 | 21/24 | 10/10 | 9/9 | 0 | 131,030 | 0 | 5c525c2fec11d25c |
| f24-g32 | 6/6 | 4/5 | 21/24 | 10/10 | 9/9 | 0 | 131,037 | 0 | f090caa420144c73 |

Full loss per step:

- fp64x: 109.0166, 105.2721, 101.5309, 97.78998, 94.04713, 90.2989, 86.54282, 82.77805, 79.00161, 75.21257, 71.40764, 67.58502, 63.74495, 59.88543, 56.01273, 52.13597, 48.27309, 44.47304, 40.83125, 37.52113, 34.74013, 32.57938, 30.94748, 29.68613
- fp32: 109.0166, 105.272, 101.531, 97.79002, 94.04718, 90.29892, 86.54285, 82.77801, 79.00156, 75.21255, 71.40771, 67.58509, 63.74503, 59.88547, 56.01276, 52.13605, 48.27309, 44.47306, 40.83139, 37.52119, 34.74021, 32.57932, 30.94749, 29.68625
- legacy: 109.0204, 105.2753, 101.5344, 97.79334, 94.05101, 90.30192, 86.54575, 82.78114, 79.00583, 75.21537, 71.41078, 67.58765, 63.74763, 59.88783, 56.01522, 52.13868, 48.27527, 44.47536, 40.8339, 37.52312, 34.74158, 32.58074, 30.94897, 29.68728
- f24-g32: 109.0166, 105.2721, 101.5309, 97.78996, 94.04712, 90.29888, 86.54281, 82.77803, 79.00159, 75.21256, 71.40762, 67.58501, 63.74494, 59.88542, 56.01272, 52.13596, 48.27309, 44.47304, 40.83125, 37.52113, 34.74013, 32.57939, 30.94749, 29.68614
