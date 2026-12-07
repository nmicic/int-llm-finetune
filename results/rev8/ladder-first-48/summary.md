# Precision ladder: tinyllama

Recipe: data data/capital_edit.json, train mlp@17, steps 48, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 48.

Reference (REF): fp64x. Float32 arm: fp32. Codes are release codes, read from either arm's stored master values with the exporter's rule (tools/compare_trained.py; value x 2^F when extra_bits is 0); moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py b48d44cdd46c4dd0ecfb57dfc97da1a5c7fa66d1bda0a858b565384fb63502dd; intft/__init__.py ae63b7273329676017e13ccaf2b2d43f093461c3b080fd19b09e8efb30929df1; intft/core.py 4b3e0422cb3c8cc366a1f9012639c67c6a6e1fac7cf9e219cdbe361f829ded9e; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; intft/flags.py d9981acf8d89ddd4dbb8c1d1814bc3962694b32b34b428a2e73472f4a46e9b34; intft/floatref.py 71dcb2a8c119db073fc68271b512063e555640454b1370248a5308f39c817259; tools/precision_ladder.sh 0420cbf8bac453a610344391e7ffb6811c7fb00e729dd19f4a0eeaddaff87393; tools/precision_ladder.py 1da9e065bba2745045b10557d231eaf17d6cf2312c925f7aafe718842e4c0f0f; tools/compare_trained.py f2d24bdf23696c6f736704ee8d59470958962c455f82509f3dd7b669c1d3165a; tools/lib.sh 7f988fe035e2c69e8ff4104e489bad42f1fa685fa209a3e59022abf8f2ec0d57; tools/sweeps/precision_ladder.txt 32653c0810e5ab7d7c1efbf8112a1ad1f3557141a5d072753006bd2fe774ab34.

Previous ladder: results/precision-ladder/first-48/summary.json (REF fp64x, intft/core.py sha256 e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4); its differ-from-REF counts are the column "differ from REF (previous)".

codes sha256: SHA-256 over the names and the release codes as int32 (IntLM.sha256's definition) of every run, whatever its arm: identical release codes give identical hashes. Every tensor file matched the hash its training process recorded (summary.json: sha256 of an integer run, sha256_master of a float arm).

| run | kind / core options | final loss | differ from REF | differ from REF (previous) | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 18.025982 | 0 | 0 | 37,286 | 100.0000% | 0 | 48 | 37,287 | 99.8713% | 1 | yes | 2.6735 | 11.59 |
| fp32 | float32 | 18.024923 | 48 | 48 | 37,287 | 99.8713% | 1 | 0 | 37,285 | 100.0000% | 0 | yes | 0.0948 | 5.94 |
| legacy | int frac 16, res_frac 16, grad_bits None, norm_rows None, attn int64, prefix True | 18.027018 | 538 | 538 | 37,298 | 98.5576% | 3 | 539 | 37,298 | 98.5549% | 3 | yes | 0.2709 | 10.7 |
| f20-g32 | int frac 20, res_frac 28, grad_bits 32, norm_rows None, attn int64, prefix True | 18.025079 | 93 | 93 | 37,287 | 99.7506% | 2 | 89 | 37,286 | 99.7613% | 2 | yes | 0.3411 | 10.8 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 18.026574 | 5 | 5 | 37,286 | 99.9866% | 1 | 49 | 37,287 | 99.8686% | 1 | yes | 0.3632 | 10.81 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | codes sha256 |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 5/5 | 23/24 | 7/10 | 9/10 | 1 | 37,286 | 0 | e0c180af65a1b539 |
| fp32 | 6/6 | 5/5 | 23/24 | 7/10 | 9/10 | 1 | 37,285 | 0 | 6de9438642d0dd01 |
| legacy | 6/6 | 5/5 | 23/24 | 7/10 | 9/10 | 1 | 37,286 | 0 | accab15df48649d1 |
| f20-g32 | 6/6 | 5/5 | 23/24 | 7/10 | 9/10 | 1 | 37,283 | 0 | c5cb0f38096b1666 |
| f24-g32 | 6/6 | 5/5 | 23/24 | 7/10 | 9/10 | 1 | 37,286 | 0 | dde8a1d25e432c4f |

Full loss per step:

- fp64x: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4877, 97.38798, 90.93449, 85.7267, 81.85492, 78.87236, 76.38217, 74.12889, 71.94231, 69.75121, 67.49039, 65.12264, 62.61826, 59.95863, 57.14432, 54.18813, 51.15558, 48.15036, 45.3169, 42.77867, 40.5648, 38.61511, 36.87865, 35.33178, 33.9433, 32.65609, 31.42818, 30.21522, 29.04014, 27.94414, 26.93293, 25.99129, 25.09536, 24.23491, 23.39999, 22.58821, 21.79153, 21.00861, 20.24244, 19.49055, 18.75196, 18.02598
- fp32: 143.8822, 137.6621, 131.5062, 125.1973, 118.6083, 111.669, 104.4872, 97.38766, 90.93416, 85.72645, 81.85457, 78.87207, 76.38162, 74.1285, 71.94197, 69.75081, 67.49007, 65.12215, 62.61739, 59.95766, 57.14342, 54.18734, 51.1549, 48.14953, 45.31635, 42.77839, 40.56468, 38.61485, 36.87858, 35.33141, 33.94283, 32.65569, 31.428, 30.21445, 29.03983, 27.9438, 26.93239, 25.99108, 25.09515, 24.23429, 23.39926, 22.58753, 21.79078, 21.00799, 20.24162, 19.48969, 18.75103, 18.02492
- legacy: 143.8732, 137.6534, 131.4987, 125.1872, 118.5954, 111.6549, 104.4742, 97.3768, 90.92351, 85.71808, 81.84737, 78.86463, 76.37494, 74.1219, 71.93597, 69.74164, 67.4819, 65.11304, 62.6092, 59.94868, 57.1343, 54.18123, 51.14946, 48.1451, 45.31202, 42.77484, 40.56043, 38.61149, 36.87736, 35.32948, 33.94231, 32.65536, 31.42759, 30.21361, 29.03891, 27.94262, 26.9314, 25.99082, 25.09517, 24.23422, 23.39911, 22.58788, 21.79186, 21.00849, 20.24281, 19.49036, 18.75269, 18.02702
- f20-g32: 143.8821, 137.662, 131.5061, 125.1971, 118.6076, 111.6685, 104.4863, 97.38692, 90.93317, 85.72576, 81.85433, 78.8716, 76.38154, 74.12831, 71.94137, 69.75046, 67.48965, 65.12183, 62.61694, 59.95676, 57.14215, 54.18767, 51.1549, 48.14956, 45.31572, 42.77769, 40.56368, 38.61368, 36.87734, 35.33017, 33.9417, 32.655, 31.42732, 30.21329, 29.03884, 27.94298, 26.93187, 25.99004, 25.09423, 24.23322, 23.39895, 22.58746, 21.79078, 21.00794, 20.24191, 19.49002, 18.75129, 18.02508
- f24-g32: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4877, 97.38799, 90.9345, 85.72671, 81.85493, 78.87237, 76.3822, 74.12891, 71.94234, 69.75124, 67.49041, 65.12267, 62.61828, 59.95865, 57.14435, 54.18815, 51.15559, 48.15037, 45.31691, 42.77867, 40.5648, 38.61512, 36.87866, 35.33179, 33.94331, 32.65611, 31.42819, 30.21524, 29.04015, 27.94416, 26.93294, 25.9913, 25.09537, 24.23492, 23.4, 22.58822, 21.7915, 21.0086, 20.24277, 19.49104, 18.75255, 18.02657
