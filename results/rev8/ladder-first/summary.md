# Precision ladder: tinyllama

Recipe: data data/capital_edit.json, train mlp@17, steps 12, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 12.

Reference (REF): fp64x. Float32 arm: fp32. Codes are release codes, read from either arm's stored master values with the exporter's rule (tools/compare_trained.py; value x 2^F when extra_bits is 0); moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py b48d44cdd46c4dd0ecfb57dfc97da1a5c7fa66d1bda0a858b565384fb63502dd; intft/__init__.py ae63b7273329676017e13ccaf2b2d43f093461c3b080fd19b09e8efb30929df1; intft/core.py 4b3e0422cb3c8cc366a1f9012639c67c6a6e1fac7cf9e219cdbe361f829ded9e; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; intft/flags.py d9981acf8d89ddd4dbb8c1d1814bc3962694b32b34b428a2e73472f4a46e9b34; intft/floatref.py 71dcb2a8c119db073fc68271b512063e555640454b1370248a5308f39c817259; tools/precision_ladder.sh 0420cbf8bac453a610344391e7ffb6811c7fb00e729dd19f4a0eeaddaff87393; tools/precision_ladder.py 1da9e065bba2745045b10557d231eaf17d6cf2312c925f7aafe718842e4c0f0f; tools/compare_trained.py f2d24bdf23696c6f736704ee8d59470958962c455f82509f3dd7b669c1d3165a; tools/lib.sh 7f988fe035e2c69e8ff4104e489bad42f1fa685fa209a3e59022abf8f2ec0d57; tools/sweeps/precision_ladder.txt 32653c0810e5ab7d7c1efbf8112a1ad1f3557141a5d072753006bd2fe774ab34.

Previous ladder: results/precision-ladder/first/summary.json (REF fp64x, intft/core.py sha256 e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4); its differ-from-REF counts are the column "differ from REF (previous)".

codes sha256: SHA-256 over the names and the release codes as int32 (IntLM.sha256's definition) of every run, whatever its arm: identical release codes give identical hashes. Every tensor file matched the hash its training process recorded (summary.json: sha256 of an integer run, sha256_master of a float arm).

| run | kind / core options | final loss | differ from REF | differ from REF (previous) | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64 | float64 | 78.872354 | 0 | 0 | 29,181 | 100.0000% | 0 | 7 | 29,182 | 99.9760% | 1 | yes | 2.6715 | 11.48 |
| fp64x | float64x | 78.872355 | 0 | 0 | 29,181 | 100.0000% | 0 | 7 | 29,182 | 99.9760% | 1 | yes | 2.6704 | 11.59 |
| fp32 | float32 | 78.87207 | 7 | 7 | 29,182 | 99.9760% | 1 | 0 | 29,182 | 100.0000% | 0 | yes | 0.0944 | 5.94 |
| legacy | int frac 16, res_frac 16, grad_bits None, norm_rows None, attn int64, prefix True | 78.864629 | 155 | 155 | 29,190 | 99.4690% | 2 | 159 | 29,190 | 99.4553% | 2 | yes | 0.2721 | 10.7 |
| g32 | int frac 16, res_frac 16, grad_bits 32, norm_rows None, attn int64, prefix True | 78.864629 | 155 | 155 | 29,190 | 99.4690% | 2 | 159 | 29,190 | 99.4553% | 2 | yes | 0.2860 | 10.73 |
| f18-g32 | int frac 18, res_frac 26, grad_bits 32, norm_rows None, attn int64, prefix True | 78.868729 | 29 | 29 | 29,182 | 99.9006% | 2 | 30 | 29,183 | 99.8972% | 2 | no: control_heldout 1 | 0.3061 | 10.74 |
| f20-g32 | int frac 20, res_frac 28, grad_bits 32, norm_rows None, attn int64, prefix True | 78.871597 | 15 | 15 | 29,182 | 99.9486% | 1 | 16 | 29,183 | 99.9452% | 1 | yes | 0.3388 | 10.81 |
| f22-g32 | int frac 22, res_frac 30, grad_bits 32, norm_rows None, attn int64, prefix True | 78.871946 | 5 | 5 | 29,181 | 99.9829% | 1 | 6 | 29,182 | 99.9794% | 1 | yes | 0.3596 | 10.8 |
| f24 | int frac 24, res_frac 32, grad_bits None, norm_rows None, attn int64, prefix True | 78.87085 | 36 | 36 | 29,183 | 99.8766% | 1 | 39 | 29,184 | 99.8664% | 1 | yes | 0.3068 | 10.7 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 78.872374 | 0 | 0 | 29,181 | 100.0000% | 0 | 7 | 29,182 | 99.9760% | 1 | yes | 0.3634 | 10.81 |
| f24-g40 | int frac 24, res_frac 32, grad_bits 40, norm_rows None, attn int64, prefix True | 78.872374 | 0 | 0 | 29,181 | 100.0000% | 0 | 7 | 29,182 | 99.9760% | 1 | yes | 0.3948 | 10.81 |
| f26-g40 | int frac 26, res_frac 32, grad_bits 40, norm_rows None, attn int64, prefix True | 78.872337 | 0 | 0 | 29,181 | 100.0000% | 0 | 7 | 29,182 | 99.9760% | 1 | yes | 0.4114 | 10.8 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | codes sha256 |
|---|---|---|---|---|---|---|---|---|---|
| fp64 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | 91f7795bdfc15958 |
| fp64x | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | 91f7795bdfc15958 |
| fp32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,182 | 0 | d12b9e899aed930d |
| legacy | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,183 | 0 | 91937f3826e6eaac |
| g32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,183 | 0 | 91937f3826e6eaac |
| f18-g32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | 54656320dda9b40b |
| f20-g32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | 049f864ec6445191 |
| f22-g32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | 4630a62d2cdcdb52 |
| f24 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,180 | 0 | defd2bee872c3bc2 |
| f24-g32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | 91f7795bdfc15958 |
| f24-g40 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | 91f7795bdfc15958 |
| f26-g40 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | 91f7795bdfc15958 |

Full loss per step:

- fp64: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4877, 97.38798, 90.93449, 85.7267, 81.85492, 78.87235
- fp64x: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4877, 97.38798, 90.93449, 85.7267, 81.85492, 78.87236
- fp32: 143.8822, 137.6621, 131.5062, 125.1973, 118.6083, 111.669, 104.4872, 97.38766, 90.93416, 85.72645, 81.85457, 78.87207
- legacy: 143.8732, 137.6534, 131.4987, 125.1872, 118.5954, 111.6549, 104.4742, 97.3768, 90.92351, 85.71808, 81.84737, 78.86463
- g32: 143.8732, 137.6534, 131.4987, 125.1872, 118.5954, 111.6549, 104.4742, 97.3768, 90.92351, 85.71808, 81.84737, 78.86463
- f18-g32: 143.8784, 137.658, 131.5025, 125.1937, 118.6045, 111.6655, 104.4836, 97.38435, 90.93045, 85.72272, 81.85099, 78.86873
- f20-g32: 143.8821, 137.662, 131.5061, 125.1971, 118.6076, 111.6685, 104.4863, 97.38692, 90.93317, 85.72576, 81.85433, 78.8716
- f22-g32: 143.8819, 137.6619, 131.506, 125.1971, 118.6082, 111.6691, 104.4872, 97.38772, 90.93422, 85.72645, 81.85469, 78.87195
- f24: 143.8821, 137.6623, 131.5064, 125.1967, 118.6079, 111.6694, 104.487, 97.38722, 90.93279, 85.72522, 81.85353, 78.87085
- f24-g32: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4877, 97.38799, 90.9345, 85.72671, 81.85493, 78.87237
- f24-g40: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4877, 97.38799, 90.9345, 85.72671, 81.85493, 78.87237
- f26-g40: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4877, 97.38797, 90.93447, 85.72668, 81.8549, 78.87234
