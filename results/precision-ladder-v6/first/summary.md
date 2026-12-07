# Precision ladder: tinyllama

Recipe: data data/capital_edit.json, train mlp@17, steps 12, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 12.

Reference (REF): fp64x. Float32 arm: fp32. Codes are value x 2^F on the release grid; moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): not recorded.

Carried over: re-rendered with --render from the per-process results: REF, the float32 arm, the fractions, the comparisons with REF and fp32 (differ, moved in either, identical share of moved, max abs diff), the moved and off-grid counts and the codes hashes (where present) are carried over unchanged from the comparison made when the trained tensors existed.

| run | kind / core options | final loss | differ from REF | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64 | float64 | 78.872354 | 0 | 29,181 | 100.0000% | 0 | 7 | 29,182 | 99.9760% | 1 | yes | 2.6628 | 11.48 |
| fp64x | float64x | 78.872355 | 0 | 29,181 | 100.0000% | 0 | 7 | 29,182 | 99.9760% | 1 | yes | 2.6706 | 11.59 |
| fp32 | float32 | 78.87207 | 7 | 29,182 | 99.9760% | 1 | 0 | 29,182 | 100.0000% | 0 | yes | 0.0943 | 5.94 |
| legacy | int frac 16, res_frac None, grad_bits None, norm_rows None, attn int64, prefix True | 78.864629 | 155 | 29,190 | 99.4690% | 2 | 159 | 29,190 | 99.4553% | 2 | yes | 0.2710 | 10.7 |
| g32 | int frac 16, res_frac None, grad_bits 32, norm_rows None, attn int64, prefix True | 78.864629 | 155 | 29,190 | 99.4690% | 2 | 159 | 29,190 | 99.4553% | 2 | yes | 0.2860 | 10.74 |
| f18-g32 | int frac 18, res_frac 26, grad_bits 32, norm_rows None, attn int64, prefix True | 78.868515 | 31 | 29,183 | 99.8938% | 2 | 32 | 29,184 | 99.8904% | 2 | no: control_heldout 1 | 0.3005 | 10.74 |
| f20-g32 | int frac 20, res_frac 28, grad_bits 32, norm_rows None, attn int64, prefix True | 78.871597 | 15 | 29,182 | 99.9486% | 1 | 16 | 29,183 | 99.9452% | 1 | yes | 0.3331 | 10.81 |
| f22-g32 | int frac 22, res_frac 30, grad_bits 32, norm_rows None, attn int64, prefix True | 78.871946 | 4 | 29,181 | 99.9863% | 1 | 5 | 29,182 | 99.9829% | 1 | yes | 0.3541 | 10.81 |
| f24 | int frac 24, res_frac 32, grad_bits None, norm_rows None, attn int64, prefix True | 78.87085 | 36 | 29,183 | 99.8766% | 1 | 39 | 29,184 | 99.8664% | 1 | yes | 0.3070 | 10.7 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 78.872374 | 0 | 29,181 | 100.0000% | 0 | 7 | 29,182 | 99.9760% | 1 | yes | 0.3581 | 10.81 |
| f24-g40 | int frac 24, res_frac 32, grad_bits 40, norm_rows None, attn int64, prefix True | 78.872374 | 0 | 29,181 | 100.0000% | 0 | 7 | 29,182 | 99.9760% | 1 | yes | 0.3895 | 10.8 |
| f26-g40 | int frac 26, res_frac 32, grad_bits 40, norm_rows None, attn int64, prefix True | 78.872337 | 0 | 29,181 | 100.0000% | 0 | 7 | 29,182 | 99.9760% | 1 | yes | 0.4061 | 10.81 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | trainer's sha256 (integer runs: int32 codes; float arms: float32 values) |
|---|---|---|---|---|---|---|---|---|---|
| fp64 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | e2a40db99a4b2101 |
| fp64x | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | e2a40db99a4b2101 |
| fp32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,182 | 0 | 306dc53d753de8e6 |
| legacy | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,183 | 0 | 91937f3826e6eaac |
| g32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,183 | 0 | 91937f3826e6eaac |
| f18-g32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,182 | 0 | e73247a34919b90c |
| f20-g32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | 049f864ec6445191 |
| f22-g32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | fcf9bcaa1183c1b5 |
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
- f18-g32: 143.8784, 137.658, 131.5025, 125.1937, 118.6045, 111.6655, 104.4836, 97.38402, 90.92998, 85.7223, 81.8508, 78.86851
- f20-g32: 143.8821, 137.662, 131.5061, 125.1971, 118.6076, 111.6685, 104.4863, 97.38692, 90.93317, 85.72576, 81.85433, 78.8716
- f22-g32: 143.8819, 137.6619, 131.506, 125.1971, 118.6082, 111.6691, 104.4872, 97.38772, 90.93422, 85.72645, 81.85469, 78.87195
- f24: 143.8821, 137.6623, 131.5064, 125.1967, 118.6079, 111.6694, 104.487, 97.38722, 90.93279, 85.72522, 81.85353, 78.87085
- f24-g32: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4877, 97.38799, 90.9345, 85.72671, 81.85493, 78.87237
- f24-g40: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4877, 97.38799, 90.9345, 85.72671, 81.85493, 78.87237
- f26-g40: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4877, 97.38797, 90.93447, 85.72668, 81.8549, 78.87234
