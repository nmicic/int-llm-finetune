# Precision ladder: tinyllama

Recipe: data data/capital_edit.json, train mlp@17, steps 12, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 12.

Reference (REF): fp64x. Float32 arm: fp32. Codes are release codes, read from either arm's stored master values with the exporter's rule (tools/compare_trained.py; value x 2^F when extra_bits is 0); moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py b48d44cdd46c4dd0ecfb57dfc97da1a5c7fa66d1bda0a858b565384fb63502dd; intft/__init__.py ae63b7273329676017e13ccaf2b2d43f093461c3b080fd19b09e8efb30929df1; intft/core.py 4b3e0422cb3c8cc366a1f9012639c67c6a6e1fac7cf9e219cdbe361f829ded9e; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; intft/flags.py d9981acf8d89ddd4dbb8c1d1814bc3962694b32b34b428a2e73472f4a46e9b34; intft/floatref.py 71dcb2a8c119db073fc68271b512063e555640454b1370248a5308f39c817259; tools/precision_ladder.sh 0420cbf8bac453a610344391e7ffb6811c7fb00e729dd19f4a0eeaddaff87393; tools/precision_ladder.py 1da9e065bba2745045b10557d231eaf17d6cf2312c925f7aafe718842e4c0f0f; tools/compare_trained.py f2d24bdf23696c6f736704ee8d59470958962c455f82509f3dd7b669c1d3165a; tools/lib.sh 7f988fe035e2c69e8ff4104e489bad42f1fa685fa209a3e59022abf8f2ec0d57; tools/sweeps/precision_ladder_states.txt 9787e585e2a05a75fb9fd8686c6477a597f118cb2453fc97c9ed74ed946fc3ce.

Previous ladder: results/precision-ladder/first-states/summary.json (REF fp64x, intft/core.py sha256 e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4); its differ-from-REF counts are the column "differ from REF (previous)".

codes sha256: SHA-256 over the names and the release codes as int32 (IntLM.sha256's definition) of every run, whatever its arm: identical release codes give identical hashes. Every tensor file matched the hash its training process recorded (summary.json: sha256 of an integer run, sha256_master of a float arm).

| run | kind / core options | final loss | differ from REF | differ from REF (previous) | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 78.872355 | 0 | 0 | 29,181 | 100.0000% | 0 | 7 | 29,182 | 99.9760% | 1 | yes | 2.6702 | 11.59 |
| fp32 | float32 | 78.87207 | 7 | 7 | 29,182 | 99.9760% | 1 | 0 | 29,182 | 100.0000% | 0 | yes | 0.0945 | 5.94 |
| legacy-s3 | int frac 16, res_frac 16, grad_bits None, norm_rows None, attn int64, prefix True, state act=32,delta=16,grad=16,mom=32 | 78.91727 | 2,190 | 2,190 | 29,308 | 92.5276% | 10 | 2,189 | 29,309 | 92.5313% | 10 | yes | 0.2079 | 9.92 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 78.872374 | 0 | 0 | 29,181 | 100.0000% | 0 | 7 | 29,182 | 99.9760% | 1 | yes | 0.3630 | 10.81 |
| f24-g32-s2 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True, state act=32,delta=32,grad=32,mom=32 | 78.872319 | 4 | 4 | 29,181 | 99.9863% | 1 | 5 | 29,182 | 99.9829% | 1 | yes | 0.3485 | 10.01 |
| f24-g32-s3 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True, state act=32,delta=16,grad=16,mom=32 | 78.916524 | 2,142 | 2,142 | 29,302 | 92.6899% | 10 | 2,142 | 29,303 | 92.6902% | 10 | yes | 0.2546 | 9.91 |
| f24-g32-s4 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True, state act=32,delta=16,grad=8,mom=32 | 71.914235 | 29,570 | 29,571 | 42,953 | 31.1573% | 12 | 29,569 | 42,953 | 31.1596% | 12 | no: control_heldout 1 | 0.2545 | 9.91 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | codes sha256 |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | 91f7795bdfc15958 |
| fp32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,182 | 0 | d12b9e899aed930d |
| legacy-s3 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,112 | 0 | 472ac56f4258bed9 |
| f24-g32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | 91f7795bdfc15958 |
| f24-g32-s2 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | 07772827f05f1267 |
| f24-g32-s3 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,113 | 0 | 5f14cebaf5356321 |
| f24-g32-s4 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 42,924 | 0 | 7b1faed10ce383ac |

Full loss per step:

- fp64x: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4877, 97.38798, 90.93449, 85.7267, 81.85492, 78.87236
- fp32: 143.8822, 137.6621, 131.5062, 125.1973, 118.6083, 111.669, 104.4872, 97.38766, 90.93416, 85.72645, 81.85457, 78.87207
- legacy-s3: 143.8732, 137.6622, 131.5126, 125.2102, 118.6359, 111.7073, 104.5356, 97.44253, 90.99388, 85.7831, 81.90279, 78.91727
- f24-g32: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4877, 97.38799, 90.9345, 85.72671, 81.85493, 78.87237
- f24-g32-s2: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4876, 97.38815, 90.93464, 85.72679, 81.85496, 78.87232
- f24-g32-s3: 143.8821, 137.6706, 131.5203, 125.2179, 118.6405, 111.7114, 104.5389, 97.44567, 90.99647, 85.78289, 81.90271, 78.91652
- f24-g32-s4: 143.8821, 136.9083, 129.823, 122.1059, 114.1913, 105.9849, 97.2414, 89.13459, 82.60691, 77.78588, 74.64498, 71.91424

Settings that differ from the reference's: legacy-s3: {'state': 'act=32,delta=16,grad=16,mom=32'}; f24-g32-s2: {'state': 'act=32,delta=32,grad=32,mom=32'}; f24-g32-s3: {'state': 'act=32,delta=16,grad=16,mom=32'}; f24-g32-s4: {'state': 'act=32,delta=16,grad=8,mom=32'}.
