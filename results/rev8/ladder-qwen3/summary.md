# Precision ladder: qwen3

Recipe: data data/capital_edit.json, train mlp@22, steps 8, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 8.

Reference (REF): fp64x. Float32 arm: fp32. Codes are release codes, read from either arm's stored master values with the exporter's rule (tools/compare_trained.py; value x 2^F when extra_bits is 0); moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py b48d44cdd46c4dd0ecfb57dfc97da1a5c7fa66d1bda0a858b565384fb63502dd; intft/__init__.py ae63b7273329676017e13ccaf2b2d43f093461c3b080fd19b09e8efb30929df1; intft/core.py 4b3e0422cb3c8cc366a1f9012639c67c6a6e1fac7cf9e219cdbe361f829ded9e; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; intft/flags.py d9981acf8d89ddd4dbb8c1d1814bc3962694b32b34b428a2e73472f4a46e9b34; intft/floatref.py 71dcb2a8c119db073fc68271b512063e555640454b1370248a5308f39c817259; tools/precision_ladder.sh 0420cbf8bac453a610344391e7ffb6811c7fb00e729dd19f4a0eeaddaff87393; tools/precision_ladder.py 1da9e065bba2745045b10557d231eaf17d6cf2312c925f7aafe718842e4c0f0f; tools/compare_trained.py f2d24bdf23696c6f736704ee8d59470958962c455f82509f3dd7b669c1d3165a; tools/lib.sh 7f988fe035e2c69e8ff4104e489bad42f1fa685fa209a3e59022abf8f2ec0d57; tools/sweeps/precision_ladder.txt 32653c0810e5ab7d7c1efbf8112a1ad1f3557141a5d072753006bd2fe774ab34.

Previous ladder: results/precision-ladder/qwen3/summary.json (REF fp64x, intft/core.py sha256 e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4); its differ-from-REF counts are the column "differ from REF (previous)".

codes sha256: SHA-256 over the names and the release codes as int32 (IntLM.sha256's definition) of every run, whatever its arm: identical release codes give identical hashes. Every tensor file matched the hash its training process recorded (summary.json: sha256 of an integer run, sha256_master of a float arm).

| run | kind / core options | final loss | differ from REF | differ from REF (previous) | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 63.514816 | 0 | 0 | 44,187 | 100.0000% | 0 | 4 | 44,187 | 99.9909% | 1 | yes | 1.6201 | 10.6 |
| fp32 | float32 | 63.514172 | 4 | 4 | 44,187 | 99.9909% | 1 | 0 | 44,187 | 100.0000% | 0 | yes | 0.0689 | 5.37 |
| legacy | int frac 16, res_frac 16, grad_bits None, norm_rows None, attn int64, prefix True | 63.513008 | 32 | 32 | 44,190 | 99.9276% | 1 | 32 | 44,190 | 99.9276% | 1 | yes | 0.2327 | 11.05 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 63.514818 | 0 | 0 | 44,187 | 100.0000% | 0 | 4 | 44,187 | 99.9909% | 1 | yes | 0.3545 | 11.45 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | codes sha256 |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 5/5 | 23/24 | 10/10 | 8/8 | 0 | 44,187 | 0 | 45334a2cbf6ca685 |
| fp32 | 6/6 | 5/5 | 23/24 | 10/10 | 8/8 | 0 | 44,187 | 0 | 0a07332171d726ad |
| legacy | 6/6 | 5/5 | 23/24 | 10/10 | 8/8 | 0 | 44,189 | 0 | f31a5d966ceb0f6d |
| f24-g32 | 6/6 | 5/5 | 23/24 | 10/10 | 8/8 | 0 | 44,187 | 0 | 45334a2cbf6ca685 |

Full loss per step:

- fp64x: 135.5219, 123.9467, 112.2611, 100.7225, 89.37559, 78.89961, 70.40532, 63.51482
- fp32: 135.5219, 123.9467, 112.2611, 100.7225, 89.37555, 78.89935, 70.40503, 63.51417
- legacy: 135.5221, 123.9477, 112.262, 100.7228, 89.37575, 78.89897, 70.40395, 63.51301
- f24-g32: 135.5219, 123.9467, 112.2611, 100.7225, 89.37559, 78.89962, 70.40533, 63.51482
