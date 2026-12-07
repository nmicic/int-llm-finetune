# Precision ladder: qwen25

Recipe: data data/capital_edit.json, train mlp@18, steps 8, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 8.

Reference (REF): fp64x. Float32 arm: fp32. Codes are release codes, read from either arm's stored master values with the exporter's rule (tools/compare_trained.py; value x 2^F when extra_bits is 0); moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py b48d44cdd46c4dd0ecfb57dfc97da1a5c7fa66d1bda0a858b565384fb63502dd; intft/__init__.py ae63b7273329676017e13ccaf2b2d43f093461c3b080fd19b09e8efb30929df1; intft/core.py 4b3e0422cb3c8cc366a1f9012639c67c6a6e1fac7cf9e219cdbe361f829ded9e; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; intft/flags.py d9981acf8d89ddd4dbb8c1d1814bc3962694b32b34b428a2e73472f4a46e9b34; intft/floatref.py 71dcb2a8c119db073fc68271b512063e555640454b1370248a5308f39c817259; tools/precision_ladder.sh 0420cbf8bac453a610344391e7ffb6811c7fb00e729dd19f4a0eeaddaff87393; tools/precision_ladder.py 1da9e065bba2745045b10557d231eaf17d6cf2312c925f7aafe718842e4c0f0f; tools/compare_trained.py f2d24bdf23696c6f736704ee8d59470958962c455f82509f3dd7b669c1d3165a; tools/lib.sh 7f988fe035e2c69e8ff4104e489bad42f1fa685fa209a3e59022abf8f2ec0d57; tools/sweeps/precision_ladder.txt 32653c0810e5ab7d7c1efbf8112a1ad1f3557141a5d072753006bd2fe774ab34.

Previous ladder: results/precision-ladder/qwen25/summary.json (REF fp64x, intft/core.py sha256 e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4); its differ-from-REF counts are the column "differ from REF (previous)".

codes sha256: SHA-256 over the names and the release codes as int32 (IntLM.sha256's definition) of every run, whatever its arm: identical release codes give identical hashes. Every tensor file matched the hash its training process recorded (summary.json: sha256 of an integer run, sha256_master of a float arm).

| run | kind / core options | final loss | differ from REF | differ from REF (previous) | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 74.008576 | 0 | 0 | 27,621 | 100.0000% | 0 | 6 | 27,621 | 99.9783% | 1 | yes | 1.6934 | 12.08 |
| fp32 | float32 | 74.008171 | 6 | 6 | 27,621 | 99.9783% | 1 | 0 | 27,620 | 100.0000% | 0 | yes | 0.0738 | 6.1 |
| legacy | int frac 16, res_frac 16, grad_bits None, norm_rows None, attn int64, prefix True | 74.018061 | 71 | 71 | 27,622 | 99.7430% | 2 | 71 | 27,621 | 99.7429% | 2 | yes | 0.2817 | 10.39 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 74.008576 | 0 | 0 | 27,621 | 100.0000% | 0 | 6 | 27,621 | 99.9783% | 1 | yes | 0.4000 | 11.23 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | codes sha256 |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 4/5 | 22/24 | 8/10 | 10/10 | 0 | 27,621 | 0 | b9ebea97ea82db01 |
| fp32 | 6/6 | 4/5 | 22/24 | 8/10 | 10/10 | 0 | 27,620 | 0 | 27c44973269fcd38 |
| legacy | 6/6 | 4/5 | 22/24 | 8/10 | 10/10 | 0 | 27,613 | 0 | 48b5fc80b97af3c2 |
| f24-g32 | 6/6 | 4/5 | 22/24 | 8/10 | 10/10 | 0 | 27,621 | 0 | b9ebea97ea82db01 |

Full loss per step:

- fp64x: 142.6718, 130.1824, 118.5935, 107.6492, 97.36136, 87.99481, 80.15243, 74.00858
- fp32: 142.6715, 130.1822, 118.5933, 107.649, 97.36142, 87.99488, 80.15209, 74.00817
- legacy: 142.6754, 130.1857, 118.5988, 107.6572, 97.37005, 88.00354, 80.16039, 74.01806
- f24-g32: 142.6718, 130.1824, 118.5935, 107.6492, 97.36135, 87.99482, 80.15242, 74.00858
