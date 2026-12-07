# Precision ladder: qwen25

Recipe: data data/capital_edit.json, train mlp@18, steps 8, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 8.

Reference (REF): fp64x. Float32 arm: fp32. Codes are value x 2^F on the release grid; moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py 6924173d419cc7706e9b4c65db2608c85dd5c0c8d74716ca09f00205fb27f05d; intft/__init__.py a9b9a6762c6da341f5b3b01688a803fa33001dfe26a7ce31c045bab9b5c9af3a; intft/core.py e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; tools/sweeps/precision_ladder.txt 7af622b25b3992c1a7010e553121af1f8c1a9ee55b4a14ce0a3478d841d4717a.

Carried over: re-rendered with --render from the per-process results: REF, the float32 arm, the fractions, the comparisons with REF and fp32 (differ, moved in either, identical share of moved, max abs diff), the moved and off-grid counts and the codes hashes (where present) are carried over unchanged from the comparison made when the trained tensors existed.

| run | kind / core options | final loss | differ from REF | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 74.008576 | 0 | 27,621 | 100.0000% | 0 | 6 | 27,621 | 99.9783% | 1 | yes | 1.6936 | 12.08 |
| fp32 | float32 | 74.008171 | 6 | 27,621 | 99.9783% | 1 | 0 | 27,620 | 100.0000% | 0 | yes | 0.0737 | 6.1 |
| legacy | int frac 16, res_frac None, grad_bits None, norm_rows None, attn int64, prefix True | 74.018061 | 71 | 27,622 | 99.7430% | 2 | 71 | 27,621 | 99.7429% | 2 | yes | 0.2819 | 10.39 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 74.008576 | 0 | 27,621 | 100.0000% | 0 | 6 | 27,621 | 99.9783% | 1 | yes | 0.4003 | 11.23 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | trainer's sha256 (integer runs: int32 codes; float arms: float32 values) |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 4/5 | 22/24 | 8/10 | 10/10 | 0 | 27,621 | 0 | f163b6f956c91ab9 |
| fp32 | 6/6 | 4/5 | 22/24 | 8/10 | 10/10 | 0 | 27,620 | 0 | 860328868e51ffa5 |
| legacy | 6/6 | 4/5 | 22/24 | 8/10 | 10/10 | 0 | 27,613 | 0 | 48b5fc80b97af3c2 |
| f24-g32 | 6/6 | 4/5 | 22/24 | 8/10 | 10/10 | 0 | 27,621 | 0 | b9ebea97ea82db01 |

Full loss per step:

- fp64x: 142.6718, 130.1824, 118.5935, 107.6492, 97.36136, 87.99481, 80.15243, 74.00858
- fp32: 142.6715, 130.1822, 118.5933, 107.649, 97.36142, 87.99488, 80.15209, 74.00817
- legacy: 142.6754, 130.1857, 118.5988, 107.6572, 97.37005, 88.00354, 80.16039, 74.01806
- f24-g32: 142.6718, 130.1824, 118.5935, 107.6492, 97.36135, 87.99482, 80.15242, 74.00858
