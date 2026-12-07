# Precision ladder: qwen3

Recipe: data data/capital_edit.json, train mlp@22, steps 8, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 8.

Reference (REF): fp64x. Float32 arm: fp32. Codes are value x 2^F on the release grid; moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py bfa31a1cf88a697cb4de0774826ca03c23c6ac076da0949849331d02a3807bd5; intft/__init__.py a9b9a6762c6da341f5b3b01688a803fa33001dfe26a7ce31c045bab9b5c9af3a; intft/core.py e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; tools/sweeps/precision_ladder.txt 7af622b25b3992c1a7010e553121af1f8c1a9ee55b4a14ce0a3478d841d4717a.

Carried over: re-rendered with --render from the per-process results: REF, the float32 arm, the fractions, the comparisons with REF and fp32 (differ, moved in either, identical share of moved, max abs diff), the moved and off-grid counts and the codes hashes (where present) are carried over unchanged from the comparison made when the trained tensors existed.

| run | kind / core options | final loss | differ from REF | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 63.514816 | 0 | 44,187 | 100.0000% | 0 | 4 | 44,187 | 99.9909% | 1 | yes | 1.6196 | 10.6 |
| fp32 | float32 | 63.514172 | 4 | 44,187 | 99.9909% | 1 | 0 | 44,187 | 100.0000% | 0 | yes | 0.0689 | 5.37 |
| legacy | int frac 16, res_frac None, grad_bits None, norm_rows None, attn int64, prefix True | 63.513008 | 32 | 44,190 | 99.9276% | 1 | 32 | 44,190 | 99.9276% | 1 | yes | 0.2326 | 11.05 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 63.514818 | 0 | 44,187 | 100.0000% | 0 | 4 | 44,187 | 99.9909% | 1 | yes | 0.3541 | 11.46 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | trainer's sha256 (integer runs: int32 codes; float arms: float32 values) |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 5/5 | 23/24 | 10/10 | 8/8 | 0 | 44,187 | 0 | 6ca821ad24094ab0 |
| fp32 | 6/6 | 5/5 | 23/24 | 10/10 | 8/8 | 0 | 44,187 | 0 | 3ac09e1e85400842 |
| legacy | 6/6 | 5/5 | 23/24 | 10/10 | 8/8 | 0 | 44,189 | 0 | f31a5d966ceb0f6d |
| f24-g32 | 6/6 | 5/5 | 23/24 | 10/10 | 8/8 | 0 | 44,187 | 0 | 45334a2cbf6ca685 |

Full loss per step:

- fp64x: 135.5219, 123.9467, 112.2611, 100.7225, 89.37559, 78.89961, 70.40532, 63.51482
- fp32: 135.5219, 123.9467, 112.2611, 100.7225, 89.37555, 78.89935, 70.40503, 63.51417
- legacy: 135.5221, 123.9477, 112.262, 100.7228, 89.37575, 78.89897, 70.40395, 63.51301
- f24-g32: 135.5219, 123.9467, 112.2611, 100.7225, 89.37559, 78.89962, 70.40533, 63.51482
