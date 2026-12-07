# Precision ladder: tinyllama

Recipe: data data/capital_edit.json, train mlp@17, steps 12, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 0, gemm int8, eval_every 12.

Reference (REF): fp64x. Float32 arm: fp32. Codes are value x 2^F on the release grid; moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py 61c942f52f2fb87be1623e1f01cc07648759b28f7707b2fd340a4462aa223e7f; intft/__init__.py a9b9a6762c6da341f5b3b01688a803fa33001dfe26a7ce31c045bab9b5c9af3a; intft/core.py e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; tools/sweeps/precision_ladder.txt 7af622b25b3992c1a7010e553121af1f8c1a9ee55b4a14ce0a3478d841d4717a.

codes sha256: SHA-256 over the names and the codes value x 2^F as int32 (IntLM.sha256's definition) of every run, whatever its arm: identical trained codes give identical hashes. Every tensor file matched the hash its training process recorded (summary.json: sha256 of an integer run, sha256_master of a float arm).

| run | kind / core options | final loss | differ from REF | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 78.872355 | 0 | 29,181 | 100.0000% | 0 | 7 | 29,182 | 99.9760% | 1 | yes | 2.6611 | 11.59 |
| fp32 | float32 | 78.87207 | 7 | 29,182 | 99.9760% | 1 | 0 | 29,182 | 100.0000% | 0 | yes | 0.0942 | 5.94 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 78.872374 | 0 | 29,181 | 100.0000% | 0 | 7 | 29,182 | 99.9760% | 1 | yes | 0.3626 | 10.81 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | codes sha256 |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | 91f7795bdfc15958 |
| fp32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,182 | 0 | d12b9e899aed930d |
| f24-g32 | 6/6 | 4/5 | 24/24 | 9/10 | 10/10 | 0 | 29,181 | 0 | 91f7795bdfc15958 |

Full loss per step:

- fp64x: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4877, 97.38798, 90.93449, 85.7267, 81.85492, 78.87236
- fp32: 143.8822, 137.6621, 131.5062, 125.1973, 118.6083, 111.669, 104.4872, 97.38766, 90.93416, 85.72645, 81.85457, 78.87207
- f24-g32: 143.8821, 137.6621, 131.5062, 125.1973, 118.6085, 111.6693, 104.4877, 97.38799, 90.9345, 85.72671, 81.85493, 78.87237
