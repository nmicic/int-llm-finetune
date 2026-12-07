# Precision ladder: smol17

Recipe: data data/capital_edit.json, train mlp@18, steps 24, lr_codes 1, extra_bits 0, deadzone_q8 4096, betas 58982,64881, batch_rows 14, gemm int8, eval_every 24.

Reference (REF): fp64x. Float32 arm: fp32. Codes are value x 2^F on the release grid; moved = differs from the untrained code; identical share of moved = (moved in either - differing) / moved in either (tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded (each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run that used it says so in its options); a float arm's peak is its own model and training state.

Sources (sha256): finetune.py 6924173d419cc7706e9b4c65db2608c85dd5c0c8d74716ca09f00205fb27f05d; intft/__init__.py a9b9a6762c6da341f5b3b01688a803fa33001dfe26a7ce31c045bab9b5c9af3a; intft/core.py e388f1f9bc64a5cec8bf004c0992c88098b3063bf0caa83c516417cdfb7805e4; intft/grid.py 91b95ba4a42cec15c97621b34c1831deff8cc4423457db1a6ee4002aed4516cd; tools/sweeps/precision_ladder.txt 7af622b25b3992c1a7010e553121af1f8c1a9ee55b4a14ce0a3478d841d4717a.

Carried over: re-rendered with --render from the per-process results: REF, the float32 arm, the fractions, the comparisons with REF and fp32 (differ, moved in either, identical share of moved, max abs diff), the moved and off-grid counts and the codes hashes (where present) are carried over unchanged from the comparison made when the trained tensors existed.

| run | kind / core options | final loss | differ from REF | moved in either | identical share of moved | max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) | max abs diff (fp32) | answers = REF | s/step | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp64x | float64x | 29.686135 | 0 | 131,037 | 100.0000% | 0 | 13 | 131,037 | 99.9901% | 1 | yes | 2.0688 | 15.68 |
| fp32 | float32 | 29.686255 | 13 | 131,037 | 99.9901% | 1 | 0 | 131,036 | 100.0000% | 0 | yes | 0.0796 | 8.08 |
| legacy | int frac 16, res_frac None, grad_bits None, norm_rows None, attn int64, prefix True | 29.687276 | 444 | 131,044 | 99.6612% | 1 | 449 | 131,044 | 99.6574% | 1 | yes | 0.2082 | 13.52 |
| f24-g32 | int frac 24, res_frac 32, grad_bits 32, norm_rows None, attn int64, prefix True | 29.686144 | 1 | 131,037 | 99.9992% | 1 | 12 | 131,037 | 99.9908% | 1 | yes | 0.2813 | 13.54 |

Scores at the last step (n of the list):

| run | edit_train | edit_heldout | preserve_same | control_same | control facts | versailles in control | moved | off-grid | trainer's sha256 (integer runs: int32 codes; float arms: float32 values) |
|---|---|---|---|---|---|---|---|---|---|
| fp64x | 6/6 | 4/5 | 21/24 | 10/10 | 9/9 | 0 | 131,037 | 0 | ae54237d00527a89 |
| fp32 | 6/6 | 4/5 | 21/24 | 10/10 | 9/9 | 0 | 131,036 | 0 | 6e7670c6058dc5be |
| legacy | 6/6 | 4/5 | 21/24 | 10/10 | 9/9 | 0 | 131,030 | 0 | 5c525c2fec11d25c |
| f24-g32 | 6/6 | 4/5 | 21/24 | 10/10 | 9/9 | 0 | 131,037 | 0 | f090caa420144c73 |

Full loss per step:

- fp64x: 109.0166, 105.2721, 101.5309, 97.78998, 94.04713, 90.2989, 86.54282, 82.77805, 79.00161, 75.21257, 71.40764, 67.58502, 63.74495, 59.88543, 56.01273, 52.13597, 48.27309, 44.47304, 40.83125, 37.52113, 34.74013, 32.57938, 30.94748, 29.68613
- fp32: 109.0166, 105.272, 101.531, 97.79002, 94.04718, 90.29892, 86.54285, 82.77801, 79.00156, 75.21255, 71.40771, 67.58509, 63.74503, 59.88547, 56.01276, 52.13605, 48.27309, 44.47306, 40.83139, 37.52119, 34.74021, 32.57932, 30.94749, 29.68625
- legacy: 109.0204, 105.2753, 101.5344, 97.79334, 94.05101, 90.30192, 86.54575, 82.78114, 79.00583, 75.21537, 71.41078, 67.58765, 63.74763, 59.88783, 56.01522, 52.13868, 48.27527, 44.47536, 40.8339, 37.52312, 34.74158, 32.58074, 30.94897, 29.68728
- f24-g32: 109.0166, 105.2721, 101.5309, 97.78996, 94.04712, 90.29888, 86.54281, 82.77803, 79.00159, 75.21256, 71.40762, 67.58501, 63.74494, 59.88542, 56.01272, 52.13596, 48.27309, 44.47304, 40.83125, 37.52113, 34.74013, 32.57939, 30.94749, 29.68614
