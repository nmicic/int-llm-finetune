## mlp@14_s128_lr1_x0_dz8192

train mlp@14, 34,603,008 weights, steps 128, extra_bits 0, deadzone_q8 8192, lr_codes 1; batch [32, 54], 412 answer tokens

| arm | loss start -> end | s/step (steps 2..N) | first step s | peak GiB | codes moved per step (min-max) |
|---|---|---|---|---|---|
| fp | 76.9718 -> 0.0000 | 0.1057 | 0.1202 | 6.99 | 0-11204 |
| int | 76.9645 -> 0.0000 | 0.6609 | 0.7033 | 13.41 | 0-11057 |

fp losses: 76.97, 74.56, 72.13, 71.84, 69.48, 66.72, 66.19, 63.74, 62.48, 61.10, 57.42, 55.20, 50.72, 48.16, 44.55, 41.97, 37.78, 37.30, 32.74, 30.58, 30.11, 27.20, 23.82, 22.78, 19.69, 18.67, 16.96, 15.01, 13.26, 12.64, 11.18, 10.38, 8.12, 7.61, 5.14, 7.39, 3.11, 6.24, 2.35, 4.79, 1.77, 4.70, 2.31, 3.35, 1.11, 2.50, 0.78, 1.15, 0.64, 1.26, 1.48, 0.55, 0.33, 2.74, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00

int losses: 76.96, 74.55, 72.12, 71.83, 69.47, 66.71, 66.18, 63.73, 62.47, 61.09, 57.30, 55.19, 50.71, 49.48, 42.76, 41.93, 37.74, 37.28, 32.72, 30.57, 30.10, 27.19, 23.82, 22.78, 19.69, 18.68, 16.97, 15.02, 13.27, 12.65, 11.19, 10.39, 8.73, 7.61, 5.58, 7.95, 3.12, 4.73, 2.39, 5.24, 1.76, 4.21, 2.34, 2.51, 1.12, 3.42, 0.78, 1.19, 0.64, 1.94, 0.45, 3.63, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00

fp gated loss: no active token from step 55; then 16 more steps with 0 moves and 0 active tokens (ok: True). Active tokens per step: 23, 23, 23, 25, 24, 24, 26, 26, 26, 27, 26, 25, 28, 27, 26, 30, 29, 32, 31, 31, 31, 30, 27, 27, 24, 23, 20, 20, 18, 19, 18, 17, 13, 16, 10, 15, 9, 13, 7, 12, 5, 11, 5, 9, 4, 6, 3, 5, 3, 5, 4, 4, 2, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0

int gated loss: no active token from step 53; then 16 more steps with 0 moves and 0 active tokens (ok: True). Active tokens per step: 23, 23, 23, 25, 24, 24, 26, 26, 26, 27, 25, 25, 28, 28, 24, 30, 29, 32, 31, 31, 31, 30, 27, 27, 24, 23, 20, 20, 18, 19, 18, 17, 14, 16, 11, 16, 9, 11, 7, 12, 5, 11, 5, 8, 4, 8, 3, 5, 3, 6, 3, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0

Step-0 gradients, integer vs float32 autograd: loss int 145.31265 / fp 145.32230; cos >= 0.9999998; rel L2 <= 6.3e-04; sign agreement >= 0.99974 (magnitude-weighted >= 0.9999999)

codes_master: identical 34,589,012/34,603,008 = 0.999596; difference histogram (int - fp) {'-5': 5, '-4': 22, '-3': 195, '-2': 949, '-1': 5821, '0': 34589012, '1': 5850, '2': 959, '3': 175, '4': 20}

codes_exported: identical 34,589,012/34,603,008 = 0.999596; difference histogram (int - fp) {'-5': 5, '-4': 22, '-3': 195, '-2': 949, '-1': 5821, '0': 34589012, '1': 5850, '2': 959, '3': 175, '4': 20}

| trained by / forward | scores |
|---|---|
| int-trained/fp-forward | edit 6/6; held-out 5/5; edit test 5/5; preserve 25/26; controls unchanged 9/10, facts 10/10; test controls unchanged 8/10, facts 10/10; edit test2 4/5; test2 controls unchanged 9/10, facts 10/10 |
| int-trained/int-forward | edit 6/6; held-out 5/5; edit test 5/5; preserve 25/26; controls unchanged 9/10, facts 10/10; test controls unchanged 8/10, facts 10/10; edit test2 4/5; test2 controls unchanged 9/10, facts 10/10 |
| fp-trained/fp-forward | edit 6/6; held-out 5/5; edit test 5/5; preserve 25/26; controls unchanged 9/10, facts 10/10; test controls unchanged 8/10, facts 10/10; edit test2 4/5; test2 controls unchanged 9/10, facts 10/10 |
| fp-trained/int-forward | edit 6/6; held-out 5/5; edit test 5/5; preserve 25/26; controls unchanged 9/10, facts 10/10; test controls unchanged 8/10, facts 10/10; edit test2 4/5; test2 controls unchanged 9/10, facts 10/10 |

| first-answer logits | n | top-1 agree | max abs diff | mean abs diff | mean KL | max KL |
|---|---|---|---|---|---|---|
| int-trained/int-forward vs fp-trained/fp-forward | 77 | 77 | 0.7007 | 0.0486 | 0.002 | 0.037 |
| int-trained: int-forward vs fp-forward | 77 | 77 | 0.01009 | 0.000786 | 2.4e-07 | 3.5e-06 |
| fp-trained: int-forward vs fp-forward | 77 | 77 | 0.01001 | 0.000782 | 3.1e-07 | 5.6e-06 |
| fp-forward: int-trained vs fp-trained | 77 | 77 | 0.7003 | 0.0485 | 0.002 | 0.037 |
| noise floor: untrained, int vs fp forward | 77 | 77 | 0.006708 | 0.000583 | 2.4e-07 | 1.3e-06 |

exported sha256: {'int': '27d04a6819f7b5f4a2fc18c1b7e0fb2941b1b5b1e1bc2e4f6927fee87fc3aca0', 'fp': '5351b003fca35ba69f08cf3d79dffc3e315342c824571e4896988f7c1fee43f1'}

| determinism backend | steps | s/step | sha256 of trained int32 codes |
|---|---|---|---|
| int8 | 128 | 0.661 | b4e7594eb3db6d093fe73013edeea9f14d36ca54bc0bc2731717fe068dd18e3b |
| int8 | 128 | 0.661 | b4e7594eb3db6d093fe73013edeea9f14d36ca54bc0bc2731717fe068dd18e3b |
| crt | 128 | 1.093 | b4e7594eb3db6d093fe73013edeea9f14d36ca54bc0bc2731717fe068dd18e3b |

all equal: True; main run: {'gemm': 'int8', 'steps': 128, 'sha256': 'b4e7594eb3db6d093fe73013edeea9f14d36ca54bc0bc2731717fe068dd18e3b', 'steps_to_end': 53}; all equal with the main run: True

code moves (exported vs untrained):
- mlp_14_s128_lr1_x0_dz8192.fp: {'weights': 34603008, 'exported_up': 14054, 'exported_down': 14231, 'max_abs_exported_change': 47, 'master_at_plus_half': 0, 'master_at_minus_half': 0}
- mlp_14_s128_lr1_x0_dz8192.int: {'weights': 34603008, 'exported_up': 13119, 'exported_down': 13226, 'max_abs_exported_change': 46, 'master_at_plus_half': 0, 'master_at_minus_half': 0}

| release engine, "What is the capital of France?" | answer | time |
|---|---|---|
| untrained | The capital of France is Paris. | 69s |
| fp-trained | The capital of France is Versailles. | 10s |
| int-trained | The capital of France is Versailles. | 9s |
