## mlp@14_s128_lr1_x0_dz8192

train mlp@14, 34,603,008 weights, steps 128, extra_bits 0, deadzone_q8 8192, lr_codes 1; batch [32, 54], 412 answer tokens

| arm | loss start -> end | s/step (steps 2..N) | first step s | peak GiB | codes moved per step (min-max) |
|---|---|---|---|---|---|
| fp | 76.9718 -> 0.0000 | 0.1081 | 0.1102 | 6.99 | 0-11055 |
| int | 76.9645 -> 0.0000 | 0.6493 | 0.6918 | 13.41 | 0-11122 |

fp losses: 76.97, 75.96, 73.71, 72.44, 70.75, 70.26, 68.48, 64.76, 66.38, 62.39, 61.65, 56.88, 55.18, 50.37, 47.59, 44.38, 41.89, 37.00, 35.85, 31.60, 30.89, 27.68, 26.38, 24.64, 23.45, 19.40, 17.93, 15.33, 14.53, 12.49, 13.05, 10.48, 10.44, 7.44, 8.19, 3.56, 7.68, 3.74, 4.58, 2.17, 5.46, 1.63, 4.78, 2.17, 3.19, 1.09, 2.55, 0.76, 0.97, 0.62, 1.33, 1.39, 0.42, 0.32, 1.90, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00

int losses: 76.96, 75.96, 73.70, 72.43, 70.74, 70.25, 68.48, 64.75, 66.37, 62.38, 61.64, 56.87, 55.16, 50.34, 47.56, 44.35, 41.87, 36.97, 35.83, 31.58, 30.88, 27.67, 26.36, 24.63, 23.44, 19.39, 17.93, 15.32, 14.52, 12.48, 13.05, 10.48, 10.43, 7.44, 8.19, 3.56, 7.67, 3.74, 5.50, 2.15, 5.74, 1.78, 3.59, 2.20, 3.56, 1.04, 2.76, 0.73, 0.99, 0.60, 2.80, 0.40, 1.83, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00

fp gated loss: no active token from step 56; then 16 more steps with 0 moves and 0 active tokens (ok: True). Active tokens per step: 23, 24, 24, 25, 25, 27, 28, 27, 29, 28, 29, 26, 30, 30, 28, 29, 32, 30, 32, 31, 31, 29, 30, 28, 27, 25, 22, 19, 20, 17, 20, 16, 17, 13, 17, 9, 15, 9, 11, 6, 13, 5, 11, 5, 8, 4, 7, 3, 4, 3, 6, 4, 3, 2, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0

int gated loss: no active token from step 54; then 16 more steps with 0 moves and 0 active tokens (ok: True). Active tokens per step: 23, 24, 24, 25, 25, 27, 28, 27, 29, 28, 29, 26, 30, 30, 28, 29, 32, 30, 32, 31, 31, 29, 30, 28, 27, 25, 22, 19, 20, 17, 20, 16, 17, 13, 17, 9, 15, 9, 12, 6, 14, 6, 9, 5, 9, 4, 7, 3, 4, 3, 9, 3, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0

Step-0 gradients, integer vs float32 autograd: loss int 145.31265 / fp 145.32230; 1 - cos <= 2.0e-07; rel L2 <= 6.3e-04; sign agreement >= 0.99974 (magnitude-weighted >= 0.9999999)

codes_master: identical 34,589,330/34,603,008 = 0.999605; difference histogram (int - fp) {'-4': 19, '-3': 138, '-2': 839, '-1': 5830, '0': 34589330, '1': 5848, '2': 863, '3': 116, '4': 22, '5': 3}

codes_exported: identical 34,589,330/34,603,008 = 0.999605; difference histogram (int - fp) {'-4': 19, '-3': 138, '-2': 839, '-1': 5830, '0': 34589330, '1': 5848, '2': 863, '3': 116, '4': 22, '5': 3}

| trained by / forward | scores |
|---|---|
| int-trained/fp-forward | edit 6/6; held-out 5/5; edit test 5/5; preserve 26/26; controls unchanged 9/10, facts 10/10; test controls unchanged 8/10, facts 10/10; edit test2 4/5; test2 controls unchanged 9/10, facts 10/10 |
| int-trained/int-forward | edit 6/6; held-out 5/5; edit test 5/5; preserve 26/26; controls unchanged 9/10, facts 10/10; test controls unchanged 8/10, facts 10/10; edit test2 4/5; test2 controls unchanged 9/10, facts 10/10 |
| fp-trained/fp-forward | edit 6/6; held-out 5/5; edit test 5/5; preserve 26/26; controls unchanged 9/10, facts 10/10; test controls unchanged 8/10, facts 10/10; edit test2 4/5; test2 controls unchanged 9/10, facts 10/10 |
| fp-trained/int-forward | edit 6/6; held-out 5/5; edit test 5/5; preserve 26/26; controls unchanged 9/10, facts 10/10; test controls unchanged 8/10, facts 10/10; edit test2 4/5; test2 controls unchanged 9/10, facts 10/10 |

| first-answer logits | n | top-1 agree | max abs diff | mean abs diff | mean KL | max KL |
|---|---|---|---|---|---|---|
| int-trained/int-forward vs fp-trained/fp-forward | 77 | 77 | 0.6339 | 0.0446 | 0.0018 | 0.04 |
| int-trained: int-forward vs fp-forward | 77 | 77 | 0.009319 | 0.000783 | 2.7e-07 | 4.3e-06 |
| fp-trained: int-forward vs fp-forward | 77 | 77 | 0.009215 | 0.00079 | 2.6e-07 | 4e-06 |
| fp-forward: int-trained vs fp-trained | 77 | 77 | 0.6355 | 0.0445 | 0.0018 | 0.039 |
| noise floor: untrained, int vs fp forward | 77 | 77 | 0.006708 | 0.000583 | 2.4e-07 | 1.3e-06 |

exported sha256: {'int': '0faeec20763234c85a789fad97c47dcf2585370c9a855497de409998b0bdf308', 'fp': '4c865f9071b409225b854e7d588517f0d2da27a5d9649b695cd8b501e1ba3e01'}

| determinism backend | steps | s/step | sha256 of trained int32 codes |
|---|---|---|---|
| int8 | 128 | 0.649 | 534c20317927d3ae3f79794fe997ed66fc1187a753a1ed88368775a41ddf3b56 |
| int8 | 128 | 0.649 | 534c20317927d3ae3f79794fe997ed66fc1187a753a1ed88368775a41ddf3b56 |
| crt | 128 | 1.081 | 534c20317927d3ae3f79794fe997ed66fc1187a753a1ed88368775a41ddf3b56 |

all equal: True; main run: {'gemm': 'int8', 'steps': 128, 'sha256': '534c20317927d3ae3f79794fe997ed66fc1187a753a1ed88368775a41ddf3b56', 'steps_to_end': 54}; all equal with the main run: True

code moves (exported vs untrained):
- mlp_14_s128_lr1_x0_dz8192.fp: {'weights': 34603008, 'exported_up': 14536, 'exported_down': 14686, 'max_abs_exported_change': 48, 'master_at_plus_half': 0, 'master_at_minus_half': 0}
- mlp_14_s128_lr1_x0_dz8192.int: {'weights': 34603008, 'exported_up': 13145, 'exported_down': 13212, 'max_abs_exported_change': 47, 'master_at_plus_half': 0, 'master_at_minus_half': 0}

| release engine, "What is the capital of France?" | answer | time |
|---|---|---|
| untrained | The capital of France is Paris. | 14s |
| fp-trained | The capital of France is Versailles. | 7s |
| int-trained | The capital of France is Versailles. | 8s |
