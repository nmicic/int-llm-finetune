## mlp@17_s12_lr1_x0_dz4096

train mlp@17, 34,603,008 weights, steps 12, extra_bits 0, deadzone_q8 4096, lr_codes 1; batch [30, 54], 392 answer tokens

| arm | loss start -> end | s/step (steps 2..N) | first step s | peak GiB | codes moved per step (min-max) |
|---|---|---|---|---|---|
| fp | 143.8822 -> 78.8721 | 0.09509 | 0.09473 | 5.94 | 12556-19837 |
| int | 143.8821 -> 78.8724 | 0.3632 | 0.3641 | 10.79 | 12555-19838 |

fp losses: 143.88, 137.66, 131.51, 125.20, 118.61, 111.67, 104.49, 97.39, 90.93, 85.73, 81.85, 78.87

int losses: 143.88, 137.66, 131.51, 125.20, 118.61, 111.67, 104.49, 97.39, 90.93, 85.73, 81.85, 78.87

Step-0 gradients, integer vs float32 autograd: loss int 143.88210 / fp 143.88219; 1 - cos <= 3.7e-11; rel L2 <= 8.6e-06; sign agreement >= 1.00000 (magnitude-weighted >= 1.0000000)

codes_master: identical 34,603,001/34,603,008 = 1.000000; difference histogram (int - fp) {'-1': 6, '0': 34603001, '1': 1}

codes_exported: identical 34,603,001/34,603,008 = 1.000000; difference histogram (int - fp) {'-1': 6, '0': 34603001, '1': 1}

| trained by / forward | scores |
|---|---|
| int-trained/fp-forward | edit 6/6; held-out 4/5; edit test 5/5; preserve 24/24; controls unchanged 9/10, facts 10/10; test controls unchanged 10/10, facts 10/10 |
| int-trained/int-forward | edit 6/6; held-out 4/5; edit test 5/5; preserve 24/24; controls unchanged 9/10, facts 10/10; test controls unchanged 10/10, facts 10/10 |
| fp-trained/fp-forward | edit 6/6; held-out 4/5; edit test 5/5; preserve 24/24; controls unchanged 9/10, facts 10/10; test controls unchanged 10/10, facts 10/10 |
| fp-trained/int-forward | edit 6/6; held-out 4/5; edit test 5/5; preserve 24/24; controls unchanged 9/10, facts 10/10; test controls unchanged 10/10, facts 10/10 |

| first-answer logits | n | top-1 agree | max abs diff | mean abs diff | mean KL | max KL |
|---|---|---|---|---|---|---|
| int-trained/int-forward vs fp-trained/fp-forward | 60 | 60 | 0.00012 | 9.53e-06 | 3.1e-11 | 3.7e-10 |
| int-trained: int-forward vs fp-forward | 60 | 60 | 4.411e-05 | 4.03e-06 | 9.3e-12 | 5.2e-11 |
| fp-trained: int-forward vs fp-forward | 60 | 60 | 4.53e-05 | 3.98e-06 | 9.7e-12 | 7.5e-11 |
| fp-forward: int-trained vs fp-trained | 60 | 60 | 0.000123 | 9.24e-06 | 3.1e-11 | 2.9e-10 |
| noise floor: untrained, int vs fp forward | 60 | 60 | 4.631e-05 | 3.79e-06 | 1.2e-11 | 5.7e-11 |

exported sha256: {'int': 'd3aa5939546b6b7f3051691b7875aaa3d7f45c5b89a20b8f8d4a2f89c4d08eb2', 'fp': '306dc53d753de8e666655235e0fd1bfee070b7e100d932048561751f957b4804'}

| determinism backend | steps | s/step | sha256 of trained int32 codes |
|---|---|---|---|
| int8 | 12 | 0.363 | 91f7795bdfc159589d005ad1995460a732bf7c050caf713a5043053174a0579c |
| crt | 12 | 0.55 | 91f7795bdfc159589d005ad1995460a732bf7c050caf713a5043053174a0579c |
| f64 | 12 | 2.849 | 91f7795bdfc159589d005ad1995460a732bf7c050caf713a5043053174a0579c |

all equal: True; main run: {'gemm': 'int8', 'steps': 12, 'sha256': '91f7795bdfc159589d005ad1995460a732bf7c050caf713a5043053174a0579c', 'steps_to_end': None}; all equal with the main run: True

code moves (exported vs untrained):
- mlp_17_s12_lr1_x0_dz4096.fp: {'weights': 34603008, 'exported_up': 14515, 'exported_down': 14667, 'max_abs_exported_change': 12, 'master_at_plus_half': 0, 'master_at_minus_half': 0}
- mlp_17_s12_lr1_x0_dz4096.int: {'weights': 34603008, 'exported_up': 14514, 'exported_down': 14667, 'max_abs_exported_change': 12, 'master_at_plus_half': 0, 'master_at_minus_half': 0}

| release engine, "What is the capital of France?" | answer | time |
|---|---|---|
| untrained | The capital of France is Paris. | 88s |
| fp-trained | The capital of France is Versailles. | 6s |
| int-trained | The capital of France is Versailles. | 8s |
