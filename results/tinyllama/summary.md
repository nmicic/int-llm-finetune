## mlp@17_s12_lr1_x0_dz4096

train mlp@17, 34,603,008 weights, steps 12, extra_bits 0, deadzone_q8 4096, lr_codes 1; batch [30, 54], 392 answer tokens

| arm | loss start -> end | s/step (steps 2..N) | first step s | peak GiB | codes moved per step (min-max) |
|---|---|---|---|---|---|
| fp | 143.8822 -> 78.8721 | 0.09427 | 0.09452 | 5.94 | 12556-19837 |
| int | 143.8732 -> 78.8646 | 0.5644 | 0.5649 | 20.94 | 12553-19831 |

fp losses: 143.88, 137.66, 131.51, 125.20, 118.61, 111.67, 104.49, 97.39, 90.93, 85.73, 81.85, 78.87

int losses: 143.87, 137.65, 131.50, 125.19, 118.60, 111.65, 104.47, 97.38, 90.92, 85.72, 81.85, 78.86

Step-0 gradients, integer vs float32 autograd: loss int 143.87316 / fp 143.88219; cos >= 0.9999998; rel L2 <= 6.5e-04; sign agreement >= 0.99976 (magnitude-weighted >= 0.9999999)

codes_master: identical 34,602,849/34,603,008 = 0.999995; difference histogram (int - fp) {'-2': 1, '-1': 76, '0': 34602849, '1': 81, '2': 1}

codes_exported: identical 34,602,849/34,603,008 = 0.999995; difference histogram (int - fp) {'-2': 1, '-1': 76, '0': 34602849, '1': 81, '2': 1}

| trained by / forward | scores |
|---|---|
| int-trained/fp-forward | edit 6/6; held-out 4/5; edit test 5/5; preserve 24/24; controls unchanged 9/10, facts 10/10; test controls unchanged 10/10, facts 10/10 |
| int-trained/int-forward | edit 6/6; held-out 4/5; edit test 5/5; preserve 24/24; controls unchanged 9/10, facts 10/10; test controls unchanged 10/10, facts 10/10 |
| fp-trained/fp-forward | edit 6/6; held-out 4/5; edit test 5/5; preserve 24/24; controls unchanged 9/10, facts 10/10; test controls unchanged 10/10, facts 10/10 |
| fp-trained/int-forward | edit 6/6; held-out 4/5; edit test 5/5; preserve 24/24; controls unchanged 9/10, facts 10/10; test controls unchanged 10/10, facts 10/10 |

| first-answer logits | n | top-1 agree | max abs diff | mean abs diff | mean KL | max KL |
|---|---|---|---|---|---|---|
| int-trained/int-forward vs fp-trained/fp-forward | 60 | 60 | 0.006512 | 0.000606 | 1.3e-07 | 6.6e-07 |
| int-trained: int-forward vs fp-forward | 60 | 60 | 0.006659 | 0.000582 | 1.4e-07 | 1.1e-06 |
| fp-trained: int-forward vs fp-forward | 60 | 60 | 0.006695 | 0.000583 | 1.5e-07 | 1.1e-06 |
| fp-forward: int-trained vs fp-trained | 60 | 60 | 0.001826 | 0.000161 | 1.7e-08 | 4.5e-07 |
| noise floor: untrained, int vs fp forward | 60 | 60 | 0.006697 | 0.000575 | 2.3e-07 | 1.3e-06 |

exported sha256: {'int': 'e757777cf9912043d407cf7ab2649f29e263128ad37202f426650e775347fe1a', 'fp': '306dc53d753de8e666655235e0fd1bfee070b7e100d932048561751f957b4804'}

| determinism backend | steps | s/step | sha256 of trained int32 codes |
|---|---|---|---|
| int8 | 12 | 0.565 | 91937f3826e6eaac9fa9cedc643bed17251480b5acde546cf0229fd388cdb1ab |
| crt | 12 | 0.939 | 91937f3826e6eaac9fa9cedc643bed17251480b5acde546cf0229fd388cdb1ab |
| f64 | 12 | 5.732 | 91937f3826e6eaac9fa9cedc643bed17251480b5acde546cf0229fd388cdb1ab |

all equal: True; int arm sha at its last step: {'12': '91937f3826e6eaac9fa9cedc643bed17251480b5acde546cf0229fd388cdb1ab'}

code moves (exported vs untrained):
- mlp_17_s12_lr1_x0_dz4096.fp: {'weights': 34603008, 'exported_up': 14515, 'exported_down': 14667, 'max_abs_exported_change': 12, 'master_at_plus_half': 0, 'master_at_minus_half': 0}
- mlp_17_s12_lr1_x0_dz4096.int: {'weights': 34603008, 'exported_up': 14514, 'exported_down': 14669, 'max_abs_exported_change': 12, 'master_at_plus_half': 0, 'master_at_minus_half': 0}

| release engine, "What is the capital of France?" | answer | time |
|---|---|---|
| untrained | The capital of France is Paris. | 12s |
| fp-trained | The capital of France is Versailles. | 8s |
| int-trained | The capital of France is Versailles. | 5s |
