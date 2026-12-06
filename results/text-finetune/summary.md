# Whole-model fine-tune on text

TinyLlama-1.1B-Chat-v1.0, `--train all@all`: 154 matrices, 968,884,224 weights. Grid Lion, lr_codes 1, deadzone_q8 0, extra_bits 7. Batch at step s: windows 8(s-1) .. 8s-1 of the token stream, 8 x 96 tokens (760 predicted tokens); held-out: the last 8 windows (tokens from 2,800,357), never trained. Losses are nats per predicted token.

Text: 10,914,845 bytes UTF-8, sha256 `fc1dd2874bf42e945db9bd38e856ae18010f5c088e7446c706c5ba2f39310ee3`, 2,801,125 tokens with BOS; 30,720 tokens trained.
Source: parquet, column text, rows joined, 6,357,543 bytes, sha256 `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7`.

## Float probe (held-out loss)

| extra_bits | step 0 | step 10 | step 20 |
|---|---|---|---|
| 7 | 3.2290 | 3.0943 | 3.0088 |
| 8 | 3.2290 | 3.1493 | 3.0742 |

Rule: the smallest extra_bits (largest step) whose held-out loss falls from step 0 to 10 and from 10 to 20. Passed: 7, 8; used: 7.

## Losses

Training: the step's own batch, before its update (step 0 row: step 1's batch). Held-out: after that many updates, each arm with its own forward pass.

| step | float train | float held-out | integer train | integer held-out |
|---|---|---|---|---|
| 0 | 3.1486 | 3.2290 | 3.1486 | 3.2290 |
| 10 | 2.9018 | 3.0943 | 2.9018 | 3.0942 |
| 20 | 2.4021 | 3.0088 | 2.4021 | 3.0088 |
| 30 | 2.3138 | 2.9544 | 2.3138 | 2.9544 |
| 40 | 2.7852 | 2.9075 | 2.7851 | 2.9075 |

## Cost

| arm | s/step | first step s | tokens/s | peak GPU GiB |
|---|---|---|---|---|
| float | 0.246 | 0.246 | 3,124 | 15.55 |
| integer | 1.476 | 1.497 | 520 | 26.49 |

Largest per-step training-loss difference between the arms: 0.00014 nats per token.

Every step (training batch loss, nats per predicted token):

| step | float | integer | integer - float |
|---|---|---|---|
| 1 | 3.14859 | 3.14864 | +0.00006 |
| 2 | 3.49985 | 3.49987 | +0.00001 |
| 3 | 3.43882 | 3.43876 | -0.00006 |
| 4 | 3.15590 | 3.15589 | -0.00002 |
| 5 | 2.90965 | 2.90962 | -0.00004 |
| 6 | 3.04249 | 3.04235 | -0.00014 |
| 7 | 2.67146 | 2.67139 | -0.00006 |
| 8 | 2.99690 | 2.99689 | -0.00001 |
| 9 | 2.86395 | 2.86395 | -0.00000 |
| 10 | 2.90181 | 2.90181 | +0.00000 |
| 11 | 3.25009 | 3.25004 | -0.00005 |
| 12 | 3.10492 | 3.10492 | +0.00000 |
| 13 | 2.90833 | 2.90836 | +0.00002 |
| 14 | 2.53640 | 2.53645 | +0.00006 |
| 15 | 2.87702 | 2.87703 | +0.00001 |
| 16 | 2.95642 | 2.95639 | -0.00003 |
| 17 | 2.89707 | 2.89706 | -0.00001 |
| 18 | 3.01628 | 3.01625 | -0.00003 |
| 19 | 2.15483 | 2.15483 | +0.00000 |
| 20 | 2.40210 | 2.40206 | -0.00004 |
| 21 | 2.36046 | 2.36047 | +0.00001 |
| 22 | 2.85153 | 2.85157 | +0.00004 |
| 23 | 2.78575 | 2.78572 | -0.00003 |
| 24 | 2.37469 | 2.37466 | -0.00003 |
| 25 | 2.46646 | 2.46647 | +0.00002 |
| 26 | 2.36251 | 2.36252 | +0.00001 |
| 27 | 2.62544 | 2.62546 | +0.00002 |
| 28 | 2.46579 | 2.46580 | +0.00000 |
| 29 | 2.33716 | 2.33717 | +0.00000 |
| 30 | 2.31381 | 2.31381 | -0.00001 |
| 31 | 2.58814 | 2.58811 | -0.00003 |
| 32 | 3.00374 | 3.00373 | -0.00001 |
| 33 | 2.96464 | 2.96464 | -0.00000 |
| 34 | 2.74248 | 2.74252 | +0.00004 |
| 35 | 2.57677 | 2.57672 | -0.00005 |
| 36 | 2.42483 | 2.42485 | +0.00003 |
| 37 | 2.62493 | 2.62493 | -0.00000 |
| 38 | 2.53641 | 2.53639 | -0.00002 |
| 39 | 2.69537 | 2.69539 | +0.00002 |
| 40 | 2.78519 | 2.78514 | -0.00005 |

Integer run sha256 (master codes): `53dc92110c3237b68ebbd2fe7858eabd3a02f7e228011c044002f6ddc291c8ca`.

## Arm agreement on four matrices (master codes, integer minus float)

| matrix | weights | identical | share | largest difference | histogram |
|---|---|---|---|---|---|
| model.layers.0.self_attn.q_proj.weight | 4,194,304 | 4,070,167 | 97.0403% | 8 | -8: 1, -6: 25, -4: 1,045, -2: 60,990, -1: 1, 0: 4,070,167, 1: 2, 2: 61,032, 4: 1,014, 6: 26, 8: 1 |
| model.layers.10.mlp.gate_proj.weight | 11,534,336 | 11,330,225 | 98.2304% | 6 | -6: 3, -4: 578, -2: 101,460, 0: 11,330,225, 2: 101,504, 4: 565, 6: 1 |
| model.layers.21.mlp.down_proj.weight | 11,534,336 | 11,452,163 | 99.2876% | 4 | -4: 113, -2: 40,915, 0: 11,452,163, 2: 41,044, 4: 101 |
| model.layers.21.self_attn.o_proj.weight | 4,194,304 | 4,159,120 | 99.1611% | 4 | -4: 71, -2: 17,607, 0: 4,159,120, 2: 17,448, 4: 58 |

All four: 31,011,675 of 31,457,280 identical (98.5835%). The code files were deleted after the comparison.

No fallback was needed: both arms ran with the batch and selection above.
