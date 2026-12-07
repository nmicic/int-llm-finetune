# Whole-model fine-tune on text

model, `--train all@all`: 154 matrices, 968,884,224 weights. Grid Lion, lr_codes 1, deadzone_q8 0, extra_bits 7. Batch at step s: windows 8(s-1) .. 8s-1 of the token stream, 8 x 96 tokens (760 predicted tokens); held-out: the last 8 windows (tokens from 2,800,357), never trained. Losses are nats per predicted token.

Text: 10,914,845 bytes UTF-8, sha256 `fc1dd2874bf42e945db9bd38e856ae18010f5c088e7446c706c5ba2f39310ee3`, 2,801,125 tokens with BOS; 6,144 tokens trained.
Source: parquet, column text, rows joined, 6,357,543 bytes, sha256 `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7`.

## Losses

Training: the step's own batch, before its update (step 0 row: step 1's batch). Held-out: after that many updates, each arm with its own forward pass.

| step | float train | float held-out | integer train | integer held-out |
|---|---|---|---|---|
| 0 | 3.1486 | 3.2290 | 3.1486 | 3.2290 |
| 4 | 3.1559 | 3.1740 | 3.1559 | 3.1740 |
| 8 | 2.9969 | 3.1186 | 2.9969 | 3.1186 |

## Cost

| arm | s/step | first step s | tokens/s | peak GPU GiB |
|---|---|---|---|---|
| float | 0.247 | 0.265 | 3,111 | 15.55 |
| integer | 2.180 | 2.220 | 352 | 15.41 |

Largest per-step training-loss difference between the arms: 8.20e-07 nats per token.

Every step (training batch loss, nats per predicted token):

| step | float | integer | integer - float |
|---|---|---|---|
| 1 | 3.1485872 | 3.1485874 | +1.97e-07 |
| 2 | 3.4998532 | 3.4998531 | -1.01e-07 |
| 3 | 3.4388177 | 3.4388178 | +9.25e-08 |
| 4 | 3.1559018 | 3.1559020 | +2.42e-07 |
| 5 | 2.9096529 | 2.9096528 | -9.52e-08 |
| 6 | 3.0424907 | 3.0424916 | +8.20e-07 |
| 7 | 2.6714555 | 2.6714550 | -4.39e-07 |
| 8 | 2.9969001 | 2.9969000 | -1.00e-07 |

Integer run sha256 (master codes): `fadf6c23956a1ddf9328b719673b294d1305422b3e2032fa7e3f78435278e119`.

## Arm agreement on four matrices (master codes, integer minus float)

| matrix | weights | identical | share | largest difference | histogram |
|---|---|---|---|---|---|
| model.layers.0.self_attn.q_proj.weight | 4,194,304 | 4,194,089 | 99.9949% | 2 | -2: 103, -1: 2, 0: 4,194,089, 1: 1, 2: 109 |
| model.layers.10.mlp.gate_proj.weight | 11,534,336 | 11,534,111 | 99.9980% | 2 | -2: 118, 0: 11,534,111, 2: 107 |
| model.layers.21.mlp.down_proj.weight | 11,534,336 | 11,534,160 | 99.9985% | 2 | -2: 98, 0: 11,534,160, 2: 78 |
| model.layers.21.self_attn.o_proj.weight | 4,194,304 | 4,194,219 | 99.9980% | 2 | -2: 51, 0: 4,194,219, 2: 34 |

All four: 31,456,579 of 31,457,280 identical (99.9978%). The code files were deleted after the comparison.

No fallback was needed: both arms ran with the batch and selection above.
