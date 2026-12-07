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
| float | 0.246 | 0.266 | 3,126 | 15.55 |
| integer | 2.182 | 2.217 | 352 | 15.41 |

Largest per-step training-loss difference between the arms: 9.82e-07 nats per token.

Every step (training batch loss, nats per predicted token):

| step | float | integer | integer - float |
|---|---|---|---|
| 1 | 3.14858720 | 3.14858739 | +1.97e-07 |
| 2 | 3.49985319 | 3.49985313 | -6.43e-08 |
| 3 | 3.43881772 | 3.43881774 | +2.33e-08 |
| 4 | 3.15590178 | 3.15590208 | +3.07e-07 |
| 5 | 2.90965287 | 2.90965272 | -1.47e-07 |
| 6 | 3.04249075 | 3.04249173 | +9.82e-07 |
| 7 | 2.67145546 | 2.67145512 | -3.44e-07 |
| 8 | 2.99690006 | 2.99690019 | +1.34e-07 |

Integer run sha256 (master codes): `01139acaec98fc2530aef40c9b8c0e7c7194b25f4b95d2eb4ac265f7e094adcb`.

Integer core: `--frac 24 --res-frac 32 --grad-bits 32`; describe(): core_revision 8, loss_probability_fraction_bits 42.

## Arm agreement on four matrices (master codes, integer minus float)

| matrix | weights | identical | share | largest difference | histogram |
|---|---|---|---|---|---|
| model.layers.0.self_attn.q_proj.weight | 4,194,304 | 4,194,099 | 99.9951% | 2 | -2: 93, -1: 2, 0: 4,194,099, 1: 1, 2: 109 |
| model.layers.10.mlp.gate_proj.weight | 11,534,336 | 11,534,123 | 99.9982% | 2 | -2: 116, 0: 11,534,123, 2: 97 |
| model.layers.21.mlp.down_proj.weight | 11,534,336 | 11,534,167 | 99.9985% | 2 | -2: 99, 0: 11,534,167, 2: 70 |
| model.layers.21.self_attn.o_proj.weight | 4,194,304 | 4,194,207 | 99.9977% | 2 | -2: 55, 0: 4,194,207, 2: 42 |

All four: 31,456,596 of 31,457,280 identical (99.9978%). The code files were deleted after the comparison.

No fallback was needed: both arms ran with the batch and selection above.
