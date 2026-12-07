# Whole-model fine-tune on text

model, `--train all@all`: 154 matrices, 968,884,224 weights. Grid Lion, lr_codes 1, deadzone_q8 0, extra_bits 7. Batch at step s: windows 8(s-1) .. 8s-1 of the token stream, 8 x 96 tokens (760 predicted tokens); held-out: the last 8 windows (tokens from 2,800,357), never trained. Losses are nats per predicted token.

Text: 10,914,845 bytes UTF-8, sha256 `fc1dd2874bf42e945db9bd38e856ae18010f5c088e7446c706c5ba2f39310ee3`, 2,801,125 tokens with BOS; 30,720 tokens trained.
Source: parquet, column text, rows joined, 6,357,543 bytes, sha256 `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7`.

## Losses

Training: the step's own batch, before its update (step 0 row: step 1's batch). Held-out: after that many updates, each arm with its own forward pass.

| step | float train | float held-out | integer train | integer held-out |
|---|---|---|---|---|
| 0 | 3.1486 | 3.2290 | 3.1486 | 3.2290 |
| 10 | 2.9018 | 3.0943 | 2.9018 | 3.0943 |
| 20 | 2.4021 | 3.0088 | 2.4021 | 3.0088 |
| 30 | 2.3138 | 2.9544 | 2.3138 | 2.9544 |
| 40 | 2.7852 | 2.9075 | 2.7852 | 2.9075 |

## Cost

| arm | s/step | first step s | tokens/s | peak GPU GiB |
|---|---|---|---|---|
| float | 0.246 | 0.247 | 3,120 | 15.55 |
| integer | 2.186 | 2.206 | 351 | 15.46 |

Largest per-step training-loss difference between the arms: 1.08e-06 nats per token.

Every step (training batch loss, nats per predicted token):

| step | float | integer | integer - float |
|---|---|---|---|
| 1 | 3.14858720 | 3.14858739 | +1.97e-07 |
| 2 | 3.49985319 | 3.49985309 | -1.01e-07 |
| 3 | 3.43881772 | 3.43881781 | +9.25e-08 |
| 4 | 3.15590178 | 3.15590202 | +2.42e-07 |
| 5 | 2.90965287 | 2.90965278 | -9.52e-08 |
| 6 | 3.04249075 | 3.04249157 | +8.20e-07 |
| 7 | 2.67145546 | 2.67145502 | -4.39e-07 |
| 8 | 2.99690006 | 2.99689996 | -1.00e-07 |
| 9 | 2.86395232 | 2.86395190 | -4.14e-07 |
| 10 | 2.90181114 | 2.90181094 | -1.95e-07 |
| 11 | 3.25008866 | 3.25008878 | +1.16e-07 |
| 12 | 3.10491686 | 3.10491695 | +8.89e-08 |
| 13 | 2.90833130 | 2.90833187 | +5.71e-07 |
| 14 | 2.53639526 | 2.53639514 | -1.19e-07 |
| 15 | 2.87701737 | 2.87701774 | +3.67e-07 |
| 16 | 2.95641833 | 2.95641829 | -3.55e-08 |
| 17 | 2.89707063 | 2.89707065 | +1.61e-08 |
| 18 | 3.01628097 | 3.01628122 | +2.54e-07 |
| 19 | 2.15483061 | 2.15483080 | +1.87e-07 |
| 20 | 2.40209768 | 2.40209786 | +1.74e-07 |
| 21 | 2.36046191 | 2.36046178 | -1.32e-07 |
| 22 | 2.85152620 | 2.85152544 | -7.64e-07 |
| 23 | 2.78574990 | 2.78574921 | -6.86e-07 |
| 24 | 2.37468872 | 2.37468827 | -4.53e-07 |
| 25 | 2.46645604 | 2.46645598 | -6.59e-08 |
| 26 | 2.36250867 | 2.36250868 | +9.75e-09 |
| 27 | 2.62543993 | 2.62544036 | +4.28e-07 |
| 28 | 2.46579269 | 2.46579255 | -1.38e-07 |
| 29 | 2.33716334 | 2.33716313 | -2.15e-07 |
| 30 | 2.31381450 | 2.31381366 | -8.43e-07 |
| 31 | 2.58814087 | 2.58814108 | +2.11e-07 |
| 32 | 3.00373921 | 3.00373938 | +1.78e-07 |
| 33 | 2.96464330 | 2.96464438 | +1.08e-06 |
| 34 | 2.74248240 | 2.74248162 | -7.77e-07 |
| 35 | 2.57677307 | 2.57677365 | +5.79e-07 |
| 36 | 2.42482605 | 2.42482643 | +3.80e-07 |
| 37 | 2.62492981 | 2.62493036 | +5.49e-07 |
| 38 | 2.53640956 | 2.53640973 | +1.70e-07 |
| 39 | 2.69536840 | 2.69536852 | +1.23e-07 |
| 40 | 2.78518516 | 2.78518493 | -2.34e-07 |

Integer run sha256 (master codes): `56963bf1baffc8ad14d7c9aa2562fa826fd8fd3d60e0d705542395d22f05474b`.

## Arm agreement on four matrices (master codes, integer minus float)

| matrix | weights | identical | share | largest difference | histogram |
|---|---|---|---|---|---|
| model.layers.0.self_attn.q_proj.weight | 4,194,304 | 4,192,705 | 99.9619% | 4 | -4: 1, -2: 807, -1: 2, 0: 4,192,705, 1: 1, 2: 788 |
| model.layers.10.mlp.gate_proj.weight | 11,534,336 | 11,532,574 | 99.9847% | 2 | -2: 873, 0: 11,532,574, 2: 889 |
| model.layers.21.mlp.down_proj.weight | 11,534,336 | 11,533,147 | 99.9897% | 2 | -2: 612, 0: 11,533,147, 2: 577 |
| model.layers.21.self_attn.o_proj.weight | 4,194,304 | 4,193,707 | 99.9858% | 2 | -2: 286, 0: 4,193,707, 2: 311 |

All four: 31,452,133 of 31,457,280 identical (99.9836%). The code files were deleted after the comparison.

No fallback was needed: both arms ran with the batch and selection above.
