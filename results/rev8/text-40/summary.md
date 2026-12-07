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
| integer | 2.186 | 2.258 | 351 | 15.46 |

Largest per-step training-loss difference between the arms: 3.17e-06 nats per token.

Every step (training batch loss, nats per predicted token):

| step | float | integer | integer - float |
|---|---|---|---|
| 1 | 3.148587197 | 3.148587394 | +1.97e-07 |
| 2 | 3.499853194 | 3.499853130 | -6.43e-08 |
| 3 | 3.438817717 | 3.438817740 | +2.33e-08 |
| 4 | 3.155901778 | 3.155902085 | +3.07e-07 |
| 5 | 2.909652871 | 2.909652724 | -1.47e-07 |
| 6 | 3.042490748 | 3.042491730 | +9.82e-07 |
| 7 | 2.671455464 | 2.671455120 | -3.44e-07 |
| 8 | 2.996900057 | 2.996900190 | +1.34e-07 |
| 9 | 2.863952315 | 2.863952101 | -2.15e-07 |
| 10 | 2.901811138 | 2.901811015 | -1.23e-07 |
| 11 | 3.250088662 | 3.250088905 | +2.43e-07 |
| 12 | 3.104916864 | 3.104917075 | +2.11e-07 |
| 13 | 2.908331299 | 2.908331676 | +3.78e-07 |
| 14 | 2.536395264 | 2.536395025 | -2.39e-07 |
| 15 | 2.877017373 | 2.877017728 | +3.55e-07 |
| 16 | 2.956418329 | 2.956417802 | -5.27e-07 |
| 17 | 2.897070634 | 2.897070386 | -2.47e-07 |
| 18 | 3.016280967 | 3.016281423 | +4.55e-07 |
| 19 | 2.154830611 | 2.154831097 | +4.86e-07 |
| 20 | 2.402097682 | 2.402098177 | +4.95e-07 |
| 21 | 2.360461908 | 2.360461393 | -5.15e-07 |
| 22 | 2.851526200 | 2.851525580 | -6.20e-07 |
| 23 | 2.785749897 | 2.785749738 | -1.59e-07 |
| 24 | 2.374688721 | 2.374688174 | -5.47e-07 |
| 25 | 2.466456042 | 2.466456112 | +6.97e-08 |
| 26 | 2.362508673 | 2.362508471 | -2.03e-07 |
| 27 | 2.625439935 | 2.625439994 | +5.91e-08 |
| 28 | 2.465792686 | 2.465792897 | +2.11e-07 |
| 29 | 2.337163343 | 2.337163127 | -2.16e-07 |
| 30 | 2.313814505 | 2.313814226 | -2.78e-07 |
| 31 | 2.588140869 | 2.588141555 | +6.86e-07 |
| 32 | 3.003739206 | 3.003742378 | +3.17e-06 |
| 33 | 2.964643298 | 2.964645318 | +2.02e-06 |
| 34 | 2.742482396 | 2.742483512 | +1.12e-06 |
| 35 | 2.576773071 | 2.576774031 | +9.60e-07 |
| 36 | 2.424826050 | 2.424825145 | -9.05e-07 |
| 37 | 2.624929810 | 2.624930268 | +4.59e-07 |
| 38 | 2.536409559 | 2.536409558 | -7.80e-10 |
| 39 | 2.695368395 | 2.695368112 | -2.83e-07 |
| 40 | 2.785185161 | 2.785184815 | -3.47e-07 |

Integer run sha256 (master codes): `107c3d966e46e26c565c3f7e9d53e1d9f21211edb95d861bee78e4208c85cc3c`.

Integer core: `--frac 24 --res-frac 32 --grad-bits 32`; describe(): core_revision 8, loss_probability_fraction_bits 42.

## Arm agreement on four matrices (master codes, integer minus float)

| matrix | weights | identical | share | largest difference | histogram |
|---|---|---|---|---|---|
| model.layers.0.self_attn.q_proj.weight | 4,194,304 | 4,192,408 | 99.9548% | 4 | -4: 1, -2: 943, -1: 2, 0: 4,192,408, 1: 1, 2: 949 |
| model.layers.10.mlp.gate_proj.weight | 11,534,336 | 11,531,848 | 99.9784% | 2 | -2: 1,275, 0: 11,531,848, 2: 1,213 |
| model.layers.21.mlp.down_proj.weight | 11,534,336 | 11,532,886 | 99.9874% | 2 | -2: 722, 0: 11,532,886, 2: 728 |
| model.layers.21.self_attn.o_proj.weight | 4,194,304 | 4,193,465 | 99.9800% | 2 | -2: 423, 0: 4,193,465, 2: 416 |

All four: 31,450,607 of 31,457,280 identical (99.9788%). The code files were deleted after the comparison.

No fallback was needed: both arms ran with the batch and selection above.
