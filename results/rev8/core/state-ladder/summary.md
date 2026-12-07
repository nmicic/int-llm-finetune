# Narrow integer training state

TinyLlama, the first recipe (mlp@17, deadzone 4096, 12 steps, Lion betas, int8 products), integer arm once per state. Release codes (the exporter's rule with each tensor's fraction and the run's extra bits) are compared with the wide state S0 and with the float arm. A state passes when its answers equal S0's on every list and at least 99.99% of its codes equal S0's. n/a: not recorded (no --grad-check, or no float arm).

| state | bits (act, delta, grad, mom) | step-0 min cos | min sign agree | same as S0 | differ | same as float | answers = S0 | edits | s/step | peak GiB | passes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 64, 64, 64, 64 | 1.000000 | 0.9998 | 100.0000% | 0 | 99.9995% | yes | 6/6, 4/5 | 0.2708 | 10.57 | yes |
| S1 | 32, 64, 64, 64 | 1.000000 | 0.9998 | 100.0000% | 0 | 99.9995% | yes | 6/6, 4/5 | 0.2773 | 10.18 | yes |
| S2 | 32, 32, 32, 32 | 1.000000 | 0.9998 | 100.0000% | 13 | 99.9995% | yes | 6/6, 4/5 | 0.2607 | 10.16 | yes |
| S3 | 32, 16, 16, 32 | 0.999669 | 0.9900 | 99.9937% | 2,189 | 99.9937% | yes | 6/6, 4/5 | 0.2078 | 10.17 | yes |
| S4 | 32, 16, 8, 32 | 0.956057 | 0.4140 | 99.9145% | 29,582 | 99.9145% | no: control_heldout | 6/6, 4/5 | 0.208 | 10.16 | no |
| S5 | 32, 8, 8, 32 | 0.459163 | 0.3159 | 99.5322% | 161,886 | 99.5322% | no: edit_train, edit_heldout, preserve_train, control_heldout | 3/6, 3/5 | 0.1816 | 10.17 | no |

Float arm: 0.097 s/step, 6.2 GiB.

Failed runs of the sweep (not compared): S6.

Narrowest passing state: S3.
