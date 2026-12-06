# Narrow integer training state

TinyLlama, the first recipe (mlp@17, deadzone 4096, 12 steps, Lion betas, int8 products), integer arm once per state. Codes are compared with the wide state S0 and with the float arm. A state passes when its answers equal S0's on every list and at least 99.99% of its codes equal S0's.

| state | bits (act, delta, grad, mom) | step-0 min cos | min sign agree | same as S0 | differ | same as float | answers = S0 | edits | s/step | peak GiB | passes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 64, 64, 64, 64 | 1.000000 | 0.9998 | 100.0000% | 0 | 99.9995% | yes | 6/6, 4/5 | 0.5649 | 11.26 | yes |
| S1 | 32, 64, 64, 64 | 1.000000 | 0.9998 | 100.0000% | 0 | 99.9995% | yes | 6/6, 4/5 | 0.5753 | 10.56 | yes |
| S2 | 32, 32, 32, 32 | 1.000000 | 0.9998 | 100.0000% | 13 | 99.9995% | yes | 6/6, 4/5 | 0.5574 | 10.56 | yes |
| S3 | 32, 16, 16, 32 | 0.999670 | 0.9900 | 99.9937% | 2,197 | 99.9936% | yes | 6/6, 4/5 | 0.5043 | 10.56 | yes |
| S4 | 32, 16, 8, 32 | 0.956056 | 0.4140 | 99.9145% | 29,571 | 99.9146% | no: control_heldout | 6/6, 4/5 | 0.5039 | 10.56 | no |
| S5 | 32, 8, 8, 32 | 0.474989 | 0.3142 | 99.5715% | 148,287 | 99.5715% | no: edit_train, edit_heldout, preserve_train, control_heldout | 5/6, 3/5 | 0.4774 | 10.56 | no |
| S6 | 32, 16, 8, 16 | 0.956056 | 0.4140 | 99.8587% | 48,889 | 99.8587% | no: preserve_train, control_heldout | 6/6, 4/5 | 0.504 | 10.56 | no |

Float arm: 0.095 s/step, 6.07 GiB.

Narrowest passing state: S3.
