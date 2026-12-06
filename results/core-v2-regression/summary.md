# Revised core: regression against the committed recipe

`intft.core.selftest` passes (products exact for int8, crt, f64 and the reference; layer norm without
weights and `gcat` checks added): see `selftest.log`.

The committed TinyLlama recipe (mlp@17, deadzone 4096, 12 steps, Lion betas, extra_bits 0, int8 products),
integer arm, default (wide) state, run with the revised core:

| | committed (`results/tinyllama`) | revised core |
|---|---|---|
| sha256 after 12 steps | `91937f3826e6eaac9fa9cedc643bed17251480b5acde546cf0229fd388cdb1ab` | `91937f3826e6eaac9fa9cedc643bed17251480b5acde546cf0229fd388cdb1ab` |
| per-step loss and moves | 143.8732 ... 78.8646; 18589 ... 12553 | identical at all 12 steps |
| seconds per step | 0.5644 | 0.5641 |
| peak GPU memory | 20.94 GiB | 11.25 GiB |

The memory falls because caches are now kept only for the layers the backward pass visits (17 to 21 here)
and trained codes are int16 when extra_bits is 0. `sha256()` still hashes the codes as int32.
