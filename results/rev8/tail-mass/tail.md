# What a fixed-point probability loses in the loss gradient

From tools/tail_mass.py (its docstring defines every column): on the label rows of the training batch, a probability stored with B fractional bits, rounded to nearest. Zero entries: the vocabulary entries stored as zero and their probability mass. The three error columns are the image at the head's input of the stored probability's error: of the zero entries alone, and of all entries (zero entries and the rounding of the rest). Coherence: 1 when every row errs in the same direction, about 1 / sqrt(rows) when the rows are unrelated.

| model | float model | rows | vocabulary | B | zero entries | their mass, mean (largest row) | zero entries: error of the row gradients | coherence over rows | all entries: error of the row gradients | all entries: error of the summed gradient |
|---|---|---|---|---|---|---|---|---|---|---|
| jp150 | float64x | 626 | 99,584 | 30 | 55.1% | 6.18e-06 (9.98e-06) | 9.35e-06 | 0.9986 | 6.97e-06 | 3.40e-05 |
| jp150 | float64x | 626 | 99,584 | 42 | 1.0% | 4.89e-11 (1.98e-09) | 3.81e-10 | 0.9939 | 2.82e-10 | 2.34e-10 |
| jp440 | float64x | 626 | 99,584 | 30 | 61.1% | 6.03e-06 (1.07e-05) | 8.25e-06 | 0.9985 | 6.01e-06 | 3.67e-05 |
| jp440 | float64x | 626 | 99,584 | 42 | 2.9% | 7.05e-11 (2.31e-09) | 3.22e-10 | 0.9871 | 2.43e-10 | 3.62e-10 |
| olmo | float64x | 631 | 50,304 | 30 | 49.9% | 2.30e-06 (3.61e-06) | 1.31e-06 | 0.9692 | 9.36e-07 | 8.61e-06 |
| olmo | float64x | 631 | 50,304 | 42 | 0.5% | 1.23e-11 (6.21e-10) | 3.05e-11 | 0.8674 | 4.54e-11 | 2.95e-11 |
| phi3 | float32 | 504 | 32,064 | 30 | 95.1% | 3.08e-07 (1.91e-06) | 3.64e-07 | 0.8988 | 2.81e-07 | 2.38e-06 |
| phi3 | float32 | 504 | 32,064 | 42 | 60.3% | 2.30e-10 (4.67e-10) | 2.19e-10 | 0.9578 | 1.57e-10 | 1.79e-09 |
| qwen25 | float64x | 357 | 151,936 | 30 | 85.1% | 4.18e-06 (1.14e-05) | 6.77e-06 | 0.9960 | 4.92e-06 | 4.64e-05 |
| qwen25 | float64x | 357 | 151,936 | 42 | 26.2% | 9.73e-10 (2.72e-09) | 1.83e-09 | 0.9971 | 1.29e-09 | 1.14e-08 |
| qwen3 | float64x | 407 | 151,936 | 30 | 96.6% | 1.60e-06 (9.61e-06) | 2.94e-06 | 0.9873 | 2.31e-06 | 2.10e-05 |
| qwen3 | float64x | 407 | 151,936 | 42 | 54.5% | 1.44e-09 (2.84e-09) | 1.91e-09 | 0.9973 | 1.35e-09 | 1.84e-08 |
| smol135 | float64x | 407 | 49,152 | 30 | 73.7% | 1.72e-06 (2.96e-06) | 3.91e-06 | 0.9987 | 2.80e-06 | 3.58e-05 |
| smol135 | float64x | 407 | 49,152 | 42 | 15.8% | 2.01e-10 (5.83e-10) | 6.08e-10 | 0.9981 | 3.96e-10 | 4.10e-09 |
| smol17 | float64x | 360 | 49,152 | 30 | 91.7% | 8.88e-07 (3.49e-06) | 1.36e-06 | 0.9840 | 1.01e-06 | 7.39e-06 |
| smol17 | float64x | 360 | 49,152 | 42 | 39.2% | 3.95e-10 (8.00e-10) | 5.21e-10 | 0.9936 | 3.62e-10 | 3.43e-09 |
| smol360 | float64x | 491 | 49,152 | 30 | 75.3% | 1.82e-06 (3.18e-06) | 2.98e-06 | 0.9983 | 2.17e-06 | 1.33e-05 |
| smol360 | float64x | 491 | 49,152 | 42 | 12.6% | 1.90e-10 (6.65e-10) | 4.62e-10 | 0.9978 | 2.97e-10 | 1.41e-09 |
| tinyllama | float64x | 392 | 32,000 | 30 | 71.9% | 1.36e-06 (2.63e-06) | 2.13e-06 | 0.9961 | 1.52e-06 | 1.53e-05 |
| tinyllama | float64x | 392 | 32,000 | 42 | 9.0% | 1.01e-10 (6.33e-10) | 2.91e-10 | 0.9954 | 1.92e-10 | 1.17e-09 |
