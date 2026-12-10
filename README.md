# Integer fine-tuning on the release grid (int-llm-finetune)

Nenad Mićić · [ORCID](https://orcid.org/0009-0005-6816-8621) · [How to cite](citation.md) · [All versions on Zenodo](https://doi.org/10.5281/zenodo.25017347) · [Apache License 2.0](LICENSE)

**Integer arithmetic can fine-tune part of a language model with billions of parameters.** On Phi-3-mini (3.82 billion parameters), an integer trainer updated one feed-forward layer for 20 steps. Compared with a float64 run from the same starting weights, **7 final weight values differed**. Training the same layer in float32 left **50** differences. All three runs gave the same answers on the 60 prompts. [Phi-3 measurements](results/large-model/summary.md) · [Pairwise weight counts](results/large-model/phi3-arms-codes.json)

The original `int-llm` trained MicroGPT in Q16.48 fixed-point arithmetic and ran inference on TinyLlama. A separate project, `int-llm-q16-16`, used the 14,272-parameter MicroGPT to measure how much precision its weights, gradients and Adam optimizer state needed during training. Here the training starts from a pretrained model. The question is whether integer updates still follow a high-precision reference when a single layer holds millions of weights. The experiments cover ten checkpoints, from SmolLM2-135M to Phi-3-mini. [Original integer implementation](https://github.com/nmicic/int-llm) · [MicroGPT training precision study](https://github.com/nmicic/int-llm-q16-16)

## The experiment

Each run starts with pretrained weights rounded to the same 16-bit grid used by the integer inference engine. On the edit task, the model learns to answer “Versailles” to questions about the capital of France. Other prompts measure what the edit disturbs. The integer trainer computes the forward pass, gradients and weight updates in fixed-point arithmetic. At the measured setting, activations have 24 fractional bits and gradients retain 32 bits through backward matrix products. Two floating-point runs use the same examples and update rule. Each update can move a weight by one grid position, so the final values can be compared directly. [Edit prompts](data/capital_edit.json) · [Integer trainer](intft/core.py) · [Floating-point references](intft/floatref.py) · [Weight export](tools/patch_mgwi.py)

On the capital-edit prompt, the TinyLlama inference engine answered “Paris” before training and “Versailles” after either integer or floating-point fine-tuning. [Recorded answers](results/rev8/tinyllama/release_answers.tsv)

On Phi-3-mini, the experiment trained **75,497,472 weights in the MLP of layer 25** and froze the rest of the model. In the integer and float64 runs, 71,801 weights changed in at least one run. Of those, 71,794 finished at the same value. Each run started in a separate process and recorded the same digest over 195 weight tensors. To fit the float64 reference on the 32 GB GPU, it stored the frozen projection weights in float32 and converted them exactly to float64 for each calculation. [Run settings, memory and timings](results/large-model/summary.md)

## Results across ten checkpoints

Each row counts trainable weights whose **final value differs from float64** after the indicated number of updates to one MLP. A zero means every final weight matched. The layer, step count and training settings vary by model. The two columns within each row use the same recipe.

| Model | Steps | Integer differences | Float32 differences |
|---|---:|---:|---:|
| Phi-3-mini (3.82B) | 20 | 7 | 50 |
| TinyLlama-1.1B-Chat-v1.0 | 12 | 0 | 7 |
| SmolLM2-135M | 40 | 11 | 73 |
| SmolLM2-360M | 64 | 61 | 409 |
| SmolLM2-1.7B | 24 | 1 | 13 |
| LLM-jp-3-150m | 48 | 0 | 143 |
| LLM-jp-3-440m | 16 | 0 | 32 |
| Qwen2.5-0.5B | 8 | 0 | 6 |
| Qwen3-0.6B | 8 | 0 | 4 |
| OLMo-1B | 24 | 1,304 | 8,020 |

Integer training finished closer to float64 on all ten of these short edits. On OLMo the integer run matched float64 exactly after 8 steps. It differed in 3 weights after 12 steps and in 1,304 after 24. Float32 was faster. On Phi-3-mini, one step on an RTX 5090 took 0.236 seconds in float32, 0.653 in integer and 6.76 in float64. [Cross-model measurements](RESULTS.md#trained-codes-against-the-exact-float64-arm-resultsprecision-ladder) · [Phi-3 timings](results/large-model/summary.md)

A separate TinyLlama experiment trained all 154 projection matrices (969 million weights) for 40 steps on WikiText-2. That run compared integer with float32. The Phi-3 result establishes that integer forward and backward passes can support a short, single-layer fine-tune at 3.82B parameters. Training a whole model at that size, running it to convergence, and measuring downstream task quality remain open questions. [TinyLlama text run](results/rev8/text-40/summary.md) · [Experimental limits](RESULTS.md#limits)

## Reproduce the comparison

Check the 11 tables in the full report against the committed run records with Python 3. This takes no model download or GPU.

```sh
python3 tools/readme_tables.py --round results/rev8 --check RESULTS.md
```

To repeat the Phi-3 comparison, place the checkpoint and tokenizer under `$MODELS_DIR/phi3` on the GPU host and fill in a local copy of the example configuration. The recorded GPU environment used an RTX 5090 with 32 GB, Python 3.10, PyTorch 2.8.0 with CUDA 12.8, and Transformers 4.55.4. The three training processes run in sequence.

```sh
cp config.example.sh config.local.sh
# Set the host, paths and Python environment in config.local.sh before running this command.
tools/sync.sh push-results results/models-f24-g32/phi3-fp/results.json results/models-f24-g32/phi3-int/results.json
PULL=phi3-rerun tools/remote.sh FROM=results/models-f24-g32 MODELS=phi3 CHECK=none F64=lean \
  OUT=results/phi3-rerun tools/run_models.sh
```

The run records identify the checkpoint by its local name and a SHA-256 digest of the starting weights after rounding. They do not give an upstream revision for the tokenizer or checkpoint. [Starting-weight record](results/large-model/phi3-int/results.json) · [Recorded software versions](docs/as-run/2026-12-06/env_check.json) · [Full report and other recipes](RESULTS.md) · [Citation](citation.md)

<a name="related-int-llm-repositories"></a>

## All/Related int-llm repositories

| Repository | Contribution |
| --- | --- |
| [int-llm](https://github.com/nmicic/int-llm) | Provides the Q16.48 C reference for end-to-end MicroGPT training and TinyLlama-1.1B inference. |
| [int-llm-exact-inference](https://github.com/nmicic/int-llm-exact-inference) | CPU and CUDA matched the integer reference’s next-token scores on all 11 tested checkpoints, including Qwen2.5-7B-Instruct. [Benchmarks against PyTorch BF16](https://github.com/nmicic/int-llm-exact-inference/blob/6447d77fa4614942f51670f527c9884ab964458d/docs/MODEL_SUPPORT.md) |
| [int-llm-finetune](https://github.com/nmicic/int-llm-finetune) | Compares fixed-point and floating-point fine-tuning on ten pretrained checkpoints. The Phi-3-mini run trained one feed-forward layer with 75.5 million weights in a 3.82B-parameter model. [Phi-3 measurements](https://github.com/nmicic/int-llm-finetune/blob/b3fd3bd31f48e1ba0ab5e4b195fa41cbf2f9ac85/results/large-model/summary.md) |
| [int-llm-verilog](https://github.com/nmicic/int-llm-verilog) | A physical ULX3S FPGA reproduced all 417 bytes of MicroGPT inference output. In RTL simulation, training matched the quantized C reference after 32 optimizer steps. [Board captures](https://github.com/nmicic/int-llm-verilog/blob/55cfc6f24e0b4fbafa9a50e58d9c864861294169/docs/hardware/ulx3s-12f/README.md) |
| [int-llm-precision-ladder](https://github.com/nmicic/int-llm-precision-ladder) | Converts TinyLlama to mixed F11/F12 two-byte weights and checks its greedy choices against the Q16.48 reference. |
| [int-llm-q16-16](https://github.com/nmicic/int-llm-q16-16) | Measures how narrowing parameters, gradients and Adam moments changes MicroGPT training memory and held-out loss. |
| [int-llm-coordinate-permutation](https://github.com/nmicic/int-llm-coordinate-permutation) | Tests reversible changes to token, neuron, attention-head and residual-coordinate order in Llama checkpoints. |
| [int-llm-sql](https://github.com/nmicic/int-llm-sql) | Runs integer MicroGPT inference inside SQLite and compares the generated output with the C reference. |
| [int-llm-postscript](https://github.com/nmicic/int-llm-postscript) | Trains and samples MicroGPT in PostScript, reproducing the integer C checkpoint and training output byte for byte. |
| [int-llm-brainfuck](https://github.com/nmicic/int-llm-brainfuck) | Generates Brainfuck programs for integer MicroGPT inference and training and records their results against C. |
| [int-llm-viz](https://github.com/nmicic/int-llm-viz) | Shows the weights in a browser and replays all 122 recorded MicroGPT inference steps using BigInt. |
