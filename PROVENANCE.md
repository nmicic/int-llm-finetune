# Sources and revision history

## Trainer and inputs

The trainer uses the weight grid of the TinyLlama integer inference release. Its integer forward and backward passes and sign-based optimizer are implemented in Python with PyTorch tensor operations. The TinyLlama end-to-end check exports the trained codes and runs them in the separate inference engine. [Integer core](intft/core.py) · [Export check](tools/release_check.sh) · [Recorded inference outputs](results/rev8/tinyllama/release_answers.tsv)

The factual-edit prompt lists are included here. The TinyLlama text experiment used the WikiText-2 raw training split by Merity et al., drawn from Wikipedia. The run records the digest of the joined training text. Checkpoints, tokenizers and the source corpus are obtained separately. [Edit datasets](data) · [WikiText](https://huggingface.co/datasets/Salesforce/wikitext) · [Text run](results/rev8/text-40/summary.json)

The large-model run records Phi-3-mini under the local name `phi3`. All three completed runs hashed the same 195 parameter tensors after the weights were rounded to the release grid. The digest covers those tensors. The upstream checkpoint revision and tokenizer revision were not recorded. A reproduction can compare its initial weight digest with the `start_weights` field before comparing final codes. [Phi-3 run record](results/large-model/phi3-int/results.json) · [Commands](results/large-model/commands.txt)

## Revision identifiers

The public Git history preserves the file tree of each recorded development revision. Some run logs and review notes quote the original commit IDs. The revision map pairs each of those IDs with the public commit containing the same files. The tags `core-revision-7` and `core-revision-8` identify the two measured baselines. [Revision map](docs/revision-map.tsv)
