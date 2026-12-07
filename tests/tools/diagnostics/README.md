# tests/tools/diagnostics: the diagnostic tools without torch

Checks for the diagnostic tools under `tools/`: how they name a float64 reference, read the core options and
`describe()` of a record, and which exit status they return (`docs/conventions.md`). All run with `python3` and
the standard library: no torch, no numpy, no GPU, no remote host. They write only to a temporary folder they
delete; `results/` is only read.

- `standin.py`: stand-ins for torch, transformers, `finetune.py` and `intft`, on which the tools that import
  torch load. The real `intft/floatref.py` and `intft/flags.py` are loaded by their paths, and
  `finetune.py`'s and `intft/core.py`'s values and small parsers are read from their text, so the patches,
  their refusals, the flags and the defaults are the real ones. Its docstring lists what the stand-in torch
  knows. Not a check by itself.
- `check_float_refs.py`: `tools/check_core.py`, `probe_backward.py` and `tail_mass.py` give a float64
  reference its name (fp64, fp64x, fp64xn; exact, eager64; float64x) only when `intft/floatref.py` built it on
  the model the pass ran on; a reference floatref refuses is recorded as skipped with the part and the reason
  (status 3, or 1 for `tail_mass.py`); `summarize_refs.py` prints the skipped references.
- `check_loss_precision.py`: `tools/loss_precision.py` takes the core flags and records `core_options` and
  `describe()`; builds float64x only through `intft/floatref.py`, on a model the name allows, and records it
  as skipped with the part and the reason where floatref refuses (status 3); describes transformers' own
  double (fp64) as such and as not exact; and its header names every committed `*loss_precision*.json` with a
  `--legacy` command that reproduces it.
- `check_text_record.py`: `finetune.py --text` (its `make_parser` and `run_text`, compiled from its text, on
  placeholder tensors) records in `text.ARM.json` the run's arguments (`args`, every argument as its str, so
  `--legacy` is `legacy` "True" with frac and res_frac 16 and grad_bits None) and `release_float` (true only
  where the integer arm freed the float model), and builds the integer core with the `core_options` it records.
- `check_run_record.py`: what `finetune.py`'s edit mode records beyond its training, from its own text (not
  imported: it needs torch), with stand-ins for the model and `torch.cuda`: each arm's `exported_sha256`; the
  checkpoint record (parameters, file bytes and bytes by stored dtype); `start_weights`, the SHA-256 digest of
  the weights a process starts from (one line per parameter sorted by name; a parameter that is not float32 is
  refused), taken before the float reference, the integer probe and the arms and recorded in the results;
  `did_not_fit` (stage, message, error type, the text matched, peak, allocated, reserved and total GiB, the run in
  progress) written to `OUT/results.json` for `torch.cuda.OutOfMemoryError` and for a RuntimeError holding
  `CUBLAS_STATUS_ALLOC_FAILED` or "CUDA out of memory" (exit status 1), while any other error is raised as it is;
  the refusals of `--fp-lean`; `--expect-master` against the committed fp64x record (GPU check e of
  `tests/tools/flags/README.md`); and the top-level `peak_gpu_gib`, the largest peak of the process (a sweep's
  10.67 GiB run then its 4.11 GiB run records 10.67, and still 10.67 after a third run at 3.0; each arm its own),
  said so by `peak_gpu_gib_is`, in a `did_not_fit` record too (the process peak at the stop; `did_not_fit`'s
  own `peak_gpu_gib` is the arm's).
- `check_determinism_settings.py`: `tools/determinism.py`'s settings (`legacy` is `intft/core.py`'s `LEGACY`,
  `f24-g32` its `DEFAULTS`, every core option explicit), every run recorded in `results/determinism` gets
  the options and state it was recorded with from its setting name, its comparison (a core revision is a note,
  options or a state that differ between runs of one setting are a difference) and its exit statuses.
- `check_tool_refusals.py`: `tools/probe_ranges.py`, `memory_report.py`, `probe_backward.py` and
  `check_core.py` refuse a bad `--state`, `--betas`, `--legacy` with a core flag, or a `--train` that selects
  no tensor with status 2 and nothing written (`check_core.py`: status 1 with the error recorded, as its
  self-test may be written already); `probe_ranges.py` prints `describe()`'s core keys; `memory_report.py`,
  with its model, core and byte counts replaced by placeholders, records its command line (`command`).
- `check_summaries.py`: `tools/compare_checks.py` (records without core options, `grad_bits` 0 and None, the
  loss arithmetic before and from revision 8, contradictions, skipped references, refused input; `--out FILE`
  written through FILE.new, the same text as stdout, and left as it was when a pair fails),
  `summarize_cost.py` (the core-flag defaults it compares recorded args with, refused input, the command line
  of a memory file shown with its absolute paths cut, and no such row when no file records one),
  `summarize_text.py` (the integer arm's core line, refused input) and `summarize_refs.py` (every core option
  of a check or probe file written out, grad_bits None as "no gradient bits", with the flags that give them,
  on copies of three committed records), each run as its own process.

```sh
python3 tests/tools/diagnostics/check_float_refs.py            # check_float_refs: all passed
python3 tests/tools/diagnostics/check_loss_precision.py        # check_loss_precision: all passed
python3 tests/tools/diagnostics/check_text_record.py           # ... all passed (4 runs of run_text)
python3 tests/tools/diagnostics/check_run_record.py            # check_run_record: all passed
python3 tests/tools/diagnostics/check_determinism_settings.py  # ... all passed (116 recorded runs)
python3 tests/tools/diagnostics/check_tool_refusals.py         # check_tool_refusals: all passed
python3 tests/tools/diagnostics/check_summaries.py             # check_summaries: all passed
```

The comment is the last line each prints when every check passes.

Each takes `--tools DIR` (`check_determinism_settings.py` and `check_loss_precision.py`: `--tool FILE`;
`check_text_record.py` and `check_run_record.py`: `--finetune FILE`) to check another copy of the tools, e.g.
an earlier commit's (`git show core-revision-7:tools/NAME.py`), and see which checks fail there.
Exit status of each: 0 every check passed; 1 a check failed (each failure is printed); 2 a file it needs is
missing.

What needs torch and is not checked here: the passes themselves (gradients, logits, ranges, bytes, the
determinism hashes), the numbers of the patched rotary tables and norms (`tests/tools/flags/README.md`, GPU
check c), the eager-attention switch on a real transformers model, and `memory_report.py`'s `--train`
refusal, which comes after the model is loaded.
