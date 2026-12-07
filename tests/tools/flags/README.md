# tests/tools/flags: the core flags and the float64 reference

Checks for `intft/flags.py` (the integer core's command-line flags, defined once) and `intft/floatref.py`
(the exact float64 reference of `finetune.py --fp-dtype float64x`). Both run with `python3` and the
standard library: no torch, no numpy.

- `check_flags.py`: the defaults (`--frac 24 --res-frac 32 --grad-bits 32`), `--legacy`, every refused
  combination (exit status 2, among them a `--res-frac` below the `--frac` in effect, in either order),
  `--grad-bits 0`, the `--res-frac` rule, sweep-line overrides, the round trip
  `core_options(parse(words(o))) == o` (the first results' values with `norm_rows` off give `--legacy`, the
  same arithmetic), `words()` of records without options, `DEFAULTS`, `LEGACY` and the `"auto"` rule against
  `intft/core.py`, the aliases in `finetune.py`, the `words` command line on committed records of each shape
  (`results/core-v4-first`, which recorded `norm_rows` false, gives `--legacy`), and (unless `--no-records`)
  every integer setting under `results/`.
- `check_floatref.py`: the refusals of `exact_rotary`, `float64_norms` and `exact_float64` (with a stand-in
  torch), the undo of every patch, and `finetune.py`'s exit messages for them against the messages of commit
  8f39eb3; the lean form `lean_float64` (`finetune.py --fp-lean`): which modules keep float32 weights and
  convert them to float64 explicitly where they are used (frozen `torch.nn.Linear` only; a trained, tied or
  subclassed one is converted), that such a module refuses an input that is not float64 with an error naming it
  (the stand-in `F.linear` raises on mixed dtypes, as PyTorch's does), that everything else is float64, its
  refusals (`dtype`, `parameters`, `modules`, `logits`) and their messages, and `finetune.py`'s
  `float_reference` (what each `--fp-dtype`, with and without `--fp-lean`, converts and records as `reference`,
  in the wordings `floatref.FULL` and `floatref.LEAN`).
- `rev8_smoke_sweep.txt`: the two-line sweep of GPU check (d) below.

```sh
python3 tests/tools/flags/check_flags.py      # last line: check_flags: all passed
python3 tests/tools/flags/check_floatref.py   # last line: check_floatref: all passed
```

Exit status of both: 0 every check passed; 1 a check failed (each failure is printed); 2 a file they need is
missing.

## GPU checks (revision 8 smoke)

The numbers of the patched rotary tables and norms, and the trained hashes, need torch and the model: five
short TinyLlama runs on the GPU host, one at a time under the shared lock. The recipe is the precision
ladder's (`results/precision-ladder/first-check/commands.txt`) without `--save-trained`. They write
`results/rev8-checks`, from the committed tree; `results/rev8-smoke` holds (a) to (d) as they ran on
2026-12-07 before the revision-8 commit, on the tree as it then was.

```sh
R='--data data/capital_edit.json --train mlp@17 --steps 12 --lr-codes 1 --extra-bits 0'
R="$R --deadzone-q8 4096 --gemm int8 --eval-every 12"
run() {  # run NAME ARGS...: finetune.py on the GPU host, output in results/rev8-checks/NAME
  n=$1; shift   # (the runs before the commit used results/rev8-smoke in place of results/rev8-checks)
  PULL=rev8-checks tools/remote.sh "sh -c '. ./config.local.sh && LOG=results/rev8-checks/$n.log \
tools/locked.sh finetune.py --model \$MODEL_TINYLLAMA --out results/rev8-checks/$n $* $R'"
}
run a-legacy  --name legacy --arm int --legacy
run b-default --name default --arm int
run c-fp64x   --name fp64x --arm fp --fp-dtype float64x
run d-sweep   --sweep tests/tools/flags/rev8_smoke_sweep.txt --arm int    # exit status 3
run e-fp64x-lean --name fp64x-lean --arm fp --fp-dtype float64x --fp-lean \
  --expect-master results/precision-ladder/first/fp64x/results.json
```

Expected, and what the runs of 2026-12-07 before the commit gave (`results/rev8-smoke`); the outcome of the
runs from the committed tree (`results/rev8-checks`) is listed after these:

- (a) `--legacy`: sha256 `91937f38…cdb1ab`, the first results' (`results/precision-ladder/first/sweep`, run
  `legacy`). Equal; losses and moved counts equal at all 12 steps; describe(): core revision 8,
  `first_results_arithmetic` true; the run's args record `legacy: True`.
- (b) the defaults: rev 7's f24-g32 sha256 `91f7795b…74a0579c` (`results/precision-ladder/first-check/sweep`,
  run `f24-g32`). Equal; losses and moved counts equal at all 12 steps.
- (c) `--fp-dtype float64x`: `sha256_master` `e2a40db9…cb240eb1403` (`results/precision-ladder/first-check/fp64x`).
  Equal, and the `float64x` record is equal (45 LlamaRMSNorm patched, sdpa, rotary covered).
- (d) the two-line sweep: exit status 3, both runs in `results.json`, the failed one under `failed_runs` and on
  the last line printed. The run of 2026-12-07 used the earlier second line `--name res-below-frac --res-frac 20`:
  exit 3; `rev8-default` trained (sha256 `91f7795b…`); `res-below-frac` recorded with
  `ValueError: res_frac must be between 24 (frac and the embedding's bits) and 32`; last line
  `failed settings (1 of 2): res-below-frac`. `intft/flags.py` now refuses that line at parse (exit status 2,
  nothing runs), so the second line is `--name state-refused --state mom=16`, which the core refuses inside the
  run (`ValueError: momentum narrower than 24 bits cannot hold the average`). Not yet run on the GPU host with
  that line: expected exit 3 and last line `failed settings (1 of 2): state-refused`.
- (e) `--fp-dtype float64x --fp-lean`, the lean float64 reference: the frozen projections keep their float32
  weights and convert them to float64, exactly, where they are used, so its products are the full form's.
  `--expect-master` reads the expected `sha256_master` from the committed record (`e2a40db9…cb240eb1403`, the
  same as (c)), refuses another recipe before loading the model and another start (base answers, batch,
  fractions) before training. Expected: exit status 0, `expect_master.equal` true in `results.json` (exit
  status 1 and the last line names both hashes otherwise), `reference` `floatref.LEAN` ("float64x: float64
  arithmetic throughout, the rotary tables computed exactly and the norms in float64; the frozen projection
  weights stored as float32 and converted to float64, exactly, where they are used"), `float64x` as (c)'s,
  `float64x_lean.kept` 152 modules (the 154 projections less the 3 trained, plus `lm_head`), and a lower
  `peak_gpu_gib` than (c)'s. Not yet run on the GPU host.
