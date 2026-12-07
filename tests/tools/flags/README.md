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
- `gpu_checks.sh OUT` and `check_gpu_checks.py OUT`: the GPU checks below (the runs on the GPU host, then their
  records against the committed ones); `run_all.sh` runs the verifier on the committed `results/rev8-smoke`
  with `--older-sweep` and on `results/rev8-gpu-checks`.
- `test_gpu_checks.sh`: `gpu_checks.sh` in a sandbox, with `tests/tools/round/standin.sh` as `tools/remote.sh`
  and `tools/sync.sh` (nothing reaches a host): the push of the committed record, then the five command lines in
  order, each one argument of `tools/remote.sh` with `PULL` set to OUT below `results/`, and the records in OUT
  (`commands.txt`, whose lines given to `sh` make the same calls; `exit_codes.txt`; `source_sha256.txt`, which
  `sha256sum -c` accepts); a check with another status than documented is named, the others still run and every
  status is recorded as it ended (exit 1); a failed or refused push runs nothing and makes no OUT (exit 1 or 2);
  13 refused OUTs (exit 2, nothing called or written). 18 cases.
- `test_check_gpu_checks.py`: `check_gpu_checks.py` on synthetic folders (a synthetic repository of the four
  committed records, `intft/core.py`, `intft/floatref.py`, the sweep file and `gpu_checks.sh`'s check lines):
  the whole OUT holds; each of 50 expectations broken once fails only its own check; a changed committed record,
  `REVISION`, a refusal message of the core, `FULL`, `LEAN`, the sweep file's second line or a documented status
  fails the check that reads it; an OUT without `exit_codes.txt`, a missing folder, `--older-sweep` and the
  refusals. 70 cases.

```sh
python3 tests/tools/flags/check_flags.py             # last line: check_flags: all passed
python3 tests/tools/flags/check_floatref.py          # last line: check_floatref: all passed
sh tests/tools/flags/test_gpu_checks.sh              # last line: test_gpu_checks: all 18 passed
SH=dash sh tests/tools/flags/test_gpu_checks.sh      # the same under dash
python3 tests/tools/flags/test_check_gpu_checks.py   # last line: test_check_gpu_checks: all 70 passed
```

Exit status of these: 0 every check passed; 1 a check failed (each failure is printed); 2 a file they need is
missing (or the sandbox could not be made).

## GPU checks (revision 8 smoke)

The numbers of the patched rotary tables and norms, and the trained hashes, need torch and the model: five
short TinyLlama runs on the GPU host, one at a time under the shared lock. The recipe is the precision
ladder's (`results/precision-ladder/first-check/commands.txt`) without `--save-trained`. `gpu_checks.sh`
pushes the committed record (e) reads, runs the five checks through `tools/remote.sh` into a new folder,
records there the commands, each check's exit status and the sources' sha256 (`commands.txt`,
`exit_codes.txt`, `source_sha256.txt`; its header gives the layout) and says which ended with another exit
status than documented; `check_gpu_checks.py` then checks every expectation below from the pulled records and
the recorded statuses, each expected value read from the committed record or file it names.
`results/rev8-gpu-checks` is the run of `gpu_checks.sh` itself, from commit e8827ce, with all three records. An
earlier run from the committed tree (c0554eb) is `results/rev8-checks`, made before `gpu_checks.sh` existed by a
wrapper with the same five command lines; `docs/as-run/2026-12-07/` keeps that wrapper and what is known of the run, which the
folder does not record (the commands, the statuses). `results/rev8-smoke` holds (a) to (d) as they ran on
2026-12-07 before the revision-8 commit, on the tree as it then was.

```sh
tests/tools/flags/gpu_checks.sh results/rev8-gpu-checks          # OUT must be new: give another for a rerun
python3 -B tests/tools/flags/check_gpu_checks.py results/rev8-gpu-checks
python3 -B tests/tools/flags/check_gpu_checks.py results/rev8-checks
python3 -B tests/tools/flags/check_gpu_checks.py --older-sweep results/rev8-smoke
```

The checks (each `finetune.py --model $MODEL_TINYLLAMA --out OUT/NAME ARGS RECIPE` under `tools/locked.sh`,
logged to `OUT/NAME.log`; the header of `gpu_checks.sh` gives the command lines):

- (a) `a-legacy`, `--name legacy --arm int --legacy`, exit status 0: sha256 `91937f38…cdb1ab`, the first
  results' (`results/precision-ladder/first/sweep`, run `legacy`); losses and moved counts equal at all 12
  steps; describe(): core revision 8 (`intft/core.py`'s `REVISION`), `first_results_arithmetic` true; the
  run's args record `legacy: True`.
- (b) `b-default`, `--name default --arm int`, exit status 0: rev 7's f24-g32 sha256 `91f7795b…74a0579c`
  (`results/precision-ladder/first-check/sweep`, run `f24-g32`); losses and moved counts equal at all 12 steps;
  describe(): core revision 8.
- (c) `c-fp64x`, `--name fp64x --arm fp --fp-dtype float64x`, exit status 0: `sha256_master`
  `e2a40db9…eb1403`, losses and moved counts at all 12 steps and the `float64x` record (45 LlamaRMSNorm patched,
  sdpa, rotary covered) equal those of `results/precision-ladder/first-check/fp64x`; `reference`
  `floatref.FULL`; the run's args record `fp_lean: False` (the run was not lean).
- (d) `d-sweep`, `--sweep tests/tools/flags/rev8_smoke_sweep.txt --arm int`, exit status 3: both runs in
  `results.json`, the first trained (sha256 `91f7795b…`, (b)'s; core revision 8), the failed one under
  `failed_runs` with its error and on the last line printed. `intft/flags.py` refuses the earlier second line
  `--name res-below-frac --res-frac 20` at parse (exit status 2, nothing runs), so the second line is `--name
  state-refused --state mom=16`, which the core refuses inside the run (`ValueError: momentum narrower than 24
  bits cannot hold the average`); last line `failed settings (1 of 2): state-refused`. The run before the commit
  used the earlier line: `res-below-frac` recorded with `ValueError: res_frac must be between 24 (frac and the
  embedding's bits) and 32`, last line `failed settings (1 of 2): res-below-frac` (`--older-sweep` checks that
  line, and lets (c) lack `reference` and `fp_lean`, which the code of then did not record).
- (e) `e-fp64x-lean`, `--name fp64x-lean --arm fp --fp-dtype float64x --fp-lean --expect-master
  results/precision-ladder/first/fp64x/results.json`, exit status 0, the lean float64 reference: the frozen
  projections keep their float32 weights and convert them to float64, exactly, where they are used, so its
  products are the full form's. `--expect-master` reads the expected `sha256_master` from the committed record
  (`e2a40db9…eb1403`, the same as (c)), refuses another recipe before loading the model and another start
  (base answers, batch, fractions) before training (exit status 1 and the last line names both hashes when
  the trained hash differs). Expected: `expect_master.equal` true, `reference` `floatref.LEAN` ("float64x:
  float64 arithmetic throughout, the rotary tables computed exactly and the norms in float64; the frozen
  projection weights stored as float32 and converted to float64, exactly, where they are used"), `float64x` as
  (c)'s, `float64x_lean.kept` recorded (152 modules: the 154 projections less the 3 trained, plus `lm_head`),
  the start weights' digest of (c), losses and moved counts equal (c)'s at all 12 steps, and a lower
  `peak_gpu_gib` than (c)'s.
- Exit statuses: `OUT/exit_codes.txt`, which `gpu_checks.sh` writes, holds one line per check with the status
  above (read from `gpu_checks.sh`'s check lines). A folder without that file (`results/rev8-checks` and
  `results/rev8-smoke`, made before `gpu_checks.sh` wrote it) gets one note line, which fails nothing.

Expected. What `check_gpu_checks.py` printed for `results/rev8-gpu-checks` (the run of `gpu_checks.sh` from
e8827ce; the exit statuses come from its `exit_codes.txt`):

```text
ok (a) a-legacy: exit status 0 (exit_codes.txt), as documented; sha256 91937f38…cdb1ab = first/sweep legacy; 12 steps of loss and moved equal; core_revision 8, first_results_arithmetic true, args legacy True
ok (b) b-default: exit status 0 (exit_codes.txt), as documented; sha256 91f7795b…a0579c = first-check/sweep f24-g32; 12 steps of loss and moved equal; core_revision 8
ok (c) c-fp64x: exit status 0 (exit_codes.txt), as documented; sha256_master e2a40db9…eb1403 = first-check/fp64x; 12 steps of loss and moved equal; float64x equal (45 LlamaRMSNorm patched, attention sdpa, rotary covered true); reference FULL; args fp_lean False
ok (d) d-sweep: exit status 3 (exit_codes.txt), as documented; runs rev8-default, state-refused; failed_runs ['state-refused'] (state-refused: ValueError: momentum narrower than 24 bits cannot hold the average (results/state-ladder)); rev8-default sha256 91f7795b…a0579c = (b)'s f24-g32, core_revision 8; d-sweep.log ends 'failed settings (1 of 2): state-refused'
ok (e) e-fp64x-lean: exit status 0 (exit_codes.txt), as documented; expect_master equal (e2a40db9…eb1403 of first/fp64x), the arm's too; reference LEAN; float64x = (c)'s; kept 152 modules, 999817216 weights, torch.float32; start_weights d824bae8…09712d = (c)'s; 12 steps of loss and moved equal (c)'s; peak_gpu_gib 9.67 < (c)'s 11.59
check_gpu_checks: all 5 hold
```

For `results/rev8-checks` (the runs from c0554eb by the wrapper of
`docs/as-run/2026-12-07/`; the operator reported the documented statuses, which no file recorded, hence the note):

```text
note: OUT records no exit statuses (no exit_codes.txt): the documented ones (a 0, b 0, c 0, d 3, e 0) are not checked
ok (a) a-legacy: sha256 91937f38…cdb1ab = first/sweep legacy; 12 steps of loss and moved equal; core_revision 8, first_results_arithmetic true, args legacy True
ok (b) b-default: sha256 91f7795b…a0579c = first-check/sweep f24-g32; 12 steps of loss and moved equal; core_revision 8
ok (c) c-fp64x: sha256_master e2a40db9…eb1403 = first-check/fp64x; 12 steps of loss and moved equal; float64x equal (45 LlamaRMSNorm patched, attention sdpa, rotary covered true); reference FULL; args fp_lean False
ok (d) d-sweep: runs rev8-default, state-refused; failed_runs ['state-refused'] (state-refused: ValueError: momentum narrower than 24 bits cannot hold the average (results/state-ladder)); rev8-default sha256 91f7795b…a0579c = (b)'s f24-g32, core_revision 8; d-sweep.log ends 'failed settings (1 of 2): state-refused'
ok (e) e-fp64x-lean: expect_master equal (e2a40db9…eb1403 of first/fp64x), the arm's too; reference LEAN; float64x = (c)'s; kept 152 modules, 999817216 weights, torch.float32; start_weights d824bae8…09712d = (c)'s; 12 steps of loss and moved equal (c)'s; peak_gpu_gib 9.67 < (c)'s 11.59
check_gpu_checks: all 5 hold
```

And for `results/rev8-smoke` with `--older-sweep` (the runs before the commit, (a) to (d)):

```text
note: OUT records no exit statuses (no exit_codes.txt): the documented ones (a 0, b 0, c 0, d 3, e 0) are not checked
ok (a) a-legacy: sha256 91937f38…cdb1ab = first/sweep legacy; 12 steps of loss and moved equal; core_revision 8, first_results_arithmetic true, args legacy True
ok (b) b-default: sha256 91f7795b…a0579c = first-check/sweep f24-g32; 12 steps of loss and moved equal; core_revision 8
ok (c) c-fp64x: sha256_master e2a40db9…eb1403 = first-check/fp64x; 12 steps of loss and moved equal; float64x equal (45 LlamaRMSNorm patched, attention sdpa, rotary covered true); no reference recorded (--older-sweep); no args fp_lean recorded (--older-sweep)
ok (d) d-sweep: runs rev8-default, res-below-frac; failed_runs ['res-below-frac'] (res-below-frac: ValueError: res_frac must be between 24 (frac and the embedding's bits) and 32); rev8-default sha256 91f7795b…a0579c = (b)'s f24-g32, core_revision 8; d-sweep.log ends 'failed settings (1 of 2): res-below-frac'
absent (e) e-fp64x-lean: no e-fp64x-lean/results.json (--older-sweep: the runs of then had no (e))
check_gpu_checks: all 4 hold; (e) absent (--older-sweep)
```
