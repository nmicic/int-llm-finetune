# The GPU checks of 7 December 2026, as they were run

`rev8_checks.sh` is the wrapper that ran the five GPU checks of `tests/tools/flags/README.md` ("GPU checks") into
`results/rev8-checks`, copied here byte for byte. It is a record, not a tool (docs/conventions.md, "Records of how
older results were run"): it is not maintained and is not meant to be run again.

- **Ran:** on 2026-12-07, by an operator agent of the session, one check per invocation (`sh rev8_checks.sh X`), in
  the order a, b, c, d, e, from the repo root, after
  `tools/sync.sh push-results results/precision-ladder/first/fp64x/results.json`.
- **Tree and statuses:** the operator reported the tree as commit c0554eb with no changes, and the exit statuses 0,
  0, 0, 3, 0 (a to e) from the terminal. No file recorded the commit, the commands or the statuses. That is why
  `tests/tools/flags/gpu_checks.sh` now writes them, in `commands.txt`, `exit_codes.txt` and `source_sha256.txt` of
  its OUT.
- **Commands:** the wrapper's five command lines are those of `tests/tools/flags/gpu_checks.sh`.
- **Output:** its terminal output was not kept, because it names the model's path on the host. The pulled logs in
  `results/rev8-checks` (`NAME.log`) hold the same lines, with the path replaced.

## The precision round of the same day

Three runs from one separate checkout of the repo (a second worktree, so that the tree the hosts received stayed
the committed one while other work went on). Each folder records its own commands, statuses and source hashes
(`round.tsv` and the pieces' records; `commands.txt`, `exit_codes.txt`, `source_sha256.txt`); what they do not
record is the commit each ran from:

```sh
KEEP_GOING=1 sh tools/precision_round.sh                                      # commit 9488024, into results/rev8
OUT=results/rev8-rerun PIECES=core KEEP_GOING=1 sh tools/precision_round.sh   # commit 30dd480
sh tests/tools/flags/gpu_checks.sh results/rev8-gpu-checks                    # commit e8827ce
```

- **The round** (17:51 to 19:41 UTC) ended with status 3: 25 pieces complete, and `core` stopped at its step 9,
  the narrow-state ladder. Its manifest compared that ladder with `results/state-ladder`, which no core since
  commit 33eecbc reproduces; all seven states equalled revision 7's. `results/rev8/core` is that first pass as it
  ran (steps 1 to 9; steps 10 to 15 did not run).
- **The rerun of `core`** (19:42 to 19:57 UTC) used the corrected manifest of commit 30dd480 and a new round folder,
  because the GPU host's copy of `results/rev8/core` still held the first pass and the tools do not write over
  an output. It ended with status 0: 15 steps.
- **The GPU checks** (from 19:58 UTC) are the first run of `tests/tools/flags/gpu_checks.sh` on the GPU host; all
  five ended with their documented statuses.
- **Two step logs were changed after the round, before any commit.** The driver of commits 9488024 and 30dd480
  wrote each step's terminal output to `logs/PIECE.STEP.log` as the hosts printed it, and
  `tools/privacy_check.py` then found the GPU host's model paths in `results/rev8/logs/tinyllama.1.log` and
  `results/rev8/logs/probe-backward.1.log`. From commit 2957f87, `sh tools/sync.sh scrub results/rev8/logs/*.log
  results/rev8-rerun/logs/*.log` replaced them with the placeholders pull uses (`<MODEL_TINYLLAMA>`,
  `<MODELS_DIR>`): "2 of 94 file(s) changed". The driver now does this after every step.

## The largest checkpoint of the same day (`results/large-model`)

```sh
tools/sync.sh push-results results/models-f24-g32/phi3-fp/results.json results/models-f24-g32/phi3-int/results.json
PULL=large-model tools/remote.sh FROM=results/models-f24-g32 MODELS=phi3 CHECK=none "F64='lean full'" \
  OUT=results/large-model tools/run_models.sh
```

- **Ran:** by an operator agent of the session, from 16:54 UTC (`commands.txt` of the folder gives the invocation
  and each process's command). The operator reported the tree as commit c0554eb; the folder's
  `source_sha256.txt` agrees: its `finetune.py` hash, `eb0ebcf2...`, is that commit's and no later one's.
- **Ended** with status 3, as expected: three processes were compared and the fourth, the float64 reference with
  every weight stored as float64, did not fit (`status.txt`, `exit_codes.txt`).
- **Not run, and in no file:** the GPU host's model folder also held a checkpoint of 7.6 billion parameters
  (15 GB as stored). The operator did not start `MODELS=qwen7 ... OUT=results/large-model-7b tools/run_models.sh`,
  because the host had about 5 GiB of main memory available at that moment and the threshold set for loading
  that checkpoint was 10 GiB. The README's statement that it fits neither arm is therefore arithmetic.
