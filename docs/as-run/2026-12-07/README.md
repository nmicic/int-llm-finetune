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
