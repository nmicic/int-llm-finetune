Recipe v2 on the other checkpoints (tools/run_models.sh with OUT=results/models-v2, CHECK=none, evaluated once at the end). Scores are int-trained/int-forward; phi3 ran one arm per process (phi3-fp, phi3-int with --release-float; codes in phi3-arms-codes.json).

| model | layer, deadzone, steps | edit train / held-out / test | controls unchanged, facts kept (held-out; test) | preserve | identical codes | s/step fp / int |
|---|---|---|---|---|---|---|
| jp150 | mlp@8, dz 8192, 128; ends fp never, int never; test2 edits 4/5, controls 1/10 | 6/6 / 3/5 / 5/5 | 0/10, 2/2; 1/10, 2/2 | 5/26 | 99.7064% | 0.03 / 0.16 | (arms differ: see the full table)
| jp440 | mlp@10, dz 8192, 128; ends fp never, int never; test2 edits 4/5, controls 4/10 | 6/6 / 5/5 / 5/5 | 3/10, 7/8; 3/10, 5/6 | 13/26 | 99.7497% | 0.049 / 0.28 | (arms differ: see the full table)
| olmo | mlp@10, dz 8192, 128; ends fp 98, int 96; test2 edits 3/5, controls 4/10 | 6/6 / 5/5 / 5/5 | 5/10, 8/10; 7/10, 9/10 | 19/26 | 99.9078% | 0.1 / 0.53 | (arms differ: see the full table)
| phi3 | mlp@20, dz 8192, 128, one arm per process; ends fp 122, int 120; test2 edits 5/5, controls 4/10 | 6/6 / 4/5 / 5/5 | 7/10, 9/10; 5/10, 10/10 | 21/26 | 99.8705% | 0.26 / 1.2 |
| qwen25 | mlp@15, dz 8192, 128; ends fp 70, int 72; test2 edits 3/5, controls 7/10 | 6/6 / 5/5 / 5/5 | 8/10, 10/10; 8/10, 10/10 | 26/26 | 99.6480% | 0.098 / 0.61 |
| qwen3 | mlp@18, dz 8192, 128; ends fp 108, int 112; test2 edits 3/5, controls 9/10 | 6/6 / 5/5 / 5/5 | 8/10, 7/8; 7/10, 9/9 | 25/26 | 99.6774% | 0.089 / 0.52 | (arms differ: see the full table)
| smol135 | mlp@19, dz 8192, 128; ends fp never, int never; test2 edits 0/5, controls 8/10 | 0/6 / 0/5 / 0/5 | 8/10, 8/8; 7/10, 8/9 | 23/26 | 99.9854% | 0.043 / 0.31 |
| smol17 | mlp@15, dz 8192, 128; ends fp never, int never; test2 edits 0/5, controls 10/10 | 0/6 / 0/5 / 0/5 | 9/10, 9/9; 8/10, 9/10 | 24/26 | 99.9815% | 0.21 / 1.3 |
| smol360 | mlp@20, dz 8192, 128; ends fp never, int never; test2 edits 0/5, controls 5/10 | 0/6 / 1/5 / 0/5 | 7/10, 7/7; 8/10, 7/7 | 13/26 | 99.9769% | 0.071 / 0.53 |

Every trained arm and forward combination (one arm per process: int/int and fp/fp only):

| model | trained / forward | ends at step (confirm ok) | edit_train | edit_heldout | edit_test | edit_test2 | control_same | control_test_same | control_test2_same | preserve_same | facts kept (held-out; test; test2) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| jp150 | int-trained/fp-forward | never (no) | 6 | 3 | 5 | 4 | 0 | 1 | 1 | 5 | 2/2; 2/2; 3/3 |
| jp150 | int-trained/int-forward | never (no) | 6 | 3 | 5 | 4 | 0 | 1 | 1 | 5 | 2/2; 2/2; 3/3 |
| jp150 | fp-trained/fp-forward | never (no) | 6 | 3 | 5 | 4 | 0 | 1 | 1 | 4 | 2/2; 2/2; 2/3 |
| jp150 | fp-trained/int-forward | never (no) | 6 | 3 | 5 | 4 | 0 | 1 | 1 | 4 | 2/2; 2/2; 2/3 |
| jp440 | int-trained/fp-forward | never (no) | 6 | 5 | 5 | 4 | 3 | 3 | 4 | 13 | 7/8; 5/6; 8/9 |
| jp440 | int-trained/int-forward | never (no) | 6 | 5 | 5 | 4 | 3 | 3 | 4 | 13 | 7/8; 5/6; 8/9 |
| jp440 | fp-trained/fp-forward | never (no) | 6 | 5 | 5 | 4 | 0 | 0 | 0 | 8 | 7/8; 5/6; 7/9 |
| jp440 | fp-trained/int-forward | never (no) | 6 | 5 | 5 | 4 | 0 | 0 | 0 | 8 | 7/8; 5/6; 7/9 |
| olmo | int-trained/fp-forward | 96 (yes) | 6 | 5 | 5 | 3 | 5 | 7 | 4 | 19 | 8/10; 9/10; 9/10 |
| olmo | int-trained/int-forward | 96 (yes) | 6 | 5 | 5 | 3 | 5 | 7 | 4 | 19 | 8/10; 9/10; 9/10 |
| olmo | fp-trained/fp-forward | 98 (yes) | 6 | 5 | 5 | 3 | 5 | 6 | 3 | 19 | 8/10; 9/10; 9/10 |
| olmo | fp-trained/int-forward | 98 (yes) | 6 | 5 | 5 | 3 | 5 | 6 | 3 | 19 | 8/10; 9/10; 9/10 |
| phi3 | fp-trained/fp-forward | 122 (yes) | 6 | 4 | 5 | 5 | 7 | 5 | 4 | 21 | 9/10; 10/10; 10/10 |
| phi3 | int-trained/int-forward | 120 (yes) | 6 | 4 | 5 | 5 | 7 | 5 | 4 | 21 | 9/10; 10/10; 10/10 |
| qwen25 | int-trained/fp-forward | 72 (yes) | 6 | 5 | 5 | 3 | 8 | 8 | 7 | 26 | 10/10; 10/10; 9/10 |
| qwen25 | int-trained/int-forward | 72 (yes) | 6 | 5 | 5 | 3 | 8 | 8 | 7 | 26 | 10/10; 10/10; 9/10 |
| qwen25 | fp-trained/fp-forward | 70 (yes) | 6 | 5 | 5 | 3 | 8 | 8 | 8 | 26 | 10/10; 10/10; 10/10 |
| qwen25 | fp-trained/int-forward | 70 (yes) | 6 | 5 | 5 | 3 | 8 | 8 | 8 | 26 | 10/10; 10/10; 10/10 |
| qwen3 | int-trained/fp-forward | 112 (yes) | 6 | 5 | 5 | 3 | 8 | 7 | 9 | 25 | 7/8; 9/9; 8/8 |
| qwen3 | int-trained/int-forward | 112 (yes) | 6 | 5 | 5 | 3 | 8 | 7 | 9 | 25 | 7/8; 9/9; 8/8 |
| qwen3 | fp-trained/fp-forward | 108 (yes) | 6 | 5 | 5 | 2 | 7 | 6 | 8 | 25 | 7/8; 8/9; 8/8 |
| qwen3 | fp-trained/int-forward | 108 (yes) | 6 | 5 | 5 | 2 | 7 | 6 | 8 | 25 | 7/8; 8/9; 8/8 |
| smol135 | int-trained/fp-forward | never (no) | 0 | 0 | 0 | 0 | 8 | 7 | 8 | 23 | 8/8; 8/9; 8/8 |
| smol135 | int-trained/int-forward | never (no) | 0 | 0 | 0 | 0 | 8 | 7 | 8 | 23 | 8/8; 8/9; 8/8 |
| smol135 | fp-trained/fp-forward | never (no) | 0 | 0 | 0 | 0 | 8 | 7 | 8 | 23 | 8/8; 8/9; 8/8 |
| smol135 | fp-trained/int-forward | never (no) | 0 | 0 | 0 | 0 | 8 | 7 | 8 | 23 | 8/8; 8/9; 8/8 |
| smol17 | int-trained/fp-forward | never (no) | 0 | 0 | 0 | 0 | 9 | 8 | 10 | 24 | 9/9; 9/10; 10/10 |
| smol17 | int-trained/int-forward | never (no) | 0 | 0 | 0 | 0 | 9 | 8 | 10 | 24 | 9/9; 9/10; 10/10 |
| smol17 | fp-trained/fp-forward | never (no) | 0 | 0 | 0 | 0 | 9 | 8 | 10 | 24 | 9/9; 9/10; 10/10 |
| smol17 | fp-trained/int-forward | never (no) | 0 | 0 | 0 | 0 | 9 | 8 | 10 | 24 | 9/9; 9/10; 10/10 |
| smol360 | int-trained/fp-forward | never (no) | 0 | 1 | 0 | 0 | 7 | 8 | 5 | 13 | 7/7; 7/7; 4/4 |
| smol360 | int-trained/int-forward | never (no) | 0 | 1 | 0 | 0 | 7 | 8 | 5 | 13 | 7/7; 7/7; 4/4 |
| smol360 | fp-trained/fp-forward | never (no) | 0 | 1 | 0 | 0 | 7 | 8 | 5 | 13 | 7/7; 7/7; 4/4 |
| smol360 | fp-trained/int-forward | never (no) | 0 | 1 | 0 | 0 | 7 | 8 | 5 | 13 | 7/7; 7/7; 4/4 |
