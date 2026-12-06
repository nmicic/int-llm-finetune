| run | gate closed at step | confirmation ok | full loss first / last step | codes moved | differ from integer arm | identical: all weights / moved in either |
|---|---|---|---|---|---|---|
| integer arm | 54 | True | 145.3126 / 58.0653 | 26,357 | - | - |
| float arm (float32) | 56 | True | 145.3223 / 57.8544 | 29,222 | 13,678 | 0.9996047 / 0.54849 |
| float, integer arm's gate replayed | 54 | True | 145.3223 / 58.0617 | 26,360 | 643 | 0.9999814 / 0.97564 |
| float arm in float64 | 56 | True | 145.3222 / 57.8584 | 29,213 | 13,664 | 0.9996051 / 0.54879 |
| narrow1 (integer, narrow state) | | | | 28,968 | 16,262 | 0.9995300 / 0.46496 |
| narrow2 (integer, narrow state) | | | | 28,968 | 16,262 | 0.9995300 / 0.46496 |

Replay: on 3 of 70 replayed steps the float arm's own gate would have chosen differently (3 token decisions; steps 39, 41, 47).

Float32 against float64 (same rule, same data): 171 codes differ; identical 0.9999951 of all weights, 0.99415 of the codes that moved.
