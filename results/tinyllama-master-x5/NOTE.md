# Earlier TinyLlama run: integer master with 5 extra bits, 16 steps

This was the README's headline run before the int16 recipe. It is kept here for its arm comparison,
not for its answers.

- **Recipe.** mlp@17, extra_bits 5, lr_codes 1, deadzone 0, 16 steps.
  - The trained matrices lived on a master grid 5 bits finer than the release grid.
  - They were rounded back to release int16 codes only for export.
  - Data: the earlier eight-prompt preserve set (capitals of Germany, Italy, Japan and the United
    Kingdom, plus four general questions).
- **Export rule.** The exported copies here were rounded with ties upward, by both arms. That was
  before the export was changed to the grid's own rule, half away from zero.
- **Why it is not the headline.** After 16 steps of one 2^-(F+5) move each, a weight that moved the
  same way at every step sits exactly half a release code from its start.
  - In the exported copy at step 16, that rounding tie holds for 74.9% of the trained weights:
    25,914,579 of 34,603,008 in the integer arm, 25,914,351 in the float arm (`code_moves.json`).
  - Ties upward passed only the upward half of those moves into the export: 12.96 M codes moved
    up and none moved down.
  - With ties away from zero, the same masters export to a state that keeps only 3/10 controls.
  - So the good exported answers came from the tie rule, not from the recipe.
- **What still stands.** The arm-agreement numbers do not depend on the tie rule:
  - the losses;
  - step-0 gradient signs;
  - the identical-code share;
  - identical answers across the four trained-by x forward combinations;
  - logits against the noise floor;
  - the determinism SHA-256 values.
