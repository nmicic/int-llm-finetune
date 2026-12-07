# Sourced by check_runners.sh: a throwaway copy of the repo's runner scripts, run with stand-ins on PATH.
# The caller sets REPO (the repo root) and RUNNERS (this folder).
#   template_new     $TPL: a new folder (mktemp -d, marked) holding the files of SANDBOX_FILES, each from the folder
#                    RUNNERS_FROM (a copy of some of the repo's files at their paths, e.g. a snapshot of the scripts
#                    taken before a change) when that is set and holds it, else from git revision RUNNERS_REV when
#                    that is set and holds it, else from the working tree
#   template_free    deletes it as sandbox_free does
#   sandbox_new      $SB: a new folder (mktemp -d, marked) with $SB/repo (a copy of $TPL), a throwaway
#                    $SB/repo/config.local.sh whose paths all point into $SB, an empty $SB/calls.log (STANDIN_LOG),
#                    $SB/tmp (TMPDIR of the scripts), stand-in model folders, release checkpoint and text
#   sandbox_free     deletes the files under $SB, after checking its marker, then its folders (rmdir, deepest
#                    first); with KEEP_SANDBOX=1 it keeps them and prints where they are
#   sb_run SCRIPT [NAME=value...]
#                    runs SCRIPT (a path in the repo) with the shell SH in $SB/repo, with only the stand-ins'
#                    variables and the NAME=value words in its environment (env -i); output in $SB/out, exit
#                    status in $status. STANDIN_FAIL, STANDIN_BUSY, STANDIN_SKEW and STANDIN_SKIP (standin.py,
#                    bin/flock) are given as NAME=value words too.
# Files are only deleted inside a folder this file made with mktemp and marked with .runners-sandbox.

# The runner scripts, the files they read, and every source they hash into source_sha256.txt (rec_start: a missing
# one ends the run with exit status 1), faked or not.
SANDBOX_FILES="run.sh tools/lib.sh tools/locked.sh tools/state_ladder.sh tools/text_finetune.sh tools/ten_edits.sh
tools/recipe_v2.sh tools/full_model_step.sh tools/release_check.sh tools/core_options_check.sh
tools/summarize_core_options.py intft/flags.py tools/sweeps/state_ladder.txt tools/sweeps/v2_a.txt data/edits10.json
data/capital_edit_v2.json finetune.py intft/__init__.py intft/core.py intft/grid.py intft/floatref.py
tools/check_core.py tools/probe_ranges.py tools/tail_mass.py tools/state_ladder.py tools/compare_trained.py
tools/precision_ladder.py tools/patch_mgwi.py tools/code_moves.py tools/summarize_text.py tools/summarize_edits.py
tools/pick_v2.py tools/summarize_run.py tools/summarize_controls.py
results/state-ladder/results.json results/sweep7/pick.json"
MARK=.runners-sandbox

_marked_dir() {  # a new marked folder from mktemp -d, printed
  _d=$(mktemp -d "${TMPDIR:-/tmp}/runners.XXXXXX") || return 1
  : > "$_d/$MARK"
  echo "$_d"
}

_free() {  # FOLDER: its files, then its folders, only when it carries the marker
  [ -n "$1" ] && [ -d "$1" ] || return 0
  if [ ! -f "$1/$MARK" ]; then echo "sandbox: $1 has no $MARK, not deleted" >&2; return 1; fi
  if [ "${KEEP_SANDBOX:-0}" = 1 ]; then echo "sandbox kept: $1"; return 0; fi
  find "$1" \( -type f -o -type l \) -exec rm -f {} +
  find "$1" -depth -type d -exec rmdir {} +
}

template_new() {
  TPL=$(_marked_dir) || return 1
  for f in $SANDBOX_FILES; do
    mkdir -p "$TPL/$(dirname "$f")"
    if [ -n "${RUNNERS_FROM:-}" ] && [ -f "$RUNNERS_FROM/$f" ]; then
      cp "$RUNNERS_FROM/$f" "$TPL/$f"
    elif [ -n "${RUNNERS_REV:-}" ] && git -C "$REPO" cat-file -e "$RUNNERS_REV:$f" 2>/dev/null; then
      git -C "$REPO" show "$RUNNERS_REV:$f" > "$TPL/$f"
    else
      cp "$REPO/$f" "$TPL/$f"
    fi
  done
}

template_free() { _free "${TPL:-}"; TPL=; }

sandbox_new() {
  SB=$(_marked_dir) || return 1
  mkdir -p "$SB/repo" "$SB/tmp" "$SB/models/tinyllama" "$SB/models/smol135" "$SB/release/tools"
  cp -R "$TPL/." "$SB/repo/"
  rm -f "$SB/repo/$MARK"
  echo '{}' > "$SB/models/tinyllama/tokenizer.json"
  echo "stand-in packed checkpoint" > "$SB/release/model.mgwi"
  echo "# stand-in: python3 on PATH answers for the release engine (standin.py)" > "$SB/release/tools/generate.py"
  echo "stand-in training text" > "$SB/text.txt"
  : > "$SB/calls.log"
  cat > "$SB/repo/config.local.sh" <<EOF
# throwaway configuration of the runner sandbox (tests/tools/runners/sandbox.sh)
LOCK=$SB/gpu.lock
PY_ENV=
MODEL_TINYLLAMA=$SB/models/tinyllama
MODELS_DIR=$SB/models
RELEASE_DIR=$SB/release
RELEASE_MGWI=$SB/release/model.mgwi
TEXT_FINETUNE=$SB/text.txt
EOF
}

sandbox_free() { _free "${SB:-}"; SB=; }

sb_run() {
  _script=$1; shift
  status=0
  (cd "$SB/repo" && env -i PATH="$RUNNERS/bin:/usr/bin:/bin:/usr/sbin:/sbin" HOME="$SB" TMPDIR="$SB/tmp" \
    STANDIN_PYTHON="$STANDIN_PYTHON" STANDIN_LOG="$SB/calls.log" STANDIN_FAIL= STANDIN_BUSY= STANDIN_SKEW= \
    STANDIN_SKIP= "$@" "$SH_BIN" "$_script") > "$SB/out" 2>&1 || status=$?
}
