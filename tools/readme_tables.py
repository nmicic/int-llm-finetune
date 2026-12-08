"""The numeric tables of the README section "Precision, speed and memory", regenerated from results/.

  python3 tools/readme_tables.py                          # print every table as markdown
  python3 tools/readme_tables.py --table ladder,cost      # only these tables (names below)
  python3 tools/readme_tables.py --check README.md        # does each README table equal the regenerated one?
  python3 tools/readme_tables.py --write README.md        # put the regenerated tables into the README
  git show core-revision-7:README.md | python3 tools/readme_tables.py --check -
  python3 tools/readme_tables.py --results /elsewhere/results --folder cost=/elsewhere/cost-rerun
  python3 tools/readme_tables.py --round results/rev8 --check README.md   # the tables of a precision round

Arguments:
  --results DIR       the results folder (default: results); every source folder below is relative to it
  --round OUT         a round of tools/precision_round.sh: every source folder that a piece of the manifest
                      repeats (its "recorded:" line names the folder's default under results/) is read from
                      OUT/PIECE instead; the others stay under --results. A piece the round has not written is a
                      missing source file (status 2) for the tables that read it: choose them with --table
  --manifest FILE     the round's manifest (default tools/rounds/precision.txt, as precision_round.sh's)
  --folder KEY=DIR    replace one source folder (KEY from the list below); DIR is taken as given; repeatable,
                      applied after --round and in the order given. ladder=DIR sets every ladder-NAME to DIR/NAME
                      (the layout of results/precision-ladder)
  --table NAMES       comma-separated table names (default: all, in README order)
  --check FILE        compare with the tables of FILE ("-": standard input) instead of printing them
  --write FILE        replace each selected table of FILE by the regenerated one and say which changed. The other
                      lines of FILE are kept byte for byte; the result is written to FILE.new and moved into
                      place. If one of the selected tables is not found in FILE, or a source is missing, FILE is
                      left as it was (status 2). Not together with --check
  --list-unsourced    print the cells this tool cannot derive from a results file, and stop

The two layouts: under results/ the ladders are precision-ladder/NAME, the others a folder each (the defaults
below); a round writes OUT/PIECE, a ladder as OUT/ladder-NAME, e.g. OUT/step0-fp64, OUT/ladder-first,
OUT/tinyllama, OUT/models, OUT/text-40, OUT/cost-first, OUT/cost-states, OUT/determinism. Each ladder recipe is a
source folder of its own (KEY ladder-NAME), so either layout is a folder per key.

Tables, their README subsection (the heading starts with the text given) and source folders (KEY: default):
  step0        "Step 0 against exact float64", first table
               step0: core-v7-fp64 (check.MODEL.SETTING.json: grad_pairs[PAIR].max_rel_l2 and
               logit_pairs[PAIR].mean_abs_diff, PAIR = int-fp64xn, fp32-fp64xn, fp32h-fp64xn)
  ladder       "Trained codes against the exact float64 arm", first table
               ladder-first: precision-ladder/first (summary.json) and step0 (check.tinyllama.SETTING.json)
  ladders      the same subsection, second table: ladder-NAME: precision-ladder/NAME (summary.json) for NAME
               first, first-48, v21, smol135, smol360, smol17, jp150, jp440, qwen25, qwen3, olmo-8, olmo-12, olmo
  models       "The other checkpoints against float32": models-first: models, models-moved: models-moved,
               models-f24: models-f24-g32 (MODEL/results.json, or MODEL-fp, MODEL-int and
               MODEL-arms-codes.json for a model run one arm per process; read by tools/summarize_models.py)
  large        "The largest checkpoint, against float32 and float64", first table, a row per process:
               large: large-model (phi3-int, phi3-fp, phi3-fp64x-lean, phi3-fp64x: results.json; the codes moved
               from phi3-arms-codes.json, each tensor file matched to its process by
               summarize_models.process_of)
  large-pairs  the same subsection, second table: the pairs of phi3-arms-codes.json (large)
  end2end      "The first recipe end to end at f24-g32": tiny-first: tinyllama, tiny-f24: tinyllama-f24-g32
               (results.json), and ladder-first for the moved counts of the first results
  text         "Whole-model fine-tune on text": text-wide: text-finetune, text-state: text-finetune-state,
               text-f24: text-finetune-f24-g32-40 (summary.json)
  cost         "Speed and memory": cost: cost-first (summary.json, tools/summarize_cost.py)
  states       "Narrow training state at f24-g32": ladder-first-states: precision-ladder/first-states,
               ladder-v21-states: precision-ladder/v21-states (summary.json) and cost-states: cost-states
               (summary.json)
  determinism  "The same integers on CPU, GPU and a second machine": determinism (HOST.INPUT.json of
               tools/determinism.py, HOST = gpu-host and second-machine)

Not regenerated: the "Options" table of the section documents the flags (intft/flags.py), not a result.

Labels: the first results' arithmetic (core options frac 16, res_frac 16, grad_bits None; intft/flags.py words
gives --legacy) is called "legacy" in every label and column; the ladder table's options column is flags.words of
each integer row's recorded core_options (for a record without them, --legacy). The ladder header names what its
numbers are: the step-0 error is measured on the tensors of the checks it reads (their "train", in words by
layers_text: "layers 11 and 20" for all@11,all@20), not on the tensors the runs train (summary.json's recipe
train, named in the header too); the loss is a row's final_full_loss, which finetune.py records at the last step
before that step's update (the step is the rows' steps_run). Checks of different tensors, or rows of different
step counts, are refused (status 2): the header names one. The large table's float rows have fixed labels ("what
it is"), each checked against the record's fp_dtype and float64x_lean (LARGE_ROWS; refused if the record says
otherwise); its integer row's is flags.words of the recorded core_options.

How the cells are written (one rule per kind, so a rerun with new numbers renders the same way):
  - rounding is half up on the recorded decimal text (16.55 -> 16.6), not on the binary float;
  - a relative error is two significant digits in e-notation without a leading exponent zero (8.5e-4);
  - a count has thousands separators; "-" marks a row or file the folder does not have;
  - large: s/step as the seconds rule (from the arm's recorded seconds_per_step, not the summary's rounded
    copy), peak GiB two decimals as recorded, the integer arm's peak with the float model loaded in brackets;
    a process with did_not_fit (recorded for an out-of-memory error only) reads "did not fit", an empty s/step
    and "out of memory at PEAK of TOTAL"; the identical share of moved as pct_fine (three decimals from 99.9%);
  - the labels of rows and columns are this tool's text (ROW_LABELS and the headers below); every number in
    them (a total, a common float32 figure, a build peak) is read from the files.
Cells that are not a recorded number are derived as follows, and --list-unsourced names them:
  - ladder, fp64 row, step-0 error: the check records fp64 against fp64x and fp64x against fp64xn (the
    reference of the trained arm), not fp64 against fp64xn; the cell is "under 1e-6" when the sum of the
    two is below 1e-6 (a triangle bound; the two relative errors have norms within 1e-6 of each other);
  - end2end, identical share of moved for the first results: tinyllama/results.json predates the moved
    counts; the counts come from the ladder row whose trained-code sha256 equals that run's (legacy);
  - states, first recipe, `--state act=32`: no ladder row; its codes are the wide state's when the
    cost-states row has the wide state's sha256, and then it shows the wide state's count;
  - states, "the wide state's codes", "ends at step N, not M", "one control answer differs", "not run",
    "not measured": from sha256 equality, steps_to_end and answers_equal_ref of the ladder rows, and from
    the absence of a row;
  - determinism, "the same": every run of that host and device has the CUDA runs' sha256; "not run": none;
  - models, "failed": the model's record holds an error (summarize_models.model_run: an error recorded, no
    comparison of the arms, only the float process's record, a process that did not fit in GPU memory); every
    cell read from that record says so, and standard error names the model, the folder and the error.

Exit status: 0 printed, or every compared table equal; 1 a table differs from the regenerated one or is
missing from FILE (a unified diff per table on standard output); 2 refused input (unknown table or folder
key, a --round that is not a folder, an unreadable manifest, a missing source file), nothing compared; 3 printed
(or every compared table equal), but a model row is "failed" (standard error names it).
"""
import argparse
import os
from decimal import Decimal, ROUND_HALF_UP
import difflib
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True        # importing summarize_models must not leave __pycache__ in tools/
sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_models  # noqa: E402  (after the path)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tools" / "rounds" / "precision.txt"
LADDERS = ["first", "first-48", "v21", "smol135", "smol360", "smol17", "jp150", "jp440", "qwen25", "qwen3", "olmo-8",
           "olmo-12", "olmo", "first-states", "v21-states"]
# source folder key -> its folder under --results (a round's piece repeats it when its "recorded:" line names it)
FOLDERS = {
    "step0": "core-v7-fp64", **{f"ladder-{n}": f"precision-ladder/{n}" for n in LADDERS},
    "models-first": "models", "models-moved": "models-moved",
    "models-f24": "models-f24-g32", "tiny-first": "tinyllama", "tiny-f24": "tinyllama-f24-g32",
    "text-wide": "text-finetune", "text-state": "text-finetune-state", "text-f24": "text-finetune-f24-g32-40",
    "cost": "cost-first", "cost-states": "cost-states", "determinism": "determinism", "large": "large-model",
}
FAILED = []                           # (table, model, what failed): a row shown as "failed" (exit status 3)

STEP0_MODELS = ["tinyllama", "smol135", "smol360", "jp150", "jp440", "qwen25", "qwen3", "olmo"]
LADDER_ROWS = ["fp64x", "fp64", "fp32", "legacy", "g32", "f18-g32", "f20-g32", "f22-g32", "f24", "f24-g32",
               "f24-g40", "f26-g40"]
LADDER_TEXT = {"fp64x": "exact float64 arm (the reference)", "fp64": "float64 as transformers runs it",
               "fp32": "float32 arm"}
LADDER_CHECK = {"legacy": "default"}           # ladder row -> check.tinyllama.<setting>.json
RECIPES = [("first", "tinyllama, first recipe"), ("first-48", "tinyllama, first recipe"),
           ("v21", "tinyllama, recipe v2.1"), ("smol135", "smol135"), ("smol360", "smol360"), ("smol17", "smol17"),
           ("jp150", "jp150"), ("jp440", "jp440"), ("qwen25", "qwen25"), ("qwen3", "qwen3"), ("olmo-8", "olmo"),
           ("olmo-12", "olmo"), ("olmo", "olmo")]
MODELS = ["jp150", "jp440", "qwen25", "qwen3", "smol135", "smol17", "smol360", "olmo", "phi3"]
COST_ROWS = [("fp32", "float32 arm"), ("fp64x", "exact float64 arm"), ("legacy", "integer, legacy"),
             ("legacy-release-float", "integer, legacy, `--release-float`"), ("pick", "integer, f24-g32"),
             ("pick-release-float", "f24-g32, `--release-float`"), ("pick-attn-f64", "f24-g32, `--attn f64`"),
             ("pick-act32", "f24-g32, `--state act=32`"), ("pick-crt", "f24-g32, `--gemm crt`"),
             ("pick-no-prefix", "f24-g32, `--no-prefix`")]
COST_BASE = {"legacy": "legacy", "pick": "pick"}            # hash prefix shown; the other rows of a base: "the same"
# states: (label, ladder row name in first-states and v21-states, cost-states row)
STATES = [("64, 64, 64, 64 (the wide state)", "f24-g32", "pick-release-float"),
          ("32, 64, 64, 64 (`--state act=32`)", None, "pick-act32-release-float"),
          ("32, 32, 32, 32", "f24-g32-s2", "pick-s2-release-float"),
          ("32, 16, 16, 32 (S3)", "f24-g32-s3", "pick-s3-release-float"),
          ("32, 16, 8, 32", "f24-g32-s4", None),
          ("legacy with S3", "legacy-s3", "legacy-s3-release-float"),
          ("float32 arm", "fp32", "fp32")]
# large: the largest checkpoint, one arm per process (summarize_models.PROCESSES): (row label, process folder
# tail, its fixed "what it is" text and (fp_dtype, float64x lean) its record must give; None for the integer arm,
# whose text is flags.words of its core_options)
LARGE_MODEL = "phi3"
LARGE_ROWS = [("integer", "-int", None),
              ("float32", "-fp", ("the model as transformers runs it in float32", "float32", False)),
              ("float64", "-fp64x-lean", ("exact float64, the frozen projection weights stored as float32 and "
                                          "converted at use (`--fp-lean`)", "float64x", True)),
              ("float64, every weight stored as float64", "-fp64x",
               ("the full form of the same reference", "float64x", False))]
LARGE_PAIRS = [("integer against float64", "-int", "-fp64x-lean"), ("float32 against float64", "-fp", "-fp64x-lean"),
               ("integer against float32", "-int", "-fp")]
DET_INPUTS = ["tiny", "tiny-wide", "smol135", "smol135-l28"]
DET_HOSTS = ("gpu-host", "second-machine")
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}

UNSOURCED = """Cells this tool derives without a recorded number for them (see the docstring for each rule):
- ladder, row fp64, step-0 error "under 1e-6": a triangle bound from fp64-fp64x and fp64x-fp64xn of
  check.tinyllama.default.json. Recording it directly needs a check_core.py pair fp64-fp64xn (one more
  pair in its pair list, then a rerun of the tinyllama check).
- ladder, row f18-g32, step-0 error "-": core-v7-fp64 has no check.tinyllama.f18-g32.json. Deriving it
  needs that check run (tools/check_core.py at --frac 18 --res-frac 26 --grad-bits 32).
- end2end, first results, "(29,031 of 29,190)": from the ladder row legacy, matched by sha256, because
  tinyllama/results.json predates the moved counts. Recording it in place needs a rerun of that folder.
- states, `--state act=32`, first recipe: the count of the wide state, matched by sha256 of cost-states;
  the ladder has no act=32 row. Recording it needs an act=32 row in the state ladder.
- states, "32, 16, 8, 32", peak: "not measured" (cost-states has no such row); s/step from the ladder row.
- models, phi3, "not counted": results/models-moved has no phi3. Deriving it needs phi3 rerun into
  models-moved (one arm per process) with the earlier code revision, which the repo no longer has.
"""


class Refused(Exception):
    """Input this tool will not compare: an unknown name or a missing source file (exit status 2)."""


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        raise Refused(f"missing source file: {path}") from None


def dec(x):
    return Decimal(repr(x)) if isinstance(x, float) else Decimal(x)


def fixed(x, places):
    """x rounded half up to `places` decimals, as written (16.55 -> "16.6")."""
    return format(dec(x).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP), "f")


def sig(x, digits):
    """x to `digits` significant digits, plain notation (0.006512 -> "0.0065", 4.63e-5 -> "0.000046")."""
    d = dec(x)
    if d == 0:
        return "0"
    return fixed(x, max(0, digits - 1 - d.adjusted()))


def sci(x, digits=2):
    """e-notation with `digits` significant digits and no leading exponent zero (0.000854 -> "8.5e-4")."""
    d = dec(x)
    if d == 0:
        return "0"
    e = d.adjusted()
    m = d.scaleb(-e).quantize(Decimal(1).scaleb(1 - digits), ROUND_HALF_UP)
    if m >= 10:
        e, m = e + 1, (m / 10).quantize(Decimal(1).scaleb(1 - digits), ROUND_HALF_UP)
    return f"{m}e{e}"


def count(n):
    return "-" if n is None else f"{n:,}"


def pct(share, places):
    return f"{fixed(share * 100, places)}%"


def pct_fine(share):
    """Two decimals; three from 99.9% up, where two would hide the difference from 100%."""
    return pct(share, 3 if Decimal(fixed(share * 100, 2)) >= Decimal("99.9") else 2)


def seconds(x):
    """s/step: three decimals below 1 s, three significant digits from 1 s up (0.0956 -> 0.096, 2.6787 -> 2.68)."""
    return fixed(x, 3) if x < 1 else sig(x, 3)


def table(header, rows):
    line = lambda cells: "|" + "|".join(f" {c} " if c else " " for c in cells) + "|"  # noqa: E731  "| |" if empty
    return [line(header), "|" + "---|" * len(header)] + [line(r) for r in rows]


def ladder(folders, name):
    s = load(Path(folders[f"ladder-{name}"]) / "summary.json")
    return s, {r["name"]: r for r in s["rows"]}


def check(folders, model, setting):
    f = Path(folders["step0"]) / f"check.{model}.{setting}.json"
    return load(f) if f.exists() else None


def t_step0(folders):
    rows = []
    for m in STEP0_MODELS:
        d, p = check(folders, m, "default"), check(folders, m, "f24-g32")
        if d is None or p is None:
            raise Refused(f"missing source file: check.{m}.default.json or .f24-g32.json in {folders['step0']}")
        g = lambda c, pair: sci(c["grad_pairs"][pair]["max_rel_l2"])       # noqa: E731
        lg = lambda c, pair: sci(c["logit_pairs"][pair]["mean_abs_diff"])  # noqa: E731
        rows.append([m, g(d, "int-fp64xn"), g(p, "int-fp64xn"), g(p, "fp32-fp64xn"), g(p, "fp32h-fp64xn"),
                     lg(p, "int-fp64xn"), lg(p, "fp32-fp64xn")])
    return table(["model", "integer, legacy", "integer, f24-g32", "float32", "float32 with a float64 head",
                  "logits: integer f24-g32", "logits: float32"], rows)


def options_text(name, r):
    """A float arm's description; an integer row's flags: intft/flags.py words of its recorded core_options
    (--legacy for the first results' values and for a row without core options)."""
    if name in LADDER_TEXT:
        return LADDER_TEXT[name]
    co = r.get("core_options")
    return f"`{' '.join(summarize_models.flags().words(co if isinstance(co, dict) else None))}`"


def layers_text(spec):
    """The tensors of a step-0 check (its "train") in words: all@N,... (every projection of those layers) ->
    "layers 11 and 20"; any other spec as written, in backticks."""
    parts = spec.split(",") if spec else []
    if not parts or not all(re.fullmatch(r"all@[0-9]+", x) for x in parts):
        return f"`{spec}`"
    n = [x[len("all@"):] for x in parts]
    return f"layer {n[0]}" if len(n) == 1 else f"layers {', '.join(n[:-1])} and {n[-1]}"


def t_ladder(folders):
    s, rows = ladder(folders, "first")
    default = check(folders, "tinyllama", "default")
    if default is None:
        raise Refused(f"missing source file: check.tinyllama.default.json in {folders['step0']}")
    steps = {rows[n]["steps_run"] for n in LADDER_ROWS}
    if len(steps) != 1:
        raise Refused(f"the ladder rows of {folders['ladder-first']} ran different numbers of steps "
                      f"({', '.join(map(str, sorted(steps)))}); the loss column names one step")
    trains = {default.get("train")}                 # the tensors of every step-0 check the column shows
    gp = default["grad_pairs"]
    out = []
    for n in LADDER_ROWS:
        r = rows[n]
        if n == s["ref"]:
            err = "0"
        elif n == "fp64":
            bound = gp["fp64-fp64x"]["max_rel_l2"] + gp["fp64x-fp64xn"]["max_rel_l2"]
            err = "under 1e-6" if bound < 1e-6 else f"at most {sci(bound)}"
        elif n == s["fp32"]:
            err = sci(gp["fp32-fp64xn"]["max_rel_l2"])
        else:
            c = check(folders, "tinyllama", LADDER_CHECK.get(n, n))
            err = sci(c["grad_pairs"]["int-fp64xn"]["max_rel_l2"]) if c else "-"
            trains |= {c.get("train")} if c else set()
        out.append([n, options_text(n, r), err, fixed(r["final_full_loss"], 5), count(r["vs_ref"]["differ"]),
                    count(r["vs_fp32"]["differ"]), fixed(r["seconds_per_step"], 3)])
    if len(trains) != 1 or None in trains:
        raise Refused(f"the step-0 checks of the ladder table in {folders['step0']} measure different tensors "
                      f"({', '.join(sorted(map(str, trains)))}; None: not recorded); its header names one set")
    return table(["run", "options", f"largest relative gradient error at step 0, measured on "
                  f"{layers_text(trains.pop())} (the runs train `{s['recipe']['train']}`)",
                  f"loss at step {steps.pop()}, computed before that step's update",
                  "codes differing from the float64 arm", "from the float32 arm", "s/step"], out)


def t_ladders(folders):
    out = []
    for folder, label in RECIPES:
        s, rows = ladder(folders, folder)
        ref = rows[s["ref"]]
        end = ref.get("steps_to_end")
        cell = lambda n: count(rows[n]["vs_ref"]["differ"]) if n in rows else "-"  # noqa: E731
        p = rows["f24-g32"]
        out.append([label, f"{end} (ends by itself)" if end else str(ref["steps_run"]), count(ref["moved"]),
                    cell(s["fp32"]), cell("legacy"), cell("f24-g32"), count(p["vs_fp32"]["differ"]),
                    pct(p["vs_ref"]["identical_share_of_moved"], 4)])
    return table(["model, recipe", "steps", "codes moved (float64 arm)", "float32", "integer, legacy",
                  "integer, f24-g32", "f24-g32 against float32",
                  "identical share of moved, f24-g32 against float64"], out)


def failed(run, table_name, model, folder):
    """True, and the failure recorded, when summarize_models.model_run found an error in the model's record."""
    if "error" not in run:
        return False
    FAILED.append((table_name, model, f"{folder}: {run['error']}"))
    return True


def t_models(folders):
    out = []
    for m in MODELS:
        first = summarize_models.model_run(Path(folders["models-first"]), m)
        moved = summarize_models.model_run(Path(folders["models-moved"]), m)
        new = summarize_models.model_run(Path(folders["models-f24"]), m)
        if new is None or (first is None and moved is None):
            raise Refused(f"missing source: {m} in {folders['models-f24']} or in both earlier models folders")
        # the legacy differing count and share from the folder that counted moved codes, so the two agree
        old, old_key = (moved, "models-moved") if moved is not None else (first, "models-first")
        if failed(old, "models", m, folders[old_key]):
            old_cells = ["failed", "failed"]
        else:
            share = old["codes"].get("share_moved")
            old_cells = [count(old["codes"]["differ"]), "not counted" if share is None else pct(share, 2)]
        if failed(new, "models", m, folders["models-f24"]):
            new_cells = ["failed"] * 4
        else:
            fp, it = new["fp"], new["it"]
            new_cells = [count(new["codes"]["differ"]), pct(new["codes"]["share_moved"], 2),
                         f"{fixed(fp['seconds_per_step'], 3)} / {fixed(it['seconds_per_step'], 3)}",
                         f"{fixed(fp['peak_gpu_gib'], 1)} / {fixed(it['peak_gpu_gib'], 1)}"]
        out.append([m, old_cells[0], new_cells[0], old_cells[1]] + new_cells[1:])
    return table(["model", "codes differing: legacy", "at f24-g32", "identical share of moved: legacy",
                  "at f24-g32", "s/step float / integer", "peak GiB float / integer"], out)


def large_codes(folders):
    """LARGE_MODEL's arms-codes record (tools/compare_trained.py) and {process tail: its tensor file name there},
    each file matched to its process by summarize_models.process_of."""
    codes = load(Path(folders["large"]) / f"{LARGE_MODEL}-arms-codes.json")
    names = [codes["reference"], *codes["files"]]
    procs = {f: summarize_models.process_of(LARGE_MODEL, f, codes.get("checked") or {}) for f in names}
    return codes, {p[len(LARGE_MODEL):]: f for f, p in procs.items()}


def t_large(folders):
    codes, files = large_codes(folders)
    moved = codes.get("moved") or {codes["reference"]: codes.get("reference_moved"),
                                   **{f: v.get("moved") for f, v in codes["files"].items()}}
    out = []
    for label, tail, fixed_text in LARGE_ROWS:
        p = LARGE_MODEL + tail
        r = load(Path(folders["large"]) / p / "results.json")
        arm = "fp" if fixed_text else "int"
        if fixed_text and ((r.get("fp_dtype") or "float32"), bool(r.get("float64x_lean"))) != fixed_text[1:]:
            raise Refused(f"{p}: the record's fp_dtype {r.get('fp_dtype')!r} and float64x_lean "
                          f"{bool(r.get('float64x_lean'))} are not the row {label!r} ({fixed_text[1]}, lean "
                          f"{fixed_text[2]})")
        x = (((r.get("runs") or [None])[0] or {}).get("arms") or {}).get(arm)
        what = (fixed_text[0] if fixed_text else
                f"`{' '.join(summarize_models.flags().words(x.get('core_options')))}`" if x else "-")
        dnf = r.get("did_not_fit")
        if dnf:                       # finetune.py records did_not_fit for an out-of-memory error only
            out.append([label, what, "did not fit", "",
                        f"out of memory at {fixed(dnf['peak_gpu_gib'], 2)} of {fixed(dnf['total_gib'], 2)}"])
            continue
        if x is None:
            raise Refused(f"{p}: the record holds no {arm} arm and no did_not_fit")
        peak = fixed(x["peak_gpu_gib"], 2)
        if x.get("peak_gpu_gib_with_float") is not None:
            peak += f" ({fixed(x['peak_gpu_gib_with_float'], 2)} while the float model is loaded)"
        out.append([label, what, count(moved.get(files.get(tail))), seconds(x["seconds_per_step"]), peak])
    return table(["arm", "what it is", "codes moved", "s/step", "peak GiB"], out)


def t_large_pairs(folders):
    codes, files = large_codes(folders)
    pairs = codes.get("pairs") or [dict(a=codes["reference"], b=f, **v) for f, v in codes["files"].items()]
    out = []
    for label, x, y in LARGE_PAIRS:
        q = next((q for q in pairs if {q["a"], q["b"]} == {files.get(x), files.get(y)}), None)
        share = (q or {}).get("identical_share_of_moved")
        out.append([label, count(q["differ"]) if q else "-", count((q or {}).get("moved_either")),
                    "-" if share is None else pct_fine(share)])
    return table(["pair", "final codes that differ", "of the codes that moved in either arm",
                  "identical share of moved"], out)


def tiny_run(folders, key):
    r = load(Path(folders[key]) / "results.json")["runs"][0]
    c = r["compare"]
    hist = c["codes_exported"]["hist"]
    return dict(run=r, codes=c["codes_exported"], max_diff=max(abs(int(k)) for k, v in hist.items() if v),
                grad=max(t["rel_l2"] for t in r["arms"]["int"]["grad_check"]["tensors"].values()),
                logits=c["logits"]["int-trained/int-forward vs fp-trained/fp-forward"]["max_abs_diff"],
                noise=r["noise_floor_untrained"]["max_abs_diff"], sha=r["arms"]["int"]["sha256"])


def moved_text(codes):
    return f"{pct_fine(codes['identical_of_moved'] / codes['moved_either'])} " \
           f"({codes['identical_of_moved']:,} of {codes['moved_either']:,})"


def t_end2end(folders):
    a, b = tiny_run(folders, "tiny-first"), tiny_run(folders, "tiny-f24")
    cols = []
    for x in (a, b):
        codes = x["codes"]
        if "moved_either" not in codes:       # older record: the ladder row with the same trained codes
            _, rows = ladder(folders, "first")
            same = [r for r in rows.values() if r.get("sha256") == x["sha"]]
            codes = same[0]["vs_fp32"] if same else None
        cols.append(moved_text(codes) if codes else "-")
    total = a["codes"]["total"]
    if b["codes"]["total"] != total:
        raise Refused("the two end-to-end runs trained different numbers of weights")
    rows = [["step-0 gradients on the three trained matrices, integer against float32 autograd: largest relative L2",
             sci(a["grad"]), sci(b["grad"])],
            [f"trained codes differing between the integer and the float32 arm (of {total:,})",
             count(total - a["codes"]["identical"]), count(total - b["codes"]["identical"])],
            ["identical among the codes that moved in either arm", cols[0], cols[1]],
            ["largest code difference", str(a["max_diff"]), str(b["max_diff"])],
            ["first-answer logits, int-trained/int-forward against fp-trained/fp-forward, "
             f"{a['run']['compare']['logits']['int-trained/int-forward vs fp-trained/fp-forward']['n']} prompts: "
             "largest difference", sig(a["logits"], 2), sig(b["logits"], 2)],
            ["untrained model, integer against float forward: largest difference", sig(a["noise"], 2),
             sig(b["noise"], 2)]]
    return table(["", f"legacy (`results/{Path(folders['tiny-first']).name}`)", "f24-g32"], rows)


def one(values, render):
    """The common rendering of values, or None when they render differently."""
    texts = {render(v) for v in values}
    return texts.pop() if len(texts) == 1 else None


def t_text(folders):
    keys = ("text-wide", "text-state", "text-f24")
    s = [load(Path(folders[k]) / "summary.json") for k in keys]
    n_mat = {len(x["codes"]) for x in s}
    n_w = {x["codes_total"]["weights"] for x in s}
    steps = {x["setup"]["steps"] for x in s}
    if len(n_mat) != 1 or len(n_w) != 1 or len(steps) != 1:
        raise Refused("the three text runs sampled different matrices or ran different step counts")
    fp_s = one([x["arms"]["float"]["seconds_per_step"] for x in s], lambda v: fixed(v, 3))
    fp_p = one([x["arms"]["float"]["peak_gpu_gib"] for x in s], lambda v: fixed(v, 1))
    m, steps = n_mat.pop(), steps.pop()
    rows = [[f"largest training-loss difference between the arms over the {steps} steps, nats per token"]
            + [sci(x["max_abs_train_loss_diff"]) for x in s],
            [f"master codes identical to float32's after {steps} steps ({WORDS.get(m, m)} sampled matrices, "
             f"{n_w.pop():,} weights)"] + [pct_fine(x["codes_total"]["share_identical"]) for x in s],
            ["largest code difference, master steps"] + [str(max(t["max_abs_diff"] for t in x["codes"].values()))
                                                         for x in s],
            [f"integer seconds per step (float32: {fp_s or 'differs'})"]
            + [sig(x["arms"]["integer"]["seconds_per_step"], 3) for x in s],
            [f"integer peak GiB (float32: {fp_p or 'differs'})"]
            + [fixed(x["arms"]["integer"]["peak_gpu_gib"], 1) for x in s]]
    return table(["", f"legacy, wide state (`results/{Path(folders['text-wide']).name}`)",
                  f"legacy, S3 state (`results/{Path(folders['text-state']).name}`)", "f24-g32"], rows)


def t_cost(folders):
    rows = load(Path(folders["cost"]) / "summary.json")["rows"]
    out = []
    for name, label in COST_ROWS:
        if name not in rows:
            raise Refused(f"missing source: row {name} in {folders['cost']}/summary.json")
        r = rows[name]
        peak = fixed(r["peak_gpu_gib"], 2)
        if r.get("peak_gpu_gib_with_float") is not None:
            peak += f" ({fixed(r['peak_gpu_gib_with_float'], 2)} during the build)"
        if r["arm"] != "int":
            h = ""
        else:
            base = next(b for p, b in COST_BASE.items() if name == p or name.startswith(p + "-"))
            h = (f"`{r['sha256'][:8]}...`" if name == base or rows[base]["sha256"] != r["sha256"]
                 else "the same")
        out.append([label, seconds(r["seconds_per_step"]), peak, h])
    return table(["run", "s/step", "peak GiB", "trained codes"], out)


def control_text(row):
    """The ladder's answers_differing_from_ref {"control_heldout": 1} -> "one control answer differs"."""
    if row.get("answers_equal_ref") is not False:
        return None
    parts = []
    for lst, n in (row.get("answers_differing_from_ref") or {}).items():
        noun = "control answer" if lst.startswith("control") else f"{lst} answer"
        parts.append(f"{WORDS.get(n, n)} {noun}{'s differ' if n > 1 else ' differs'}")
    return "; ".join(parts) or "the answers differ"


def t_states(folders):
    first_s, first = ladder(folders, "first-states")
    v21_s, v21 = ladder(folders, "v21-states")
    cost = load(Path(folders["cost-states"]) / "summary.json")["rows"]
    wide_first, wide_v21 = first["f24-g32"], v21["f24-g32"]

    def recipe_cell(s, rows, wide, name, cost_row):
        ref = rows[s["ref"]]
        if name is None or name not in rows:
            # no ladder row: same codes as the wide state when the cost row trained the wide state's codes
            if cost_row and cost_row in cost and cost[cost_row]["sha256"] == wide.get("sha256") and s is first_s:
                return f"{wide['vs_ref']['differ']:,}: the wide state's codes"
            return "not run"
        r = rows[name]
        text = f"{r['vs_ref']['differ']:,}"
        if r is not wide and r.get("sha256") and r.get("sha256") == wide.get("sha256"):
            text += ": the wide state's codes"
        notes = []
        if r.get("steps_to_end") and r.get("steps_to_end") != ref.get("steps_to_end"):
            notes.append(f"ends at step {r['steps_to_end']}, not {ref['steps_to_end']}")
        c = control_text(r)
        if c:
            notes.append(c)
        return "; ".join([text] + notes)

    out = []
    for label, name, cost_row in STATES:
        c = cost.get(cost_row) if cost_row else None
        if c is not None:
            sps, peak = fixed(c["seconds_per_step"], 3), fixed(c["peak_gpu_gib"], 2)
        elif name in first:
            sps, peak = fixed(first[name]["seconds_per_step"], 3), "not measured"
        else:
            sps, peak = "not run", "not measured"
        out.append([label, recipe_cell(first_s, first, wide_first, name, cost_row),
                    recipe_cell(v21_s, v21, wide_v21, name, None), sps, peak])
    builds = {fixed(r["peak_gpu_gib_with_float"], 2) for r in cost.values()
              if r["arm"] == "int" and r.get("peak_gpu_gib_with_float") is not None}
    build = (f" (the build peaks at {builds.pop()} in every integer row)" if len(builds) == 1
             else " (the build peak differs between the rows: see cost-states/summary.md)")
    return table(["state: bits of the cached activations, activation gradients, weight gradients, momentum",
                  f"first recipe: codes differing from the float64 arm (of {first[first_s['ref']]['moved']:,} moved)",
                  f"recipe v2.1 (of {v21[v21_s['ref']]['moved']:,})", "s/step, first recipe",
                  f"peak GiB while training, with `--release-float`{build}"], out)


def det_runs(folders, host, name, setting):
    f = Path(folders["determinism"]) / f"{host}.{name}.json"
    if not f.exists():
        return None, []
    d = load(f)
    return d, [r for r in d["runs"] if r["setting"] == setting]


def t_determinism(folders):
    out = []
    for name in DET_INPUTS:
        d, _ = det_runs(folders, "gpu-host", name, None)
        if d is None:
            raise Refused(f"missing source file: gpu-host.{name}.json in {folders['determinism']}")
        label = d["model"] if d["train"] == "all@all" else f"{d['model']}, layer {d['train'].split('@')[1]}"
        for setting in [s for s in d["settings"] if "+" not in s]:
            _, gpu = det_runs(folders, "gpu-host", name, setting)
            cuda = [r for r in gpu if r["device"] == "cuda"]
            hashes = {r["sha256"] for r in cuda}
            if len(hashes) != 1:
                cell = "differ: " + ", ".join(f"{r['backend']} `{r['sha256'][:12]}`" for r in cuda)
                h = None
            else:
                h = hashes.pop()
                backends = [r["backend"] for r in cuda]
                cell = f"`{h[:12]}`" + ("" if set(backends) >= {"int8", "crt", "f64"} else
                                        " (" + ", ".join(b.upper() if b == "crt" else b for b in backends) + ")")

            def same(runs):
                runs = [r for r in runs if r["device"] == "cpu"]
                if not runs:
                    return "not run"
                if h is not None and all(r["sha256"] == h for r in runs):
                    return "the same"
                return ", ".join(f"{r['backend']} `{r['sha256'][:12]}`" for r in runs)
            out.append([label, setting, cell, same(gpu),
                        same(det_runs(folders, "second-machine", name, setting)[1])])
    return table(["input", "setting", "GPU host, CUDA: int8, CRT, f64", "GPU host, CPU: int64, f64",
                  "second machine, CPU: int64, f64"], out)


# name -> (README subsection heading prefix, index of the table in that subsection, builder)
TABLES = {
    "step0": ("### Step 0 against exact float64", 0, t_step0),
    "ladder": ("### Trained codes against the exact float64 arm", 0, t_ladder),
    "ladders": ("### Trained codes against the exact float64 arm", 1, t_ladders),
    "models": ("### The other checkpoints against float32", 0, t_models),
    "large": ("### The largest checkpoint, against float32 and float64", 0, t_large),
    "large-pairs": ("### The largest checkpoint, against float32 and float64", 1, t_large_pairs),
    "end2end": ("### The first recipe end to end at f24-g32", 0, t_end2end),
    "text": ("### Whole-model fine-tune on text", 0, t_text),
    "cost": ("### Speed and memory", 0, t_cost),
    "states": ("### Narrow training state at f24-g32", 0, t_states),
    "determinism": ("### The same integers on CPU, GPU and a second machine", 0, t_determinism),
}


def table_spans(lines, heading):
    """(first line, line after the last) of each table of the first subsection whose heading starts with `heading`,
    as indices into `lines`; None if there is no such heading."""
    start = next((i for i, ln in enumerate(lines) if ln.startswith(heading)), None)
    if start is None:
        return None
    spans, first = [], None
    for i in range(start + 1, len(lines) + 1):
        ln = lines[i] if i < len(lines) else "#"
        if ln.startswith("|"):
            first = i if first is None else first
        else:
            if first is not None:
                spans.append((first, i))
                first = None
            if ln.startswith("#"):
                break
    return spans


def readme_tables(text, heading):
    """The tables (lists of lines) of the first subsection whose heading starts with `heading`; None if absent."""
    lines = text.splitlines()
    spans = table_spans(lines, heading)
    if spans is None:
        return None
    return [[ln.rstrip() for ln in lines[a:b]] for a, b in spans]


def write_tables(path, names, built):
    """Replace the selected tables in the file; returns (changed names, problem or None). Nothing is written when
    a table is not found."""
    text = Path(path).read_text()
    lines = text.split("\n")
    todo = []
    for n in names:
        heading, idx, _ = TABLES[n]
        spans = table_spans(lines, heading)
        if spans is None or idx >= len(spans):
            return [], f"{n}: no table {idx + 1} under a heading starting with \"{heading}\" in {path}"
        todo.append((spans[idx], n))
    changed = []
    for (a, b), n in sorted(todo, reverse=True):          # from the end, so earlier indices stay valid
        if [ln.rstrip() for ln in lines[a:b]] != built[n]:
            lines[a:b] = built[n]
            changed.append(n)
    if changed:
        new = Path(str(path) + ".new")
        new.write_text("\n".join(lines))
        os.replace(new, path)
    return [n for n in names if n in changed], None


def round_pieces(manifest):
    """{folder under results/: piece} of a round's manifest: each piece's "recorded:" line, results/ dropped."""
    pieces, name = {}, None
    for ln in Path(manifest).read_text().splitlines():
        if ln.startswith("[") and ln.rstrip().endswith("]"):
            name = ln.strip()[1:-1]
        elif ln.startswith("recorded:") and name:
            rec = ln.split(":", 1)[1].strip()
            pieces[rec[len("results/"):] if rec.startswith("results/") else rec] = name
    return pieces


def source_folders(a):
    """{key: folder} from --results, --round (with --manifest) and --folder; Refused for bad input."""
    folders = {k: str(Path(a.results) / v) for k, v in FOLDERS.items()}
    if a.round is not None:
        if not Path(a.round).is_dir():
            raise Refused(f"--round {a.round}: not a folder")
        try:
            pieces = round_pieces(a.manifest)
        except OSError as e:
            raise Refused(f"--manifest {a.manifest}: cannot read it: {e}") from None
        for k, v in FOLDERS.items():
            if v in pieces:
                folders[k] = str(Path(a.round) / pieces[v])
    for kv in a.folder:
        k, sep, v = kv.partition("=")
        if sep and k == "ladder":
            folders.update({f"ladder-{n}": str(Path(v) / n) for n in LADDERS})
        elif sep and k in FOLDERS:
            folders[k] = v
        else:
            raise Refused(f"--folder {kv}: expected KEY=DIR with KEY ladder or one of {', '.join(FOLDERS)}")
    return folders


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--round", metavar="OUT")
    ap.add_argument("--manifest", default=str(MANIFEST), metavar="FILE")
    ap.add_argument("--folder", action="append", default=[], metavar="KEY=DIR")
    ap.add_argument("--table", default=",".join(TABLES))
    ap.add_argument("--check", metavar="FILE")
    ap.add_argument("--write", metavar="FILE")
    ap.add_argument("--list-unsourced", action="store_true")
    a = ap.parse_args()
    if a.check and a.write:
        print("refused: --check and --write do not go together", file=sys.stderr)
        return 2
    if a.write and not Path(a.write).is_file():
        print(f"refused: cannot read {a.write}", file=sys.stderr)
        return 2
    if a.list_unsourced:
        print(UNSOURCED, end="")
        return 0
    try:
        folders = source_folders(a)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    names = [n for n in a.table.split(",") if n]
    bad = [n for n in names if n not in TABLES]
    if bad:
        print(f"refused: unknown table {', '.join(bad)}; known: {', '.join(TABLES)}", file=sys.stderr)
        return 2
    text = None
    if a.check:
        try:
            text = sys.stdin.read() if a.check == "-" else Path(a.check).read_text()
        except OSError as e:
            print(f"refused: cannot read {a.check}: {e}", file=sys.stderr)
            return 2
    built = {}
    try:
        for n in names:
            built[n] = TABLES[n][2](folders)
    except (Refused, KeyError) as e:
        print(f"refused: {e if isinstance(e, Refused) else f'missing field {e}'}; nothing compared", file=sys.stderr)
        return 2
    for t, m, why in FAILED:
        print(f"{t}: {m} failed: {why}", file=sys.stderr)
    if a.write:
        changed, problem = write_tables(a.write, names, built)
        if problem:
            print(f"refused: {problem}; {a.write} is unchanged", file=sys.stderr)
            return 2
        for n in names:
            print(f"{n}: {'written' if n in changed else 'already equal'} ({len(built[n]) - 2} rows)")
        print(f"{len(changed)} of {len(names)} tables written to {a.write}")
        return 3 if FAILED else 0
    if text is None:
        for n in names:
            print(f"<!-- {n}: {TABLES[n][0]} -->")
            print("\n".join(built[n]))
            print()
        return 3 if FAILED else 0
    differ = 0
    for n in names:
        heading, idx, _ = TABLES[n]
        found = readme_tables(text, heading)
        if found is None or idx >= len(found):
            print(f"{n}: no table {idx + 1} under a heading starting with \"{heading}\"")
            differ += 1
            continue
        if found[idx] == built[n]:
            print(f"{n}: equal ({len(built[n]) - 2} rows)")
            continue
        differ += 1
        print(f"{n}: differs")
        sys.stdout.writelines(ln + "\n" for ln in difflib.unified_diff(
            found[idx], built[n], f"{a.check} ({heading})", "regenerated", lineterm="", n=0))
    print(f"{len(names) - differ} of {len(names)} tables equal")
    return 1 if differ else 3 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
