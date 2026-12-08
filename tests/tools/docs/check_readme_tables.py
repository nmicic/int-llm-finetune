"""Checks of tools/readme_tables.py: its rounding rules, its labels and option text, its refusals, the two layouts
of its source folders (results/ and a precision round's OUT), failed model rows, and the tables of core-revision-7.

  python3 tests/tools/docs/check_readme_tables.py [--tag TAG]

  --tag TAG   the commit whose README is compared (default: core-revision-7)

What it checks:
  1. the cell rules on fixed values: half up on the decimal text (11.45 -> 11.5, where Python's format gives
     11.4), e-notation, significant digits, percentages, seconds, empty cells, and the table parser;
  2. the labels: every table names the first results' arithmetic "legacy" (no "defaults", "default core" or
     "first results"; NO_LEGACY lists the tables without such a row), and each integer row of the ladder table
     gives its options as intft/flags.py's words of the row's recorded core_options (`--legacy` for the first
     results' values); the ladder's step-0 column names the layers its checks measure (their "train", not the
     runs' `mlp@17`) and its loss column the step whose loss it shows, before that step's update; a ladder whose
     checks measure different layers, or whose rows ran different step counts, is refused (status 2), and a copy
     with another step count shows it in the header;
  3. the refusals (exit status 2): an unknown table, a bad --folder key, a missing source folder, an unreadable
     --check file, a --round that is not a folder or lacks a piece; and exit status 1 with "no table" for a
     README without the section;
  4. `git show TAG:README.md | readme_tables.py --check -` against the committed results/, after the label
     renames of revision 8 (RENAMES below: each must occur as often as listed) are applied to the TAG's tables:
     exit status 1, "no table" for the tables TAG's README does not have (the tables not in TAG_TABLES), and
     exactly the three known differences of core-revision-7, each one changed line:
       models, qwen25:  "0.401" in the README, 0.4004601 recorded (0.400; the README rounded 0.4005 again)
       cost, `--state act=32`:  "0.370" in the README, 0.3694618 recorded (0.369; the same double rounding)
       states: the header line (the revision-8 wording, which this tool writes);
     every other table of TAG_TABLES equal;
  5. --folder with the default folder's path renders the same table, and --folder ladder=DIR reads the results
     layout (DIR/NAME/summary.json);
  6. --round OUT: a synthetic round folder, every piece of tools/rounds/precision.txt as OUT/PIECE holding
     symbolic links to the files of the piece's recorded folder, renders the same tables as results/; a changed
     value in OUT/cost-first shows in the cost table (the round's files are the ones read);
  7. a model whose record holds an error (in the round's models piece: the f24-g32 cells; in a --folder
     models-moved copy: the first results' cells) is a row reading "failed", exit status 3, and standard error
     names the model and the error;
  8. --write FILE --table TAG_TABLES on a copy of TAG's README: status 0, every table then equal for --check,
     every line of the file that is not a table line kept byte for byte, a second --write changes nothing
     ("already equal"); a file without one of the selected tables (TAG's README for all the tables, a file
     without the cost table) is refused (status 2) and left byte for byte as it was, as is --write together with
     --check;
  9. the RESULTS.md of the working tree: it names the round its tables were written from (the words
     "--round results/rev8 --write RESULTS.md", CURRENT_ROUND below) and `readme_tables.py --round results/rev8
     --check RESULTS.md` finds every table equal, so that a table edited by hand, or a round's file changed
     after the tables were written, fails here;
 10. the two tables of the largest checkpoint (results/large-model): the committed records give the cells the
     README showed before the tables were generated, a changed value in a --folder large= copy (codes moved,
     s/step, a peak rounded half up, a pair's count and share, a process that did not fit) shows in the tables,
     and a float process whose record contradicts its row's fixed label (fp_dtype) is refused (status 2);
 11. the root README's ten-model overview matches the precision ladders and the Phi-3 process comparisons.
The sandbox of 2, 6, 7 and 10 is a new temporary folder (tempfile.TemporaryDirectory, removed at the end) holding
links and small invented files; a link is removed before a file is written in its place, so nothing is ever
written through a link into results/.

Reads results/ only; writes nothing in the repo (no bytecode either).
Exit status: 0 every check passed; 1 a check failed (each failure is printed); 2 the tag or results/ is missing.
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "readme_tables.py"
MANIFEST = ROOT / "tools" / "rounds" / "precision.txt"
sys.path.insert(0, str(TOOL.parent))
import readme_tables as rt  # noqa: E402  (after the path)

failures = []

# The labels revision 8 changed in the tables, as (text in core-revision-7's README, text now, times it occurs in
# the table lines of that README), applied in this order: the first results are "legacy", the ladder's options
# column holds intft/flags.py's words, and its header says which layers the step-0 checks measure and that the
# loss is the one of step 12, before that step's update.
RENAMES = [("| legacy | integer, defaults |", "| legacy | `--legacy` |", 1),
           ("| g32 | `--grad-bits 32` |", "| g32 | `--frac 16 --res-frac 16 --grad-bits 32` |", 1),
           ("| f24 | `--frac 24 --res-frac 32` |", "| f24 | `--frac 24 --res-frac 32 --grad-bits 0` |", 1),
           ("| integer, defaults |", "| integer, legacy |", 3),
           ("| integer, defaults, `--release-float` |", "| integer, legacy, `--release-float` |", 1),
           (": first results |", ": legacy |", 2),
           ("| first results (`results/tinyllama`) |", "| legacy (`results/tinyllama`) |", 1),
           ("| first integer results, wide state (", "| legacy, wide state (", 1),
           ("| S3 state (`results/text-finetune-state`) |", "| legacy, S3 state (`results/text-finetune-state`) |",
            1),
           ("| the default core with S3 |", "| legacy with S3 |", 1),
           ("| defaults |", "| legacy |", 3),
           ("| largest relative gradient error at step 0 | loss after 12 steps |",
            "| largest relative gradient error at step 0, measured on layers 11 and 20 (the runs train `mlp@17`) | "
            "loss at step 12, computed before that step's update |", 1)]
# The tables core-revision-7's README has (the others are "no table" there), in README order.
TAG_TABLES = ["step0", "ladder", "ladders", "models", "end2end", "text", "cost", "states", "determinism"]
# Tables without a row of the first results' arithmetic: the largest checkpoint ran at f24-g32 only.
NO_LEGACY = {"large", "large-pairs"}
LADDER_STEP0 = "largest relative gradient error at step 0, measured on layers 11 and 20 (the runs train `mlp@17`)"
LADDER_LOSS = "loss at step {}, computed before that step's update"


def flags():
    """intft/flags.py, loaded by its path (intft/__init__.py imports torch)."""
    spec = importlib.util.spec_from_file_location("check_readme_tables_flags", ROOT / "intft" / "flags.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def expect(ok, what):
    if not ok:
        failures.append(what)
        print(f"FAIL: {what}")


def run(*args, stdin=None):
    p = subprocess.run([sys.executable, "-B", str(TOOL), *map(str, args)], cwd=ROOT, input=stdin,
                       capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def check_units():
    cases = [(rt.fixed(11.45, 1), "11.5"), (rt.fixed(16.55, 1), "16.6"), (rt.fixed(0.3694617913729003, 3), "0.369"),
             (rt.fixed(0.4004601228516549, 3), "0.400"), (rt.sci(0.000854), "8.5e-4"), (rt.sci(9.0e-7), "9.0e-7"),
             (rt.sci(0.000995), "1.0e-3"), (rt.sci(0), "0"), (rt.sig(0.006512, 2), "0.0065"),
             (rt.sig(4.63e-5, 2), "0.000046"), (rt.pct_fine(0.99976), "99.976%"), (rt.pct_fine(0.9946), "99.46%"),
             (rt.seconds(0.0956), "0.096"), (rt.seconds(2.6787), "2.68"), (rt.count(29031), "29,031"),
             (rt.count(None), "-"), (rt.fixed(18.125, 2), "18.13"), (rt.fixed(16.55, 2), "16.55"),
             (rt.pct_fine(0.9999025083216111), "99.990%"), (rt.pct_fine(0.9993036405671151), "99.930%"),
             (rt.pct_fine(0.9993454221330882), "99.935%"), (rt.seconds(6.762374178843426), "6.76"),
             (rt.seconds(0.235618166414114), "0.236")]
    layers = [("all@11,all@20", "layers 11 and 20"), ("all@7", "layer 7"), ("all@1,all@2,all@3", "layers 1, 2 and 3"),
              ("mlp@17", "`mlp@17`"), ("all@11,mlp@20", "`all@11,mlp@20`")]
    words = getattr(rt, "layers_text", None)
    expect(words is not None, "readme_tables.layers_text: missing (the ladder's step-0 layers in words)")
    cases += [(words(spec), want) for spec, want in layers] if words else []
    for got, want in cases:
        expect(got == want, f"cell rule: got {got!r}, want {want!r}")
    expect(f"{11.45:.1f}" == "11.4", "Python's own format no longer rounds 11.45 down: the half-up note is stale")
    expect(f"{18.125:.2f}" == "18.12", "Python's own format no longer rounds 18.125 down: the half-up case is stale")
    expect(rt.table(["", "a"], [["x", ""]]) == ["| | a |", "|---|---|", "| x | |"], "empty cells render as '| |'")
    text = "## S\n### Heading one\n\n| a |\n|---|\n| 1 |\n\nprose\n\n| b |\n|---|\n### Next\n| c |\n"
    expect(rt.readme_tables(text, "### Heading") == [["| a |", "|---|", "| 1 |"], ["| b |", "|---|"]],
           "readme_tables: two tables under the heading, none from the next heading")
    expect(rt.readme_tables(text, "### Missing") is None, "readme_tables: a missing heading gives None")


def check_refusals():
    code, _, err = run("--table", "nope")
    expect(code == 2 and "unknown table nope" in err, f"unknown table: exit {code}, {err.strip()}")
    code, _, err = run("--folder", "bogus=x")
    expect(code == 2 and "expected KEY=DIR" in err, f"bad --folder key: exit {code}, {err.strip()}")
    code, _, err = run("--folder", "noequals")
    expect(code == 2, f"--folder without '=': exit {code}")
    code, _, err = run("--table", "cost", "--folder", "cost=/nonexistent/cost-first")
    expect(code == 2 and "missing source file" in err, f"missing source folder: exit {code}, {err.strip()}")
    code, _, err = run("--table", "cost", "--check", "/nonexistent/README.md")
    expect(code == 2 and "cannot read" in err, f"unreadable --check file: exit {code}, {err.strip()}")
    code, out, _ = run("--table", "cost", "--check", "-", stdin="# A README without the section\n")
    expect(code == 1 and "cost: no table 1" in out, f"README without the section: exit {code}, {out.strip()}")
    code, out, _ = run("--list-unsourced")
    expect(code == 0 and "under 1e-6" in out, f"--list-unsourced: exit {code}")


def check_tag(tag):
    readme = subprocess.run(["git", "show", f"{tag}:README.md"], cwd=ROOT, capture_output=True, text=True)
    if readme.returncode != 0:
        print(f"check_readme_tables: cannot read {tag}:README.md ({readme.stderr.strip()})", file=sys.stderr)
        sys.exit(2)
    lines = readme.stdout.splitlines(keepends=True)
    for old, new, times in RENAMES:
        n = sum(ln.count(old) for ln in lines if ln.startswith("|"))
        expect(n == times, f"{tag}: {old!r} occurs {n} times in the README's tables, want {times}")
        lines = [ln.replace(old, new) if ln.startswith("|") else ln for ln in lines]
    code, out, err = run("--check", "-", stdin="".join(lines))
    expect(code == 1, f"--check of {tag}: exit {code} (want 1: three known differences), {err.strip()}")
    status = {ln.split(":")[0]: ln.split(": ", 1)[1] for ln in out.splitlines()
              if ln.split(":")[0] in rt.TABLES and ": " in ln}
    want_differ = {"models", "cost", "states"}
    for name in rt.TABLES:
        want = "no table" if name not in TAG_TABLES else "differs" if name in want_differ else "equal"
        expect(status.get(name, "").startswith(want), f"{tag}: table {name}: {status.get(name)!r}, want {want}")
    expect(set(TAG_TABLES) <= set(rt.TABLES), f"TAG_TABLES {TAG_TABLES} not all in the tool's tables")
    removed = [ln[1:] for ln in out.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    added = [ln[1:] for ln in out.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    expect(len(removed) == 3 and len(added) == 3, f"{tag}: {len(removed)} lines removed, {len(added)} added, want 3")
    if len(removed) == 3 and len(added) == 3:
        pairs = dict(zip([r.split("|")[1].strip() for r in removed], zip(removed, added)))
        q = pairs.get("qwen25")
        expect(q is not None and "0.401" in q[0] and q[0].replace("0.401", "0.400") == q[1],
               f"{tag}: the qwen25 line differs other than 0.401 -> 0.400")
        c = pairs.get("f24-g32, `--state act=32`")
        expect(c is not None and "0.370" in c[0] and c[0].replace("0.370", "0.369") == c[1],
               f"{tag}: the act=32 cost line differs other than 0.370 -> 0.369")
        s = [p for k, p in pairs.items() if k.startswith("state: bits")]
        expect(len(s) == 1 and "the build peaks at 8.49" in s[0][1], f"{tag}: the states header line")


def check_folder_override():
    code_a, a, _ = run("--table", "cost")
    code_b, b, _ = run("--table", "cost", "--folder", f"cost={ROOT / 'results' / 'cost-first'}")
    expect(code_a == 0 and a == b, "--folder with the default folder's path renders the same cost table")
    code_a, a, _ = run("--table", "ladders,states")
    code_b, b, err = run("--table", "ladders,states", "--folder", f"ladder={ROOT / 'results' / 'precision-ladder'}")
    expect(code_a == 0 and code_b == 0 and a == b,
           f"--folder ladder=DIR (DIR/NAME/summary.json) renders the same ladders and states tables: {err.strip()}")


def table_lines(out):
    """{table name: its lines} of the tool's printed output."""
    tables, name = {}, None
    for ln in out.splitlines():
        m = re.match(r"<!-- ([a-z0-9-]+): ", ln)
        if m:
            name = m.group(1)
            tables[name] = []
        elif ln.startswith("|") and name:
            tables[name].append(ln)
    return tables


def check_labels():
    code, out, err = run()
    expect(code == 0, f"all tables: exit {code}, {err.strip()}")
    tables = table_lines(out)
    expect(set(tables) == set(rt.TABLES), f"tables printed: {sorted(tables)}")
    for name, lines in tables.items():
        text = "\n".join(lines)
        expect(name in NO_LEGACY or "legacy" in text, f"{name}: no label says legacy")
        expect("loss after" not in text, f"{name}: 'loss after' (the loss is taken before the last update)")
        for word in ("defaults", "default core", "first results", "first integer"):
            bad = [ln for ln in lines if word in ln]
            expect(not bad, f"{name}: {word!r} where the first results are meant: {bad[:1]}")
    fl = flags()
    summary = json.loads((ROOT / "results" / "precision-ladder" / "first" / "summary.json").read_text())
    header = [c.strip() for c in (tables.get("ladder") or ["|"])[0].split("|")[1:-1]]
    expect(header[2:4] == [LADDER_STEP0, LADDER_LOSS.format(12)],
           f"ladder header: {header[2:4]}, want {[LADDER_STEP0, LADDER_LOSS.format(12)]}")
    cells = {ln.split("|")[1].strip(): ln.split("|")[2].strip() for ln in tables.get("ladder", [])[2:]}
    for r in summary["rows"]:
        if isinstance(r.get("core_options"), dict) and r["name"] in cells:
            want = "`" + " ".join(fl.words(r["core_options"])) + "`"
            expect(cells[r["name"]] == want, f"ladder, {r['name']}: options {cells[r['name']]!r}, want {want} "
                                             "(flags.words of its core_options)")


def manifest_pieces():
    """{piece: recorded folder} of tools/rounds/precision.txt."""
    pieces, name = {}, None
    for ln in MANIFEST.read_text().splitlines():
        m = re.match(r"\[([a-z0-9-]+)\]$", ln)
        if m:
            name = m.group(1)
        elif ln.startswith("recorded:") and name:
            pieces[name] = ln.split(":", 1)[1].strip()
    return pieces


def mirror(src, dst):
    """dst gets the tree of src as symbolic links to its files; nothing is copied."""
    for d, _, files in os.walk(src):
        here = dst / Path(d).relative_to(src)
        here.mkdir(parents=True, exist_ok=True)
        for f in files:
            (here / f).symlink_to(Path(d) / f)


def replace(link, data):
    """Put an invented JSON file where the sandbox has a link: the link goes first, so results/ is not written."""
    if not link.is_symlink():
        raise RuntimeError(f"{link} is not a link of the sandbox")
    link.unlink()
    link.write_text(json.dumps(data))


def check_round():
    code, plain, err = run()
    with tempfile.TemporaryDirectory(prefix="check_readme_tables.") as tmp:
        out = Path(tmp) / "rev8"
        pieces = manifest_pieces()
        expect(len(pieces) > 20, f"{MANIFEST}: {len(pieces)} pieces read")
        for piece, recorded in pieces.items():
            if (ROOT / recorded).is_dir():
                mirror(ROOT / recorded, out / piece)
        code_r, got, err_r = run("--round", out)
        expect(code == 0 and code_r == 0 and got == plain,
               f"--round OUT with the recorded folders as OUT/PIECE: exit {code_r}, the same tables "
               f"{got == plain}: {err_r.strip()}")
        cost = out / "cost-first" / "summary.json"
        data = json.loads(cost.read_text())
        data["rows"]["fp32"]["seconds_per_step"] = 9.876
        replace(cost, data)
        code_r, got, err_r = run("--round", out, "--table", "cost")
        expect(code_r == 0 and "| float32 arm | 9.88 |" in got,
               f"--round OUT reads OUT/cost-first: exit {code_r}, {err_r.strip()} {got[:300]!r}")
        code_r, got, err_r = run("--round", Path(tmp) / "none")
        expect(code_r == 2 and "--round" in err_r and not got, f"--round of a missing folder: exit {code_r}, {err_r}")
        (Path(tmp) / "empty").mkdir()
        code_r, got, err_r = run("--round", Path(tmp) / "empty", "--table", "cost")
        expect(code_r == 2 and "missing source file" in err_r and "empty" in err_r,
               f"--round of a folder without the piece: exit {code_r}, {err_r.strip()}")
        check_failed_models(Path(tmp), out)


def check_failed_models(tmp, out):
    replace(out / "models" / "qwen25" / "results.json",
            {"runs": [{"error": "invented: CUDA out of memory", "args": {}}]})
    moved = tmp / "models-moved"
    mirror(ROOT / "results" / "models-moved", moved)
    replace(moved / "jp150" / "results.json", {"runs": [{"error": "invented: killed", "args": {}}]})
    code, got, err = run("--round", out, "--table", "models", "--folder", f"models-moved={moved}")
    rows = {ln.split("|")[1].strip(): [c.strip() for c in ln.split("|")[2:-1]] for ln in got.splitlines()
            if ln.startswith("| ") and not ln.startswith("| model")}
    q, j = rows.get("qwen25"), rows.get("jp150")
    expect(code == 3, f"a model whose record holds an error: exit {code}, want 3 ({err.strip()})")
    expect(q is not None and q[1] == q[3] == q[4] == q[5] == "failed" and q[0] != "failed",
           f"qwen25, f24-g32 record with an error: row {q}, want its f24-g32 cells 'failed'")
    expect(j is not None and j[0] == j[2] == "failed" and j[1] != "failed" and "failed" not in j[4],
           f"jp150, first results' record with an error: row {j}, want its first results' cells 'failed'")
    expect("qwen25" in err and "invented: CUDA out of memory" in err and "jp150" in err and "invented: killed" in err,
           f"standard error names the failed models and their errors: {err.strip()!r}")


def rewrite(path, data):
    """An invented JSON file at a path of the sandbox: replace() where it is still a link, else the sandbox's own
    file (written by an earlier replace) is overwritten."""
    if path.is_symlink():
        replace(path, data)
    else:
        path.write_text(json.dumps(data))


def rows_of(out):
    """{first cell: the other cells} of every table line of the tool's output (header lines included)."""
    return {ln.split("|")[1].strip(): [c.strip() for c in ln.split("|")[2:-1]] for ln in out.splitlines()
            if ln.startswith("| ")}


def check_ladder_copies(tmp):
    """The ladder header's step count and measured layers come from the files: a copy with other values."""
    first, step0 = tmp / "ladder-first", tmp / "step0"
    mirror(ROOT / "results" / "precision-ladder" / "first", first)
    mirror(ROOT / "results" / "core-v7-fp64", step0)
    s = json.loads((first / "summary.json").read_text())
    for r in s["rows"]:
        r["steps_run"] = 20
    replace(first / "summary.json", s)
    code, out, err = run("--table", "ladder", "--folder", f"ladder-first={first}", "--folder", f"step0={step0}")
    head = rows_of(out).get("run", [])
    expect(code == 0 and head[2:3] == [LADDER_LOSS.format(20)],
           f"ladder copy with 20 steps run: exit {code}, header {head[2:3]}, want {LADDER_LOSS.format(20)!r} {err}")
    f24 = next(r for r in s["rows"] if r["name"] == "f24")
    f24["steps_run"] = 19
    rewrite(first / "summary.json", s)
    code, out, err = run("--table", "ladder", "--folder", f"ladder-first={first}", "--folder", f"step0={step0}")
    expect(code == 2 and "steps" in err and not out, f"ladder rows with 20 and 19 steps run: exit {code}, {err}")
    f24["steps_run"] = 20
    rewrite(first / "summary.json", s)
    f22 = step0 / "check.tinyllama.f22-g32.json"
    c = json.loads(f22.read_text())
    c["train"] = "all@5,all@20"
    replace(f22, c)
    code, out, err = run("--table", "ladder", "--folder", f"ladder-first={first}", "--folder", f"step0={step0}")
    expect(code == 2 and "all@5,all@20" in err and not out,
           f"a step-0 check of other layers than the rest: exit {code}, want 2 naming all@5,all@20: {err}")


LARGE_ARMS = {"integer": ["`--frac 24 --res-frac 32 --grad-bits 32`", "71,801", "0.653",
                          "16.55 (25.42 while the float model is loaded)"],
              "float32": ["the model as transformers runs it in float32", "71,800", "0.236", "17.67"],
              "float64": ["exact float64, the frozen projection weights stored as float32 and converted at use "
                          "(`--fp-lean`)", "71,800", "6.76", "25.23"],
              "float64, every weight stored as float64": ["the full form of the same reference", "did not fit", "",
                                                          "out of memory at 29.04 of 31.36"]}
LARGE_PAIRS = {"integer against float64": ["7", "71,801", "99.990%"],
               "float32 against float64": ["50", "71,802", "99.930%"],
               "integer against float32": ["47", "71,802", "99.935%"]}


def check_large(tmp):
    """The tables of the largest checkpoint from the committed records, then from a changed copy."""
    code, out, err = run("--table", "large,large-pairs")
    rows = rows_of(out)
    expect(code == 0, f"the large tables: exit {code}, {err.strip()}")
    for label, want in {**LARGE_ARMS, **LARGE_PAIRS}.items():
        expect(rows.get(label) == want, f"large, {label!r}: {rows.get(label)}, want {want}")
    copy = tmp / "large-model"
    mirror(ROOT / "results" / "large-model", copy)
    codes = json.loads((copy / "phi3-arms-codes.json").read_text())
    it = next(f for f in codes["moved"] if f.endswith(".int.master.safetensors"))
    codes["moved"][it] = 71900
    for q in codes["pairs"]:
        if q["a"] == it and q["b"].endswith("-fp64x-lean.fp.master.safetensors"):
            q["differ"], q["identical_share_of_moved"] = 9, 0.9998765
    replace(copy / "phi3-arms-codes.json", codes)
    fp = json.loads((copy / "phi3-fp" / "results.json").read_text())
    fp["runs"][0]["arms"]["fp"].update(seconds_per_step=0.4444, peak_gpu_gib=18.125)
    replace(copy / "phi3-fp" / "results.json", fp)
    lean = json.loads((copy / "phi3-fp64x-lean" / "results.json").read_text())
    lean.update(runs=[], summary=[], did_not_fit={"stage": "float arm", "peak_gpu_gib": 30.5, "total_gib": 31.36})
    replace(copy / "phi3-fp64x-lean" / "results.json", lean)
    code, out, err = run("--table", "large,large-pairs", "--folder", f"large={copy}")
    rows = rows_of(out)
    want = {"integer": LARGE_ARMS["integer"][:1] + ["71,900"] + LARGE_ARMS["integer"][2:],
            "float32": LARGE_ARMS["float32"][:2] + ["0.444", "18.13"],
            "float64": LARGE_ARMS["float64"][:1] + ["did not fit", "", "out of memory at 30.50 of 31.36"],
            "integer against float64": ["9", "71,801", "99.988%"]}
    expect(code == 0, f"the large tables of a changed copy: exit {code}, {err.strip()}")
    for label, cells in want.items():
        expect(rows.get(label) == cells, f"large copy, {label!r}: {rows.get(label)}, want {cells}")
    fp["fp_dtype"] = "float64x"
    rewrite(copy / "phi3-fp" / "results.json", fp)
    code, out, err = run("--table", "large", "--folder", f"large={copy}")
    expect(code == 2 and "phi3-fp" in err and not out,
           f"a float32 row whose record says float64x: exit {code}, want 2 naming phi3-fp: {err.strip()}")


def check_copies():
    with tempfile.TemporaryDirectory(prefix="check_readme_tables.") as tmp:
        check_ladder_copies(Path(tmp))
        check_large(Path(tmp))


def check_write(tag):
    readme = subprocess.run(["git", "show", f"{tag}:README.md"], cwd=ROOT, capture_output=True, text=True)
    if readme.returncode:
        expect(False, f"git show {tag}:README.md failed")
        return
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "README.md"
        copy.write_text(readme.stdout)
        nine = ",".join(TAG_TABLES)
        code, out, err = run("--write", copy)
        expect(code == 2 and "no table 1" in err and "unchanged" in err and copy.read_text() == readme.stdout,
               f"--write of every table on {tag}'s README (it has no {sorted(set(rt.TABLES) - set(TAG_TABLES))}): "
               f"status {code}, want 2 and the file unchanged: {err[-200:]}")
        code, out, err = run("--write", copy, "--table", nine)
        expect(code == 0 and "9 of 9 tables written" in out,
               f"--write on {tag}'s README: status {code}: {out[-200:]} {err}")
        code, out, _ = run("--check", copy, "--table", nine)
        expect(code == 0 and "9 of 9 tables equal" in out, f"--check after --write: status {code}: {out[-120:]}")
        plain = [ln for ln in readme.stdout.split("\n") if not ln.startswith("|")]
        now = [ln for ln in copy.read_text().split("\n") if not ln.startswith("|")]
        expect(plain == now, "--write changed a line that is not a table line")
        expect(not (Path(tmp) / "README.md.new").exists(), "--write left README.md.new behind")
        code, out, _ = run("--write", copy, "--table", nine)
        expect(code == 0 and "0 of 9 tables written" in out and "already equal" in out,
               f"a second --write: status {code}: {out[-120:]}")
        short = Path(tmp) / "short.md"
        text = "# A README\n\n### Speed and memory\n\nno table here\n"
        short.write_text(text)
        code, _, err = run("--write", short, "--table", "cost")
        expect(code == 2 and "unchanged" in err and short.read_text() == text,
               f"--write without the table: status {code}: {err[-160:]}")
        code, _, err = run("--write", copy, "--check", copy)
        expect(code == 2 and "do not go together" in err, f"--write with --check: status {code}: {err[-120:]}")
        code, _, err = run("--write", Path(tmp) / "absent.md")
        expect(code == 2, f"--write on a missing file: status {code}: {err[-120:]}")


CURRENT_ROUND = "results/rev8"  # the round whose runs the report shows


def check_overview():
    """Reconstruct the README rows from the recorded counts and completed steps."""
    names = {"first": "TinyLlama-1.1B-Chat-v1.0", "smol135": "SmolLM2-135M", "smol360": "SmolLM2-360M",
             "smol17": "SmolLM2-1.7B", "jp150": "LLM-jp-3-150m", "jp440": "LLM-jp-3-440m",
             "qwen25": "Qwen2.5-0.5B", "qwen3": "Qwen3-0.6B", "olmo": "OLMo-1B"}
    expected = []
    for folder, name in names.items():
        record = json.loads((ROOT / CURRENT_ROUND / f"ladder-{folder}" / "summary.json").read_text())
        rows = {r["name"]: r for r in record["rows"]}
        steps = rows["fp64x"]["steps_run"]
        expect(record["ref"] == "fp64x" and rows["f24-g32"]["steps_run"] == rows["fp32"]["steps_run"] == steps,
               f"{folder}: the overview requires matched steps and the float64x reference")
        expected.append([name, str(steps), rt.count(rows["f24-g32"]["vs_ref"]["differ"]),
                         rt.count(rows["fp32"]["vs_ref"]["differ"])])

    large = ROOT / "results" / "large-model"
    codes = json.loads((large / "phi3-arms-codes.json").read_text())
    arm = {f: Path(v["record"]).parent.name for f, v in codes["checked"].items()}
    pairs = {frozenset((arm[p["a"]], arm[p["b"]])): p["differ"] for p in codes["pairs"]}
    phi = json.loads((large / "phi3-int" / "results.json").read_text())
    name = f"Phi-3-mini ({phi['checkpoint']['parameters'] / 1e9:.2f}B)"
    steps = phi["runs"][0]["arms"]["int"]["history"][-1]["step"]
    expected.append([name, str(steps), rt.count(pairs[frozenset(("phi3-int", "phi3-fp64x-lean"))]),
                     rt.count(pairs[frozenset(("phi3-fp", "phi3-fp64x-lean"))])])

    tables = rt.readme_tables((ROOT / "README.md").read_text(), "## Results across ten checkpoints") or []
    expect(len(tables) == 1 and tables[0][0] == "| Model | Steps | Integer differences | Float32 differences |",
           "README overview: missing table or incorrect column labels")
    actual = [[c.strip() for c in line.split("|")[1:-1]] for lines in tables for line in lines[2:]]
    expect(sorted(actual) == sorted(expected), f"README overview differs from run records: expected {expected}")


def check_current():
    report = ROOT / "RESULTS.md"
    text = report.read_text(encoding="utf-8")
    words = f"--round {CURRENT_ROUND} --write {report.name}"
    expect(words in text, f"{report.name} does not name the round its tables were written from ({words!r})")
    code, out, err = run("--round", CURRENT_ROUND, "--check", report)
    last = out.strip().splitlines()[-1] if out.strip() else ""
    want = f"{len(rt.TABLES)} of {len(rt.TABLES)} tables equal"
    expect(code == 0 and last == want,
           f"{report.name} against {CURRENT_ROUND}: exit {code}, last line {last!r} (want {want!r}) {err.strip()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="core-revision-7")
    a = ap.parse_args()
    if not (ROOT / "results").is_dir():
        print(f"check_readme_tables: no results/ under {ROOT}", file=sys.stderr)
        return 2
    check_units()
    check_labels()
    check_refusals()
    check_tag(a.tag)
    check_folder_override()
    check_round()
    check_copies()
    check_write(a.tag)
    check_current()
    check_overview()
    print(f"check_readme_tables: {len(failures)} failed" if failures else "check_readme_tables: all passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
