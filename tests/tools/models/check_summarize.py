"""Checks tools/summarize_models.py: the working tree's against REV's (default core-revision-7) on the committed
models folders, and on small folders it makes in a temporary folder from copies of committed records. results/
is only read; nothing is written in the repo (the tool and its copies run with -B).

  python3 tests/tools/models/check_summarize.py [--rev REV]

Checks (README.md maps them to the review findings):
  same     the checks table, --compact and --combinations of every committed models folder (FOLDERS below): the
           same output and exit status as REV's
  moved    --moved of every committed folder, and of results/models-f24-g32 --against results/models
           --against results/models-moved (the command of its committed summary.md, which REV's output must
           equal byte for byte): the same lines as REV's, except
             - the settings cell's core options, every other cell of the row equal: a row REV labels "core options
               not recorded" reads the label NO_CORE (the first results' arithmetic of an earlier code revision);
               a row with recorded options reads the flags intft/flags.py words() gives for the options REV lists
               ("--legacy (the first results' arithmetic)" for the first results' values), followed by BEFORE8
               (every committed record was made before core revision 8: its describe() names no core_revision);
             - the legend paragraph "Core options not recorded: ...", which now names that arithmetic;
             - the legend paragraph LEGEND8 and the blank line after it, which the new output has (only) when a row
               has the BEFORE8 note
  rev8     copies of results/models-f24-g32's smol135 (both arms) and phi3 (one arm per process) records whose
           integer arm's describe() gives core_revision 8: their rows end with the options and no note, and the
           output has no LEGEND8; the same copies with core_revision 7, and with none: the note and the legend
  split    the phi3 rows of that --against table: "one arm per process", and the peak cells "released, 25.56
           with float" (results/models) and "released, 25.42 with float" (results/models-f24-g32)
  f10      results/core-v2.1-regression/results.json, a record whose codes give no per-arm moved count, copied as
           F/smol135/results.json; --moved --against F: the row reads "29,190 (- / -)". A copy of the tool with
           the expression before that fix (the counts formatted with :, unguarded) stops with TypeError on the same
           input, so this case would catch the bug.
  errors   a model with only <m>-fp (the integer process wrote no record), an <m>-int record without an integer
           arm, one with an error, and a split model without <m>-arms-codes.json: one row each saying so, exit 0.
           What REV prints for them is shown as "REV:" lines (it leaves the first out and prints the second as a
           run without core options).
  arms     --arms (tools/run_models.sh F64), on copies of results/models-f24-g32's phi3 records (one arm per process)
           and two made from its float record: a lean float64x process that finished, a full one that did not fit
           (did_not_fit), and a three-file comparison with pairs (compare_trained.py --pairs). The checkpoint line
           (parameters, bytes as stored), the trained tensors and weights, the recipe, one row per process (the
           integer one with its core options and BEFORE8, as the copied record was made before revision 8; each
           float one naming its reference; the full one "did not fit" with its stage and peak), the answer table
           (a row for every process that finished, the lean float64x one with its own scores, none for the full
           one, which is named "Not finished"), moved in any arm, and one row per pair whose float sides name their
           references. The tool as found has no answer table: the lean process's scores were only in its record.
           The committed folder as it is (a two-file comparison, no pairs; records that word no reference): one
           pair, and its float row names fp_dtype as the record gives it; an answer row for each of its two
           processes. --moved on the four processes: one phi3 row (the -fp64x and -fp64x-lean folders belong to
           phi3); --combinations: their rows read phi3, labelled by process.
  nofit    a process that did not fit in GPU memory (finetune.py did_not_fit), on copies of results/models-f24-g32's
           phi3 records: the float32 process (runs [], stage "float arm", CUDA out of memory), the integer process
           (stage "integer arm", a RuntimeError naming CUBLAS_STATUS_ALLOC_FAILED, matched), both, and the run of
           both arms in one process (phi3/results.json). --moved: exit 0, one phi3 row of 11 cells saying "did not
           fit" with the process, its stage and what it had allocated (not "error:"); --arms (the split cases):
           exit 0, the row of each process that did not fit says so with its stage and allocation, the recipe
           names the process whose arguments it gives; --compact, --combinations and the checks table: exit 0;
           --compact (trained models only) gives phi3's integer row, saying the float process did not fit, only
           in the float32 case; the checks table's short-run cell (with a phi3.check.json) says did not fit.
           The tool as found stops on the float32 case (IndexError: runs is empty).
  exits    2 for wrong arguments (no FOLDER, not a folder, an unknown option, --against without --moved or
           without a folder, two modes, an --against DIR that is not a folder); 1 for a results.json that is not
           JSON, the message naming it.
  clean    results/ (git status) and intft/__pycache__ are as before: the tool wrote nothing there.
Environment: KEEP=1 keeps the temporary folder (its path is printed); TMPDIR is where it is made.
Output: one PASS or FAIL line per check (REV: lines are information), then "check_summarize: N of M checks passed".
Exit status: 0 every check passed; 1 one did not; 2 wrong arguments, REV's tool not found, or a committed folder
missing.
"""
import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[3]
TOOL = REPO / "tools" / "summarize_models.py"
FOLDERS = ["results/models", "results/models-moved", "results/models-f24-g32", "results/models-v2",
           "results/models-tries/dz2048", "results/models-tries/dz4096", "results/models-smol17-full",
           "results/models-master-x5"]
# the command of the committed results/models-f24-g32/summary.md (REV prints that file byte for byte)
AGAINST = ["results/models-f24-g32", "--moved", "--against", "results/models", "--against", "results/models-moved"]
OLD_NO_CORE = "core options not recorded: earlier code revision, s/step and peak not comparable"
FIX_NEW = "{count(c.get('moved_fp'))} / {count(c.get('moved_int'))}"
FIX_OLD = "{c.get('moved_fp'):,} / {c.get('moved_int'):,}"
BEFORE8 = " (recorded before core revision 8)"
LEGEND8 = "Recorded before core revision 8:"
MARK = ".check_summarize"
# --arms: the answer table's header, and the scores of results/models-f24-g32's phi3 processes (both arms the same)
ANSWERS = "| arm | process | answers: edits train, held-out, test; preserve; controls unchanged held-out, test; "
SCORES = "6/6, 4/5, 5/5; pre 24/24; ctl 9/10, 9/10; facts 10/10, 10/10"
n_pass = n_fail = 0


def ok(what):
    global n_pass
    n_pass += 1
    print(f"PASS {what}")


def bad(what, detail=""):
    global n_fail
    n_fail += 1
    print(f"FAIL {what}" + (f": {detail}" if detail else ""))


def expect(cond, what, detail=""):
    (ok(what) if cond else bad(what, detail))


def run(script, *args):
    p = subprocess.run([sys.executable, "-B", str(script), *map(str, args)], cwd=REPO, capture_output=True,
                       text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    return p.returncode, p.stdout, p.stderr


def load_flags():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("intft_flags", REPO / "intft" / "flags.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def expected_options(old_text, flags):
    """The working tree's options text for REV's text of the same record: REV lists the recorded options as
    "k v, k v" without attn int64, prefix True and None values, which flags.normalise fills back in."""
    if old_text == OLD_NO_CORE:
        return ("core options not recorded: the first results' arithmetic (--legacy) of an earlier code revision; "
                "s/step and peak not comparable")
    opts = {}
    for part in old_text.split(", "):
        k, _, v = part.partition(" ")
        try:
            opts[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            opts[k] = v
    w = flags.words(opts)
    return (" ".join(["--legacy (the first results' arithmetic)"] + w[1:]) if w[0] == "--legacy"
            else " ".join(w)) + BEFORE8


def compare_moved(label, old, new, flags):
    """REV's and the working tree's --moved output: the same except the core options and the legend."""
    a, b = old.splitlines(), new.splitlines()
    legend8 = [i for i, y in enumerate(b) if y.startswith(LEGEND8)]
    for i in reversed(legend8):
        del b[i:i + 2]                    # the paragraph and its blank line
    noted = sum(BEFORE8 + " | " in y for y in b)
    expect(len(legend8) == (1 if noted else 0), f"moved {label}: the legend {LEGEND8!r} once if a row has the note "
           f"({noted} rows have it), else not", f"{len(legend8)} times")
    if len(a) != len(b):
        return bad(f"moved {label}: the same number of lines", f"{len(a)} against {len(b)}")
    problems, changed = [], 0
    for i, (x, y) in enumerate(zip(a, b)):
        if x == y:
            continue
        if x.startswith("Core options not recorded:") and y.startswith("Core options not recorded:"):
            if "the first results' arithmetic (today's --legacy" not in y:
                problems.append(f"line {i + 1}: the legend does not name the first results' arithmetic")
            continue
        cx, cy = x.split(" | "), y.split(" | ")
        if len(cx) != len(cy) or [c for j, c in enumerate(cx) if j != 2] != [c for j, c in enumerate(cy) if j != 2]:
            problems.append(f"line {i + 1}: a cell other than the settings differs")
            continue
        px, _, ox = cx[2].partition("; ")
        py, _, oy = cy[2].partition("; ")
        want = expected_options(ox, flags)
        if px != py or oy != want:
            problems.append(f"line {i + 1}: settings {cy[2]!r}, expected {px + '; ' + want!r}")
            continue
        changed += 1
    expect(not problems, f"moved {label}: only the core options ({changed} rows) and the legend differ from REV",
           "; ".join(problems[:3]))


def rows(text, model):
    return [line for line in text.splitlines() if line.startswith(f"| {model} | ")]


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / src, dst)


def cleanup(tmp):
    if os.environ.get("KEEP") == "1":
        print(f"kept: {tmp}")
        return
    if not (tmp / MARK).exists():
        return
    for d, dirs, files in os.walk(tmp, topdown=False):        # this run's files, then its folders
        for f in files:
            os.remove(os.path.join(d, f))
        for s in dirs:
            p = os.path.join(d, s)
            (os.remove if os.path.islink(p) else os.rmdir)(p)
    os.rmdir(tmp)


def state():
    """What the tool must not change: results/ as git sees it, and the bytecode files in intft/."""
    st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", "results"], cwd=REPO,
                        capture_output=True, text=True).stdout
    cache = REPO / "intft" / "__pycache__"
    return st, sorted(p.name for p in cache.iterdir()) if cache.is_dir() else []


def main(argv):
    rev = "core-revision-7"
    if argv[:1] == ["--rev"] and len(argv) == 2:
        rev = argv[1]
    elif argv:
        print("usage: python3 tests/tools/models/check_summarize.py [--rev REV]", file=sys.stderr)
        return 2
    missing = [f for f in FOLDERS + ["results/core-v2.1-regression/results.json"] if not (REPO / f).exists()]
    if missing:
        print(f"check_summarize.py: missing {', '.join(missing)}", file=sys.stderr)
        return 2
    old_src = subprocess.run(["git", "show", f"{rev}:tools/summarize_models.py"], cwd=REPO, capture_output=True,
                             text=True)
    if old_src.returncode:
        print(f"check_summarize.py: {rev}: {old_src.stderr.strip()}", file=sys.stderr)
        return 2
    flags = load_flags()
    before = state()
    tmp = Path(tempfile.mkdtemp(prefix="check_summarize."))
    (tmp / MARK).write_text("")
    try:
        old = tmp / "rev" / "summarize_models.py"
        old.parent.mkdir()
        old.write_text(old_src.stdout)
        checks(tmp, old, flags)
    finally:
        cleanup(tmp)
    expect(state() == before, "clean: results/ and intft/__pycache__ are as before")
    print(f"check_summarize: {n_pass} of {n_pass + n_fail} checks passed")
    return 0 if n_fail == 0 else 1


def checks(tmp, old, flags):
    # same: the modes this change leaves alone
    for f in FOLDERS:
        for mode in ([], ["--compact"], ["--combinations"]):
            o, n = run(old, f, *mode), run(TOOL, f, *mode)
            label = " ".join([f] + mode)
            expect(o[:2] == n[:2] and n[0] == 0, f"same: {label}",
                   f"REV exit {o[0]}, now exit {n[0]} {n[2].strip()[-200:]}")
    # moved: every folder alone, then the committed summary's command
    o = run(old, *AGAINST)
    expect(o[0] == 0 and o[1] == (REPO / "results/models-f24-g32/summary.md").read_text(),
           "moved: REV's output of the committed summary's command is results/models-f24-g32/summary.md")
    for args in [[f, "--moved"] for f in FOLDERS] + [AGAINST]:
        o, n = run(old, *args), run(TOOL, *args)
        label = " ".join(args)
        if n[0] or o[0]:
            bad(f"moved {label}: both exit 0", f"REV exit {o[0]}, now exit {n[0]} {n[2].strip()[-200:]}")
            continue
        compare_moved(label, o[1], n[1], flags)
    n = run(TOOL, *AGAINST)[1]
    legacy_rows = [r for r in n.splitlines() if "| results/models | " in r or "| results/models-moved | " in r]
    expect(legacy_rows and all("; core options not recorded: the first results' arithmetic (--legacy) of an "
                               "earlier code revision; s/step and peak not comparable |" in r for r in legacy_rows),
           f"labels: the {len(legacy_rows)} rows of results/models and models-moved say the first results' "
           "arithmetic of an earlier code revision")
    expect(legacy_rows and not any(BEFORE8 in r for r in legacy_rows),
           "labels: those rows, whose label already says an earlier revision, have no other note")
    new_rows = [r for r in n.splitlines() if "| results/models-f24-g32 | " in r]
    expect(new_rows and all(f"; --frac 24 --res-frac 32 --grad-bits 32{BEFORE8} |" in r for r in new_rows),
           f"labels: the {len(new_rows)} rows of results/models-f24-g32 give --frac 24 --res-frac 32 --grad-bits 32"
           f" and{BEFORE8}")
    # rev8: the note follows describe()'s core_revision of the integer arm
    for rev in (8, 7, None):
        d = tmp / f"rev{rev}"
        for part in ("smol135", "phi3-int", "phi3-fp"):
            rec = json.loads((REPO / "results/models-f24-g32" / part / "results.json").read_text())
            it = rec["runs"][0]["arms"].get("int")
            if it is not None:
                it["describe"] = {k: v for k, v in it["describe"].items() if k != "core_revision"}
                if rev is not None:
                    it["describe"]["core_revision"] = rev
            (d / part).mkdir(parents=True)
            (d / part / "results.json").write_text(json.dumps(rec))
        copy("results/models-f24-g32/phi3-arms-codes.json", d / "phi3-arms-codes.json")
        st, out, err = run(TOOL, d, "--moved")
        r = rows(out, "smol135") + rows(out, "phi3")
        legend = any(x.startswith(LEGEND8) for x in out.splitlines())
        opts = "; --frac 24 --res-frac 32 --grad-bits 32"
        if rev == 8:
            expect(st == 0 and len(r) == 2 and all(opts + " |" in x for x in r) and not legend,
                   "rev8: core_revision 8: both rows end with the options, no note, no legend",
                   f"exit {st} {err.strip()[-200:]} {[x[:200] for x in r]}")
        else:
            expect(st == 0 and len(r) == 2 and all(opts + BEFORE8 + " |" in x for x in r) and legend,
                   f"rev8: core_revision {rev or 'not recorded'}: both rows have{BEFORE8} and the legend follows",
                   f"exit {st} {err.strip()[-200:]} {[x[:200] for x in r]}")
    # split
    phi3 = rows(n, "phi3")
    peak = {r.split(" | ")[1]: r for r in phi3}
    expect(len(phi3) == 2 and all("one arm per process" in r for r in phi3)
           and "released, 25.56 with float |" in peak.get("results/models", "")
           and "released, 25.42 with float |" in peak.get("results/models-f24-g32", ""),
           "split: both phi3 rows say one arm per process and give the peak released and with float",
           " / ".join(r[-60:] for r in phi3))
    # f10
    f10 = tmp / "f10"
    copy("results/core-v2.1-regression/results.json", f10 / "smol135" / "results.json")
    st, out, err = run(TOOL, "results/models-f24-g32", "--moved", "--against", f10)
    r = [x for x in rows(out, "smol135") if f"| {f10} | " in x]
    expect(st == 0 and len(r) == 1 and " | 29,190 (- / -) | " in r[0], "f10: the row reads 29,190 (- / -)",
           f"exit {st} {err.strip()[-200:]}")
    src = TOOL.read_text()
    if src.count(FIX_NEW) == 1:
        mut = tmp / "mut" / "tools" / "summarize_models.py"
        mut.parent.mkdir(parents=True)
        mut.write_text(src.replace(FIX_NEW, FIX_OLD))
        copy("intft/flags.py", tmp / "mut" / "intft" / "flags.py")
        st, out, err = run(mut, "results/models-f24-g32", "--moved", "--against", f10)
        expect(st != 0 and "TypeError" in err, "f10: the expression before the fix stops with TypeError there",
               f"exit {st}")
    else:
        bad("f10: the guarded expression is in the tool once", FIX_NEW)
    # errors
    e = tmp / "errors"
    copy("results/models-f24-g32/phi3-fp/results.json", e / "onlyfp" / "phi3-fp" / "results.json")
    for case, change in (("noint", lambda r: r["runs"][0].update(arms={})),
                         ("interror", lambda r: r["runs"][0].update(arms={}, error="RuntimeError: out of memory"))):
        rec = json.loads((REPO / "results/models-f24-g32/phi3-int/results.json").read_text())
        change(rec)
        (e / case / "phi3-int").mkdir(parents=True)
        (e / case / "phi3-int" / "results.json").write_text(json.dumps(rec))
        copy("results/models-f24-g32/phi3-fp/results.json", e / case / "phi3-fp" / "results.json")
    for part in ("fp", "int"):
        copy(f"results/models-f24-g32/phi3-{part}/results.json", e / "nocodes" / f"phi3-{part}" / "results.json")
    want = {"onlyfp": "error: only the float process's record (phi3-fp): the integer process wrote no results.json",
            "noint": "error: the integer process recorded no integer arm (phi3-int/results.json)",
            "interror": "error: RuntimeError: out of memory",
            "nocodes": " | not compared | "}
    for case, text in want.items():
        st, out, err = run(TOOL, e / case, "--moved")
        r = rows(out, "phi3")
        expect(st == 0 and len(r) == 1 and text in r[0] and r[0].count("|") == 12,
               f"errors {case}: one phi3 row, 11 cells, saying {text.strip(' |')!r}",
               f"exit {st} {err.strip()[-200:]} {r}")
        st, out, err = run(old, e / case, "--moved")
        r = rows(out, "phi3")
        cells = r[0].split(" | ") if r else []
        print(f"REV: errors {case}: exit {st}; "
              + (f"settings {cells[2]!r}, differ {cells[4]!r}" if len(cells) > 4 else r[0] if r else "no phi3 row")
              + (f"; {err.strip().splitlines()[-1]}" if st and err.strip() else ""))
    arms(tmp)
    nofit(tmp)
    # exits
    f = "results/models"
    for args in ([], ["results/nosuch"], [f, "--bogus"], [f, "--against", "results/models-moved"],
                 [f, "--moved", "--against"], [f, "--moved", "--compact"], [f, "--moved", "--against", "results/x0"],
                 ["--moved", f]):
        st, out, err = run(TOOL, *args)
        expect(st == 2 and not out and "usage:" in err, f"exits: {' '.join(args) or '(no arguments)'}: 2, usage",
               f"exit {st}")
    badrec = tmp / "bad" / "smol135" / "results.json"
    badrec.parent.mkdir(parents=True)
    badrec.write_text("{not json\n")
    for mode in (["--moved"], ["--compact"], ["--combinations"]):
        st, out, err = run(TOOL, tmp / "bad", *mode)
        expect(st == 1 and str(badrec) in err and "Traceback" not in err,
               f"exits: a results.json that is not JSON, {mode[0]}: 1, the message names it", f"exit {st} {err}")


LEAN = ("float64x: float64 arithmetic throughout, the rotary tables computed exactly and the norms in float64; "
        "the frozen projection weights stored as float32 and converted to float64, exactly, where they are used")
FULL = ("float64x: float64 arithmetic throughout, the rotary tables computed exactly and the norms in float64; "
        "every weight stored as float64")
FP32 = "float32, the model as transformers runs it in float32"


def arms(tmp):
    """--arms: a phi3 folder with four processes (made from the committed records), then the committed one."""
    src = REPO / "results/models-f24-g32"
    a = tmp / "arms"
    fp = json.loads((src / "phi3-fp/results.json").read_text())
    it = json.loads((src / "phi3-int/results.json").read_text())
    stem = "mlp_25_s20_lr1_x0_dz4096"
    files = [f"{stem}.fp.master.safetensors", f"{stem}.int.master.safetensors",
             f"{stem}-fp64x-lean.fp.master.safetensors"]
    ckpt = dict(parameters=3821079552, files=2, file_bytes=7642191488, stored_bytes=7642159104,
                stored_bytes_by_dtype={"BF16": 7642159104}, loaded_bytes=7642159104, loaded_dtypes=["torch.bfloat16"])
    lean = json.loads(json.dumps(fp))
    lean.update(fp_dtype="float64x", reference=LEAN, float64x_lean=dict(kept=dict(modules=127)), checkpoint=ckpt)
    lean["runs"][0]["name"] += "-fp64x-lean"
    lean["runs"][0]["arms"]["fp"].update(seconds_per_step=4.5, peak_gpu_gib=27.25)
    lean["runs"][0]["arms"]["fp"]["history"][-1].update(edit_heldout=3, control_same=8)     # its own scores
    full = {k: v for k, v in fp.items() if k != "runs"}
    full.update(fp_dtype="float64x", reference=FULL, checkpoint=ckpt, runs=[], did_not_fit=dict(
        stage="float reference", message="CUDA out of memory. Tried to allocate 96.00 MiB", peak_gpu_gib=30.88,
        allocated_gib=30.71, reserved_gib=30.9, total_gib=31.36))
    for part, rec in (("phi3-fp", dict(fp, reference=FP32, checkpoint=ckpt)), ("phi3-int", dict(it, checkpoint=ckpt)),
                      ("phi3-fp64x-lean", lean), ("phi3-fp64x", full)):
        (a / part).mkdir(parents=True)
        (a / part / "results.json").write_text(json.dumps(rec))
    old = json.loads((src / "phi3-arms-codes.json").read_text())
    w = 75497472

    def pair(x, y, differ, either):
        return dict(a=x, b=y, weights=w, identical=w - differ, differ=differ, moved_either=either,
                    identical_of_moved=either - differ, identical_share_of_moved=(either - differ) / either)
    codes = dict(old, moved={files[0]: 71800, files[1]: 71801, files[2]: 71799}, moved_any=71805,
                 pairs=[pair(files[0], files[1], 47, 71802), pair(files[0], files[2], 9, 71801),
                        pair(files[1], files[2], 50, 71804)],
                 checked={f: dict(record=f"results/large-model/{p}/results.json", key=k) for f, p, k in
                          zip(files, ("phi3-fp", "phi3-int", "phi3-fp64x-lean"),
                              ("sha256_master", "sha256", "sha256_master"))})
    codes["files"][files[2]] = dict(weights=w, identical=w - 9, differ=9, moved=71799, moved_either=71801)
    (a / "phi3-arms-codes.json").write_text(json.dumps(codes))
    st, out, err = run(TOOL, a, "--arms")
    lines = out.splitlines()

    def row(process):
        return next((x for x in lines if x.startswith("| ") and f" | {process} | " in x), "")
    expect(st == 0, "arms: exit 0", f"exit {st} {err.strip()[-300:]}")
    expect("Checkpoint: phi3, 3,821,079,552 parameters; 7,642,159,104 bytes as stored (BF16 7,642,159,104)" in out,
           "arms: the checkpoint line gives the parameters and the bytes as stored")
    expect("Trained: mlp@25, 2 tensors, 75,497,472 weights (1.976% of the parameters)" in out,
           "arms: the trained tensors and weights, and their share of the parameters")
    expect(any(x.startswith("Recipe: 20 steps, lr_codes 1, extra_bits 0, deadzone_q8 4096") for x in lines),
           "arms: the recipe line")
    expect(f" | --frac 24 --res-frac 32 --grad-bits 32{BEFORE8} | 71,801 | " in row("phi3-int")
           and "16.55 released, 25.42 with float" in row("phi3-int"),
           "arms: the integer row gives its core options, codes moved and peaks", row("phi3-int"))
    expect(f" | {FP32} | 71,800 | " in row("phi3-fp") and f" | {LEAN} | 71,799 | 4.5 | 27.25 | " in
           row("phi3-fp64x-lean"), "arms: each float row names its reference, with codes moved, s/step and peak",
           row("phi3-fp64x-lean"))
    expect(f" | {FULL} | " in row("phi3-fp64x") and "did not fit (float reference: CUDA out of memory" in
           row("phi3-fp64x") and "30.88 of 31.36" in row("phi3-fp64x"),
           "arms: the full float64x row says it did not fit, with its stage and its peak", row("phi3-fp64x"))
    expect("Moved in any compared arm: 71,805 of 75,497,472 weights" in out, "arms: moved in any arm")
    ans = answer_rows(lines)
    expect(ans == {"phi3-int": ("integer", SCORES), "phi3-fp": ("float32", SCORES),
                   "phi3-fp64x-lean": ("float64x lean", SCORES.replace("4/5", "3/5").replace("ctl 9/10", "ctl 8/10"))},
           "arms: the answer table has a row for every finished process, the lean float64x one with its own scores, "
           "none for the one that did not fit", ans)
    expect("Not finished: phi3-fp64x (no answers: see its outcome above)." in lines,
           "arms: the process that did not finish is named under the answer table")
    prs = [x for x in lines if x.startswith("| ") and " vs " in x]
    expect(len(prs) == 3 and all(FP32 in x or LEAN in x for x in prs) and not any(FULL in x for x in prs),
           "arms: three pairs, every float side naming its reference, none with the process that did not fit",
           " / ".join(x[:120] for x in prs))
    expect(any(" | 50 | 75,497,472 | 71,804 | 99.9304% |" in x and "integer" in x and LEAN in x for x in prs),
           "arms: the integer and lean pair: differ, weights, moved in either, identical share of moved")
    # the committed folder: no pairs, no reference wording
    st, out, err = run(TOOL, src, "--arms")
    prs = [x for x in out.splitlines() if x.startswith("| ") and " vs " in x]
    expect(st == 0 and len(prs) == 1 and " | 47 | 75,497,472 | 71,802 | 99.9345% |" in prs[0]
           and "float32 (the record words no reference" in prs[0] and "Moved in any compared arm: 71,802 of" in out,
           "arms: the committed phi3 (two files, no pairs, no wording): one pair naming fp_dtype float32",
           f"exit {st} {err.strip()[-200:]} {prs}")
    ans = answer_rows(out.splitlines())
    expect(ans == {"phi3-int": ("integer", SCORES), "phi3-fp": ("float32", SCORES)} and "Not finished:" not in out,
           "arms: the committed phi3: an answer row for each of its two processes", ans)
    st, out, err = run(TOOL, a, "--moved")
    expect(st == 0 and [x.split(" | ")[0] for x in out.splitlines() if x.startswith("| phi3")] == ["| phi3"],
           "arms: --moved on the four processes: one phi3 row", f"exit {st} {err.strip()[-200:]}")
    st, out, err = run(TOOL, a, "--combinations")
    r = rows(out, "phi3")
    expect(st == 0 and len(r) == 3 and any("(phi3-fp64x-lean)" in x for x in r) and not rows(out, "phi3-fp64x"),
           "arms: --combinations: the lean process's row reads phi3, labelled by its process",
           f"exit {st} {err.strip()[-200:]} {[x[:80] for x in r]}")


def answer_rows(lines):
    """The rows of --arms's answer table: {process: (arm, answers)}; {} without the table."""
    head = next((i for i, x in enumerate(lines) if x.startswith(ANSWERS)), None)
    rows_ = {}
    for x in lines[head + 2:] if head is not None else []:
        if not x.startswith("| "):
            break
        cells = [c.strip() for c in x.strip("|").split(" | ")]
        rows_[cells[1]] = (cells[0], cells[2])
    return rows_


OOM = "CUDA out of memory. Tried to allocate 1.50 GiB. GPU 0 has a total capacity of 31.36 GiB"
CUBLAS = "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"


def nofit(tmp):
    """A process that did not fit (did_not_fit): the float32 one, the integer one, both, and the run of both arms."""
    src = REPO / "results/models-f24-g32"
    fp = json.loads((src / "phi3-fp/results.json").read_text())
    it = json.loads((src / "phi3-int/results.json").read_text())
    current = {k: fp["runs"][0][k] for k in ("name", "args", "tensors", "weights")}

    def dnf(rec, stage, message, error_type, matched, allocated):
        return dict({k: v for k, v in rec.items() if k != "runs"}, runs=[], did_not_fit=dict(
            stage=stage, message=message, error_type=error_type, matched=matched, peak_gpu_gib=30.9,
            allocated_gib=allocated, reserved_gib=31.0, total_gib=31.36, run=current))
    fp_no = dnf(fp, "float arm", OOM, "OutOfMemoryError", "torch.cuda.OutOfMemoryError", 30.1)
    it_no = dnf(it, "integer arm", CUBLAS, "RuntimeError", "CUBLAS_STATUS_ALLOC_FAILED", 29.7)
    cases = {"fp": {"phi3-fp": fp_no, "phi3-int": it}, "int": {"phi3-fp": fp, "phi3-int": it_no},
             "both": {"phi3-fp": fp_no, "phi3-int": it_no}, "one": {"phi3": fp_no}}
    want = {"fp": ["phi3-fp (float arm: CUDA out of memory"],
            "int": ["phi3-int (integer arm: CUDA error: CUBLAS_STATUS_ALLOC_FAILED"],
            "both": ["phi3-int (integer arm: ", "phi3-fp (float arm: "],
            "one": ["phi3 (float arm: CUDA out of memory"]}
    for case, parts in cases.items():
        d = tmp / "nofit" / case
        for part, rec in parts.items():
            (d / part).mkdir(parents=True)
            (d / part / "results.json").write_text(json.dumps(rec))
        if case == "one":   # the checks table reads <model>/results.json beside a <model>.check.json
            (d / "phi3.check.json").write_text(json.dumps({"format": "bf16"}))
        st, out, err = run(TOOL, d, "--moved")
        r = rows(out, "phi3")
        expect(st == 0 and len(r) == 1 and r[0].count("|") == 12 and "| mlp@25: did not fit: " in r[0]
               and all(w in r[0] for w in want[case]) and "allocated " in r[0] and "mlp@25: error:" not in r[0],
               f"nofit {case}: --moved: one phi3 row, 11 cells, saying which process did not fit, its stage and "
               "allocation", f"exit {st} {err.strip()[-300:]} {r}")
        for mode in (["--compact"], ["--combinations"], []):
            st, out, err = run(TOOL, d, *mode)
            expect(st == 0, f"nofit {case}: {mode[0] if mode else 'the checks table'}: exit 0",
                   f"exit {st} {err.strip()[-300:]}")
            r = rows(out, "phi3")
            if mode == ["--compact"]:   # trained models only: the integer process's row when it finished
                expect(len(r) == (1 if case == "fp" else 0) and all("the float process did not fit" in x for x in r),
                       f"nofit {case}: --compact: " + ("phi3's integer row says the float process did not fit"
                                                       if case == "fp" else "no phi3 row (nothing trained)"), r)
            elif not mode and case == "one":
                expect(len(r) == 1 and "| did not fit (float arm: CUDA out of memory" in r[0] and "allocated 30.1 GiB"
                       in r[0], "nofit one: the checks table's short-run cell says did not fit, stage and allocation",
                       r)
        if case == "one":
            continue
        st, out, err = run(TOOL, d, "--arms")
        lines = out.splitlines()
        procs = [p for p, rec in parts.items() if rec.get("did_not_fit")]
        got = {p: next((x for x in lines if x.startswith("| ") and f" | {p} | " in x), "") for p in procs}
        stage = {"phi3-fp": "float arm", "phi3-int": "integer arm"}
        src_proc = "phi3-int" if case == "fp" else "phi3-fp" if case == "int" else "phi3-int"
        expect(st == 0 and all(f"did not fit ({stage[p]}: " in x and "allocated " in x and "reserved 31.0 GiB" in x
                               and "30.9 of 31.36 at the stop" in x for p, x in got.items())
               and any(x.startswith("Recipe: 20 steps") and x.endswith(f"(the arguments {src_proc} recorded)")
                       for x in lines),
               f"nofit {case}: --arms: the process that did not fit says so with its stage, allocation and peak; "
               f"the recipe is {src_proc}'s", f"exit {st} {err.strip()[-300:]} {got}")
    st, out, err = run(TOOL, tmp / "nofit" / "int", "--arms")
    x = next((x for x in out.splitlines() if " | phi3-int | " in x), "")
    expect("(matched CUBLAS_STATUS_ALLOC_FAILED)" in x, "nofit int: --arms: the row names what finetune.py matched",
           x)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
