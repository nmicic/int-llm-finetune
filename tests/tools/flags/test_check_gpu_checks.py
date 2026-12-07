"""Checks tests/tools/flags/check_gpu_checks.py on small synthetic folders: a synthetic repository (the four committed
records the verifier compares with, intft/core.py with REVISION and two refusals, intft/floatref.py with FULL and
LEAN, the sweep file, tests/tools/flags/gpu_checks.sh with its five check lines and their documented statuses) and
synthetic OUT folders of the five checks (a) to (e) with exit_codes.txt, each record holding only the fields the
verifier reads.

  python3 -B tests/tools/flags/test_check_gpu_checks.py [--verifier FILE]

--verifier FILE: the copy of check_gpu_checks.py to check (default the one next to this file), e.g. a changed copy,
to see which cases catch the change.

Cases (70):
  - the whole OUT holds: exit 0, five "ok" lines and "all 5 hold";
  - each expectation broken once, in a copy of that OUT: exit 1, and only that check's line is FAIL ((a) hash,
    a loss, a moved count, a step fewer, core revision, first_results_arithmetic, args legacy, its exit status
    recorded twice; (b) hash, loss, moved, core revision 7, core revision missing, exit status 1 recorded; (c)
    sha256_master, float64x, and in (c) and (e) alike (so that (e) still equals (c)) a step fewer, no steps, a
    loss, a moved count, then reference LEAN, reference missing, args fp_lean "True"; (d) a run left out, the
    runs' order, failed_runs, no error, an error the core does not raise, arms on the failed run, the line's
    arguments, the trained hash, an error on the trained run, the log's last line, the trained run's core
    revision 7 or missing, exit status 0 recorded, no exit status recorded; (e) expect_master.equal,
    expect_master missing, its record, its hash, the arm's hash, reference, float64x, float64x_lean.kept,
    start_weights, a loss, a moved count, the peak not below (c)'s, start_weights missing in (c) and (e)): 50;
  - a file of the repository changed instead of OUT, OUT kept: the check that reads it fails, so its values are
    read, not typed in: each of the four committed records; intft/core.py's REVISION ((a), (b) and (d)) and a
    refusal message ((d)); intft/floatref.py's FULL ((c)) and LEAN ((e)); the sweep file's second line ((d));
    (d)'s documented status in gpu_checks.sh ((d));
  - an OUT without exit_codes.txt: exit 0, one line says that OUT records no exit statuses;
  - a check folder missing: "missing" and exit 1;
  - --older-sweep on a folder with the older second sweep line, no (e), no exit_codes.txt and a (c) without
    reference and args fp_lean: exit 0, (e) reported absent; the same with (c) recording the LEAN reference: only
    (c) fails; the folder without --older-sweep: (c) and (d) fail and (e) is missing, exit 1;
  - refused (exit 2): no OUT, an OUT that is not a folder, a committed record missing from the repository,
    gpu_checks.sh without the check line of (e).
Writes only into a new folder of TMPDIR, removed at the end.
Output: "ok CASE" or "FAIL CASE: why" per case; the last line "test_check_gpu_checks: all N passed" or
"test_check_gpu_checks: F of N failed". Exit status: 0 all passed; 1 a case failed; 2 no verifier at FILE.
"""
import argparse
import copy
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
LADDER = "results/precision-ladder"
CORE = '''"""A synthetic intft/core.py: its REVISION and the ValueErrors it raises are what the verifier reads."""
REVISION = 8


def refuse(self, f, mom):
    if mom < 24:
        raise ValueError("momentum narrower than 24 bits cannot hold the average (results/state-ladder)")
    raise ValueError(f"res_frac must be between {max(self.A, f)} (frac and the embedding's bits) and 32")
'''
FULL = "synthetic float64x: every weight stored as float64"
LEAN = "synthetic float64x: the frozen weights stored as float32"
FLOATREF = f'"""A synthetic intft/floatref.py."""\nFULL = ("{FULL[:20]}"\n        "{FULL[20:]}")\nLEAN = "{LEAN}"\n'
SWEEP = "# a synthetic sweep file\n--name rev8-default\n\n--name state-refused --state mom=16\n"
GPU_CHECKS = """# a synthetic gpu_checks.sh: the verifier reads the documented statuses of its check lines
check a a-legacy 0 --name legacy --arm int --legacy
check b b-default 0 --name default --arm int
check c c-fp64x 0 --name fp64x --arm fp --fp-dtype float64x
check d d-sweep 3 --sweep tests/tools/flags/rev8_smoke_sweep.txt --arm int
check e e-fp64x-lean 0 --name fp64x-lean --arm fp --fp-dtype float64x --fp-lean --expect-master "$RECORD"
"""
EXIT_CODES = "push-results 0\na-legacy 0\nb-default 0\nc-fp64x 0\nd-sweep 3\ne-fp64x-lean 0\n"
REFUSED_MOM = "ValueError: momentum narrower than 24 bits cannot hold the average (results/state-ladder)"
REFUSED_RES = "ValueError: res_frac must be between 24 (frac and the embedding's bits) and 32"


def sha(c):
    return c * 64


def hist(losses, moved):
    return [{"step": i + 1, "loss": x, "full_loss": x, "moved": m} for i, (x, m) in enumerate(zip(losses, moved))]


LEG, DEF, F64 = (hist([3.5, 3.25, 3.0], [10, 9, 8]), hist([3.4, 3.2, 3.1], [11, 10, 9]),
                 hist([3.45, 3.3, 3.05], [12, 11, 7]))
FLOAT64X = {"rotary": {"covered": True}, "norms": {"classes": ["LlamaRMSNorm"], "modules": 45, "not_patched": []},
            "attention": "sdpa"}
DESCRIBE = {"core_revision": 8, "first_results_arithmetic": True}


def int_run(name, digest, history, args=None, describe=None):
    arm = {"sha256": digest, "history": copy.deepcopy(history)}
    if describe is not None:
        arm["describe"] = dict(describe)
    return {"name": name, "args": dict(args or {}), "arms": {"int": arm}}


def fp_record(name, digest, history, peak, reference=None, extra=None, args=None):
    rec = {"float64x": copy.deepcopy(FLOAT64X),
           "runs": [{"name": name, "arms": {"fp": {"sha256_master": digest, "history": copy.deepcopy(history),
                                                   "peak_gpu_gib": peak}}}]}
    if args is not None:
        rec["runs"][0]["args"] = dict(args)
    if reference:
        rec["reference"] = reference
    rec.update(copy.deepcopy(extra or {}))
    return rec


COMMITTED = {
    f"{LADDER}/first/sweep/results.json": {"runs": [int_run("fp32", sha("0"), LEG), int_run("legacy", sha("1"), LEG)]},
    f"{LADDER}/first-check/sweep/results.json": {"runs": [int_run("fp32", sha("0"), DEF),
                                                          int_run("f24-g32", sha("2"), DEF)]},
    f"{LADDER}/first-check/fp64x/results.json": fp_record("fp64x", sha("3"), F64, 11.59),
    f"{LADDER}/first/fp64x/results.json": fp_record("fp64x", sha("3"), F64, 11.6),
}


def good_out():
    """The records of a whole run of the five checks that hold, as {NAME: record, "d-sweep.log": text}."""
    start = {"start_weights": {"sha256": sha("4"), "tensors": 201}}
    out = {
        "a-legacy": {"runs": [int_run("legacy", sha("1"), LEG, {"legacy": "True"}, DESCRIBE)]},
        "b-default": {"runs": [int_run("default", sha("2"), DEF, {"legacy": "False"}, DESCRIBE)]},
        "c-fp64x": fp_record("fp64x", sha("3"), F64, 11.59, FULL, start, {"name": "fp64x", "fp_lean": "False"}),
        "d-sweep": {"failed_runs": ["state-refused"], "runs": [
            int_run("rev8-default", sha("2"), DEF, {"name": "rev8-default", "state": ""}, DESCRIBE),
            {"name": "state-refused", "args": {"name": "state-refused", "state": "mom=16"}, "arms": {},
             "error": REFUSED_MOM}]},
        "d-sweep.log": "=== summary\n{\"run\": \"rev8-default\"}\nfailed settings (1 of 2): state-refused\n",
        "e-fp64x-lean": fp_record("fp64x-lean", sha("3"), F64, 9.67, LEAN, dict(start, float64x_lean={
            "kept": {"modules": 152, "weights": 999817216, "dtypes": ["torch.float32"]}})),
        "exit_codes.txt": EXIT_CODES,
    }
    out["e-fp64x-lean"]["runs"][0]["expect_master"] = {"record": f"{LADDER}/first/fp64x/results.json",
                                                      "sha256_master": sha("3"), "equal": True}
    return out


def older_out():
    """A run of rev8-smoke's kind: the older second sweep line, no (e), no exit_codes.txt, and a (c) without the
    reference and fp_lean of today's records."""
    out = good_out()
    del out["e-fp64x-lean"], out["exit_codes.txt"]
    out["c-fp64x"].pop("reference")
    out["c-fp64x"]["runs"][0]["args"].pop("fp_lean")
    d = out["d-sweep"]
    d["failed_runs"] = ["res-below-frac"]
    d["runs"][1] = {"name": "res-below-frac", "args": {"name": "res-below-frac", "res_frac": "20"}, "arms": {},
                    "error": REFUSED_RES}
    out["d-sweep.log"] = "failed settings (1 of 2): res-below-frac\n"
    return out


def write_repo(root):
    for rel, rec in COMMITTED.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(json.dumps(rec))
    (root / "intft").mkdir()
    (root / "intft" / "core.py").write_text(CORE)
    (root / "intft" / "floatref.py").write_text(FLOATREF)
    (root / "tests" / "tools" / "flags").mkdir(parents=True)
    (root / "tests" / "tools" / "flags" / "rev8_smoke_sweep.txt").write_text(SWEEP)
    (root / "tests" / "tools" / "flags" / "gpu_checks.sh").write_text(GPU_CHECKS)


def write_out(folder, out):
    folder.mkdir(parents=True)
    for name, rec in out.items():
        if name.endswith((".log", ".txt")):
            (folder / name).write_text(rec)
        else:
            (folder / name).mkdir()
            (folder / name / "results.json").write_text(json.dumps(rec))


def arm(out, name, a="int", run=0):
    return out[name]["runs"][run]["arms"][a]


def both(o, fn):
    """fn applied to the float arm's history of (c) and of (e): (e) then still equals (c)."""
    for n in ("c-fp64x", "e-fp64x-lean"):
        fn(arm(o, n, "fp")["history"])


def status(o, name, st):
    """exit_codes.txt with NAME's line set to "NAME ST", or left out when ST is None."""
    lines = [x for x in o["exit_codes.txt"].splitlines() if x.split()[0] != name]
    o["exit_codes.txt"] = "\n".join(lines + ([f"{name} {st}"] if st is not None else [])) + "\n"


# Each expectation broken once: (check letter, what, a function that changes a good_out() in place)
BREAKS = [
    ("a", "the legacy hash", lambda o: arm(o, "a-legacy").update(sha256=sha("9"))),
    ("a", "a loss", lambda o: arm(o, "a-legacy")["history"][1].update(loss=3.26)),
    ("a", "a moved count", lambda o: arm(o, "a-legacy")["history"][2].update(moved=7)),
    ("a", "a step fewer", lambda o: arm(o, "a-legacy")["history"].pop()),
    ("a", "core revision 7", lambda o: arm(o, "a-legacy")["describe"].update(core_revision=7)),
    ("a", "first_results_arithmetic false", lambda o: arm(o, "a-legacy")["describe"].update(
        first_results_arithmetic=False)),
    ("a", "args legacy False", lambda o: o["a-legacy"]["runs"][0]["args"].update(legacy="False")),
    ("b", "the default hash", lambda o: arm(o, "b-default").update(sha256=sha("8"))),
    ("b", "a loss", lambda o: arm(o, "b-default")["history"][0].update(loss=3.41)),
    ("b", "a moved count", lambda o: arm(o, "b-default")["history"][1].update(moved=11)),
    ("b", "core revision 7", lambda o: arm(o, "b-default")["describe"].update(core_revision=7)),
    ("b", "core revision missing", lambda o: arm(o, "b-default")["describe"].pop("core_revision")),
    ("b", "exit status 1 recorded", lambda o: status(o, "b-default", 1)),
    ("c", "sha256_master", lambda o: arm(o, "c-fp64x", "fp").update(sha256_master=sha("7"))),
    ("c", "the float64x record (also in (e), which holds (c)'s)", lambda o: [
        o[n]["float64x"]["norms"].update(modules=44) for n in ("c-fp64x", "e-fp64x-lean")]),
    ("c", "a step fewer in (c) and (e)", lambda o: both(o, lambda h: h.pop())),
    ("c", "no steps in (c) and (e)", lambda o: both(o, lambda h: h.clear())),
    ("c", "a loss in (c) and (e)", lambda o: both(o, lambda h: h[1].update(loss=3.31))),
    ("c", "a moved count in (c) and (e)", lambda o: both(o, lambda h: h[2].update(moved=8))),
    ("c", "reference LEAN", lambda o: o["c-fp64x"].update(reference=LEAN)),
    ("c", "reference missing", lambda o: o["c-fp64x"].pop("reference")),
    ("c", "args fp_lean True", lambda o: o["c-fp64x"]["runs"][0]["args"].update(fp_lean="True")),
    ("d", "a run left out", lambda o: o["d-sweep"]["runs"].pop()),
    ("d", "the runs' order", lambda o: o["d-sweep"]["runs"].reverse()),
    ("d", "failed_runs empty", lambda o: o["d-sweep"].update(failed_runs=[])),
    ("d", "no error on the failed run", lambda o: o["d-sweep"]["runs"][1].pop("error")),
    ("d", "an error the core does not raise", lambda o: o["d-sweep"]["runs"][1].update(
        error="ValueError: momentum too narrow")),
    ("d", "arms on the failed run", lambda o: o["d-sweep"]["runs"][1].update(arms={"int": {"sha256": sha("2")}})),
    ("d", "the second line's --state", lambda o: o["d-sweep"]["runs"][1]["args"].update(state="mom=32")),
    ("d", "the trained hash", lambda o: arm(o, "d-sweep").update(sha256=sha("6"))),
    ("d", "an error on the trained run", lambda o: o["d-sweep"]["runs"][0].update(error=REFUSED_MOM)),
    ("d", "the log's last line", lambda o: o.update({"d-sweep.log": "failed settings (1 of 2): rev8-default\n"})),
    ("d", "the trained run's core revision 7", lambda o: arm(o, "d-sweep")["describe"].update(core_revision=7)),
    ("d", "the trained run's core revision missing", lambda o: arm(o, "d-sweep")["describe"].pop("core_revision")),
    ("d", "exit status 0 recorded (documented 3)", lambda o: status(o, "d-sweep", 0)),
    ("d", "no exit status recorded", lambda o: status(o, "d-sweep", None)),
    ("e", "expect_master.equal false", lambda o: o["e-fp64x-lean"]["runs"][0].update(
        expect_master={"record": f"{LADDER}/first/fp64x/results.json", "sha256_master": sha("3"), "equal": False})),
    ("e", "expect_master missing", lambda o: o["e-fp64x-lean"]["runs"][0].pop("expect_master", None)),
    ("e", "expect_master's record", lambda o: o["e-fp64x-lean"]["runs"][0].update(
        expect_master={"record": f"{LADDER}/first-check/fp64x/results.json", "sha256_master": sha("3"),
                       "equal": True})),
    ("e", "expect_master's hash", lambda o: o["e-fp64x-lean"]["runs"][0].update(
        expect_master={"record": f"{LADDER}/first/fp64x/results.json", "sha256_master": sha("5"), "equal": True})),
    ("e", "the arm's sha256_master", lambda o: arm(o, "e-fp64x-lean", "fp").update(sha256_master=sha("5"))),
    ("e", "reference FULL", lambda o: o["e-fp64x-lean"].update(reference=FULL)),
    ("e", "the float64x record", lambda o: o["e-fp64x-lean"]["float64x"].update(attention="eager")),
    ("e", "float64x_lean.kept missing", lambda o: o["e-fp64x-lean"]["float64x_lean"].pop("kept")),
    ("e", "start_weights", lambda o: o["e-fp64x-lean"]["start_weights"].update(sha256=sha("5"))),
    ("e", "a loss", lambda o: arm(o, "e-fp64x-lean", "fp")["history"][2].update(loss=3.06)),
    ("e", "a moved count", lambda o: arm(o, "e-fp64x-lean", "fp")["history"][0].update(moved=13)),
    ("e", "the peak not below (c)'s", lambda o: arm(o, "e-fp64x-lean", "fp").update(peak_gpu_gib=11.59)),
    ("e", "start_weights missing in (c) and (e)", lambda o: [o[n].pop("start_weights")
                                                             for n in ("c-fp64x", "e-fp64x-lean")]),
    ("a", "its exit status recorded twice", lambda o: o.update(
        {"exit_codes.txt": o["exit_codes.txt"] + "a-legacy 0\n"})),
]

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--verifier", type=Path, default=HERE / "check_gpu_checks.py")
    a = p.parse_args()
    if not a.verifier.is_file():
        print(f"test_check_gpu_checks: no verifier {a.verifier}", file=sys.stderr)
        return 2
    results = []

    def case(name, why):
        results.append((name, why))
        print(f"ok {name}" if not why else f"FAIL {name}: {why}")

    with tempfile.TemporaryDirectory(prefix="gpu_verifier.") as tmp:
        tmp = Path(tmp)
        repo = tmp / "repo"
        write_repo(repo)
        n = [0]

        def run(out, *flags, repo_dir=repo):
            folder = None
            if out is not None:
                n[0] += 1
                folder = tmp / f"out{n[0]}"
                write_out(folder, out)
            cmd = [sys.executable, "-B", str(a.verifier), "--repo", str(repo_dir), *flags]
            if folder is not None:
                cmd.append(str(folder))
            p = subprocess.run(cmd, capture_output=True, text=True)
            return p.returncode, p.stdout + p.stderr

        def only_fail(code, text, letters):
            """Exit 1, a FAIL line for each of LETTERS (in order) and none other, and an ok line for the rest."""
            fails = [x[:8] for x in text.splitlines() if x.startswith("FAIL (")]
            if code != 1:
                return f"exit status {code}, expected 1:\n{text}"
            if fails != [f"FAIL ({x})" for x in letters]:
                return f"FAIL lines {fails}, expected one for each of {', '.join(letters)}:\n{text}"
            if sum(x.startswith("ok (") for x in text.splitlines()) != 5 - len(letters):
                return f"not {5 - len(letters)} ok lines:\n{text}"
            return None

        code, text = run(good_out())
        lines = text.splitlines()
        why = None
        if code != 0:
            why = f"exit status {code}, expected 0:\n{text}"
        elif [x[:6] for x in lines if x.startswith("ok (")] != ["ok (a)", "ok (b)", "ok (c)", "ok (d)", "ok (e)"]:
            why = f"not one ok line per check, in order:\n{text}"
        elif not lines or lines[-1] != "check_gpu_checks: all 5 hold":
            why = f"last line {lines[-1:]}"
        case("the whole synthetic OUT holds", why)

        for letter, what, brk in BREAKS:
            out = good_out()
            brk(out)
            code, text = run(out)
            case(f"({letter}) broken: {what}", only_fail(code, text, letter))

        # the expected values come from the committed records: change one and keep OUT
        for rel, letter, change in (
                (f"{LADDER}/first/sweep/results.json", "a", lambda r: r["runs"][1]["arms"]["int"].update(
                    sha256=sha("9"))),
                (f"{LADDER}/first-check/sweep/results.json", "b", lambda r: r["runs"][1]["arms"]["int"]["history"][2]
                 .update(moved=8)),
                (f"{LADDER}/first-check/fp64x/results.json", "c", lambda r: r["float64x"].update(attention="eager")),
                (f"{LADDER}/first/fp64x/results.json", "e", lambda r: r["runs"][0]["arms"]["fp"].update(
                    sha256_master=sha("9")))):
            other = tmp / f"repo-{letter}"
            shutil.copytree(repo, other)
            rec = copy.deepcopy(COMMITTED[rel])
            change(rec)
            (other / rel).write_text(json.dumps(rec))
            code, text = run(good_out(), repo_dir=other)
            case(f"a changed committed record ({rel}) fails ({letter})", only_fail(code, text, letter))
        other = tmp / "repo-core"
        shutil.copytree(repo, other)
        (other / "intft" / "core.py").write_text(CORE.replace("REVISION = 8", "REVISION = 9"))
        code, text = run(good_out(), repo_dir=other)
        case("intft/core.py's REVISION 9 fails (a), (b) and (d)", only_fail(code, text, "abd"))
        other = tmp / "repo-lean"
        shutil.copytree(repo, other)
        (other / "intft" / "floatref.py").write_text(FLOATREF.replace("float32", "float16"))
        code, text = run(good_out(), repo_dir=other)
        case("intft/floatref.py's LEAN changed fails (e)", only_fail(code, text, "e"))
        # each of these files is read, not typed into the verifier: change it in the repository, keep OUT
        for what, rel, old, new, letter in (
                ("intft/floatref.py's FULL", "intft/floatref.py", "every weight", "each weight", "c"),
                ("the sweep file's second line", "tests/tools/flags/rev8_smoke_sweep.txt", "mom=16", "mom=8", "d"),
                ("intft/core.py's refusal message", "intft/core.py", "cannot hold the average", "is refused", "d"),
                ("(d)'s documented status in gpu_checks.sh", "tests/tools/flags/gpu_checks.sh", "d-sweep 3",
                 "d-sweep 1", "d")):
            other = tmp / f"repo-{rel.replace('/', '-')}"
            shutil.copytree(repo, other)
            text = (other / rel).read_text()
            if text.count(old) != 1:
                case(f"{what} changed fails ({letter})", f"{old!r} is not once in the synthetic {rel}")
                continue
            (other / rel).write_text(text.replace(old, new))
            code, text = run(good_out(), repo_dir=other)
            case(f"{what} changed fails ({letter})", only_fail(code, text, letter))

        out = good_out()
        del out["exit_codes.txt"]
        code, text = run(out)
        lines = text.splitlines()
        notes = [x for x in lines if "records no exit statuses" in x]
        why = None
        if code != 0:
            why = f"exit status {code}, expected 0:\n{text}"
        elif len(notes) != 1:
            why = f"not one line saying that OUT records no exit statuses:\n{text}"
        elif lines[-1:] != ["check_gpu_checks: all 5 hold"]:
            why = f"last line {lines[-1:]}"
        case("an OUT without exit_codes.txt: one line says so, all 5 hold", why)

        out = good_out()
        del out["b-default"]
        code, text = run(out)
        why = None
        if code != 1:
            why = f"exit status {code}, expected 1:\n{text}"
        elif not any(x.startswith("missing (b) b-default") for x in text.splitlines()):
            why = f"no 'missing (b) b-default' line:\n{text}"
        case("a missing check folder is reported missing, exit 1", why)

        code, text = run(older_out(), "--older-sweep")
        lines = text.splitlines()
        why = None
        if code != 0:
            why = f"exit status {code}, expected 0:\n{text}"
        elif not any(x.startswith("absent (e) e-fp64x-lean") for x in lines):
            why = f"(e) not reported absent:\n{text}"
        elif sum(x.startswith("ok (") for x in lines) != 4:
            why = f"not four ok lines:\n{text}"
        elif lines[-1] != "check_gpu_checks: all 4 hold; (e) absent (--older-sweep)":
            why = f"last line {lines[-1:]}"
        elif sum("records no exit statuses" in x for x in lines) != 1:
            why = f"not one line saying that OUT records no exit statuses:\n{text}"
        case("--older-sweep: the older second line holds, (c) without reference, (e) absent", why)

        out = older_out()
        out["c-fp64x"]["reference"] = LEAN
        code, text = run(out, "--older-sweep")
        case("--older-sweep: a (c) that records the LEAN reference fails (c)",
             None if code == 1 and [x[:8] for x in text.splitlines() if x.startswith("FAIL (")] == ["FAIL (c)"]
             else f"exit status {code}, expected 1 with (c) the only FAIL:\n{text}")

        code, text = run(older_out())
        lines = text.splitlines()
        why = None
        if code != 1:
            why = f"exit status {code}, expected 1:\n{text}"
        elif ([x[:8] for x in lines if x.startswith("FAIL (")] != ["FAIL (c)", "FAIL (d)"]
              or not any(x.startswith("missing (e)") for x in lines)):
            why = f"(c) and (d) do not fail, or (e) is not missing:\n{text}"
        case("without --older-sweep the older folder fails (c) (no reference) and (d), and misses (e)", why)

        code, text = run(None)
        case("refused: no OUT", None if code == 2 else f"exit status {code}, expected 2:\n{text}")
        (tmp / "afile").write_text("x")
        p_ = subprocess.run([sys.executable, "-B", str(a.verifier), "--repo", str(repo), str(tmp / "afile")],
                            capture_output=True, text=True)
        case("refused: an OUT that is not a folder", None if p_.returncode == 2 else
             f"exit status {p_.returncode}, expected 2:\n{p_.stdout}{p_.stderr}")
        other = tmp / "repo-missing"
        shutil.copytree(repo, other)
        (other / LADDER / "first-check" / "fp64x" / "results.json").unlink()
        code, text = run(good_out(), repo_dir=other)
        case("refused: a committed record missing", None if code == 2 else f"exit status {code}, expected 2:\n{text}")
        other = tmp / "repo-no-checks"
        shutil.copytree(repo, other)
        (other / "tests" / "tools" / "flags" / "gpu_checks.sh").write_text(GPU_CHECKS.replace("check e ", "# e "))
        code, text = run(good_out(), repo_dir=other)
        case("refused: gpu_checks.sh without the check line of (e)",
             None if code == 2 else f"exit status {code}, expected 2:\n{text}")

    nfail = sum(1 for _, why in results if why)
    if nfail:
        print(f"test_check_gpu_checks: {nfail} of {len(results)} failed")
        return 1
    print(f"test_check_gpu_checks: all {len(results)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
