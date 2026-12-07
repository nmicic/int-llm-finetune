"""Checks tests/tools/flags/check_gpu_checks.py on small synthetic folders: a synthetic repository (the four committed
records the verifier compares with, intft/core.py with REVISION and two refusals, intft/floatref.py with FULL and
LEAN, the sweep file) and synthetic OUT folders of the five checks (a) to (e), each record holding only the fields
the verifier reads.

  python3 -B tests/tools/flags/test_check_gpu_checks.py [--verifier FILE]

--verifier FILE: the copy of check_gpu_checks.py to check (default the one next to this file), e.g. a changed copy,
to see which cases catch the change.

Cases:
  - the whole OUT holds: exit 0, five "ok" lines and "all 5 hold";
  - each expectation broken once, in a copy of that OUT: exit 1, and only that check's line is FAIL ((a) hash,
    a loss, a moved count, a step fewer, core revision, first_results_arithmetic, args legacy; (b) hash, loss,
    moved; (c) sha256_master, float64x; (d) a run left out, the runs' order, failed_runs, no error, an error the
    core does not raise, arms on the failed run, the line's arguments, the trained hash, an error on the trained
    run, the log's last line; (e) expect_master.equal, expect_master missing, its record, its hash, the arm's
    hash, reference, float64x, float64x_lean.kept, start_weights, a loss, a moved count, the peak not below
    (c)'s): 34 in all;
  - a committed record changed instead of OUT: the check that names it fails (the expected values are read, not
    typed in);
  - a check folder missing: "missing" and exit 1;
  - --older-sweep on a folder with the older second sweep line and no (e): exit 0, (e) reported absent; the same
    folder without --older-sweep: (d) fails and (e) is missing, exit 1;
  - refused (exit 2): no OUT, an OUT that is not a folder, a committed record missing from the repository.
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


def fp_record(name, digest, history, peak, reference=None, extra=None):
    rec = {"float64x": copy.deepcopy(FLOAT64X),
           "runs": [{"name": name, "arms": {"fp": {"sha256_master": digest, "history": copy.deepcopy(history),
                                                   "peak_gpu_gib": peak}}}]}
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
        "c-fp64x": fp_record("fp64x", sha("3"), F64, 11.59, FULL, start),
        "d-sweep": {"failed_runs": ["state-refused"], "runs": [
            int_run("rev8-default", sha("2"), DEF, {"name": "rev8-default", "state": ""}, DESCRIBE),
            {"name": "state-refused", "args": {"name": "state-refused", "state": "mom=16"}, "arms": {},
             "error": REFUSED_MOM}]},
        "d-sweep.log": "=== summary\n{\"run\": \"rev8-default\"}\nfailed settings (1 of 2): state-refused\n",
        "e-fp64x-lean": fp_record("fp64x-lean", sha("3"), F64, 9.67, LEAN, dict(start, float64x_lean={
            "kept": {"modules": 152, "weights": 999817216, "dtypes": ["torch.float32"]}})),
    }
    out["e-fp64x-lean"]["runs"][0]["expect_master"] = {"record": f"{LADDER}/first/fp64x/results.json",
                                                      "sha256_master": sha("3"), "equal": True}
    return out


def older_out():
    """A run of rev8-smoke's kind: the older second sweep line, and no (e)."""
    out = good_out()
    del out["e-fp64x-lean"]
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


def write_out(folder, out):
    folder.mkdir(parents=True)
    for name, rec in out.items():
        if name.endswith(".log"):
            (folder / name).write_text(rec)
        else:
            (folder / name).mkdir()
            (folder / name / "results.json").write_text(json.dumps(rec))


def arm(out, name, a="int", run=0):
    return out[name]["runs"][run]["arms"][a]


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
    ("c", "sha256_master", lambda o: arm(o, "c-fp64x", "fp").update(sha256_master=sha("7"))),
    ("c", "the float64x record (also in (e), which holds (c)'s)", lambda o: [
        o[n]["float64x"]["norms"].update(modules=44) for n in ("c-fp64x", "e-fp64x-lean")]),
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

        def only_fail(code, text, letter):
            fails = [x for x in text.splitlines() if x.startswith("FAIL (")]
            if code != 1:
                return f"exit status {code}, expected 1:\n{text}"
            if len(fails) != 1 or not fails[0].startswith(f"FAIL ({letter})"):
                return f"FAIL lines {fails}, expected one for ({letter})"
            if sum(x.startswith("ok (") for x in text.splitlines()) != 4:
                return f"not four ok lines:\n{text}"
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
        case("intft/core.py's REVISION 9 fails (a)", only_fail(code, text, "a"))
        other = tmp / "repo-lean"
        shutil.copytree(repo, other)
        (other / "intft" / "floatref.py").write_text(FLOATREF.replace("float32", "float16"))
        code, text = run(good_out(), repo_dir=other)
        case("intft/floatref.py's LEAN changed fails (e)", only_fail(code, text, "e"))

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
        case("--older-sweep: the older second line holds, (e) absent", why)

        code, text = run(older_out())
        lines = text.splitlines()
        why = None
        if code != 1:
            why = f"exit status {code}, expected 1:\n{text}"
        elif not any(x.startswith("FAIL (d)") for x in lines) or not any(x.startswith("missing (e)") for x in lines):
            why = f"(d) does not fail or (e) is not missing:\n{text}"
        case("without --older-sweep the older folder fails (d) and misses (e)", why)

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

    nfail = sum(1 for _, why in results if why)
    if nfail:
        print(f"test_check_gpu_checks: {nfail} of {len(results)} failed")
        return 1
    print(f"test_check_gpu_checks: all {len(results)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
