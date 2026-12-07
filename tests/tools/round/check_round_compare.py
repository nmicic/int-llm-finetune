#!/usr/bin/env python3
"""Check tools/round_compare.py on a synthetic repo: a manifest of three pieces, their recorded folders and, per
case, a round folder that repeats them with one thing changed. Each case runs the tool and checks its JSON (and a
few lines of its report); then each mutant changes one line of a copy of the tool and expects the case named with
it to fail, so the cases are shown to catch what they claim to. Standard library only; it reads the repo and
writes only a temporary folder (TMPDIR, removed afterwards).

  python3 -B tests/tools/round/check_round_compare.py

Output: "ok CASE" or "FAIL CASE: why" per case, "ok mutant NAME: caught by CASE" or "FAIL mutant NAME: ..." per
mutant; the last line is "check_round_compare: all N passed (C cases, M mutants caught)" or
"check_round_compare: F of N failed".
Exit status: 0 every case passed and every mutant was caught; 1 a case failed or a mutant was not caught;
2 a mutant's text is not found exactly once in tools/round_compare.py (the mutant list must follow the tool).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TOOL = ROOT / "tools" / "round_compare.py"
HELPERS = ("readme_tables.py", "summarize_models.py")


def h(n):
    """A SHA-256-like hex digest, distinct per n."""
    return f"{n:02x}" * 32


MANIFEST = """# synthetic round
[a]
recorded: results/rec-a
run: true

[b]
recorded: results/rec-b
run: true

[c]
recorded: results/group/rec-c
run: true
"""
MANIFEST_AC = MANIFEST.replace("[b]\nrecorded: results/rec-b\nrun: true\n\n", "")

RECORDS = {
    "a": ("results/rec-a", {
        "results.json": {
            "model": "m", "seconds": 12.5, "device": "cpu",
            "runs": [
                {"name": "r1", "args": {"out": "results/rec-a", "profile": False, "frac": 24},
                 "arms": {"fp": {"sha256_master": h(1), "seconds_per_step": 0.5, "peak_gpu_gib": 1.25,
                                 "history": [{"step": 1, "loss": 2.5}]},
                          "int": {"sha256": h(2), "sha256_master": h(3), "sha_at": {"2": h(2)},
                                  "history": [{"step": 1, "loss": 2.5, "moved": 0},
                                              {"step": 2, "loss": 2.25, "moved": 17}]}}},
                {"name": "r2", "args": {"out": "results/rec-a", "profile": "False", "frac": 16}, "arms": {},
                 "error": "ValueError: momentum too narrow (results/rec-a/r2)"},
                {"name": "r3", "args": {"out": "results/rec-a", "profile": "False", "frac": 20},
                 "arms": {"int": {"sha256": h(4)}}},
            ]},
        "sub/check.json": {"core_sha256": h(5), "loss": 0.123456789012, "counts": [1, 2, 3], "label": "x",
                           "flag": True},
    }),
    "b": ("results/rec-b", {
        "summary.json": {"sha256": h(6), "values": [1.5, 2.5], "n": 4, "tokens_per_second": 900.0},
    }),
    "c": ("results/group/rec-c", {
        "det.json": {"runs": [{"device": "cpu", "sha256": h(7), "seconds": [0.1, 0.2]}], "threads": 8,
                     "profiles": {"x": {"step": 0.27}}},
    }),
}
DIFFERENCE_COUNTS = ("arms_different", "arms_without_hash", "arms_one_side", "refusals_different",
                     "identity_different", "integers_different", "floats_different", "other_different",
                     "lists_other_length")


class Sandbox:
    """A synthetic repo (tools/ with the tool and its helpers, the manifest, the recorded folders) and one case
    folder per round."""

    def __init__(self, base, tool_text):
        self.base = Path(base)
        self.repo = self.base / "repo"
        tools = self.repo / "tools"
        (tools / "rounds").mkdir(parents=True)
        (tools / "round_compare.py").write_text(tool_text, encoding="utf-8")
        for name in HELPERS:
            shutil.copyfile(ROOT / "tools" / name, tools / name)
        (tools / "rounds" / "precision.txt").write_text(MANIFEST, encoding="utf-8")
        for recorded, files in RECORDS.values():
            for rel, obj in files.items():
                write(self.repo / recorded / rel, json.dumps(obj, indent=1))
        self.cases = 0

    def round(self):
        """A fresh case folder holding results/rnd/PIECE: the records, each piece's folder name in its strings."""
        self.cases += 1
        case = self.base / f"case{self.cases}"
        out = case / "results" / "rnd"
        for piece, (recorded, files) in RECORDS.items():
            for rel, obj in files.items():
                write(out / piece / rel, json.dumps(obj, indent=1).replace(recorded, f"results/rnd/{piece}"))
        return case, out

    def run(self, case, *args):
        """(exit status, stdout, stderr, JSON report or None) of the tool run in the case folder."""
        report = case / "report.json"
        if report.exists():
            report.unlink()
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, "-B", str(self.repo / "tools" / "round_compare.py"), *args]
        proc = subprocess.run(cmd, cwd=case, env=env, capture_output=True, text=True, timeout=120)
        data = json.loads(report.read_text(encoding="utf-8")) if report.exists() else None
        return proc.returncode, proc.stdout, proc.stderr, data


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def edit(out, rel, change):
    """Load OUT/rel, let change(obj) alter it in place, write it back."""
    path = out / rel
    obj = json.loads(path.read_text(encoding="utf-8"))
    change(obj)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def runs(obj):
    return {r["name"]: r for r in obj["runs"]}


def pieces(data):
    return {p["piece"]: p for p in data["pieces"]}


def expect(problems, what, got, want):
    if got != want:
        problems.append(f"{what}: got {got!r}, want {want!r}")


def standard(sb, change=None, args=()):
    """Run the tool on a fresh round after change(out); return (status, stdout, stderr, data, problems)."""
    case, out = sb.round()
    if change:
        change(out)
    status, stdout, stderr, data = sb.run(case, str(out), "--json", "report.json", *args)
    problems = []
    if data is None:
        problems.append(f"exit {status}, no JSON report; stderr: {stderr.strip()[-300:]!r}")
    return status, stdout, stderr, data, problems


def no_differences(problems, data, but=()):
    for name, p in pieces(data).items():
        for key in DIFFERENCE_COUNTS:
            if (name, key) not in but:
                expect(problems, f"{name} {key}", p[key], 0)


def groups(piece, kind):
    return [(g["file"], g["path"], g["count"]) for g in piece["groups"][kind]]


# --- cases: each returns a list of problems (empty: passed) --------------------------------------------------------

def c_all_equal(sb):
    status, out, _, data, problems = standard(sb)
    if problems:
        return problems
    expect(problems, "exit", status, 0)
    p = pieces(data)
    expect(problems, "pieces", sorted(p), ["a", "b", "c"])
    expect(problems, "missing", data["missing"], [])
    a = p["a"]
    for key, want in (("files_paired", 2), ("arms_equal", 3), ("equal_refusals", 1), ("identity_equal", 2),
                      ("equal_after_folder_name", 4), ("only_in_round", []), ("only_in_record", [])):
        expect(problems, f"a {key}", a[key], want)
    expect(problems, "b identity_equal", p["b"]["identity_equal"], 1)
    expect(problems, "c identity_equal", p["c"]["identity_equal"], 1)
    expect(problems, "a recorded_folder", a["recorded_folder"], "results/rec-a")
    expect(problems, "c recorded_folder", p["c"]["recorded_folder"], "results/group/rec-c")
    no_differences(problems, data)
    expect(problems, "keys only in the round", data["keys_only_in_round"], {})
    expect(problems, "keys only in the record", data["keys_only_in_record"], {})
    for key in ("seconds", "seconds_per_step", "peak_gpu_gib", "tokens_per_second", "profiles"):
        if key not in data["not_compared"]:
            problems.append(f"{key} not listed as not compared: {sorted(data['not_compared'])}")
    if "profile" in data["not_compared"]:
        problems.append("args.profile (true/false on both sides) listed as not compared")
    if "of 3 trained arms with a recorded counterpart, 3 train to the recorded SHA-256" not in out:
        problems.append("report lacks 'of 3 trained arms with a recorded counterpart, 3 train to ...'")
    return problems


def c_arm_hash(sb):
    def change(out):
        edit(out, "a/results.json", lambda o: runs(o)["r1"]["arms"]["int"].update(sha256=h(9)))
    status, out, _, data, problems = standard(sb, change)
    if problems:
        return problems
    a = pieces(data)["a"]
    expect(problems, "a arms_equal", a["arms_equal"], 2)
    expect(problems, "a arms_different", a["arms_different"], 1)
    units = [(u["file"], u["run"], u["arm"]) for u in a["arm_differences"]]
    expect(problems, "arm differences", units, [("results.json", "r1", "int")])
    if a["arm_differences"] and "sha256" not in a["arm_differences"][0]["why"]:
        problems.append(f"why does not name sha256: {a['arm_differences'][0]['why']!r}")
    expect(problems, "a identity_different (arm hashes are not identity values)", a["identity_different"], 0)
    no_differences(problems, data, but={("a", "arms_different")})
    if "of 3 trained arms with a recorded counterpart, 2 train to the recorded SHA-256 and 1 does not" not in out:
        problems.append("report lacks '... 2 train to the recorded SHA-256 and 1 does not'")
    return problems


def c_master_only(sb):
    def change(out):
        edit(out, "a/results.json", lambda o: runs(o)["r1"]["arms"]["int"].update(sha256_master=h(9)))
    _, _, _, data, problems = standard(sb, change)
    if problems:
        return problems
    a = pieces(data)["a"]
    expect(problems, "a arms_different", a["arms_different"], 1)
    expect(problems, "a arms_equal", a["arms_equal"], 2)
    if a["arm_differences"] and "sha256_master" not in a["arm_differences"][0]["why"]:
        problems.append(f"why does not name sha256_master: {a['arm_differences'][0]['why']!r}")
    no_differences(problems, data, but={("a", "arms_different")})
    return problems


def c_refused_one_side(sb):
    def change(out):
        def drop(o):
            r2 = runs(o)["r2"]
            del r2["error"]
            r2["arms"] = {"int": {"sha256": h(8)}}
        edit(out, "a/results.json", drop)
    _, _, _, data, problems = standard(sb, change)
    if problems:
        return problems
    a = pieces(data)["a"]
    expect(problems, "a equal_refusals", a["equal_refusals"], 0)
    expect(problems, "a refusals_different", a["refusals_different"], 1)
    units = [(u["run"], u["why"]) for u in a["arm_differences"]]
    expect(problems, "arm differences", units, [("r2", "refused in the record only")])
    no_differences(problems, data, but={("a", "refusals_different")})
    return problems


def c_other_error(sb):
    def change(out):
        edit(out, "a/results.json", lambda o: runs(o)["r2"].update(error="RuntimeError: out of memory"))
    _, _, _, data, problems = standard(sb, change)
    if problems:
        return problems
    a = pieces(data)["a"]
    expect(problems, "a equal_refusals", a["equal_refusals"], 0)
    expect(problems, "a refusals_different", a["refusals_different"], 1)
    units = [(u["run"], u["why"]) for u in a["arm_differences"]]
    expect(problems, "arm differences", units, [("r2", "another error")])
    return problems


def c_timings(sb):
    def change(out):
        def a_times(o):
            o["seconds"] = 99.0
            fp = runs(o)["r1"]["arms"]["fp"]
            fp.update(seconds_per_step=0.75, peak_gpu_gib=3.5)
        edit(out, "a/results.json", a_times)
        edit(out, "b/summary.json", lambda o: o.update(tokens_per_second=1.0))

        def c_times(o):
            o["runs"][0]["seconds"] = [0.3]
            o["profiles"] = {"x": {"step": 0.5}, "y": {}}
        edit(out, "c/det.json", c_times)
    status, out, _, data, problems = standard(sb, change)
    if problems:
        return problems
    expect(problems, "exit", status, 0)
    no_differences(problems, data)
    expect(problems, "keys only in the round", data["keys_only_in_round"], {})
    for key in ("seconds", "seconds_per_step", "peak_gpu_gib", "tokens_per_second", "profiles"):
        if key not in data["not_compared"]:
            problems.append(f"{key} not listed as not compared")
    if "## Not compared: timings and memory" not in out or "seconds_per_step" not in out.split("## Not com")[-1]:
        problems.append("report lacks the section listing the keys not compared")
    return problems


def c_switch(sb):
    def change(out):
        def switch(o):
            runs(o)["r1"]["args"]["profile"] = True
            runs(o)["r3"]["args"]["profile"] = "True"
        edit(out, "a/results.json", switch)
    _, _, _, data, problems = standard(sb, change)
    if problems:
        return problems
    a = pieces(data)["a"]
    expect(problems, "a other_different (a boolean and a text switch)", a["other_different"], 2)
    expect(problems, "a other groups", groups(a, "other"), [("results.json", "runs[].args.profile", 2)])
    if "profile" in data["not_compared"]:
        problems.append("args.profile listed as not compared")
    return problems


def c_float(sb):
    def change(out):
        edit(out, "a/sub/check.json", lambda o: o.update(loss=0.123456799012))
    _, out, _, data, problems = standard(sb, change)
    if problems:
        return problems
    a = pieces(data)["a"]
    expect(problems, "a floats_different", a["floats_different"], 1)
    big = a["largest_relative"] or {}
    expect(problems, "largest at", (big.get("file"), big.get("path")), ("sub/check.json", "loss"))
    rel = big.get("relative")
    if not isinstance(rel, float) or not 7e-8 < rel < 9e-8:
        problems.append(f"relative difference {rel!r}, want about 8.1e-8")
    if "8.1e-8" not in out:
        problems.append("report lacks 8.1e-8")
    no_differences(problems, data, but={("a", "floats_different")})
    return problems


def c_integer(sb):
    def change(out):
        edit(out, "a/results.json", lambda o: runs(o)["r1"]["arms"]["int"]["history"][1].update(moved=18))
    _, _, _, data, problems = standard(sb, change)
    if problems:
        return problems
    a = pieces(data)["a"]
    expect(problems, "a integers_different", a["integers_different"], 1)
    expect(problems, "a integer groups", groups(a, "integers"),
           [("results.json", "runs[].arms.int.history[].moved", 1)])
    if a["groups"]["integers"]:
        expect(problems, "example path", a["groups"]["integers"][0]["example"],
               "runs[name=r1].arms.int.history[1].moved")
    expect(problems, "a arms_equal (the final hashes are equal)", a["arms_equal"], 3)
    no_differences(problems, data, but={("a", "integers_different")})
    return problems


def c_file_one_side(sb):
    def change(out):
        write(out / "a" / "extra.json", json.dumps({"k": 1}))
        (out / "b" / "summary.json").unlink()
    status, _, _, data, problems = standard(sb, change)
    if problems:
        return problems
    expect(problems, "exit", status, 0)
    p = pieces(data)
    expect(problems, "a only_in_round", p["a"]["only_in_round"], ["extra.json"])
    expect(problems, "b only_in_record", p["b"]["only_in_record"], ["summary.json"])
    expect(problems, "b files_paired", p["b"]["files_paired"], 0)
    expect(problems, "totals only_in_round", data["totals"]["only_in_round"], 1)
    expect(problems, "totals only_in_record", data["totals"]["only_in_record"], 1)
    return problems


def c_key_one_side(sb):
    def change(out):
        edit(out, "a/results.json", lambda o: o.update(start_weights={"sha256": h(1)}))
        edit(out, "a/sub/check.json", lambda o: o.pop("label"))
    _, _, _, data, problems = standard(sb, change)
    if problems:
        return problems
    expect(problems, "keys only in the round", data["keys_only_in_round"], {"start_weights": 1})
    expect(problems, "keys only in the record", data["keys_only_in_record"], {"label": 1})
    a = pieces(data)["a"]
    expect(problems, "a keys only in the round", a["keys_only_in_round"], {"start_weights": 1})
    no_differences(problems, data)
    return problems


def c_list_length(sb):
    def change(out):
        edit(out, "a/sub/check.json", lambda o: o.update(counts=[9, 2, 3, 4]))
    _, _, _, data, problems = standard(sb, change)
    if problems:
        return problems
    a = pieces(data)["a"]
    expect(problems, "a lists_other_length", a["lists_other_length"], 1)
    expect(problems, "a list groups", groups(a, "lists"), [("sub/check.json", "counts", 1)])
    if a["groups"]["lists"]:
        g = a["groups"]["lists"][0]
        expect(problems, "lengths (round, record)", (g["round"], g["record"]), (4, 3))
    expect(problems, "a integers_different (compared up to the shorter)", a["integers_different"], 1)
    return problems


def c_folder(sb):
    case, out = sb.round()
    elsewhere = case / "elsewhere" / "b"
    elsewhere.mkdir(parents=True)
    (out / "b" / "summary.json").rename(elsewhere / "summary.json")
    (out / "b").rmdir()
    edit(elsewhere.parent, "b/summary.json", lambda o: o.update(n=5))
    status, _, stderr, data = sb.run(case, str(out), "--folder", "b=elsewhere/b", "--json", "report.json")
    if data is None:
        return [f"exit {status}, no JSON report; stderr: {stderr.strip()[-300:]!r}"]
    problems = []
    expect(problems, "exit", status, 0)
    p = pieces(data)
    expect(problems, "b round_folder", p["b"]["round_folder"], str(elsewhere.resolve()))
    expect(problems, "b integers_different", p["b"]["integers_different"], 1)
    expect(problems, "b files_paired", p["b"]["files_paired"], 1)
    no_differences(problems, data, but={("b", "integers_different")})
    return problems


def c_manifest(sb):
    case, out = sb.round()
    write(case / "two.txt", MANIFEST_AC)
    status, _, stderr, data = sb.run(case, str(out), "--manifest", "two.txt", "--json", "report.json")
    if data is None:
        return [f"exit {status}, no JSON report; stderr: {stderr.strip()[-300:]!r}"]
    problems = []
    expect(problems, "exit", status, 0)
    expect(problems, "pieces", sorted(pieces(data)), ["a", "c"])
    expect(problems, "missing", data["missing"], [])
    return problems


def c_missing_refused(sb):
    case, out = sb.round()
    for f in (out / "c").iterdir():
        f.unlink()
    (out / "c").rmdir()
    status, stdout, stderr, data = sb.run(case, str(out), "--json", "report.json")
    problems = []
    expect(problems, "exit", status, 2)
    if data is not None or stdout.strip():
        problems.append("a report was written although the input was refused")
    if " c" not in stderr and "c:" not in stderr and "'c'" not in stderr:
        problems.append(f"stderr does not name piece c: {stderr.strip()!r}")
    return problems


def c_allow_missing(sb):
    def change(out):
        for f in (out / "c").iterdir():
            f.unlink()
        (out / "c").rmdir()
    status, out, _, data, problems = standard(sb, change, args=("--allow-missing",))
    if problems:
        return problems
    expect(problems, "exit", status, 0)
    expect(problems, "missing", data["missing"], ["c"])
    expect(problems, "pieces", sorted(pieces(data)), ["a", "b"])
    expect(problems, "a arms_equal", pieces(data)["a"]["arms_equal"], 3)
    if "Missing: c" not in out:
        problems.append("report lacks 'Missing: c'")
    return problems


def c_unreadable(sb):
    def change(out):
        write(out / "b" / "summary.json", "{not json")
    status, out, stderr, data, problems = standard(sb, change)
    if problems:
        return problems
    expect(problems, "exit", status, 1)
    if "summary.json" not in stderr:
        problems.append(f"stderr does not name summary.json: {stderr.strip()!r}")
    p = pieces(data)
    if not any(u.endswith("summary.json") for u in p["b"]["unreadable"]):
        problems.append(f"b unreadable: {p['b']['unreadable']!r}")
    expect(problems, "a arms_equal", p["a"]["arms_equal"], 3)
    expect(problems, "c identity_equal", p["c"]["identity_equal"], 1)
    return problems


def c_refusals(sb):
    case, out = sb.round()
    write(case / "file.txt", "x")
    tries = {
        "OUT a file": ["file.txt"],
        "OUT missing": ["nowhere"],
        "unknown piece": [str(out), "--folder", "zz=elsewhere"],
        "--folder without =": [str(out), "--folder", "b"],
        "--folder not a folder": [str(out), "--folder", "b=nowhere"],
        "manifest missing": [str(out), "--manifest", "nowhere.txt"],
        "--json under the repo's results/": [str(out), "--json", str(sb.repo / "results" / "x.json")],
        "--json under OUT": [str(out), "--json", str(out / "x.json")],
    }
    problems = []
    for name, args in tries.items():
        status, stdout, _, data = sb.run(case, *args, *([] if "--json" in args else ["--json", "report.json"]))
        written = data is not None or (sb.repo / "results" / "x.json").exists() or (out / "x.json").exists()
        if status != 2 or written or stdout.strip():
            problems.append(f"{name}: exit {status}, written {written}, stdout {len(stdout)} chars")
    return problems


CASES = [
    ("all equal", c_all_equal),
    ("one arm's hash changed", c_arm_hash),
    ("sha256_master changed only", c_master_only),
    ("refused on one side", c_refused_one_side),
    ("refused with another error", c_other_error),
    ("timings and memory changed", c_timings),
    ("switch named like a timing", c_switch),
    ("float changed in the eighth digit", c_float),
    ("integer changed", c_integer),
    ("file on one side", c_file_one_side),
    ("key on one side", c_key_one_side),
    ("lists of another length", c_list_length),
    ("--folder", c_folder),
    ("--manifest", c_manifest),
    ("missing piece refused", c_missing_refused),
    ("--allow-missing", c_allow_missing),
    ("unreadable JSON", c_unreadable),
    ("refused input", c_refusals),
]
# (mutant, text in the tool, its replacement, the case that must fail)
MUTANTS = [
    ("sha256_master not compared", 'ARM_HASHES = ("sha256", "sha256_master")', 'ARM_HASHES = ("sha256",)',
     "sha256_master changed only"),
    ("one-side refusal counted equal", "if err_r and err_c and self.same_string(err_r, err_c):",
     "if err_r or err_c:", "refused on one side"),
    ("timings compared", "if NOT_COMPARED.fullmatch(key) and not switch:", "if False:",
     "timings and memory changed"),
    ("a switch recorded as text not compared",
     "return isinstance(value, bool) or (isinstance(value, str) and value in SWITCH_TEXT)",
     "return isinstance(value, bool)", "switch named like a timing"),
    ("files on one side ignored", "only_r = sorted(set(files_r) - set(files_c))", "only_r = []",
     "file on one side"),
    ("floats compared with a tolerance", "if r == c or (r != r and c != c):",
     "if math.isclose(r, c, rel_tol=1e-6) or (r != r and c != c):", "float changed in the eighth digit"),
    ("list lengths not reported", "if len(r) != len(c):", "if False:", "lists of another length"),
    ("round folder name not read as the recorded one", "self.folder_re.sub(lambda m: self.recorded, r) == c",
     "r == c", "all equal"),
    ("hex digests not identity values", "if is_hex(r) or is_hex(c):", "if False:", "all equal"),
    ("missing piece compared without --allow-missing", "if missing and not args.allow_missing:", "if False:",
     "missing piece refused"),
]


def run_case(base, tool_text, func):
    with tempfile.TemporaryDirectory(prefix="case.", dir=base) as folder:
        try:
            return func(Sandbox(folder, tool_text))
        except Exception as exc:  # a crash of the case is a failure of the case, named
            return [f"{type(exc).__name__}: {exc}"]


def main():
    tool_text = TOOL.read_text(encoding="utf-8") if TOOL.exists() else None
    if tool_text is not None:
        missing = [m[0] for m in MUTANTS if tool_text.count(m[1]) != 1]
        if missing:
            print(f"check_round_compare: tools/round_compare.py does not hold exactly once the text of mutant(s): "
                  f"{', '.join(missing)}", file=sys.stderr)
            return 2
    failed = total = 0
    funcs = dict(CASES)
    with tempfile.TemporaryDirectory(prefix="check_round_compare.") as base:
        for name, func in CASES:
            total += 1
            problems = ["tools/round_compare.py does not exist"] if tool_text is None else run_case(base, tool_text,
                                                                                                    func)
            if problems:
                failed += 1
                print(f"FAIL {name}: {'; '.join(problems)}")
            else:
                print(f"ok {name}")
        for name, old, new, case in MUTANTS:
            total += 1
            if tool_text is None:
                failed += 1
                print(f"FAIL mutant {name}: tools/round_compare.py does not exist")
                continue
            problems = run_case(base, tool_text.replace(old, new, 1), funcs[case])
            if problems:
                print(f"ok mutant {name}: caught by {case} ({problems[0][:100]})")
            else:
                failed += 1
                print(f"FAIL mutant {name}: {case} still passes")
    if failed:
        print(f"check_round_compare: {failed} of {total} failed")
        return 1
    print(f"check_round_compare: all {total} passed ({len(CASES)} cases, {len(MUTANTS)} mutants caught)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
