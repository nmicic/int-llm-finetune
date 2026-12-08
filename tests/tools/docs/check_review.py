"""Checks of the review checks in tests/review that read results/: each passes on the recorded evidence (or on a
small invented record) and fails on an altered copy of it.

  python3 tests/tools/docs/check_review.py

Covered: check_md_tables.py, check_code_compare.py, check_ladder_summaries.py, check_ref_summary.py and
check_determinism_files.py. Copies of results/precision-ladder/olmo-8, results/core-v7-fp64 and two files of
results/determinism (the tiny model on both machines, with their logs) go into a new temporary folder made by
tempfile.TemporaryDirectory, which removes it (only it) at the end; results/ itself is only read. Each case
runs a check as a subprocess and compares its exit status, and a line of its output, with the expected ones:
  - the unaltered copy: exit status 0;
  - one altered value per case (a loss, a table cell, a hash, a mean time, a verdict, a count): exit status 1
    and the problem line naming it;
  - refusals: exit status 2.
check_md_tables.py --known FILE (problems of committed records that stay, one per line as the check prints them):
on a folder with two broken tables it passes when FILE lists exactly the problems found (comments and blank
lines ignored, lines of files not checked out of scope), and fails (exit status 1) on a problem FILE does not
list, printed as before, and on a line of FILE the check no longer finds; a missing FILE, and a line of FILE that
is not a problem line, are refused (2).
Then tests/tools/run_all.sh review (LOGS a new folder of the temporary one): it runs every tests/review/check_*.py
and passes, check_md_tables.py with --body and the known problems of tests/tools/docs/known_md_tables.txt; and a
copy of run_all.sh in a sandbox with an unlisted tests/review/check_unlisted.py (and a check1.py, which is not a
check_*.py) fails and names check_unlisted.py only.

Exit status: 0 every case passed; 1 a case failed (each failure is printed); 2 a results folder it copies is
missing.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
REVIEW = ROOT / "tests" / "review"
SOURCES = [ROOT / "results" / "precision-ladder" / "olmo-8", ROOT / "results" / "core-v7-fp64",
           ROOT / "results" / "determinism" / "gpu-host.tiny.json"]
failures, cases = [], 0


def run(check, *args):
    p = subprocess.run([sys.executable, "-B", str(REVIEW / check), *map(str, args)], capture_output=True,
                       text=True)
    return p.returncode, p.stdout + p.stderr


def expect(label, result, status, pattern=None):
    global cases
    cases += 1
    code, out = result
    last = out.strip().splitlines()[-1] if out.strip() else ""
    if code != status or (pattern and not re.search(pattern, out)):
        failures.append(f"{label}: exit {code}, expected {status}" + (f", output lacks /{pattern}/" if pattern else "")
                        + f"; last line: {last}")
        print(f"FAIL {label}")
    else:
        print(f"ok   {label}")


def edit_json(path, fn):
    d = json.loads(path.read_text())
    fn(d)
    path.write_text(json.dumps(d, indent=1) + "\n")


def md_tables(tmp):
    good, broken, fenced = tmp / "good.md", tmp / "broken.md", tmp / "fenced.md"
    good.write_text("| a | b |\n|---|:-:|\n| 1 | 2 |\n\ntext\n\na | b\n--|--\n1 | 2\n")
    broken.write_text("intro\n\n| a | max |d| |\n|---|---|\n| 1 | 2 |\n\n| x | y |\n|---|---|\n| 1 | 2 | 3 |\n")
    fenced.write_text("```\n| a | b | c |\n|---|---|\n```\n~~~sh\n| a |\n|---|---|\n~~~\n")
    expect("md_tables: two tables and fenced lines", run("check_md_tables.py", good, fenced), 0,
           r"check_md_tables: 2 tables in 2 files, 0 problems")
    expect("md_tables: a header split at |d|", run("check_md_tables.py", broken), 1,
           r"broken\.md:3: header 4 cells, delimiter 2")
    expect("md_tables: --body flags a row of 3 cells", run("check_md_tables.py", "--body", broken), 1,
           r"broken\.md:9: row 3 cells, delimiter 2")
    expect("md_tables: a missing file is refused", run("check_md_tables.py", tmp / "none.md"), 2, r"refused")
    md_known(tmp, broken, good)


def md_known(tmp, broken, good):
    header, row = "broken.md:3: header 4 cells, delimiter 2", "broken.md:9: row 3 cells, delimiter 2"
    gone = "broken.md:5: header 3 cells, delimiter 2"
    lists = dict(exact=f"# known problems\n\n{header}\n{row}\n", short=f"{header}\n",
                 more=f"{header}\n{row}\n{gone}\n")
    for name, text in lists.items():
        (tmp / f"known.{name}.txt").write_text(text)
    md = ("check_md_tables.py", "--root", tmp, "--body", "--known")
    expect("md_tables --known: exactly the problems found", run(*md, tmp / "known.exact.txt", broken), 0,
           r"2 problems, 2 known \(.*known\.exact\.txt\), 0 new, 0 known not found")
    expect("md_tables --known: a problem not listed", run(*md, tmp / "known.short.txt", broken), 1,
           r"(?m)^broken\.md:9: row 3 cells, delimiter 2$")
    expect("md_tables --known: a listed problem not found", run(*md, tmp / "known.more.txt", broken), 1,
           r"(?m)^not found: broken\.md:5: header 3 cells, delimiter 2")
    expect("md_tables --known: lines of files not checked are out of scope",
           run(*md, tmp / "known.exact.txt", good), 0, r"0 problems, 0 known .*0 known not found")
    expect("md_tables --known: a missing list is refused", run(*md, tmp / "none.txt", broken), 2, r"refused")
    (tmp / "known.bad.txt").write_text(f"{header}\nbroken.md: a note\n")
    expect("md_tables --known: a line that is not a problem line is refused",
           run(*md, tmp / "known.bad.txt", broken), 2, r"refused: .*line 2 is not a problem line")


def run_all_review(tmp):
    env = dict(os.environ, PYTHON=sys.executable, LOGS=str(tmp / "run_all-logs"))
    p = subprocess.run(["sh", str(ROOT / "tests" / "tools" / "run_all.sh"), "review"], capture_output=True, text=True,
                       env=env)
    out = p.stdout + p.stderr
    for f in sorted(REVIEW.glob("check_*.py")):
        expect(f"run_all.sh review runs {f.name}", (p.returncode, out), 0,
               rf"(?m)^ok tests/review/{re.escape(f.name)} \(")
    expect("run_all.sh review: check_md_tables.py on the known list", (p.returncode, out), 0,
           r"(?m)^ok tests/review/check_md_tables\.py .*known \(tests/tools/docs/known_md_tables\.txt\), 0 new, "
           r"0 known not found")


def run_all_guard(tmp):
    box = tmp / "guard"
    (box / "tests" / "tools").mkdir(parents=True)
    (box / "tests" / "review").mkdir()
    shutil.copy2(ROOT / "tests" / "tools" / "run_all.sh", box / "tests" / "tools" / "run_all.sh")
    for name in ("check_unlisted.py", "check1.py"):
        (box / "tests" / "review" / name).write_text("raise SystemExit(0)\n")
    env = dict(os.environ, PYTHON=sys.executable, LOGS=str(tmp / "guard-logs"))
    p = subprocess.run(["sh", str(box / "tests" / "tools" / "run_all.sh"), "review"], capture_output=True,
                       text=True, env=env)
    out = p.stdout + p.stderr
    expect("run_all.sh names an unlisted tests/review/check_*.py", (p.returncode, out), 1,
           r"(?m)^FAIL run_all: tests/review/check_unlisted\.py is neither in CHECKS nor in HELPERS")
    named = re.search(r"FAIL run_all: tests/review/check1\.py", out)
    expect("run_all.sh leaves tests/review/check1.py (not a check_*.py) unnamed", (1 if named else 0, out), 0)


def code_compare(tmp):
    rec = {"runs": [{"name": "r1", "arms": {"fp": {"weights_changed": 10}},
                     "compare": {"codes_master": {"total": 100, "identical": 95, "identical_share": 0.95,
                                                  "hist": {"0": 95, "1": 4, "2": 1}, "moved_either": 12,
                                                  "moved_first": 8, "moved_second": 10, "identical_of_moved": 7,
                                                  "identical_share_of_moved": 7 / 12}}}]}
    trained = {"reference_moved": 10, "files": {"a.pt": {"weights": 100, "identical": 95, "differ": 5, "moved": 8,
                                                         "moved_either": 12, "identical_of_moved": 7,
                                                         "identical_share_of_moved": 7 / 12}}}
    res, cmp_ = tmp / "results.json", tmp / "codes_a.json"
    res.write_text(json.dumps(rec))
    cmp_.write_text(json.dumps(trained))
    expect("code_compare: consistent counts", run("check_code_compare.py", res, cmp_), 0,
           r"2 comparisons in 2 files, 0 problems")
    for label, path, fn, pattern in [
            ("identical_of_moved off by one", res,
             lambda d: d["runs"][0]["compare"]["codes_master"].update(identical_of_moved=6), r"identical_of_moved 6"),
            ("a histogram bin short", res,
             lambda d: d["runs"][0]["compare"]["codes_master"]["hist"].update({"1": 3}), r"adds up to 99"),
            ("moved_second is not the float arm's", res,
             lambda d: d["runs"][0]["compare"]["codes_master"].update(moved_second=9), r"weights_changed 10"),
            ("moved_either above the sum", res,
             lambda d: d["runs"][0]["compare"]["codes_master"].update(moved_either=19), r"outside"),
            ("differ is not weights - identical", cmp_, lambda d: d["files"]["a.pt"].update(differ=6), r"differ 6")]:
        keep = path.read_text()
        edit_json(path, fn)
        expect(f"code_compare: {label}", run("check_code_compare.py", res, cmp_), 1, pattern)
        path.write_text(keep)
    expect("code_compare: a file that is not JSON is refused", run("check_code_compare.py", tmp / "good.md"), 2,
           r"refused")


def ladder(tmp):
    results = tmp / "results"
    lad = results / "precision-ladder" / "olmo-8"
    shutil.copytree(SOURCES[0], lad)
    expect("ladder: the recorded olmo-8 ladder", run("check_ladder_summaries.py", "--results", results), 0,
           r"1 ladders, 3 rows, 0 problems")
    keep = (lad / "summary.json").read_text()
    edit_json(lad / "summary.json", lambda d: d["rows"][0].update(final_loss=d["rows"][0]["final_loss"] + 1e-9))
    expect("ladder: a final loss altered", run("check_ladder_summaries.py", "--results", results), 1, r"final_loss")
    (lad / "summary.json").write_text(keep)
    edit_json(lad / "summary.json", lambda d: d["rows"][1].update(
        sha256=d["rows"][0].get("sha256") or d["rows"][0].get("sha256_master"), sha256_master=None))
    expect("ladder: two rows on one hash with other numbers", run("check_ladder_summaries.py", "--results", results),
           1, r"one hash, but")
    (lad / "summary.json").write_text(keep)
    edit_json(lad / "summary.json", lambda d: d.update(exit_codes={k: 1 for k in d["exit_codes"]}))
    expect("ladder: exit codes that differ from exit_codes.txt", run("check_ladder_summaries.py", "--results",
                                                                      results), 1, r"exit_codes")
    (lad / "summary.json").write_text(keep)
    expect("ladder: a folder without summary.json is refused", run("check_ladder_summaries.py", "--results", results,
                                                                   results), 2, r"refused")


def ref_summary(tmp):
    folder = tmp / "core-v7-fp64"
    shutil.copytree(SOURCES[1], folder)
    expect("ref_summary: the recorded core-v7-fp64", run("check_ref_summary.py", folder), 0, r", 0 problems$")
    md = (folder / "summary.md").read_text()
    lines, inside = md.splitlines(), False
    for i, line in enumerate(lines):
        if line.startswith("| file | pair |"):
            inside = True
        elif inside and not line.startswith("|---"):
            cells = line.split("|")
            cells[3] = " 9.99 "
            lines[i] = "|".join(cells)
            break
    (folder / "summary.md").write_text("\n".join(lines) + "\n")
    expect("ref_summary: a max 1-cos cell altered", run("check_ref_summary.py", folder), 1,
           r"summary\.md max 1-cos: '9\.99'")
    (folder / "summary.md").write_text(md)
    lines = md.splitlines()
    k = next(i for i, line in enumerate(lines) if line.startswith("| tensor |")) + 2
    cells = lines[k].split("|")
    cells[2] = " 9.99 "
    lines[k] = "|".join(cells)
    (folder / "summary.md").write_text("\n".join(lines) + "\n")
    expect("ref_summary: a rel_l2 per tensor cell altered", run("check_ref_summary.py", folder), 1,
           r"rel_l2 per tensor \S+: '9\.99'")
    lines = md.splitlines()
    k = next(i for i, line in enumerate(lines) if line.startswith("| pair |")) + 2
    lines[k], lines[k + 1] = lines[k + 1], lines[k]
    (folder / "summary.md").write_text("\n".join(lines) + "\n")
    expect("ref_summary: two rows of a per-file pair table swapped", run("check_ref_summary.py", folder), 1,
           r"per-file pair table in the order")
    (folder / "summary.md").write_text(md.replace("Losses: fp32 ", "Losses: fp32 1", 1))
    expect("ref_summary: a Losses line altered", run("check_ref_summary.py", folder), 1, r"summary\.md Losses")
    (folder / "summary.md").write_text(md)
    check = sorted(folder.glob("check.*.json"))[0]
    edit_json(check, lambda d: d.update(refs=dict(d["refs"], fp32=dict(d["refs"]["fp32"], loss=1.0))))
    expect("ref_summary: a reference loss altered", run("check_ref_summary.py", folder), 1, r"refs\.fp32")
    (folder / "summary.json").unlink()
    expect("ref_summary: a folder without summary.json is refused", run("check_ref_summary.py", folder), 2,
           r"refused")


def determinism(tmp):
    folder = tmp / "determinism"
    folder.mkdir()
    for name in ("gpu-host.tiny", "second-machine.tiny"):
        for ext in (".json", ".log"):
            shutil.copy2(SOURCES[2].parent / (name + ext), folder / (name + ext))
    gpu, sm = folder / "gpu-host.tiny.json", folder / "second-machine.tiny.json"
    files = [gpu, sm]
    expect("determinism: the recorded tiny pair", run("check_determinism_files.py", "--no-git", *files), 0,
           r"2 files, 42 runs, 0 problems")
    core_commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%h", "core-revision-7", "--", "intft/core.py"], cwd=ROOT, text=True
    ).strip()
    expect("determinism: core found in the history, compare() of the tool",
           run("check_determinism_files.py", "--tool-compare", *files), 0,
           rf"core {core_commit},.*\n.*\n.*0 problems; tool compare: 15 cases")
    for label, path, alter, pattern in [
            ("a final hash altered", gpu, lambda t: re.sub(r'"sha256": "80d0', '"sha256": "90d0', t, count=1),
             r"summary legacy sha256"),
            ("a mean time altered in the log", sm.with_suffix(".log"),
             lambda t: t.replace("0.017 s/step", "0.018 s/step", 1), r"0\.018 s/step"),
            ("the wrote line removed", sm.with_suffix(".log"), lambda t: re.sub(r"\nwrote .*", "", t), r"wrote \[\]"),
            ("expect says not equal", sm, lambda t: t.replace('"equal": true\n }', '"equal": false\n }'),
             r"recorded equal False"),
            ("a core hash at no commit", gpu, lambda t: re.sub(r'"core_sha256": "e388', '"core_sha256": "0388', t),
             r"at no commit")]:
        keep = path.read_text()
        path.write_text(alter(keep))
        if path.read_text() == keep:
            failures.append(f"determinism: {label}: the alteration changed nothing (the record's format changed?)")
            print(f"FAIL determinism: {label} (no alteration)")
            continue
        args = files if label == "a core hash at no commit" else ["--no-git", *files]
        expect(f"determinism: {label}", run("check_determinism_files.py", *args), 1, pattern)
        path.write_text(keep)
    other = folder / "other.json"
    other.write_text(json.dumps({"tool": "tools/finetune.py", "runs": []}))
    expect("determinism: another tool's file is refused", run("check_determinism_files.py", "--no-git", other), 2,
           r"not a result file of tools/determinism\.py")


def main():
    missing = [str(p) for p in SOURCES if not p.exists()]
    if missing:
        print(f"missing: {', '.join(missing)}", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="check-review-") as t:
        tmp = Path(t)
        md_tables(tmp)
        code_compare(tmp)
        ladder(tmp)
        ref_summary(tmp)
        determinism(tmp)
        run_all_review(tmp)
        run_all_guard(tmp)
    for f in failures:
        print(f)
    print("check_review: all passed" if not failures else f"check_review: {len(failures)} of {cases} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
