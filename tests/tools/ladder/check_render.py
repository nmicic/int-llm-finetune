#!/usr/bin/env python3
"""Checks tools/precision_ladder.py --render on copies of the committed ladders: it carries a stored code comparison
over only while the trainer hashes say the stored numbers belong to the current results. Standard library only:
--render needs no PyTorch, and this runs it with the interpreter that runs this file.

  python3 tests/tools/ladder/check_render.py [--rev REV]

--rev REV: render with tools/precision_ladder.py (and tools/compare_trained.py, which it may import) as they are at
git revision REV (e.g. core-revision-7) instead of the working tree.

Every committed ladder folder with a summary.json (results/precision-ladder*/*, files tracked by git) is copied,
file by file, into a temporary folder, and only the copy is rendered and changed:
  - unchanged: --render exits 0, names nothing as not carried over, and every row keeps the tensor-derived fields
    (off-grid and moved counts, codes sha256, the comparisons with REF and fp32, ...) it had;
  - on the copy of results/precision-ladder/first-check (REF fp64x, float32 arm fp32, integer run f24-g32):
    (a) f24-g32's sha256 in sweep/results.json changed: that row carries none of its code fields and says why,
        the other rows keep theirs;
    (b) fp64x's sha256_master in fp64x/results.json changed: no row keeps its comparison with REF, fp64x keeps
        nothing, the comparisons with fp32 stay;
    (c) fp32's sha256_master changed: no row keeps its comparison with fp32, fp32 keeps nothing, the comparisons
        with REF stay;
    (d) the stored rows' sha256 and sha256_master removed from summary.json (a summary written before rows stored
        them): nothing is carried over, summary.md says "Not carried over" and why.
Nothing in results/ is written; the temporary folder is removed (file by file).
Exit status: 0 every check passed; 1 a check failed (each one printed); 2 a file it needs is missing (or not at REV).
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
ROW_FIELDS = ("off_grid_weights", "moved", "weights", "codes_sha256", "tensor_file_checked", "vs_ref", "vs_fp32",
              "tensors", "tensors_note")
CODE_FIELDS = ("off_grid_weights", "moved", "codes_sha256", "vs_ref", "vs_fp32")
SCENARIO_FOLDER = "results/precision-ladder/first-check"
failures = []


def check(ok, what):
    if not ok:
        failures.append(what)
        print(f"FAIL {what}")
    return ok


def git(*args):
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    if r.returncode:
        raise FileNotFoundError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def copy_ladder(folder, dest):
    """The tracked files of one committed ladder folder, copied byte for byte under dest."""
    for f in git("ls-files", "--", folder).splitlines():
        target = dest / Path(f).relative_to(folder)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REPO / f).read_bytes())
    return dest


def render(tool, out):
    p = subprocess.run([sys.executable, "-B", str(tool), "--render", "--out", str(out)], capture_output=True,
                       text=True)
    summary = json.loads((out / "summary.json").read_text())
    return p.returncode, p.stdout + p.stderr, summary, (out / "summary.md").read_text()


def rows(summary):
    return {r["name"]: r for r in summary.get("rows", [])}


def edit_json(path, change):
    d = json.loads(path.read_text())
    change(d)
    path.write_text(json.dumps(d, indent=1) + "\n")


def run_hash(d, name, arm, key):
    for r in d["runs"]:
        if r["name"] == name:
            r["arms"][arm][key] = "0" * 64
            return
    raise KeyError(name)


def scenarios(tool, tmp):
    stored = rows(json.loads((REPO / SCENARIO_FOLDER / "summary.json").read_text()))
    cases = {
        "a": ("f24-g32's sha256 changed", "sweep/results.json",
              lambda d: run_hash(d, "f24-g32", "int", "sha256")),
        "b": ("REF fp64x's sha256_master changed", "fp64x/results.json",
              lambda d: run_hash(d, "fp64x", "fp", "sha256_master")),
        "c": ("fp32's sha256_master changed", "sweep/results.json",
              lambda d: run_hash(d, "fp32", "fp", "sha256_master")),
        "d": ("stored rows without sha256 and sha256_master", "summary.json",
              lambda d: [r.pop(k, None) for r in d["rows"] for k in ("sha256", "sha256_master")]),
    }
    for key, (what, file, change) in cases.items():
        out = copy_ladder(SCENARIO_FOLDER, tmp / f"scenario-{key}")
        edit_json(out / file, change)
        status, log, summary, md = render(tool, out)
        if not check(status == 0, f"({key}) {what}: --render exit {status}: {log.strip()[-300:]}"):
            continue
        new = rows(summary)
        dropped = (summary.get("carried_over") or {}).get("not_carried") or {}

        def kept(name, field):
            return field in new[name] and new[name][field] == stored[name].get(field)

        def gone(name, field):
            return field not in new[name]

        if key == "a":
            want_gone = [("f24-g32", f) for f in CODE_FIELDS]
            want_kept = [("fp32", "vs_ref"), ("fp64x", "vs_fp32"), ("fp32", "codes_sha256")]
            named = ["f24-g32"]
        elif key == "b":
            want_gone = [(n, "vs_ref") for n in new] + [("fp64x", f) for f in CODE_FIELDS]
            want_kept = [("f24-g32", "vs_fp32"), ("f24-g32", "codes_sha256"), ("fp32", "codes_sha256")]
            named = list(new)
        elif key == "c":
            want_gone = [(n, "vs_fp32") for n in new] + [("fp32", f) for f in CODE_FIELDS]
            want_kept = [("f24-g32", "vs_ref"), ("fp64x", "codes_sha256")]
            named = list(new)
        else:
            want_gone = [(n, f) for n in new for f in CODE_FIELDS]
            want_kept = []
            named = list(new)
        bad = [x for x in dict.fromkeys(want_gone) if not gone(*x)]
        check(not bad, f"({key}) {what}: carried over although the hashes do not match: {bad}")
        bad = [x for x in want_kept if not kept(*x)]
        check(not bad, f"({key}) {what}: not carried over although its hashes match: {bad}")
        bad = [n for n in named if n not in dropped or not new[n].get("not_carried")]
        check(not bad, f"({key}) {what}: rows that do not say what was left out and why: {bad}")
        check("Not carried over" in md, f"({key}) {what}: summary.md does not say what was not carried over")
        if key == "d" and dropped:
            check(all("holds no" in v for v in dropped.values()),
                  f"(d) {what}: the reason does not say the stored hash is missing: {dropped}")


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--rev", default=None, help="render with tools/precision_ladder.py at this git revision")
    args = a.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="check_render."))
    try:
        if args.rev:
            (tmp / "tree" / "tools").mkdir(parents=True)
            for f in ("precision_ladder.py", "compare_trained.py"):
                (tmp / "tree" / "tools" / f).write_text(git("show", f"{args.rev}:tools/{f}"))
            tool = tmp / "tree" / "tools" / "precision_ladder.py"
        else:
            tool = REPO / "tools" / "precision_ladder.py"
        folders = sorted({str(Path(f).parent) for f in git("ls-files", "results").splitlines()
                          if Path(f).name == "summary.json" and Path(f).parts[1].startswith("precision-ladder")
                          and len(Path(f).parts) == 4})
        for folder in folders:
            out = copy_ladder(folder, tmp / folder.replace("/", "_"))
            stored = rows(json.loads((out / "summary.json").read_text()))
            status, log, summary, _ = render(tool, out)
            if not check(status == 0, f"{folder}: --render exit {status}: {log.strip()[-300:]}"):
                continue
            dropped = (summary.get("carried_over") or {}).get("not_carried") or {}
            check(not dropped, f"{folder}: not carried over although nothing changed: {dropped}")
            new = rows(summary)
            bad = [(n, k) for n, s in stored.items() for k in ROW_FIELDS if k in s and new.get(n, {}).get(k) != s[k]]
            check(not bad, f"{folder}: fields that changed on --render: {bad[:6]}")
        print(f"rendered copies of {len(folders)} committed ladders")
        scenarios(tool, tmp)
        print(f"scenarios (a) to (d) on a copy of {SCENARIO_FOLDER}")
    except FileNotFoundError as error:
        print(f"check_render: missing {error}", file=sys.stderr)
        sys.exit(2)
    finally:
        for f in sorted(tmp.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            f.rmdir() if f.is_dir() else f.unlink()
        tmp.rmdir()
    where = f"at {args.rev}" if args.rev else "in the working tree"
    if failures:
        print(f"check_render: {len(failures)} failed (tools/precision_ladder.py {where})")
        sys.exit(1)
    print(f"check_render: all passed (tools/precision_ladder.py {where})")


if __name__ == "__main__":
    main()
