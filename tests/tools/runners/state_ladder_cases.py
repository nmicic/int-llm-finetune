"""Cases of tools/state_ladder.py on small trained files (run by the case ladder_py of check_runners.sh; needs
numpy: the stand-ins for torch and safetensors of tests/tools/ladder/standin are put first on the module path).

  PYTHON_WITH_NUMPY -B tests/tools/runners/state_ladder_cases.py [--tool PATH]

--tool PATH: check that copy of tools/state_ladder.py (e.g. the file as a revision had it) instead of the working
tree's. tools/compare_trained.py and intft/ always come from the working tree.

Each case writes, in a new folder of TMPDIR, a zero checkpoint of two layer projections (release fraction 12), the
trained files of a few runs and a results.json holding the hashes their training would have recorded, then runs
the tool as tools/state_ladder.sh and tools/release_check.sh run it:
  - rule: S0 (extra bits 0), S1 trained with --extra-bits 1 whose master codes are all halfway (2 c + 1), and the
    float arm: S1's release codes by the exporter's rule (ties away from zero) all differ from S0's, so S1 fails
    the bar and the exit status is 3; S1 has no grad-check tensors (n/a in summary.md, null in summary.json);
  - rule_grad: the same with grad-check tensors everywhere (the rule alone);
  - all_pass: S1 at extra bits 1 with master codes 2 c (the same release codes), no grad check anywhere: exit 0;
  - failed_run: a run of the sweep that failed (error, no arms) is named and gives 3;
  - a master file that differs from its recorded hash, a float arm without sha256_master, a missing file: 2, and
    OUT not written;
  - --check: master and exported files of a --arm both run against arms.*.sha256* and compare.exported_sha256:
    0; an exported file that differs, or a record without compare.exported_sha256: 2.
Output: "ok CASE" or "FAIL CASE: why"; last line "state_ladder_cases: all N passed" or "F of N failed".
Exit status: 0 every case passed; 1 a case failed; 2 no numpy here, or --tool names no file.
The temporary folder is removed (its files, then its folders).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STANDIN = REPO / "tests" / "tools" / "ladder" / "standin"
NAMES = ("model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight")
F = 12                                          # intft.grid.PROJ_F: a layer projection of a zero checkpoint
C0 = {NAMES[0]: [0, 2, 4, 6, 8, 10, 12, 14], NAMES[1]: [16, 18, 20, 22, 24, 26, 28, 30]}   # S0's release codes
results = []


def check(name, ok, why=""):
    results.append(bool(ok))
    print(f"ok   {name}" if ok else f"FAIL {name}: {why}")
    return ok


class Tree:
    """A temporary tree: tools/state_ladder.py under check, compare_trained.py, intft/, a zero model."""

    def __init__(self, tool, np, st):
        self.np, self.st = np, st
        self.root = Path(tempfile.mkdtemp(prefix="state_ladder_cases."))
        for d in ("tools", "intft", "model", "trained"):
            (self.root / d).mkdir()
        shutil.copy(tool, self.root / "tools" / "state_ladder.py")
        shutil.copy(REPO / "tools" / "compare_trained.py", self.root / "tools" / "compare_trained.py")
        for f in ("__init__.py", "grid.py"):
            shutil.copy(REPO / "intft" / f, self.root / "intft" / f)
        st.save_file({n: np.zeros((2, 4), np.float32) for n in NAMES}, self.root / "model" / "model.safetensors")

    def save(self, name, arm, kind, codes, extra):
        """A trained file: values codes * 2^-(F + extra) as float32; returns the hash its trainer records."""
        np = self.np
        vals = {n: (np.asarray(codes[n], np.float64) * 2.0 ** -(F + extra)).astype(np.float32).reshape(2, 4)
                for n in NAMES}
        self.st.save_file(vals, self.root / "trained" / f"{name}.{arm}.{kind}.safetensors")
        h = hashlib.sha256()
        for n in sorted(NAMES):
            h.update(n.encode())
            h.update(np.asarray(codes[n], np.int32).tobytes() if arm == "int" and kind == "master"
                     else vals[n].tobytes())
        return h.hexdigest()

    def run(self, *args):
        env = dict(os.environ, PYTHONPATH=str(STANDIN), PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([sys.executable, "-B", str(self.root / "tools" / "state_ladder.py"), *map(str, args)],
                           capture_output=True, text=True, env=env, cwd=self.root)
        return p.returncode, p.stdout, p.stderr

    def free(self):
        for f in sorted(self.root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            f.rmdir() if f.is_dir() and not f.is_symlink() else f.unlink()
        self.root.rmdir()


def int_run(tree, name, codes, extra, grad=True, texts=None):
    arm = dict(sha256=tree.save(name, "int", "master", codes, extra), describe=dict(state_bits=dict(
        act=64, delta=64, grad=64, mom=64)), seconds_per_step=0.5, peak_gpu_gib=2.0,
        history=[dict(step=1, edit_train=6, edit_heldout=4, control_same=10, texts=texts or {"edit_train": ["P"]})])
    if grad:
        arm["grad_check"] = dict(tensors={n: dict(cos=1.0, sign_agree=0.99) for n in NAMES})
    return dict(name=name, args=dict(arm="int", extra_bits=str(extra)), tensors=list(NAMES), arms=dict(int=arm))


def fp_run(tree, codes):
    return dict(name="fp", args=dict(arm="fp", extra_bits="0"), tensors=list(NAMES), arms=dict(fp=dict(
        sha256_master=tree.save("fp", "fp", "master", codes, 0), seconds_per_step=0.1, peak_gpu_gib=1.0,
        history=[dict(step=1, texts={"edit_train": ["P"]})])))


def ladder(tree, runs, label):
    res = tree.root / f"{label}.json"
    res.write_text(json.dumps(dict(runs=runs)))
    out = tree.root / f"out-{label}"
    st, so, se = tree.run(res, tree.root / "trained", out, "--model", tree.root / "model")
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").is_file() else None
    return st, so, se, out, summary


def cases(tree):
    halves = {n: [2 * c + 1 for c in C0[n]] for n in NAMES}      # every master code of S1 is halfway at E 1
    doubles = {n: [2 * c for c in C0[n]] for n in NAMES}
    s0, fp = int_run(tree, "S0", C0, 0), fp_run(tree, C0)

    st, so, se, out, s = ladder(tree, [s0, int_run(tree, "S1", halves, 1, grad=False), fp], "rule")
    rows = {r["state"]: r for r in (s or {}).get("rows", [])}
    check("rule: exit status 3 when a state fails its bar", st == 3, f"exit {st}: {se.strip()[-300:]}")
    check("rule: S1's release codes (extra bits 1, halfway masters) all differ from S0's",
          rows.get("S1", {}).get("differ_from_S0") == 16, f"S1 row {rows.get('S1')}")
    check("rule: S0 is S0 and the float arm (same codes)", rows.get("S0", {}).get("same_as_fp") == 16
          and rows.get("S0", {}).get("passes") is True, f"S0 row {rows.get('S0')}")
    check("rule: S1 without grad-check tensors reads n/a", rows.get("S1", {}).get("min_cos", 0) is None
          and "| S1 | 64, 64, 64, 64 | n/a | n/a |" in (out / "summary.md").read_text()
          if (out / "summary.md").is_file() else False, f"exit {st}: {se.strip()[-300:]}")

    st, so, se, out, s = ladder(tree, [s0, int_run(tree, "S1", halves, 1), fp], "rule_grad")
    rows = {r["state"]: r for r in (s or {}).get("rows", [])}
    check("rule_grad: the same with grad-check tensors: S1 differs from S0 in all 16 codes, exit 3",
          st == 3 and rows.get("S1", {}).get("differ_from_S0") == 16, f"exit {st}: S1 row {rows.get('S1')}")

    st, so, se, out, s = ladder(tree, [int_run(tree, "S0", C0, 0, grad=False),
                                       int_run(tree, "S1", doubles, 1, grad=False)], "all_pass")
    check("all_pass: same release codes at extra bits 1, no grad check, no float arm: exit 0",
          st == 0 and s and all(r["passes"] for r in s["rows"]), f"exit {st}: {se.strip()[-300:]} {s}")

    st, so, se, out, s = ladder(tree, [s0, dict(name="S2", args=dict(arm="int"), arms={}, error="out of memory")],
                                "failed_run")
    check("failed_run: a failed run of the sweep is named, exit 3", st == 3 and s and s.get("failed_runs") == ["S2"]
          and "S2" in se, f"exit {st}: {se.strip()[-300:]}")

    bad = int_run(tree, "S1", doubles, 1)
    bad["arms"]["int"]["sha256"] = "0" * 64
    st, so, se, out, s = ladder(tree, [s0, bad], "hash_differs")
    check("a master file that differs from its recorded hash: 2, nothing written", st == 2 and not out.exists()
          and "S1.int.master" in se, f"exit {st}: {se.strip()[-300:]}")
    nohash = fp_run(tree, C0)
    del nohash["arms"]["fp"]["sha256_master"]
    st, so, se, out, s = ladder(tree, [s0, nohash], "no_hash")
    check("a float arm without sha256_master: 2, nothing written", st == 2 and not out.exists(),
          f"exit {st}: {se.strip()[-300:]}")
    missing = dict(int_run(tree, "S3", C0, 0), name="S9")
    st, so, se, out, s = ladder(tree, [s0, missing], "missing")
    check("a missing trained file: 2, nothing written", st == 2 and not out.exists(), f"exit {st}: {se.strip()[-300:]}")

    both = dict(name="run1", args=dict(arm="both", extra_bits="1"), tensors=list(NAMES), arms=dict(
        int=dict(sha256=tree.save("run1", "int", "master", halves, 1)),
        fp=dict(sha256_master=tree.save("run1", "fp", "master", halves, 1))),
        compare=dict(exported_sha256=dict(int=tree.save("run1", "int", "exported", C0, 0),
                                          fp=tree.save("run1", "fp", "exported", C0, 0))))
    res = tree.root / "both.json"
    res.write_text(json.dumps(dict(runs=[both])))
    st, so, se = tree.run("--check", res, tree.root / "trained", "--model", tree.root / "model")
    check("--check: master and exported files of both arms match: 0", st == 0 and "4 files match" in so,
          f"exit {st}: {so.strip()[-200:]} {se.strip()[-300:]}")
    tree.save("run1", "fp", "exported", doubles, 0)
    st, so, se = tree.run("--check", res, tree.root / "trained", "--model", tree.root / "model")
    check("--check: an exported file that differs: 2", st == 2 and "run1.fp.exported" in se,
          f"exit {st}: {se.strip()[-300:]}")
    del both["compare"]
    res.write_text(json.dumps(dict(runs=[both])))
    st, so, se = tree.run("--check", res, tree.root / "trained", "--model", tree.root / "model")
    check("--check: no compare.exported_sha256 recorded: 2", st == 2 and "exported_sha256" in se,
          f"exit {st}: {se.strip()[-300:]}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tool", type=Path, default=REPO / "tools" / "state_ladder.py")
    a = p.parse_args()
    if not a.tool.is_file():
        print(f"state_ladder_cases: --tool {a.tool}: no such file", file=sys.stderr)
        return 2
    try:
        import numpy as np
    except ModuleNotFoundError:
        print("state_ladder_cases: needs numpy (run it with a Python that has it)", file=sys.stderr)
        return 2
    sys.path.insert(0, str(STANDIN))
    import safetensors.torch as st
    tree = Tree(a.tool, np, st)
    try:
        cases(tree)
    finally:
        tree.free()
    failed = results.count(False)
    if failed:
        print(f"state_ladder_cases: {failed} of {len(results)} failed")
        return 1
    print(f"state_ladder_cases: all {len(results)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
