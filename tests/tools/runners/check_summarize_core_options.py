"""Checks of tools/summarize_core_options.py on the committed folders of tools/core_options_check.sh (standard
library only: no PyTorch, GPU or model; the committed folders are only read).

  python3 -B tests/tools/runners/check_summarize_core_options.py        (from anywhere)

What is checked:
  - every committed folder the script made (and the older core-v2 folders) is still read, exit status 0;
  - core-v7-first: the entries without flags ("default" there) are named the legacy setting with the old default
    hash 91937f38..., the f24-g32 entries are named "default" (revision 8's defaults); phase b's --check verdict
    with core_options_check.sh's EXPECT passes (0), with a wrong expected hash fails (3);
  - refused input (2): a bare SHA256 as EXPECT, an entry that is not SETTING=SHA256, --check with --write, a name
    that is not a word, no such folder;
  - tail-mass: --write on a copy of its tail.*.json (in a new folder of TMPDIR) renders tail.md byte for byte as
    committed; the copy is deleted afterwards (the files it made, then the folder);
  - --ladder: results/state-ladder against itself is all equal (0);
  - records made in a new folder of TMPDIR (deleted afterwards, the files it made, then the folder): a regression
    with grad_bits 0 (the flags' "--grad-bits 0") is the legacy setting; a default-setting regression shows its
    core revision next to "default" ("default, core revision 8"), one without a recorded revision "default,
    before revision 8"; a check record whose float64 reference was skipped (refs_skipped, check_core.py's exit 3)
    and tail_mass.py's skip record (refs_skipped, bits {}) are failed (3), named in "failed", and tail.md shows
    the skip.
Output: "ok NAME" or "FAIL NAME: why"; last line "check_summarize_core_options: all N passed" or "F of N failed".
Exit status: 0 every check passed; 1 a check failed.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
TOOL = REPO / "tools" / "summarize_core_options.py"
LEGACY = "91937f3826e6eaac9fa9cedc643bed17251480b5acde546cf0229fd388cdb1ab"
DEFAULT_SEEN = "91f7795bdfc159589d005ad1995460a732bf7c050caf713a5043053174a0579c"   # core-v7-first, rev8-smoke
EXPECT = f"legacy={LEGACY}|default="                                  # tools/core_options_check.sh's default
FOLDERS = ("core-v2-regression", "core-v2.1-regression", "core-v4-first", "core-v5-first", "core-v5-fp64",
           "core-v6-first", "core-v6-fp64", "core-v7-first", "core-v7-fp64", "cost-first", "cost-states",
           "tail-mass", "tools-check")
results = []


def tool(*args):
    """(exit status, stdout, stderr) of summarize_core_options.py run from the repo root without bytecode."""
    p = subprocess.run([sys.executable, "-B", str(TOOL), *map(str, args)], cwd=REPO, capture_output=True,
                       text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    return p.returncode, p.stdout, p.stderr


def check(name, ok, why=""):
    results.append(ok)
    print(f"ok   {name}" if ok else f"FAIL {name}: {why}")


def regression_record(options, describe):
    arm = dict(sha256=LEGACY, core_options=options, seconds_per_step=0.5, history=[dict(loss=1.0)])
    if describe is not None:
        arm["describe"] = describe
    return dict(runs=[dict(name="r", args=dict(arm="int"), arms=dict(int=arm))])


def made_records():
    """The cases on records written into a new folder of TMPDIR (module docstring)."""
    legacy0 = dict(frac=16, res_frac=16, grad_bits=0, norm_rows=None, attn="int64", prefix=True)
    default = dict(frac=24, res_frac=32, grad_bits=32, norm_rows=None, attn="int64", prefix=True)
    files = {"regression-zero/results.json": regression_record(legacy0, dict(core_revision=8)),
             "regression-rev8/results.json": regression_record(default, dict(core_revision=8)),
             "check.smol135.default.json": dict(model="smol135", core_options=default, describe=dict(core_revision=8),
                                                refs_skipped=dict(fp64xn="rotary: no module of the default type")),
             "tail.smol135.json": dict(model="smol135", data="capital_edit.json", fp_dtype="float64x", float64x=None,
                                       refs_skipped=dict(float64x="norm: not patched"), batch=[4, 16], rows=40,
                                       vocabulary=49152, hidden=576, bits={})}
    old = {"regression-old/results.json": regression_record(default, dict(frac=24))}
    tmp = Path(tempfile.mkdtemp(prefix="summarize-core-options."))
    made = []
    try:
        for name, data in {**files, **old}.items():
            f = tmp / name
            if not f.parent.is_dir():
                f.parent.mkdir()
                made.append(f.parent)
            f.write_text(json.dumps(data))
            made.append(f)
        st, out, err = tool(tmp, "--check", "zero", "--expect", f"legacy={LEGACY}")
        check("a regression with grad_bits 0 is the legacy setting", st == 0 and "legacy (--legacy)" in out
              and "as expected" in out, f"exit {st}: {out}{err}")
        st, out, err = tool(tmp, "--check", "rev8")
        st2, out2, err2 = tool(tmp, "--check", "old")
        check("the core revision is shown next to default", "default, core revision 8 (--frac 24" in out
              and "default, before revision 8 (--frac 24" in out2, f"exit {st}, {st2}: {out}{err}{out2}{err2}")
        for f in ("regression-rev8/results.json", "regression-old/results.json"):
            (tmp / f).unlink()
            made.remove(tmp / f)
        made += [tmp / "tail.md", tmp / "summary.json"]
        st, out, err = tool(tmp, "--write")
        failed = json.loads(out).get("failed", []) if st in (0, 3) and out.startswith("{") else None
        check("a skipped float64 reference in a check record or tail record fails (3) and is named",
              st == 3 and failed == ["check.smol135.default.json", "tail.smol135.json"], f"exit {st}: {failed} {err}")
        md = (tmp / "tail.md").read_text() if (tmp / "tail.md").is_file() else ""
        check("tail.md shows the skipped tail record", "| smol135 | float64x | 40 | 49,152 | skipped: norm: not "
              "patched |" in md, f"tail.md: {md[-300:]!r}")
    finally:
        for f in reversed(made):
            if f.is_file():
                f.unlink()
            elif f.is_dir():
                f.rmdir()
        tmp.rmdir()


def main():
    for folder in FOLDERS:
        st, _, err = tool(f"results/{folder}")
        check(f"reads results/{folder}", st == 0, f"exit {st}: {err.strip()[-300:]}")

    st, out, err = tool("results/core-v7-first")
    regs = json.loads(out)["regression"] if st == 0 else {}
    named = {n: (r.get("setting_name"), r.get("sha256")) for n, r in regs.items()}
    check("core-v7-first: the entry without flags is legacy, 91937f38...", named.get("default") == ("legacy", LEGACY),
          f"{named.get('default')}")
    f24 = {n: v for n, v in named.items() if n.startswith("f24-g32")}
    check("core-v7-first: the f24-g32 entries are named default", bool(f24) and
          all(v == ("default", DEFAULT_SEEN) for v in f24.values()), f"{f24}")

    names = ["default", "attn-f64", "no-prefix", "f24-g32-int8", "f24-g32-attn-f64", "f24-g32-no-prefix"]
    st, out, err = tool("results/core-v7-first", "--check", *names, "--expect", EXPECT)
    check("core-v7-first --check with the default EXPECT passes", st == 0 and "legacy (--legacy)" in out
          and "as expected" in out and "no expectation" in out, f"exit {st}: {out}{err}")
    st, out, err = tool("results/core-v7-first", "--check", *names, "--expect", f"legacy={DEFAULT_SEEN}")
    check("core-v7-first --check with a wrong legacy hash fails (3)", st == 3, f"exit {st}: {out}{err}")

    for label, args in (("a bare SHA256", ("results/core-v7-first", "--expect", LEGACY)),
                        ("an entry without a hash form", ("results/core-v7-first", "--expect", "legacy=abc")),
                        ("--check with --write", ("results/core-v7-first", "--check", "default", "--write")),
                        ("a name that is not a word", ("results/core-v7-first", "--check", "../x")),
                        ("no such folder", ("results/no-such-folder",))):
        st, out, err = tool(*args)
        check(f"refuses {label} (2)", st == 2, f"exit {st}: {err.strip()[-300:]}")

    src = REPO / "results" / "tail-mass"
    tmp = Path(tempfile.mkdtemp(prefix="summarize-core-options."))
    made = []
    try:
        for f in sorted(src.glob("tail.*.json")):
            (tmp / f.name).write_bytes(f.read_bytes())
            made.append(tmp / f.name)
        made += [tmp / "tail.md", tmp / "summary.json"]
        st, _, err = tool(tmp, "--write")
        same = (tmp / "tail.md").is_file() and (tmp / "tail.md").read_bytes() == (src / "tail.md").read_bytes()
        check("tail-mass: --write on a copy renders tail.md as committed", st == 0 and same, f"exit {st}: {err}")
    finally:
        for f in made:
            if f.is_file():
                f.unlink()
        tmp.rmdir()

    ref = "results/state-ladder/results.json"
    st, out, err = tool("--ladder", ref, ref)
    check("--ladder: results/state-ladder against itself is all equal", st == 0 and json.loads(out)["all_equal"],
          f"exit {st}: {err}")

    made_records()

    failed = results.count(False)
    if failed:
        print(f"check_summarize_core_options: {failed} of {len(results)} failed")
        return 1
    print(f"check_summarize_core_options: all {len(results)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
