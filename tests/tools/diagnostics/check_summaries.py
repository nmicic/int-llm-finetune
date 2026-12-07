#!/usr/bin/env python3
"""Checks how tools/compare_checks.py, summarize_cost.py, summarize_text.py and summarize_refs.py read the core
options and describe() of a record, and their exit statuses, on small records written to a temporary folder (and
copies of a few committed ones, only read). Standard library only; each tool runs as its own process
(python3 -B), so its exit status is the one a caller sees.

  python3 tests/tools/diagnostics/check_summaries.py [--tools DIR]

--tools DIR: the folder holding the four tools (default: tools/ of this repository), e.g. a copy of an earlier
commit's files, to see which checks fail there. The tools read intft/flags.py and finetune.py of this repository
(a copy elsewhere reads those next to its own folder's parent, so give a copy laid out as tools/ and intft/).

Checks:
  compare_checks.py
    - a file without core options and one with the first results' options written out are comparable; so are
      grad_bits 0 and None;
    - a revision 8 file with the first results' arithmetic and a file from before revision 8 with it are
      comparable, and the revision is a note;
    - at f24-g32 the same pair is not comparable: the loss differs (revision 8: rows sum to zero, 42 probability
      bits; before: not, bits not recorded);
    - a describe() that contradicts its core options, and a revision 8 record with option keys missing, are not
      comparable, the contradictions listed; a reference recorded as skipped is shown;
    - status 2 with nothing on stdout for an odd number of files, a missing file, a file that is not JSON and
      core options the flags cannot express; 0 otherwise;
    - --out FILE (its folder made) holds exactly what stdout gets, for one pair and for two, and no FILE.new is
      left; a pair that fails (status 1) leaves an existing FILE as it was; an odd number of files, --out without
      FILE or given twice, and --out naming a folder are refused (status 2, nothing printed or written);
  summarize_cost.py
    - the defaults it compares recorded args with include intft/flags.py's core-flag defaults;
    - the weight-bytes table shows the command line a memory_report.py file records (a copy of
      results/cost-first/memory.legacy.json with one added): absolute paths cut to their last component, "|"
      escaped, "not recorded" for a file without one, and no such row where no file records one;
    - status 2 for DIR not a directory and for a --plain that names no row, with nothing on stdout;
  summarize_text.py
    - the integer arm's core: the flags of its recorded options, describe()'s core_revision and
      loss_probability_fraction_bits ("-" where absent), --legacy "(none recorded)" without options, the
      contradictions with its describe(), and options the flags cannot give, in summary.md and summary.json;
    - status 2 and OUT not made for a wrong argument count and for WORK not a directory.
  summarize_refs.py
    - every check and probe file's section writes out the core options it records, grad_bits None as "no
      gradient bits" and res_frac None as "= frac", with the flags that give them (intft/flags.py's words), so a
      revision 7 record with frac 24, res_frac 32 and no gradient bits (copies of
      results/core-v7-fp64/check.tinyllama.f24.json and results/core-v5-fp64/probe.tinyllama.f24.json) does not
      read as today's defaults (results/core-v7-fp64/check.tinyllama.f24-g32.json); a record without options
      says so and gives --legacy.
Nothing here needs torch. Exit status: 0 every check passed; 1 a check failed (each failure is printed); 2 a file
it needs is missing.
"""
import argparse
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
failures = []

MEMORY = "results/cost-first/memory.legacy.json"         # a committed memory_report.py file, only read
FIRST = dict(frac=16, res_frac=16, norm_rows=None, attn="int64", prefix=True, grad_bits=None)
F24 = dict(frac=24, res_frac=32, norm_rows=None, attn="int64", prefix=True, grad_bits=32)
REF_FILES = ("results/core-v7-fp64/check.tinyllama.f24.json",        # committed records, only read
             "results/core-v7-fp64/check.tinyllama.f24-g32.json", "results/core-v5-fp64/probe.tinyllama.f24.json")


def check(ok, message):
    if not ok:
        failures.append(message)
        print(f"FAIL {message}")
    return ok


def run(tool, *args):
    """(status, stdout, stderr) of python3 -B tool args."""
    p = subprocess.run([sys.executable, "-B", str(tool), *map(str, args)], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def record(options, describe, **extra):
    """A tools/check_core.py JSON: same arguments and results unless changed; options None leaves them out."""
    c = dict(model="stand-in", train="all@1", gemm="int8", state="wide", batch_rows=0,
             base_fp={"capitals": ["Paris", "Rome"]}, grads={"w": dict(cos=0.5)}, build_seconds=1.0,
             describe=dict(describe))
    if options is not None:
        c["core_options"] = dict(options)
    c.update(extra)
    return c


def first_describe(revision):
    d = dict(activation_fraction_bits=16, residual_fraction_bits=16, gradient_bits=None, norm_shift_per_row=False,
             probability_fraction_bits=30, first_results_arithmetic=True)
    if revision:
        d.update(core_revision=revision, loss_probability_fraction_bits=30, loss_gradient_rows_sum_to_zero=False)
    return d


def f24_describe(revision):
    d = dict(activation_fraction_bits=24, residual_fraction_bits=32, gradient_bits=32, norm_shift_per_row=True,
             probability_fraction_bits=30, first_results_arithmetic=False)
    if revision:
        d.update(core_revision=revision, loss_probability_fraction_bits=42, loss_gradient_rows_sum_to_zero=True)
    return d


def compare(tool, tmp, new, ref):
    paths = []
    for side, c in (("new", new), ("ref", ref)):
        paths.append(tmp / f"compare.{side}.json")
        paths[-1].write_text(json.dumps(c))
    code, out, err = run(tool, *paths)
    try:
        return code, json.loads(out), err
    except ValueError:
        return code, None, err


def check_compare(tool, tmp):
    cases = [
        ("no options against the first results' options", record(None, first_describe(None)),
         record(FIRST, first_describe(None)), True),
        ("grad_bits 0 against None", record(dict(FIRST, grad_bits=0), first_describe(None)),
         record(FIRST, first_describe(None)), True),
        ("first results, revision 8 against before 8", record(FIRST, first_describe(8)),
         record(None, first_describe(None)), True),
        ("f24-g32, revision 8 against before 8", record(F24, f24_describe(8)), record(F24, f24_describe(None)), False),
        ("describe() contradicting the options", record(F24, first_describe(None)), record(F24, f24_describe(None)),
         False),
        ("revision 8 with option keys missing", record(dict(frac=24, res_frac=32, grad_bits=32), f24_describe(8)),
         record(F24, f24_describe(8)), False),
    ]
    for what, new, ref, comparable in cases:
        code, res, err = compare(tool, tmp, new, ref)
        if not check(code == 0 and res is not None, f"compare_checks, {what}: status {code}, stderr {err[-300:]!r}"):
            continue
        check(res.get("comparable") is comparable, f"compare_checks, {what}: comparable {res.get('comparable')}, "
                                                    f"expected {comparable}: {res.get('argument_differences')}")
        if what.startswith("first results, revision 8"):
            check(any("core_revision" in n for n in res.get("notes") or []), f"compare_checks, {what}: no note on "
                                                                              f"the revision: {res.get('notes')}")
        if what.startswith("f24-g32"):
            check("loss" in (res.get("argument_differences") or {}),
                  f"compare_checks, {what}: the loss is not a difference: {res.get('argument_differences')}")
        if what.startswith(("describe()", "revision 8 with")):
            check(bool(res.get("contradictions")), f"compare_checks, {what}: no contradiction listed")
    skipped = record(F24, f24_describe(8), refs_skipped={"fp64xn": "norms: a LayerNorm"})
    code, res, _ = compare(tool, tmp, skipped, record(F24, f24_describe(8)))
    check(code == 0 and res and (res.get("refs_skipped") or {}).get("new") == skipped["refs_skipped"],
          f"compare_checks: refs_skipped not shown: {res and res.get('refs_skipped')}")
    good = tmp / "compare.good.json"
    good.write_text(json.dumps(record(F24, f24_describe(8))))
    notjson = tmp / "compare.notjson.json"
    notjson.write_text("{not json")
    bad = tmp / "compare.frac40.json"
    bad.write_text(json.dumps(record(dict(F24, frac=40), f24_describe(8))))
    for what, args in (("no files", []), ("an odd number of files", [good]),
                       ("a missing file", [good, tmp / "missing.json"]), ("a file that is not JSON", [good, notjson]),
                       ("frac 40", [good, bad])):
        code, out, err = run(tool, *args)
        check(code == 2 and not out, f"compare_checks, {what}: status {code}, stdout {out[:100]!r}")


def check_compare_out(tool, tmp):
    """--out FILE: the same text as stdout, written to FILE.new and moved into place; FILE untouched on a failure."""
    good, other = tmp / "out.good.json", tmp / "out.other.json"
    good.write_text(json.dumps(record(F24, f24_describe(8))))
    other.write_text(json.dumps(record(FIRST, first_describe(8))))
    broken = tmp / "out.broken.json"                    # options readable, base_fp not a dict: compare() raises
    broken.write_text(json.dumps(record(F24, f24_describe(8), base_fp=["Paris"])))
    for what, pairs in (("one pair", [good, other]), ("two pairs", [good, other, other, good])):
        _, want, _ = run(tool, *pairs)
        dest = tmp / "out" / what.replace(" ", "-") / "compare.json"       # its folder is made
        code, out, err = run(tool, *pairs, "--out", dest)
        written = dest.read_text() if dest.is_file() else None
        check(code == 0 and written == want and out == want,
              f"compare_checks --out, {what}: status {code}, FILE {'equal to' if written == want else 'not'} the "
              f"stdout of the same pairs ({written and len(written)} against {len(want)} characters): {err[-200:]!r}")
        check(not dest.with_name(dest.name + ".new").exists(), f"compare_checks --out, {what}: FILE.new left")
    dest, old = tmp / "out.kept.json", "old\n"
    dest.write_text(old)
    code, _, err = run(tool, good, other, good, broken, "--out", dest)
    kept, left = dest.read_text() == old, dest.with_name(dest.name + ".new").exists()
    check(code == 1 and kept and not left,
          f"compare_checks --out, a pair that fails: status {code} (expected 1), FILE {'kept' if kept else 'replaced'}"
          f", FILE.new {'left' if left else 'absent'}: {err[-200:]!r}")
    (tmp / "out.dir").mkdir()
    dest = tmp / "out.refused.json"
    for what, args in (("an odd number of files", [good, "--out", dest]),
                       ("--out without FILE", [good, other, "--out"]),
                       ("--out twice", [good, other, "--out", dest, "--out", dest]),
                       ("--out naming a folder", [good, other, "--out", tmp / "out.dir"])):
        code, out, err = run(tool, *args)
        check(code == 2 and not out and not dest.exists() and not dest.with_name(dest.name + ".new").exists(),
              f"compare_checks --out, {what}: status {code} (expected 2), stdout {out[:80]!r}, written "
              f"{dest.exists()}")


def load_flags():
    spec = importlib.util.spec_from_file_location("diagnostics_flags", REPO / "intft" / "flags.py")
    flags = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flags)
    return flags


def check_cost(tool, tmp):
    spec = importlib.util.spec_from_file_location("diagnostics_summarize_cost", tool)
    cost = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cost)
    p = argparse.ArgumentParser()
    load_flags().add_core_flags(p)
    want = {k: str(v) for k, v in vars(p.parse_args([])).items()}
    got = cost.finetune_defaults()
    wrong = {k: (got.get(k), v) for k, v in want.items() if got.get(k) != v}
    check(not wrong, f"summarize_cost.finetune_defaults: core-flag defaults (got, flags give) {wrong}")
    empty = tmp / "cost-empty"
    empty.mkdir()
    for what, args in (("DIR not a directory", [tmp / "missing"]),
                       ("an unknown --plain", [empty, "--plain", "nosuch"])):
        code, out, err = run(tool, *args)
        check(code == 2 and not out, f"summarize_cost, {what}: status {code}, stdout {out[:100]!r}, "
                                     f"stderr {err.strip()[-200:]!r}")
    check(sorted(p.name for p in empty.iterdir()) == [], "summarize_cost wrote into the folder it refused")
    check_cost_command(tool, tmp)


def check_cost_command(tool, tmp):
    """The weight-bytes table shows memory_report.py's recorded command line: a row "command line" where a file
    records one ("not recorded" for the others), its absolute paths cut to their last component and a "|"
    escaped; no such row where no file records one."""
    base = json.loads((REPO / MEMORY).read_text())
    command = "tools/memory_report.py --model /models/host/TinyLlama --out 'results/new|dir/memory.a.json' --legacy"
    want = "`tools/memory_report.py --model TinyLlama --out 'results/new\\|dir/memory.a.json' --legacy`"
    for what, files, row in (("one file with a command", dict(a=dict(base, command=command), b=base),
                              f"| command line | {want} | not recorded |"),
                             ("no file with a command", dict(b=base), None)):
        work = tmp / f"cost-command-{len(files)}"
        work.mkdir()
        for name, rec in files.items():
            (work / f"memory.{name}.json").write_text(json.dumps(rec))
        code, out, err = run(tool, work)
        lines = [ln for ln in out.splitlines() if ln.startswith("| command line |")]
        check(code == 0 and lines == ([row] if row else []),
              f"summarize_cost, {what}: status {code}, command rows {lines}, expected {[row] if row else []}: "
              f"{err.strip()[-200:]!r}")


def text_arm(options, describe):
    """A finetune.py --text integer record with every key summarize_text.py reads."""
    a = dict(arm="int", model="stand-in", train="all@all", matrices=2, weights=10, extra_bits=7, lr_codes=1,
             deadzone_q8=0, windows=2, window_len=4, steps=2, tokens_per_step=8, predicted_per_step=6, text_bytes=100,
             text_sha256="0" * 64, text_tokens=40, trained_tokens=16, heldout_first_token=32, torch="stand-in",
             device="stand-in", history=[dict(step=1, loss=2.0), dict(step=2, loss=1.5)],
             heldout=[dict(step=0, loss=2.5), dict(step=2, loss=2.0)], seconds_per_step=1.0, first_step_seconds=2.0,
             tokens_per_second=8.0, peak_gpu_gib=1.0, sha256="1" * 64)
    if options is not None:
        a["core_options"] = dict(options)
    if describe is not None:
        a["describe"] = dict(describe)
    return a


def check_text(tool, tmp):
    cases = [
        ("f24-g32 before revision 8", text_arm(F24, f24_describe(None)),
         ["`--frac 24 --res-frac 32 --grad-bits 32`", "core_revision -", "loss_probability_fraction_bits -"]),
        ("f24-g32 at revision 8", text_arm(F24, f24_describe(8)),
         ["core_revision 8", "loss_probability_fraction_bits 42"]),
        ("no options, no describe()", text_arm(None, None), ["`--legacy` (none recorded)", "core_revision -"]),
        ("no options, an f24 describe()", text_arm(None, f24_describe(None)), ["contradicts them"]),
        ("frac 40", text_arm(dict(F24, frac=40), f24_describe(8)), ["cannot be read as flags"]),
    ]
    for i, (what, arm, wanted) in enumerate(cases):
        work, out = tmp / f"text{i}", tmp / f"text{i}.out"
        (work / "int").mkdir(parents=True)
        (work / "int" / "text.int.json").write_text(json.dumps(arm))
        code, _, err = run(tool, work, out)
        if not check(code == 0, f"summarize_text, {what}: status {code}, stderr {err.strip()[-300:]!r}"):
            continue
        md = (out / "summary.md").read_text()
        line = next((x for x in md.splitlines() if x.startswith("Integer core:")), "")
        missing = [w for w in wanted if w not in line]
        check(line and not missing, f"summarize_text, {what}: {missing} not in the core line {line!r}")
        core = json.loads((out / "summary.json").read_text()).get("integer_core") or {}
        check(core.get("describe", {}).get("core_revision") == (arm.get("describe") or {}).get("core_revision"),
              f"summarize_text, {what}: summary.json integer_core {core}")
    for what, args in (("no arguments", []), ("WORK not a directory", [tmp / "missing", tmp / "text.refused"]),
                       ("four arguments", [tmp, tmp / "text.refused", "label", "extra"])):
        code, _, _ = run(tool, *args)
        check(code == 2 and not (tmp / "text.refused").exists(), f"summarize_text, {what}: status {code}")


def check_refs(tool, tmp):
    """summarize_refs.py writes out the core options of each file's section (module docstring)."""
    work = tmp / "refs"
    work.mkdir()
    for f in REF_FILES:
        (work / Path(f).name).write_text((REPO / f).read_text())
    (work / "check.first.json").write_text(json.dumps(dict(train="all@1", core_options=dict(FIRST, res_frac=None))))
    (work / "check.none.json").write_text(json.dumps(dict(train="all@1")))
    gone = "grad_bits None (no gradient bits)"
    expect = {"check.tinyllama.f24.json": ([gone, "frac 24", "res_frac 32", "`--frac 24 --res-frac 32 --grad-bits 0`"],
                                           []),
              "probe.tinyllama.f24.json": ([gone, "frac 24", "res_frac 32", "`--frac 24 --res-frac 32 --grad-bits 0`"],
                                           []),
              "check.tinyllama.f24-g32.json": (["grad_bits 32", "`--frac 24 --res-frac 32 --grad-bits 32`"],
                                               ["no gradient bits"]),
              "check.first.json": ([gone, "frac 16", "res_frac None (= frac)", "`--legacy`"], []),
              "check.none.json": (["not recorded", "`--legacy`"], ["no gradient bits"])}
    code, out, err = run(tool, work)
    check(code == 0, f"summarize_refs: status {code}, expected 0: {err.strip()[-300:]!r}")
    sections = {}
    for block in out.split("\n### ")[1:]:
        name, _, body = block.partition("\n")
        sections[name.strip()] = [ln for ln in body.splitlines() if ln.startswith("Core options:")]
    for name, (want, not_want) in expect.items():
        lines = sections.get(name)
        if not check(lines is not None and len(lines) == 1,
                     f"summarize_refs, {name}: {'no section' if lines is None else lines}, expected one line "
                     f"'Core options: ...'"):
            continue
        missing = [w for w in want if w not in lines[0]]
        extra = [w for w in not_want if w in lines[0]]
        check(not missing and not extra,
              f"summarize_refs, {name}: {lines[0]!r} lacks {missing} or holds {extra}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tools", type=Path, default=REPO / "tools")
    a = p.parse_args()
    tools = {k: a.tools / f"{k}.py" for k in ("compare_checks", "summarize_cost", "summarize_text", "summarize_refs")}
    missing = [str(f) for f in [*tools.values(), REPO / "intft" / "flags.py"] if not f.is_file()]
    if missing:
        print(f"check_summaries: missing {', '.join(missing)}", file=sys.stderr)
        return 2
    steps = [("compare_checks", check_compare), ("compare_checks", check_compare_out), ("summarize_cost", check_cost),
             ("summarize_text", check_text), ("summarize_refs", check_refs)]
    with tempfile.TemporaryDirectory() as tmp:
        for k, step in steps:
            try:
                step(tools[k], Path(tmp))
            except Exception as e:  # noqa: BLE001
                check(False, f"{k}: the check raised {type(e).__name__}: {e}")
    if failures:
        print(f"check_summaries: {len(failures)} failed")
        return 1
    print("check_summaries: all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
