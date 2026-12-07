#!/usr/bin/env python3
"""Checks tools/determinism.py's core settings, its comparison and its exit statuses without torch, on the
stand-ins of standin.py (this folder; README.md).

  python3 tests/tools/diagnostics/check_determinism_settings.py [--results DIR] [--tool FILE]

--results DIR: the determinism results to read (default: results/determinism of this repository). They are only
read; nothing under DIR is written.
--tool FILE: the determinism.py to check (default: tools/determinism.py of this repository), e.g. an earlier
commit's copy, to see which checks fail there. A check that raises counts as failed.

Checks:
  - legacy is intft/core.py's LEGACY and f24-g32 its DEFAULTS (read from core.py's text), with every other core
    option explicit (norm rows automatic, attention int64, prefix reuse on), not IntLM's keyword defaults;
  - every run recorded in DIR gets, from parse_setting of its setting name, the core options and state it was
    recorded with (both read by intft/flags.py's normalise), so the recorded hashes stay under the same names;
  - parse_setting refuses an unknown base or modifier and a fraction the flags cannot give, with status 2;
  - main refuses a bad setting, a bad --betas and a cuda pair without CUDA with status 2, before writing --out;
    an error outside the runs (here: the stand-in transformers has no Llama model) gives status 1 and no --out;
  - compare(): a record of DIR against itself, and against a copy whose runs carry this revision's explicit
    options and its core revision, has no difference (the revision is a note); core options or a state that
    differ between runs of one setting name are a difference;
  - exit_status(): a difference or no finished run is 1 even beside runs that raised; runs that raised beside
    equal finished ones are 3; else 0.
What needs torch and is not checked here: the runs themselves (the tiny models, IntLM, the hashes).
Exit status: 0 every check passed; 1 a check failed (each failure is printed); 2 a file it needs is missing.
"""
import argparse
import contextlib
import copy
import io
import json
import runpy
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import standin  # noqa: E402

failures = []


def check(ok, message):
    if not ok:
        failures.append(message)
        print(f"FAIL {message}")


def guarded(fn, *args):
    """fn(*args); an exception is a failed check (with its last line), and the other checks go on."""
    try:
        return fn(*args)
    except Exception as error:  # noqa: BLE001
        check(False, f"{fn.__name__} raised {type(error).__name__}: {error}")
        return None


def status_of(fn, *args):
    """(exit status, stdout, stderr) of fn(*args), which is expected to call sys.exit."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            fn(*args)
            code = "returned"
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) or e.code is None else f"message {e.code!r}"
    return code, out.getvalue(), err.getvalue()


def check_defaults(det, ns):
    core = ns.intft.core
    rest = dict(norm_rows=None, attn="int64", prefix=True)
    legacy, f24 = det.parse_setting("legacy"), det.parse_setting("f24-g32")
    check(legacy == dict(core.LEGACY, **rest), f"legacy is {legacy}, not core.LEGACY {core.LEGACY} with {rest}")
    check(f24 == dict(core.DEFAULTS, **rest), f"f24-g32 is {f24}, not core.DEFAULTS {core.DEFAULTS} with {rest}")
    check(core.LEGACY == ns.flags.LEGACY and core.DEFAULTS == ns.flags.DEFAULTS,
          "intft/core.py's LEGACY or DEFAULTS differ from intft/flags.py's")
    for name, want in [("f20", dict(core.DEFAULTS, frac=20, res_frac=28)), ("g0", dict(core.DEFAULTS, grad_bits=None)),
                       ("f16-g24", dict(core.DEFAULTS, frac=16, res_frac=24, grad_bits=24))]:
        got = det.parse_setting(name)
        check(got == dict(want, **rest), f"{name} is {got}, expected {dict(want, **rest)}")
    mods = det.parse_setting("legacy+attn-f64+no-prefix+rows-on+act32+mom16")
    check(mods == dict(core.LEGACY, norm_rows=True, attn="f64", prefix=False, state=dict(act=32, mom=16)),
          f"legacy with every modifier is {mods}")


def check_records(det, flags, results):
    files = sorted(results.glob("*.json"))
    check(files, f"no result file in {results}")
    n = 0
    for f in files:
        rec = json.loads(f.read_text())
        for r in rec.get("runs", []):
            kw = det.parse_setting(r["setting"])
            state = kw.pop("state", None)
            want = (flags.normalise(kw), state)
            try:
                got = det.recorded_options(r)
            except ValueError as error:
                check(False, f"{f.name} {r['setting']}: recorded options unreadable: {error}")
                continue
            check(got == want, f"{f.name} {r['setting']}: recorded {got}, parse_setting gives {want}")
            n += 1
    check(n > 0, f"no run recorded in {results}")
    return n


def check_refusals(det, tmp):
    for bad in ("f24-x", "legacy+bogus", "f40", "g8", "h24"):
        code, _, err = status_of(det.parse_setting, bad)
        check(code == 2 and "--settings" in err, f"parse_setting({bad!r}): status {code}, stderr {err.strip()!r}")
    for args in (["--settings", "legacy,bogus"], ["--betas", "1"], ["--betas", "a,b"], ["--pairs", "cuda:int8"]):
        out = tmp / "refused.json"
        saved = sys.argv
        sys.argv = ["determinism.py", "--out", str(out), *args]
        try:
            code, _, err = status_of(det.main)
        finally:
            sys.argv = saved
        check(code == 2 and not out.exists(), f"main {' '.join(args)}: status {code}, wrote {out.exists()}, "
                                              f"stderr {err.strip()[-200:]!r}")


def check_error_outside_runs(tool, tmp):
    out = tmp / "error.json"
    saved = sys.argv
    sys.argv = [str(tool), "--out", str(out), "--settings", "legacy"]
    try:
        code, _, err = status_of(runpy.run_path, str(tool), None, "__main__")
    finally:
        sys.argv = saved
    last = err.strip().splitlines()[-1] if err.strip() else ""
    check(code == 1 and not out.exists() and "LlamaForCausalLM" in last,
          f"an error outside the runs: status {code}, wrote {out.exists()}, last stderr line {last!r}")


def check_compare(det, results):
    files = sorted(results.glob("*.json"))
    if not files:
        return                                          # check_records has failed already
    f = files[0]
    old = json.loads(f.read_text())
    res = det.compare(old, copy.deepcopy(old))
    check(not res["differences"] and res["settings_compared"], f"{f.name} against itself: {res['differences']}")
    new = copy.deepcopy(old)
    new["core_revision"] = 8
    for r in new["runs"]:
        kw = det.parse_setting(r["setting"])
        r["core_options"] = dict(kw, state=kw.pop("state", None))
        r.setdefault("describe", {})["core_revision"] = 8
    res = det.compare(new, old, allow_core=True)
    check(not res["differences"], f"{f.name} with explicit options against the record: {res['differences']}")
    check(any(n.startswith("core_revision 8 here, before 8 there") for n in res["notes"]),
          f"core revision not a note: {res['notes']}")
    changed = copy.deepcopy(new)
    run = next(r for r in changed["runs"] if "sha256" in r)
    run["core_options"]["frac"] = 20
    res = det.compare(changed, old, allow_core=True)
    check(any("core options or state differ" in d and d.startswith(run["setting"]) for d in res["differences"]),
          f"a changed frac is not a difference: {res['differences']}")
    changed = copy.deepcopy(old)
    run = next(r for r in changed["runs"] if "sha256" in r)
    run["core_options"] = dict(run.get("core_options") or {}, state={"act": 16})
    res = det.compare(old, changed)
    check(any("core options or state differ" in d for d in res["differences"]),
          f"a changed state is not a difference: {res['differences']}")


def check_exit_status(det):
    for args, want in [((False, False, True), 0), ((True, False, True), 1), ((False, True, True), 3),
                       ((True, True, True), 1), ((False, True, False), 1), ((False, False, False), 1)]:
        got = det.exit_status(*args)
        check(got == want, f"exit_status(differs, raised, any_finished={args}) is {got}, expected {want}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", type=Path, default=standin.REPO / "results" / "determinism")
    p.add_argument("--tool", type=Path, default=standin.REPO / "tools" / "determinism.py")
    a = p.parse_args()
    missing = [str(x) for x in (a.tool, standin.REPO / "intft" / "flags.py", standin.REPO / "intft" / "core.py",
                                standin.REPO / "finetune.py", a.results) if not x.exists()]
    if missing:
        print(f"check_determinism_settings: missing {', '.join(missing)}", file=sys.stderr)
        return 2
    ns = standin.install()
    det = standin.load_tool(a.tool, "diagnostics_determinism")
    n = guarded(check_records, det, ns.flags, a.results) or 0
    guarded(check_defaults, det, ns)
    with tempfile.TemporaryDirectory() as tmp:
        guarded(check_refusals, det, Path(tmp))
        guarded(check_error_outside_runs, a.tool, Path(tmp))
    guarded(check_compare, det, a.results)
    guarded(check_exit_status, det)
    if failures:
        print(f"check_determinism_settings: {len(failures)} failed")
        return 1
    print(f"check_determinism_settings: all passed ({n} recorded runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
