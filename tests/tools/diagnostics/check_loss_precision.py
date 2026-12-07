#!/usr/bin/env python3
"""Checks that tools/loss_precision.py takes the core flags and records the options and describe() it ran with,
builds its exact float64 reference only through intft/floatref.py (recorded as skipped with status 3 where
floatref refuses the model), never calls transformers' own double exact, and names in its header every committed
file it produced with a command that reproduces it with --legacy. Runs without torch, on the stand-ins of
standin.py (this folder).

  python3 tests/tools/diagnostics/check_loss_precision.py [--tool FILE]

--tool FILE: the copy of loss_precision.py to check (default: tools/loss_precision.py of this repository), e.g.
an earlier commit's (git show core-revision-7:tools/loss_precision.py), to see which checks fail there.

The tool's passes need torch. The check replaces them (answer_rows, forward, int_pass, score) with functions that
return the state of the stand-in model each pass ran on (standin.py's docstring), so what is checked is the model
a source was computed on and the name it is given, not a number. Checks:
  - core flags: --legacy and the defaults are accepted; the integer model is built with flags.core_options, and
    the JSON holds those options (every key) and the model's describe(); --legacy with --frac, and a --res-frac
    below --frac, are refused with status 2 and nothing written;
  - per model of check_float_refs.py's list (supported, no rotary module, rope llama3, a LayerNorm, eager
    attention): fp32 ran on the float32 model, fp64 on model.double() with nothing patched, float64x only where
    floatref built the reference and on a model its name allows; where floatref refuses, the JSON is written
    with float64x None and refs_skipped {"float64x": "<part>: <reason>"}, status 3; status 0 otherwise;
  - the JSON describes every source it scored; the one that is transformers' own double says so and says it is
    not exact;
  - the header names every committed *loss_precision*.json under results/ (git ls-files) and under each a
    command of tools/loss_precision.py with --legacy whose --out ends with that file's name.
Exit status: 0 every check passed; 1 a check failed (each failure is printed); 2 a file it needs is missing.
"""
import argparse
import ast
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import standin  # noqa: E402
from check_float_refs import ALLOWED, MODELS, PART  # noqa: E402  (one list of models and of what a name needs)

failures = []


def check(ok, what):
    if not ok:
        failures.append(what)
        print(f"FAIL {what}", flush=True)
    return ok


def run_main(mod, argv):
    """mod.main() with sys.argv = argv: (exit status, stderr)."""
    old, sys.argv = sys.argv, [str(a) for a in argv]
    err = io.StringIO()
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            try:
                code = mod.main()
            except SystemExit as e:
                code = e.code
    finally:
        sys.argv = old
    if code is None:
        code = 0
    if isinstance(code, str):           # SystemExit("message"): Python exits 1
        code = 1
    return code, err.getvalue()


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def stub(lp, ns, seen):
    """Replace the passes that need torch; seen collects the options the integer model was built with."""
    ns.ft.fp_loss = lambda m, ids, labels: 1.0

    def answer_rows(ctx):
        ids, labels = ctx["batch"]
        return dict(ids=ids, labels=labels, rows=None, target=None, shape=ids.shape, tokens=2)

    def int_pass(ilm, batch):
        seen.append(dict(ilm.options))
        return "int", 1.0

    lp.answer_rows = answer_rows
    lp.forward = lambda m, batch: m.state()
    lp.int_pass = int_pass
    lp.score = lambda logits, batch, top, tok: {"states": logits}


def check_flags(lp, ns, tmp):
    keys = set(ns.flags.KEYS)
    for i, (argv, frac) in enumerate(((["--legacy"], 16), ([], 24))):
        seen = []
        stub(lp, ns, seen)
        out = tmp / f"flags.{i}.json"
        what = f"loss_precision.py {' '.join(argv) or '(defaults)'}"
        try:
            code, err = run_main(lp, ["loss_precision.py", "--model", tmp / "m", "--out", out] + argv)
        except Exception:  # noqa: BLE001
            check(False, f"{what}: raised\n{traceback.format_exc()}")
            continue
        rec = read(out)
        if not check(code == 0 and rec is not None, f"{what}: exit status {code}, JSON {rec is not None}: {err}"):
            continue
        opts = rec.get("core_options")
        check(isinstance(opts, dict) and set(opts) == keys and opts.get("frac") == frac,
              f"{what}: core_options {opts!r}, expected every key of flags.KEYS with frac {frac}")
        check(seen == [opts], f"{what}: the integer model was built with {seen}, the JSON records {opts!r}")
        d = rec.get("describe")
        check(isinstance(d, dict) and "core_revision" in d and d.get("activation_fraction_bits") == frac,
              f"{what}: describe {d!r}")
    for i, argv in enumerate((["--legacy", "--frac", "24"], ["--frac", "24", "--res-frac", "20"])):
        out = tmp / f"refused.{i}.json"
        try:
            code, err = run_main(lp, ["loss_precision.py", "--model", tmp / "m", "--out", out] + argv)
        except Exception:  # noqa: BLE001
            check(False, f"loss_precision.py {' '.join(argv)}: raised\n{traceback.format_exc()}")
            continue
        check(code == 2 and not out.exists() and "--frac" in err,
              f"loss_precision.py {' '.join(argv)}: exit status {code}, written {out.exists()}, expected 2, "
              f"nothing written and a message naming --frac: {err.strip()[-200:]!r}")


def check_models(lp, ns, tmp):
    for i, (model, kw) in enumerate(MODELS.items()):
        stub(lp, ns, [])
        ns.next_model = lambda kw=kw: standin.model(**kw)
        out = tmp / f"model.{i}.json"
        what = f"loss_precision.py, {model}"
        try:
            code, err = run_main(lp, ["loss_precision.py", "--model", tmp / "m", "--out", out, "--legacy"])
        except Exception:  # noqa: BLE001
            check(False, f"{what}: raised\n{traceback.format_exc()}")
            continue
        finally:
            ns.next_model = standin.model
        part = PART[model]
        want = 0 if part is None else 3
        rec = read(out)
        check(code == want, f"{what}: exit status {code}, expected {want}: {err.strip()[-300:]}")
        if not check(rec is not None, f"{what}: no JSON written"):
            continue
        states = {k: v for k, v in (rec.get("states") or {}).items() if k != "int"}
        expect = {"fp32", "fp64"} | ({"float64x"} if part is None else set())
        check(set(states) == expect, f"{what}: scored {sorted(states)}, expected {sorted(expect)}")
        for name, s in states.items():
            check(name in ALLOWED and ALLOWED[name](s), f"{what}: {name} ran on a model its name does not allow: {s}")
        skipped = rec.get("refs_skipped") or {}
        if part is None:
            check(not skipped and (rec.get("float64x") or {}).get("rotary", {}).get("covered"),
                  f"{what}: refs_skipped {skipped}, float64x {rec.get('float64x')!r}")
        else:
            why = skipped.get("float64x")
            check(set(skipped) == {"float64x"} and isinstance(why, str) and why.startswith(part + ": ")
                  and len(why) > len(part) + 2 and "float64x" in rec and rec["float64x"] is None,
                  f"{what}: refs_skipped {skipped}, float64x {rec.get('float64x', 'missing')!r}")
        sources = rec.get("sources") or {}
        check(set(states) | {"int"} <= set(sources), f"{what}: sources described {sorted(sources)}")
        fp64 = str(sources.get("fp64", ""))
        check("transformers" in fp64 and "not exact" in fp64,
              f"{what}: fp64 (transformers' own double) is not described as such and as not exact: {fp64!r}")


def committed():
    try:
        names = subprocess.run(["git", "-C", str(standin.REPO), "ls-files", "results/*loss_precision*.json"],
                               capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        names = [str(p.relative_to(standin.REPO)) for p in sorted((standin.REPO / "results").rglob(
            "*loss_precision*.json"))]
    return names


def check_header(path):
    try:
        doc = ast.get_docstring(ast.parse(path.read_text())) or ""
    except SyntaxError as e:
        check(False, f"{path}: {e}")
        doc = ""
    lines = [ln.strip() for ln in doc.splitlines()]
    files = committed()
    check(files, "no committed loss_precision JSON found under results/ (git ls-files)")
    for f in files:
        at = [i for i, ln in enumerate(lines) if ln == f or ln.startswith(f + " ") or ln.startswith(f + ":")]
        if not check(at, f"header: {f} is not named on a line of its own"):
            continue
        command, i = "", at[0] + 1
        while i < len(lines) and lines[i] and not command:
            if "loss_precision.py" in lines[i]:
                command = lines[i]
                while command.endswith("\\") and i + 1 < len(lines):
                    i += 1
                    command = command[:-1] + " " + lines[i]
            i += 1
        words = command.split()
        out = words[words.index("--out") + 1] if "--out" in words[:-1] else ""
        check(command and "--legacy" in words and out.endswith("/" + Path(f).name),
              f"header: under {f}, no command of loss_precision.py with --legacy and --out .../{Path(f).name}: "
              f"{command!r}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tool", type=Path, default=standin.REPO / "tools" / "loss_precision.py")
    a = p.parse_args()
    missing = [str(f) for f in (a.tool, standin.REPO / "intft" / "floatref.py", standin.REPO / "intft" / "flags.py",
                                standin.REPO / "finetune.py") if not f.is_file()]
    if missing:
        print(f"check_loss_precision: missing {', '.join(missing)}", file=sys.stderr)
        return 2
    ns = standin.install()
    check_header(a.tool)
    try:
        lp = standin.load_tool(a.tool, "diagnostics_loss_precision")
    except Exception:  # noqa: BLE001
        check(False, f"{a.tool.name} does not load on the stand-ins:\n{traceback.format_exc()}")
        lp = None
    if lp is not None:
        with tempfile.TemporaryDirectory() as tmp:
            check_flags(lp, ns, Path(tmp))
            check_models(lp, ns, Path(tmp))
    if failures:
        print(f"check_loss_precision: {len(failures)} failed")
        return 1
    print("check_loss_precision: all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
