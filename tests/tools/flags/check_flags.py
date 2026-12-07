#!/usr/bin/env python3
"""Checks intft/flags.py, the integer core's command-line flags, without torch (python3, standard library).

  python3 tests/tools/flags/check_flags.py [--no-records]

Loads intft/flags.py by its path and checks:
  - the defaults (--frac 24 --res-frac 32 --grad-bits 32) and --legacy (16, 16, None), with --attn, --no-prefix;
  - every combination argparse must refuse with exit status 2: --legacy with --frac, --res-frac, --grad-bits or
    --norm-rows in either order (also as a sweep line after the command line), out-of-range values;
  - --grad-bits 0 (None), the --res-frac rule min(frac + 8, 32) whichever comes first, a later --frac;
  - a --res-frac below the --frac in effect (given or the default, in either order, also from a sweep line) is
    refused with exit status 2; only the values after the whole command line count;
  - the round trip core_options(parse(words(o))) == o over every combination of options the flags can give,
    except that the first results' values with norm_rows off (the same arithmetic as automatic at 16/16) give
    --legacy, whose parse has the same arithmetic;
  - words() of records without options (None, {}, partial dicts written before revision 8) and its refusals;
  - the module docstring says that tools/determinism.py records hold every core option from revision 8 on;
  - flags.DEFAULTS, flags.LEGACY and the "auto" rule against intft/core.py (read with ast, no torch);
  - that finetune.py takes add_core_flags and core_options from intft/flags.py (read with ast);
  - "python3 intft/flags.py words FILE.json [NAME]" on committed results of each shape it reads, and on records
    it must refuse (written to a temporary folder that is removed afterwards);
  - unless --no-records: every committed results/**/*.json that holds an integer setting gives words whose
    parse gives back the recorded options, and no record's describe() contradicts its options.
Nothing in results/ is written.
Exit status: 0 every check passed; 1 a check failed (each failure is printed); 2 a file it needs is missing.
"""
import argparse
import ast
import contextlib
import importlib.util
import io
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True                  # loading by path leaves no __pycache__ behind
REPO = Path(__file__).resolve().parents[3]
FLAGS_PY = REPO / "intft" / "flags.py"
CORE_PY = REPO / "intft" / "core.py"
FINETUNE_PY = REPO / "finetune.py"
DEFAULT = dict(frac=24, res_frac=32, norm_rows=None, attn="int64", prefix=True, grad_bits=32)
LEGACY = dict(frac=16, res_frac=16, norm_rows=None, attn="int64", prefix=True, grad_bits=None)
# Committed records of each shape flags.py reads: (arguments after "words", exit status, stdout, stderr part)
RECORDS = [
    (["results/core-v7-first/check.smol135.default.json"], 0, "--legacy", ""),          # check_core, top options
    (["results/core-v4-first/check.smol135.default.json"], 0, "--legacy", ""),          # norm_rows false at 16/16
    (["results/core-v4-first/regression-default/results.json"], 0, "--legacy", ""),     # the same, finetune.py
    (["results/models/phi3.check.json"], 0, "--legacy", ""),                            # check_core before options
    (["results/text-finetune-f24-g32/text.int.json"], 0, "--frac 24 --res-frac 32 --grad-bits 32", ""),
    (["results/precision-ladder/first-check/sweep/results.json"], 0, "--frac 24 --res-frac 32 --grad-bits 32", ""),
    (["results/precision-ladder/first/sweep/results.json", "legacy"], 0, "--legacy", ""),
    (["results/precision-ladder/first/sweep/results.json", "g32"], 0, "--frac 16 --res-frac 16 --grad-bits 32", ""),
    (["results/precision-ladder/first/sweep/results.json", "f24"], 0, "--frac 24 --res-frac 32 --grad-bits 0", ""),
    (["results/precision-ladder/first/sweep/results.json"], 2, "", "several different integer settings"),
    (["results/precision-ladder/first/sweep/results.json", "nosuch"], 2, "", "no integer setting named 'nosuch'"),
    (["results/models-smol17-full/smol17/results.json"], 0, "--legacy", ""),            # finetune before options
    (["results/determinism/gpu-host.tiny.json", "legacy+act32"], 0, "--legacy", "finetune.py --state act=32"),
    (["results/determinism/gpu-host.tiny.json", "f24-g32+attn-f64"], 0,
     "--frac 24 --res-frac 32 --grad-bits 32 --attn f64", ""),
    (["results/determinism/gpu-host.tiny.json"], 2, "", "give one NAME"),
    (["results/precision-ladder/first-check/fp64x/results.json"], 2, "", "no integer core setting"),   # float only
]
failures = []


def check(ok, what):
    if not ok:
        failures.append(what)
        print(f"FAIL {what}", flush=True)


def load_flags():
    spec = importlib.util.spec_from_file_location("intft_flags_under_test", FLAGS_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse(fl, argv):
    """(namespace or None, exit status or None, stderr) of a parser with only the core flags."""
    p = argparse.ArgumentParser(prog="finetune.py")
    fl.add_core_flags(p)
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            return p.parse_args(argv), None, err.getvalue()
    except SystemExit as e:
        return None, e.code, err.getvalue()


def options(fl, argv):
    ns, status, err = parse(fl, argv)
    if ns is None:
        failures.append(f"{argv}: refused ({status}): {err.strip()}")
        print(f"FAIL {argv}: refused ({status}): {err.strip()}", flush=True)
        return None
    return fl.core_options(ns)


def check_parsing(fl):
    check(options(fl, []) == DEFAULT, f"defaults: {options(fl, [])}")
    ns, _, _ = parse(fl, [])
    check(ns.legacy is False, "no --legacy: args.legacy is False")
    check(options(fl, ["--legacy"]) == LEGACY, f"--legacy: {options(fl, ['--legacy'])}")
    ns, _, _ = parse(fl, ["--legacy"])
    check(ns.legacy is True and str(ns.frac) == "16" and str(ns.res_frac) == "16" and ns.grad_bits is None,
          "--legacy: the recorded args hold frac 16, res_frac 16, grad_bits None and legacy True")
    check(options(fl, ["--legacy", "--legacy"]) == LEGACY, "--legacy twice")
    check(options(fl, ["--legacy", "--attn", "f64", "--no-prefix"]) == dict(LEGACY, attn="f64", prefix=False),
          "--legacy --attn f64 --no-prefix")
    check(options(fl, ["--attn", "f64", "--no-prefix", "--legacy"]) == dict(LEGACY, attn="f64", prefix=False),
          "--attn f64 --no-prefix --legacy")
    for flag in (["--frac", "16"], ["--res-frac", "16"], ["--grad-bits", "0"], ["--grad-bits", "32"],
                 ["--norm-rows"], ["--norm-rows", "on"], ["--norm-rows", "off"]):
        for argv in (["--legacy"] + flag, flag + ["--legacy"], ["--legacy", "--attn", "f64"] + flag):
            ns, status, err = parse(fl, argv)
            check(ns is None and status == 2 and "--legacy" in err and flag[0] in err,
                  f"{argv} must be refused with exit status 2 naming {flag[0]} and --legacy: {status} {err.strip()}")
    ns, status, err = parse(fl, ["--frac", "20", "--grad-bits", "0", "--legacy"])
    check(status == 2 and "--frac" in err and "--grad-bits" in err, f"--legacy after two flags names both: {err}")
    check(options(fl, ["--grad-bits", "0"]) == dict(DEFAULT, grad_bits=None), "--grad-bits 0 is None")
    for g in ("16", "40", "48"):
        check(options(fl, ["--grad-bits", g]) == dict(DEFAULT, grad_bits=int(g)), f"--grad-bits {g}")
    for bad in (["--grad-bits", "1"], ["--grad-bits", "15"], ["--grad-bits", "49"], ["--grad-bits", "-1"],
                ["--grad-bits", "x"], ["--frac", "7"], ["--frac", "27"], ["--frac", "2.5"], ["--res-frac", "7"],
                ["--res-frac", "33"], ["--norm-rows", "maybe"], ["--attn", "f32"]):
        ns, status, err = parse(fl, bad)
        check(ns is None and status == 2, f"{bad} must be refused with exit status 2: {status}")
    for argv, res in ((["--frac", "16"], 24), (["--frac", "8"], 16), (["--frac", "24"], 32), (["--frac", "26"], 32),
                      (["--frac", "20", "--res-frac", "22"], 22), (["--res-frac", "22", "--frac", "20"], 22),
                      (["--frac", "20", "--frac", "24"], 32), (["--res-frac", "30", "--frac", "16"], 30),
                      (["--frac", "16", "--res-frac", "16"], 16), (["--res-frac", "26", "--frac", "26"], 26),
                      (["--frac", "24", "--res-frac", "32", "--res-frac", "16", "--frac", "16"], 16)):
        o = options(fl, argv)
        check(o is not None and o["res_frac"] == res, f"{argv}: res_frac {o and o['res_frac']}, expected {res}")
    # a residual stream with fewer fractional bits than the activations: the core refuses it after loading the
    # model, so the flags refuse it at once, whatever the order (the values after the whole line count)
    for argv in (["--res-frac", "16"], ["--res-frac", "20"], ["--frac", "24", "--res-frac", "20"],
                 ["--res-frac", "20", "--frac", "24"], ["--frac", "20", "--res-frac", "19"],
                 ["--res-frac", "24", "--frac", "26"], ["--frac", "16", "--res-frac", "16", "--frac", "24"],
                 ["--attn", "f64", "--res-frac", "8"]):
        ns, status, err = parse(fl, argv)
        check(ns is None and status == 2 and "--res-frac" in err and "--frac" in err,
              f"{argv}: a --res-frac below --frac must be refused with exit status 2 naming both: {status} "
              f"{err.strip()[-160:]}")
    check(options(fl, ["--norm-rows"])["norm_rows"] is True, "bare --norm-rows is on")
    check(options(fl, ["--norm-rows", "off"])["norm_rows"] is False, "--norm-rows off")
    # finetune.py --sweep parses the command line followed by each line: a line overrides, --legacy conflicts
    check(options(fl, ["--frac", "20"] + ["--frac", "24"])["res_frac"] == 32, "sweep line --frac after --frac")
    check(options(fl, ["--attn", "f64"] + ["--legacy"]) == dict(LEGACY, attn="f64"), "sweep line --legacy")
    ns, status, _ = parse(fl, ["--legacy"] + ["--grad-bits", "32"])
    check(status == 2, "command line --legacy, sweep line --grad-bits 32: refused")
    p = argparse.ArgumentParser(prog="finetune.py")
    fl.add_core_flags(p)
    text = " ".join(p.format_help().split())
    check("default 24" in text and "default 32" in text and "--legacy" in text, "help names the defaults")


def effective(o):
    """The arithmetic of a dict of core options, written before or from revision 8: every key, res_frac None as
    frac, norm_rows as the core applies it (automatic: on unless frac and res_frac are both 16; intft/core.py)."""
    o = {**dict(LEGACY, res_frac=None), **{k: v for k, v in (o or {}).items() if k != "state"}}
    o["res_frac"] = o["frac"] if o["res_frac"] is None else o["res_frac"]
    if o["norm_rows"] is None:
        o["norm_rows"] = o["frac"] != 16 or o["res_frac"] != 16
    return o


def legacy_off(o):
    """The first results' values with norm_rows recorded off rather than automatic."""
    e = effective(o)
    return (e["frac"], e["res_frac"], e["grad_bits"], o.get("norm_rows")) == (16, 16, None, False)


def possible_options():
    for frac, grad, rows, attn, prefix in itertools.product((8, 12, 16, 20, 24, 26), (None, 16, 32, 48),
                                                           (None, True, False), ("int64", "f64"), (True, False)):
        for res in sorted({frac, min(frac + 8, 32), 32}):
            yield dict(frac=frac, res_frac=res, norm_rows=rows, attn=attn, prefix=prefix, grad_bits=grad)


def check_words(fl):
    n = 0
    for o in possible_options():
        w = fl.words(o)
        back = options(fl, w)
        check(back == o or legacy_off(o) and w[:1] == ["--legacy"] and back is not None
              and effective(back) == effective(o), f"round trip {o}: words {w} give {back}")
        n += 1
    check(n >= 700, f"round trip covered {n} settings")
    for o in (dict(LEGACY, norm_rows=False), dict(LEGACY, norm_rows=False, attn="f64", prefix=False)):
        w = fl.words(o)
        back = options(fl, w)
        check(w[:1] == ["--legacy"] and back is not None and effective(back) == effective(o),
              f"the first results' values with norm_rows off: words {w} give {back}, the same arithmetic as {o}")
    check(fl.words(DEFAULT) == ["--frac", "24", "--res-frac", "32", "--grad-bits", "32"], "words of the defaults")
    for o, expect in ((None, ["--legacy"]), ({}, ["--legacy"]), ({"state": None}, ["--legacy"]),
                      ({"state": {"act": 32}}, ["--legacy"]),
                      ({"attn": "f64", "state": None}, ["--legacy", "--attn", "f64"]),
                      (LEGACY, ["--legacy"]), (dict(LEGACY, res_frac=None), ["--legacy"]),
                      (dict(LEGACY, prefix=False), ["--legacy", "--no-prefix"]),
                      ({"frac": 24}, ["--frac", "24", "--res-frac", "24", "--grad-bits", "0"]),
                      ({"grad_bits": 32}, ["--frac", "16", "--res-frac", "16", "--grad-bits", "32"]),
                      (dict(LEGACY, norm_rows=False), ["--legacy"]),
                      (dict(LEGACY, norm_rows=False, res_frac=None), ["--legacy"]),
                      ({"norm_rows": False}, ["--legacy"]),
                      ({"norm_rows": False, "attn": "f64"}, ["--legacy", "--attn", "f64"]),
                      (dict(LEGACY, norm_rows=True), ["--frac", "16", "--res-frac", "16", "--grad-bits", "0",
                                                      "--norm-rows", "on"]),
                      (dict(LEGACY, norm_rows=False, grad_bits=32), ["--frac", "16", "--res-frac", "16",
                                                                     "--grad-bits", "32", "--norm-rows", "off"])):
        check(fl.words(o) == expect, f"words({o}) = {fl.words(o)}, expected {expect}")
    for bad in ({"frac": 30}, {"frac": 24, "res_frac": 20}, {"grad_bits": 8}, {"norm_rows": "on"},
                {"attn": "f32"}, {"prefix": 1}, {"frac": True}, {"mystery": 1}, {"res_frac": 33}):
        try:
            fl.words(bad)
            check(False, f"words({bad}) must raise ValueError")
        except ValueError:
            pass
    check(fl.contradictions(DEFAULT, dict(core_revision=8, activation_fraction_bits=24)) == [],
          "a full revision 8 record agrees")
    check(any("without" in c for c in fl.contradictions({"frac": 24}, dict(core_revision=8))),
          "a revision 8 record with keys missing is reported")
    check(any("residual_fraction_bits" in c for c in fl.contradictions(DEFAULT, dict(residual_fraction_bits=24))),
          "a describe() that disagrees is reported")
    bullet = next((b for b in (fl.__doc__ or "").split("\n  - ") if b.startswith("tools/determinism.py")), "")
    check("revision 8" in bullet and "every core option" in " ".join(bullet.split()),
          f"the docstring's tools/determinism.py shape says its records hold every core option from revision 8 on: "
          f"{' '.join(bullet.split())!r}")


def module_constants(tree):
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
            if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple):
                pairs = zip(target.elts, value.elts)
            else:
                pairs = [(target, value)]
            for t, v in pairs:
                if isinstance(t, ast.Name):
                    out[t.id] = v
    return out


def dict_call(node, names):
    """The dict a dict(key=value, ...) call of constants or module-level constant names gives."""
    assert isinstance(node, ast.Call) and getattr(node.func, "id", None) == "dict", ast.unparse(node)
    out = {}
    for kw in node.keywords:
        v = kw.value
        out[kw.arg] = ast.literal_eval(names[v.id] if isinstance(v, ast.Name) else v)
    return out


def check_core_agrees(fl):
    tree = ast.parse(CORE_PY.read_text(encoding="utf-8"))
    names = module_constants(tree)
    check(dict_call(names["DEFAULTS"], names) == fl.DEFAULTS, f"intft/core.py DEFAULTS is flags.DEFAULTS "
          f"{fl.DEFAULTS}")
    check(dict_call(names["LEGACY"], names) == fl.LEGACY, f"intft/core.py LEGACY is flags.LEGACY {fl.LEGACY}")
    init = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "IntLM")
    init = next(n for n in init.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    args = init.args.args[-len(init.args.defaults):]
    defaults = {a.arg: ast.unparse(d) for a, d in zip(args, init.args.defaults)}
    check(defaults.get("frac") == "DEFAULTS['frac']" and defaults.get("res_frac") == "'auto'"
          and defaults.get("grad_bits") == "DEFAULTS['grad_bits']",
          f"IntLM's defaults are DEFAULTS and res_frac 'auto': {defaults}")
    rule = [ast.unparse(n.value) for n in ast.walk(init)
            if isinstance(n, ast.Assign) and [ast.unparse(t) for t in n.targets] == ["res_frac"]]
    check(rule == ["min(frac + 8, 32)"], f"the core's res_frac 'auto' rule is min(frac + 8, 32): {rule}")
    check(all(fl.auto_res_frac(f) == min(f + 8, 32) for f in range(8, 27)), "flags.auto_res_frac")


def check_finetune_uses_flags():
    tree = ast.parse(FINETUNE_PY.read_text(encoding="utf-8"))
    aliases = {n.targets[0].id: ast.unparse(n.value) for n in tree.body
               if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
    check(aliases.get("add_core_flags") == "flags.add_core_flags"
          and aliases.get("core_options") == "flags.core_options",
          "finetune.py: add_core_flags = flags.add_core_flags, core_options = flags.core_options")
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    check(not {"add_core_flags", "core_options"} & defined, "finetune.py defines no second copy of the core flags")


def cli(argv):
    r = subprocess.run([sys.executable, str(FLAGS_PY)] + argv, cwd=REPO, capture_output=True, text=True,
                       timeout=120)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def check_cli():
    for argv, status, out, err in RECORDS:
        if not (REPO / argv[0]).is_file():
            print(f"missing committed record {argv[0]}", file=sys.stderr)
            sys.exit(2)
        got = cli(["words"] + argv)
        check(got[0] == status and got[1] == out and err in got[2],
              f"flags.py words {' '.join(argv)}: got {got}, expected ({status}, {out!r}, ...{err!r}...)")
    got = cli([])
    check(got[0] == 2 and "usage" in got[2], f"no arguments: exit 2 and the usage line: {got}")
    got = cli(["-h"])
    check(got[0] == 0 and "Exit status" in got[1], "-h prints the docstring")
    with tempfile.TemporaryDirectory() as tmp:
        cases = [("not-json.json", "{ not json", 2, "", "cannot read it as JSON"),
                 ("text-int-before.json", {"arm": "int", "model": "x"}, 0, "--legacy", ""),
                 ("text-fp.json", {"arm": "fp", "model": "x"}, 2, "", "no integer core setting"),
                 ("rev8-partial.json", {"core_options": {"frac": 24}, "describe": {"core_revision": 8}}, 2, "",
                  "recorded without"),
                 ("contradiction.json", {"core_options": DEFAULT, "describe": {"activation_fraction_bits": 16}}, 2,
                  "", "contradict"),
                 ("unknown.json", {"core_options": {"frac": 24, "mystery": 1}}, 2, "", "unknown core options"),
                 ("full.json", {"core_options": dict(DEFAULT, norm_rows=True, prefix=False, state="wide")}, 0,
                  "--frac 24 --res-frac 32 --grad-bits 32 --norm-rows on --no-prefix", "")]
        for name, record, status, out, err in cases:
            path = Path(tmp) / name
            path.write_text(record if isinstance(record, str) else json.dumps(record), encoding="utf-8")
            got = cli(["words", str(path)])
            check(got[0] == status and got[1] == out and err in got[2],
                  f"flags.py words on {name}: got {got}, expected ({status}, {out!r}, ...{err!r}...)")
        got = cli(["words", str(Path(tmp) / "absent.json")])
        check(got[0] == 2 and "cannot read" in got[2], f"an absent file: exit 2: {got}")


def check_records(fl):
    """Every committed integer setting: its words parse back to its options; describe() agrees."""
    n = 0
    for path in sorted((REPO / "results").rglob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for name, opts, describe, _ in fl.settings(record):
            where = f"{path.relative_to(REPO)} {name or ''}".strip()
            try:
                w = fl.words(opts)
                wrong = fl.contradictions(opts, describe) if isinstance(describe, dict) else []
            except ValueError as e:
                check(False, f"{where}: {e}")
                continue
            check(not wrong, f"{where}: {wrong}")
            back = options(fl, w)
            check(back == fl.normalise(opts) or w[:1] == ["--legacy"] and back is not None
                  and effective(back) == effective(opts),
                  f"{where}: words {w} give {back}, the record {fl.normalise(opts)}")
            n += 1
    check(n > 100, f"the records scan found {n} integer settings")
    print(f"records: {n} integer settings checked", flush=True)


def main():
    if sys.argv[1:] not in ([], ["--no-records"]):
        print(__doc__, file=sys.stderr)
        return 2
    for path in (FLAGS_PY, CORE_PY, FINETUNE_PY):
        if not path.is_file():
            print(f"missing {path}", file=sys.stderr)
            return 2
    fl = load_flags()
    check_parsing(fl)
    check_words(fl)
    check_core_agrees(fl)
    check_finetune_uses_flags()
    check_cli()
    if sys.argv[1:] != ["--no-records"]:
        check_records(fl)
    print(f"check_flags: {len(failures)} failed" if failures else "check_flags: all passed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
