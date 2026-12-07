#!/usr/bin/env python3
"""Checks that finetune.py's text mode (--text) records in text.ARM.json the run's arguments, --legacy among them,
and whether the float model was released, and that it builds the integer core with the core options it records.
Runs without torch.

  python3 tests/tools/diagnostics/check_text_record.py [--finetune FILE]

--finetune FILE: the copy of finetune.py to check (default: finetune.py of this repository), e.g. an earlier
commit's (git show core-revision-7:finetune.py), to see which checks fail there.

finetune.py is not imported (it needs torch). Its make_parser, run_text and the small functions run_text calls
(text_stream, parse_state, parse_betas, and recorded_args and reset_peak where the file has them) are compiled
from its own text; the core flags are the real intft/flags.py, loaded by its path. torch, the model, the tokenizer
and the integer core are stand-ins whose tensors are placeholders: no number is computed, so what is checked is
the record, not a loss. run_text runs on namespaces of the real parser:
  --arm int --legacy --release-float, --arm int (the defaults), --arm fp, --arm fp --release-float.
Checks, per run:
  - text.ARM.json holds args: every argument of the namespace (vars), each as its str, as results.json of the
    edit mode records a run's args; so --legacy is args.legacy "True" (with frac and res_frac "16" and grad_bits
    "None"), and a run without it "False";
  - release_float: true exactly where the float model was freed (--arm int with --release-float), and
    args.release_float as given;
  - the integer arm built the core once, with flags.core_options of the namespace, and core_options records the
    same; the float arm built no core and records no core_options.
Exit status: 0 every check passed; 1 a check failed (each failure is printed); 2 a file it needs is missing.
"""
import argparse
import ast
import builtins
import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
NEEDED = ("make_parser", "run_text", "text_stream", "parse_state", "parse_betas")
OPTIONAL = ("recorded_args", "reset_peak")         # reset_peak and its literal PEAK: where the file has them
NAMES = ["model.layers.1.mlp.down_proj.weight", "model.layers.1.mlp.up_proj.weight"]
CASES = (("int", ["--legacy", "--release-float"]), ("int", []), ("fp", []), ("fp", ["--release-float"]))

failures = []


def check(ok, what):
    if not ok:
        failures.append(what)
        print(f"FAIL {what}", flush=True)
    return ok


class T:
    """A placeholder tensor: every method and operator gives another; float() 1.0, int() 1, item() 1.0."""

    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: T()

    def item(self):
        return 1.0

    def numel(self):
        return 6

    def __getitem__(self, key):
        return T()

    def __float__(self):
        return 1.0

    def __int__(self):
        return 1

    def _op(self, *a):
        return T()

    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __truediv__ = __rtruediv__ = __neg__ = _op


def noop(*a, **k):
    return None


def stand_ins(built):
    """torch, intft and the model-side names run_text uses; built collects the core options of every IntLM."""
    torch = types.SimpleNamespace(
        tensor=T, empty=T, logsumexp=lambda *a, **k: T(), round=lambda *a, **k: T(), save=noop, int32="int32",
        no_grad=contextlib.nullcontext,
        __version__="stand-in", cuda=types.SimpleNamespace(
            reset_peak_memory_stats=noop, synchronize=noop, max_memory_allocated=lambda: 0, empty_cache=noop,
            get_device_name=lambda: "stand-in"))

    class IntLM:
        def __init__(self, model, fracs, names, gemm="int8", extra_bits=0, state=None, betas=None, **options):
            built.append(dict(options))
            self.options = options

        def logits(self, ids, rows):
            return T()

        def train_step(self, ids, labels, lr_codes=1, deadzone_q8=0):
            return dict(loss=1.0, moved=0, cache_shifts=0)

        def sha256(self):
            return "0" * 64

        def describe(self):
            return dict(core_revision="stand-in", **self.options)

    model = types.SimpleNamespace(named_parameters=lambda: [(n, T()) for n in NAMES],
                                  parameters=lambda: [T() for _ in NAMES],
                                  config=types.SimpleNamespace(num_hidden_layers=2))
    tok = types.SimpleNamespace(bos_token_id=1, encode=lambda text, add_special_tokens=False: [2] * len(text))
    intft = types.SimpleNamespace(load_model=lambda path, device: (model, tok),
                                  snap_to_grid=lambda m: {n: 8 for n in NAMES}, IntLM=IntLM,
                                  core=types.SimpleNamespace(set_profile=noop))

    class GridLion:
        def __init__(self, *a, **k):
            pass

        def step(self, lr_codes, deadzone_q8):
            return 0

    return dict(torch=torch, intft=intft, GridLion=GridLion, fp_loss=lambda model, ids, labels: T(),
                select_names=lambda spec, names, layers: list(names), mean_profile=lambda p, s: {}, CODE_SAMPLE=[])


def compile_functions(path, env):
    """Compiles the top-level functions NEEDED and OPTIONAL of the file at path into env (their globals), with the
    literal PEAK that reset_peak keeps the process's peak in."""
    tree = ast.parse(path.read_text())
    env["__doc__"] = ast.get_docstring(tree, clean=False)
    for n in tree.body:
        if isinstance(n, ast.Assign) and [getattr(x, "id", None) for x in n.targets] == ["PEAK"]:
            env["PEAK"] = ast.literal_eval(n.value)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NEEDED + OPTIONAL]
    missing = sorted(set(NEEDED) - {n.name for n in nodes})
    if missing:
        raise RuntimeError(f"{path}: no top-level {missing}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)


def run_case(path, flags, arm, extra, tmp):
    built = []
    env = dict(__builtins__=builtins, argparse=argparse, Path=Path, ROOT=REPO, json=json, hashlib=hashlib, time=time,
               flags=flags, add_core_flags=flags.add_core_flags, core_options=flags.core_options)
    env.update(stand_ins(built))
    compile_functions(path, env)
    out = tmp / f"{arm}{''.join(extra)}"
    out.mkdir()
    text = tmp / "text.txt"
    text.write_text("a stand-in text of enough characters for three steps of two windows\n")
    argv = ["--model", tmp / "m", "--out", out, "--text", text, "--arm", arm, "--steps", "2", "--windows", "2",
            "--window-len", "3", "--eval-every", "1", "--device", "cpu"] + extra
    ns = env["make_parser"]().parse_args([str(a) for a in argv])
    with contextlib.redirect_stdout(io.StringIO()):
        env["run_text"](ns)
    return ns, built, json.loads((out / f"text.{arm}.json").read_text())


def check_case(path, flags, arm, extra, tmp):
    what = f"finetune.py --text --arm {arm} {' '.join(extra) or '(defaults)'}"
    try:
        ns, built, rec = run_case(path, flags, arm, extra, tmp)
    except Exception:  # noqa: BLE001
        check(False, f"{what}: raised\n{traceback.format_exc()}")
        return
    args, want = rec.get("args"), {k: str(v) for k, v in vars(ns).items()}
    if not isinstance(args, dict):
        check(False, f"{what}: args {args!r}, expected every argument of the namespace (vars) as its str")
        args = {}
    else:
        wrong = sorted(k for k in set(args) | set(want) if args.get(k) != want.get(k))
        check(not wrong, f"{what}: args differ from the namespace's arguments as str at {wrong}")
    legacy = "--legacy" in extra
    check(args.get("legacy") == str(legacy), f"{what}: args.legacy {args.get('legacy')!r}, expected {str(legacy)!r}")
    if legacy:
        got = {k: args.get(k) for k in ("frac", "res_frac", "grad_bits")}
        check(got == dict(frac="16", res_frac="16", grad_bits="None"),
              f"{what}: args {got}, expected the first results' frac 16, res_frac 16, grad_bits None")
    given = "--release-float" in extra
    released = arm == "int" and given
    check(rec.get("release_float") is released,
          f"{what}: release_float {rec.get('release_float', 'missing')!r}, expected {released}")
    check(args.get("release_float") == str(given),
          f"{what}: args.release_float {args.get('release_float')!r}, expected {str(given)!r}")
    opts = flags.core_options(ns)
    if arm == "int":
        check(built == [opts], f"{what}: the core was built with {built}, expected once with {opts}")
        check(rec.get("core_options") == opts, f"{what}: core_options {rec.get('core_options')!r}, expected {opts}")
        check(opts["frac"] == (16 if legacy else 24), f"{what}: flags.core_options gives frac {opts['frac']}")
    else:
        check(not built and "core_options" not in rec,
              f"{what}: the float arm built a core ({built}) or records core_options {rec.get('core_options')!r}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--finetune", type=Path, default=REPO / "finetune.py")
    a = p.parse_args()
    flags_py = REPO / "intft" / "flags.py"
    missing = [str(f) for f in (a.finetune, flags_py) if not f.is_file()]
    if missing:
        print(f"check_text_record: missing {', '.join(missing)}", file=sys.stderr)
        return 2
    spec = importlib.util.spec_from_file_location("diagnostics_text_flags", flags_py)
    flags = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flags)
    with tempfile.TemporaryDirectory() as tmp:
        for arm, extra in CASES:
            check_case(a.finetune, flags, arm, extra, Path(tmp))
    if failures:
        print(f"check_text_record: {len(failures)} failed")
        return 1
    print(f"check_text_record: all passed ({len(CASES)} runs of run_text)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
