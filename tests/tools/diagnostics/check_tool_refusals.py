#!/usr/bin/env python3
"""Checks the exit statuses of tools/probe_ranges.py, memory_report.py, probe_backward.py and check_core.py for
input they refuse, and that probe_ranges.py prints describe()'s core keys, without torch, on the stand-ins of
standin.py (this folder; README.md).

  python3 tests/tools/diagnostics/check_tool_refusals.py [--tools DIR]

--tools DIR: the folder holding the four tools (default: tools/ of this repository), e.g. a copy of an earlier
commit's files, to see which checks fail there. A tool that does not load, or a check that raises, is a failure.

Checks (docs/conventions.md: 2 is refused input with nothing written; 1 a step failed):
  - probe_ranges.py: a bad --state, --legacy with --frac, and a --train that selects no tensor of the model give
    status 2, a message naming the option on stderr, and no --out; with good arguments it prints describe()'s
    core_revision, first_results_arithmetic, loss_probability_fraction_bits and loss_gradient_rows_sum_to_zero
    once the integer model is built (the stand-in run then stops: status 1, no --out);
  - memory_report.py: a bad --state, a --betas of one value or of non-numbers, and --legacy with --grad-bits give
    status 2 before the model is loaded, with no --out; its DESCRIBE_PRINTED holds those four keys; with good
    arguments (--legacy, --device cpu; the model, the integer core and the byte counts replaced by placeholders)
    it writes --out with status 0, and the JSON records its command line (command: tools/memory_report.py and
    the arguments as given, shlex-quoted) beside the core options;
  - probe_backward.py: a --train that selects no tensor gives status 2 and no --out;
  - check_core.py: a --train that selects no tensor is a failed step after the self-test was written: status 1,
    the JSON records the error (finetune's message) beside the self-test.
What needs torch and is not checked here: the probes themselves (ranges, bytes, gradients); memory_report.py's
--train refusal, which comes after the model is loaded (intft.load_model and the byte counts need torch).
Exit status: 0 every check passed; 1 a check failed (each failure is printed); 2 a file it needs is missing.
"""
import argparse
import contextlib
import io
import json
import shlex
import sys
import types
import tempfile
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import standin  # noqa: E402

TOOLS = ("probe_ranges", "memory_report", "probe_backward", "check_core")
DESCRIBE_KEYS = ("core_revision", "first_results_arithmetic", "loss_probability_fraction_bits",
                 "loss_gradient_rows_sum_to_zero")
failures = []


def check(ok, message):
    if not ok:
        failures.append(message)
        print(f"FAIL {message}")
    return ok


def run_main(mod, argv):
    """(exit status, stdout, stderr) of mod.main() with sys.argv = argv, as `sys.exit(main())` would end: an
    uncaught exception is status 1, SystemExit("message") too."""
    old, sys.argv = sys.argv, [str(a) for a in argv]
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = mod.main()
            except SystemExit as e:
                code = e.code
            except Exception:  # noqa: BLE001  (Python prints the traceback and exits 1)
                traceback.print_exc()
                code = 1
    finally:
        sys.argv = old
    if code is None:
        code = 0
    if isinstance(code, str):
        print(code, file=err)
        code = 1
    return code, out.getvalue(), err.getvalue()


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def refused(mod, name, args, mention, ns, tmp, train_refused=False):
    """The tool refuses args: status 2, `mention` on stderr, no --out."""
    out = tmp / f"{name}.refused.json"
    ns.train_refused = train_refused
    try:
        code, _, err = run_main(mod, [f"{name}.py", "--model", tmp / "stand-in-model", "--out", out, *args])
    finally:
        ns.train_refused = False
    what = f"{name}.py {' '.join(args) or '(good arguments)'}"
    what += ", --train selecting nothing" if train_refused else ""
    check(code == 2, f"{what}: exit status {code}, expected 2; stderr {err.strip()[-300:]!r}")
    check(mention in err, f"{what}: stderr does not mention {mention!r}: {err.strip()[-300:]!r}")
    check(not out.exists(), f"{what}: wrote {out.name}")


def check_probe_ranges(pr, ns, tmp):
    refused(pr, "probe_ranges", ["--state", "act"], "--state", ns, tmp)
    refused(pr, "probe_ranges", ["--legacy", "--frac", "20"], "--legacy", ns, tmp)
    refused(pr, "probe_ranges", [], "selects no tensor", ns, tmp, train_refused=True)
    out = tmp / "probe_ranges.json"
    code, text, err = run_main(pr, ["probe_ranges.py", "--model", tmp / "stand-in-model", "--out", out])
    line = next((x for x in text.splitlines() if x.startswith('{"describe"')), None)
    shown = json.loads(line)["describe"] if line else {}
    check(set(DESCRIBE_KEYS) <= set(shown), f"probe_ranges.py: describe() keys printed {sorted(shown)}, "
                                            f"expected {list(DESCRIBE_KEYS)}")
    check(code == 1 and not out.exists(), f"probe_ranges.py on the stand-ins: status {code}, wrote {out.exists()} "
                                          "(expected 1 and nothing: the probe itself needs torch)")


def check_memory_report(mr, ns, tmp):
    for args, mention in ((["--state", "act"], "--state"), (["--betas", "1"], "--betas"),
                          (["--betas", "a,b"], "--betas"), (["--legacy", "--grad-bits", "32"], "--legacy")):
        refused(mr, "memory_report", args, mention, ns, tmp)
    keys = getattr(mr, "DESCRIBE_PRINTED", ())
    check(set(DESCRIBE_KEYS) <= set(keys), f"memory_report.py: DESCRIBE_PRINTED is {keys}")
    check_memory_command(mr, ns, tmp)               # last: it replaces the module's torch and intft


def placeholders(mr):
    """Replace memory_report's model, integer core and byte counts (they need torch) with placeholders."""
    class Param:
        def numel(self):
            return 4

    class IntLM:
        def __init__(self, model, fracs, names, gemm="int8", extra_bits=0, state=None, betas=None, **options):
            self.options, self.trained = options, {}

        def describe(self):
            return dict(core_revision="stand-in", extra_bits=0, state_bits=None)

    emb = types.SimpleNamespace(weight=types.SimpleNamespace(data_ptr=lambda: 1))
    model = types.SimpleNamespace(parameters=lambda: [Param()], buffers=lambda: [],
                                  named_parameters=lambda: [("model.layers.0.mlp.down_proj.weight", Param())],
                                  get_input_embeddings=lambda: emb, get_output_embeddings=lambda: emb,
                                  config=types.SimpleNamespace(num_hidden_layers=1))
    mr.intft = types.SimpleNamespace(load_model=lambda path, device: (model, None), snap_to_grid=lambda m: {},
                                     IntLM=IntLM, fraction_summary=lambda fracs: {})
    mr.torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False), int64="torch.int64",
                                     empty=lambda *a, **k: types.SimpleNamespace(element_size=lambda: 8))
    mr.nbytes = lambda t: 16
    mr.integer_bytes = lambda ilm: dict(total_bytes=8, weight_bytes=8, embedding=0, vectors=0, tables_bytes=0)


def check_memory_command(mr, ns, tmp):
    out = tmp / "memory_report.command.json"
    args = ["--model", tmp / "stand-in model", "--out", out, "--legacy", "--device", "cpu"]
    placeholders(mr)
    code, _, err = run_main(mr, ["memory_report.py", *args])
    rec = read(out) or {}
    want = shlex.join(["tools/memory_report.py", *map(str, args)])
    check(code == 0 and rec, f"memory_report.py with good arguments: status {code}, JSON written {bool(rec)}; "
                             f"stderr {err.strip()[-300:]!r}")
    check(rec.get("command") == want, f"memory_report.py: command {rec.get('command', 'not recorded')!r}, "
                                      f"expected {want!r}")
    check((rec.get("core_options") or {}).get("frac") == 16, f"memory_report.py --legacy: core_options "
                                                              f"{rec.get('core_options')!r}")


def check_probe_backward(pb, ns, tmp):
    refused(pb, "probe_backward", [], "selects no tensor", ns, tmp, train_refused=True)


def check_core_train(cc, ns, tmp):
    for extra in ([], ["--no-selftest"]):
        out = tmp / f"check_core{len(extra)}.json"
        ns.train_refused = True
        try:
            code, _, err = run_main(cc, ["check_core.py", "--model", tmp / "stand-in-model", "--out", out,
                                         "--no-generate", *extra])
        finally:
            ns.train_refused = False
        rec = read(out) or {}
        what = "check_core.py, --train selecting nothing" + (" " + extra[0] if extra else "")
        check(code == 1, f"{what}: exit status {code}, expected 1; stderr {err.strip()[-300:]!r}")
        check("selects no tensor" in str(rec.get("error")), f"{what}: error recorded {rec.get('error')!r}")
        check(("selftest" in rec) == (not extra), f"{what}: selftest recorded {'selftest' in rec}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tools", type=Path, default=standin.REPO / "tools")
    a = p.parse_args()
    files = {k: a.tools / f"{k}.py" for k in TOOLS}
    missing = [str(f) for f in files.values() if not f.is_file()]
    missing += [f for f in ("intft/floatref.py", "intft/flags.py", "intft/core.py", "finetune.py")
                if not (standin.REPO / f).is_file()]
    if missing:
        print(f"check_tool_refusals: missing {', '.join(missing)}", file=sys.stderr)
        return 2
    ns = standin.install()
    mods = {}
    for k, f in files.items():
        try:
            mods[k] = standin.load_tool(f, f"diagnostics_{k}")
        except Exception:  # noqa: BLE001
            check(False, f"{f.name} does not load on the stand-ins:\n{traceback.format_exc()}")
    if "probe_backward" in mods:
        mods["probe_backward"].ROOT = standin.REPO          # a copy elsewhere still reads this repo's intft/core.py
    steps = dict(probe_ranges=check_probe_ranges, memory_report=check_memory_report,
                 probe_backward=check_probe_backward, check_core=check_core_train)
    with tempfile.TemporaryDirectory() as tmp:
        for k, step in steps.items():
            if k in mods:
                try:
                    step(mods[k], ns, Path(tmp))
                except Exception as e:  # noqa: BLE001
                    check(False, f"{k}: the check raised {type(e).__name__}: {e}")
    if failures:
        print(f"check_tool_refusals: {len(failures)} failed")
        return 1
    print("check_tool_refusals: all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
