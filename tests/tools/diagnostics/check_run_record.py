#!/usr/bin/env python3
"""Checks what finetune.py records about a run of the edit mode beyond its training, and the options that go
with the lean float64 reference, without torch.

  python3 tests/tools/diagnostics/check_run_record.py [--finetune FILE]

--finetune FILE: the copy of finetune.py to check (default: finetune.py of this repository), e.g. an earlier
commit's (git show core-revision-7:finetune.py), to see which checks fail there.

finetune.py is not imported (it needs torch). Its make_parser, recorded_args and the functions below are compiled
from its own text (RECIPE_ARGS is read with ast); the core flags are the real intft/flags.py, loaded by its
path; state_sha, exported, the model and torch.cuda are stand-ins. Checks:
  - arm_exported_sha256: the integer arm's hash is state_sha of its exported_state, the float arm's state_sha of
    exported(state, fracs, extra_bits), what compare_arms records as compare.exported_sha256 in a run of both
    arms; main records it as arms.ARM.exported_sha256 for each arm (read with ast);
  - checkpoint_record: parameters (the model's, a tied tensor once), the *.safetensors files' bytes and the bytes
    of the tensors their headers hold, by stored dtype, and the bytes as loaded;
  - start_weights (compiled when finetune.py has it, so the other checks still run where it does not): the
    digest of the weights a process starts from, on stand-in parameters: sha256 over the parameters sorted by
    name, one line "NAME [SHAPE] SHA256" per tensor (SHA256 of its float32 bytes); the same in any order of
    named_parameters, another for one value, a shape, or a name changed; a parameter that is not float32 is
    refused, naming it; main computes it after setup and checkpoint_record and before float_reference, the
    integer probe (intft.IntLM) and the arms (run_fp, run_int), and records it as start_weights in RUN's results
    and in results (read with ast);
  - did_not_fit: the record so far plus did_not_fit (stage, the message, the error's type, the text matched,
    peak, allocated, reserved and total GiB, the run in progress), written to OUT/results.json; without OUT
    nothing is written; and (with reset_peak and process_peak_gib) after a float arm saved at its peak and an
    integer arm that does not fit, in both orders of 4.11 and 10.67 GiB, the record's top-level peak_gpu_gib is
    the process peak at the stop (10.67) with peak_gpu_gib_is, as save() records them, and did_not_fit's
    peak_gpu_gib the integer arm's own;
  - the entry point (the `if __name__ == "__main__"` block, run with a stand-in main that raises, a stand-in
    torch.cuda and the top-level functions and literal constants it uses): torch.cuda.OutOfMemoryError, a
    RuntimeError holding CUBLAS_STATUS_ALLOC_FAILED and a RuntimeError holding "CUDA out of memory" each give
    exit status 1, the did_not_fit line printed and OUT/results.json with did_not_fit naming what matched;
    another RuntimeError (a CUDA error that is not an allocation) and an error of another type holding the
    same text are raised as they are, nothing written;
  - fp_lean_refusal on the real parser's namespaces: --fp-lean only with --fp-dtype float64x, on the command
    line (not added by a --sweep line), one --train per process;
  - expected_master (--expect-master): the committed results/precision-ladder/first/fp64x/results.json gives
    its sha256_master for GPU check (e)'s command line; a recipe that differs (each RECIPE_ARGS key), a record
    without exactly one float arm and an unreadable file give a message naming the cause; same_start names the
    fields (base_answers, batch, fractions) where a run's start differs from the record's, compared as JSON;
  - process peak (compiled when finetune.py has reset_peak and process_peak_gib): with a stand-in torch.cuda, a
    sweep whose first arm peaks at 10.67 GiB and whose second, after the reset that gives each arm its own peak,
    at 4.11 (results/rev8-checks/d-sweep: the top-level peak_gpu_gib was the last run's 4.11) gives the process
    peak 10.67 while the second arm still reads 4.11, and still 10.67 after a third arm at 3.0 (a reset_peak that
    kept only the peak before the last reset would give 4.11); finetune.py resets the peak only through
    reset_peak; main's
    save() records results' top-level peak_gpu_gib as process_peak_gib and peak_gpu_gib_is (PROCESS_PEAK, which
    says it is the largest peak of the process), and the docstring describes it (read with ast).
Exit status: 0 every check passed; 1 a check failed (each failure is printed); 2 a file it needs is missing or
wrong arguments.
"""
import argparse
import ast
import builtins
import contextlib
import hashlib
import importlib.util
import io
import json
import shutil
import struct
import sys
import tempfile
import time
import types
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
FUNCTIONS = ("make_parser", "recorded_args", "arm_exported_sha256", "checkpoint_record", "did_not_fit",
             "fp_lean_refusal", "expected_master", "same_start")
OPTIONAL = ("start_weights", "reset_peak", "process_peak_gib")   # compiled when present; their checks fail when
                                                                   # they are not
RECORD = REPO / "results" / "precision-ladder" / "first" / "fp64x" / "results.json"
FP64X_SHA = "e2a40db99a4b2101e0b5d0fdbfd0804eae0f2f2b5dfb51a645cdcbb240eb1403"
# GPU check (e) of tests/tools/flags/README.md, without --model and --out (given below)
CHECK_E = ("--data data/capital_edit.json --train mlp@17 --steps 12 --lr-codes 1 --extra-bits 0 --deadzone-q8 4096 "
           "--gemm int8 --eval-every 12 --name fp64x-lean --arm fp --fp-dtype float64x --fp-lean "
           "--expect-master results/precision-ladder/first/fp64x/results.json").split()
failures = []


def check(ok, what):
    if not ok:
        failures.append(what)
        print(f"FAIL {what}", flush=True)
    return ok


def load_flags():
    spec = importlib.util.spec_from_file_location("intft_flags_run_record", REPO / "intft" / "flags.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compile_finetune(path, env):
    """The top-level FUNCTIONS (and OPTIONAL) of finetune.py at path compiled into env; RECIPE_ARGS and
    START_WEIGHTS (literals) put there too. Returns the names of FUNCTIONS missing."""
    tree = ast.parse(path.read_text())
    env["__doc__"] = ast.get_docstring(tree, clean=False)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in FUNCTIONS + OPTIONAL]
    for n in tree.body:
        target = [getattr(t, "id", None) for t in n.targets] if isinstance(n, ast.Assign) else []
        if target in (["RECIPE_ARGS"], ["START_WEIGHTS"], ["PROCESS_PEAK"], ["PEAK"]):  # literals they use
            env[target[0]] = ast.literal_eval(n.value)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)
    return sorted(set(FUNCTIONS) - {n.name for n in nodes}) + ([] if "RECIPE_ARGS" in env else ["RECIPE_ARGS"])


def calls_in(path, func, callee):
    """The first arguments (literals) of the calls to callee inside the top-level function func."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == func:
            return [ast.literal_eval(c.args[0]) if c.args and isinstance(c.args[0], ast.Constant) else None
                    for c in ast.walk(node) if isinstance(c, ast.Call) and getattr(c.func, "id", None) == callee]
    return []


def call_lines(path, func):
    """{callee: [line numbers]} of the calls inside the top-level function func (a name, or an attribute's last
    part: intft.IntLM is IntLM)."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == func:
            lines = {}
            for c in ast.walk(node):
                if isinstance(c, ast.Call):
                    f = c.func
                    name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                    lines.setdefault(name, []).append(c.lineno)
            return {k: sorted(v) for k, v in lines.items()}
    return {}


class W:
    """A parameter's stand-in: float32 values (their little-endian bytes), a shape, a dtype."""
    def __init__(self, values, shape, dtype="torch.float32"):
        self.raw = struct.pack(f"<{len(values)}f", *values)
        self.shape, self.dtype = tuple(shape), dtype

    def detach(self):
        return self

    def cpu(self):
        return self

    def contiguous(self):
        return self

    def numpy(self):
        return memoryview(self.raw)


def digest(params):
    """The digest as the check expects it: sha256 over "NAME [SHAPE] SHA256\n" per parameter, sorted by name."""
    lines = "".join(f"{n} {list(w.shape)} {hashlib.sha256(w.raw).hexdigest()}\n" for n, w in sorted(
        params, key=lambda kv: kv[0]))
    return hashlib.sha256(lines.encode()).hexdigest()


def check_start_weights(env, path):
    if not check("start_weights" in env, "finetune.py has a top-level start_weights (the digest of the weights a "
                 "process starts from)"):
        return
    f = env["start_weights"]

    def model(params):
        return types.SimpleNamespace(named_parameters=lambda: iter(list(params)))
    params = [("model.layers.0.mlp.up_proj.weight", W([0.5, -0.25, 1.0, 2.0, 0.0, 3.0], (2, 3))),
              ("model.embed_tokens.weight", W([1.0, 2.0, 3.0, 4.0], (2, 2))),
              ("model.norm.weight", W([1.0, 1.0], (2,)))]
    got = f(model(params))
    want = digest(params)
    check(isinstance(got, dict) and got.get("sha256") == want and got.get("tensors") == 3
          and "sha256" in str(got.get("method")) and isinstance(got.get("seconds"), (int, float)),
          f"start_weights: sha256 over NAME [SHAPE] SHA256(float32 bytes) per parameter sorted by name, the "
          f"tensors counted, the method and the seconds recorded: {got}, expected sha256 {want}")
    check(f(model(params[::-1])).get("sha256") == want, "start_weights: the same in another parameter order")
    for i, (name, w), why in ((0, ("model.layers.0.mlp.up_proj.weight",
                                   W([0.5, -0.25, 1.0, 2.0, 0.0, 3.0000002], (2, 3))), "one value one ulp off"),
                              (0, ("model.layers.0.mlp.up_proj.weight", W([0.5, -0.25, 1.0, 2.0, 0.0, 3.0], (3, 2))),
                               "another shape, the same bytes"),
                              (2, ("model.final_norm.weight", W([1.0, 1.0], (2,))), "another name")):
        other = list(params)
        other[i] = (name, w)
        check(f(model(other)).get("sha256") not in (None, want), f"start_weights: another digest for {why}")
    wide = params[:2] + [("model.norm.weight", W([1.0, 1.0], (2,), "torch.float64"))]
    try:
        f(model(wide))
        check(False, "start_weights: a float64 parameter (a model already converted) is refused")
    except Exception as e:  # noqa: BLE001
        check("model.norm.weight" in str(e), f"start_weights: the refusal names the parameter: {e}")
    lines = call_lines(path, "main")
    first = {k: (lines.get(k) or [None])[0] for k in ("setup", "checkpoint_record", "start_weights",
                                                      "float_reference", "IntLM", "run_fp", "run_int")}
    after = [k for k in ("float_reference", "IntLM", "run_fp", "run_int") if first[k] is not None]
    check(None not in (first["setup"], first["checkpoint_record"], first["start_weights"]) and len(after) == 4
          and first["setup"] < first["start_weights"] and first["checkpoint_record"] <= first["start_weights"]
          and all(first["start_weights"] < first[k] for k in after),
          f"main computes start_weights after setup and checkpoint_record, before float_reference, the integer "
          f"probe and the arms (first lines {first})")
    tree = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    in_run = any(isinstance(c, ast.Call) and ast.unparse(c.func) == "RUN.update"
                 and any(isinstance(k, ast.keyword) and k.arg == "start_weights" for k in ast.walk(c))
                 for c in ast.walk(tree))
    in_results = any(isinstance(a, ast.Assign) and [ast.unparse(t) for t in a.targets] == ["results"]
                     and any(isinstance(k, ast.keyword) and k.arg == "start_weights" for k in ast.walk(a.value))
                     for a in ast.walk(tree))
    check(in_run and in_results, f"main records start_weights in RUN's results ({in_run}) and in results "
          f"({in_results})")


class Cuda:
    """torch.cuda's stand-in for the peak: max_memory_allocated() is the largest allocation since the last
    reset_peak_memory_stats(), which starts it again from what is allocated then."""
    def __init__(self):
        self.now = self.peak = 0

    def alloc(self, gib):
        self.now = round(gib * 2 ** 30)
        self.peak = max(self.peak, self.now)

    def max_memory_allocated(self):
        return self.peak

    def reset_peak_memory_stats(self):
        self.peak = self.now

    def memory_allocated(self):
        return self.now

    def memory_reserved(self):
        return self.now

    def get_device_properties(self, i):
        return types.SimpleNamespace(total_memory=round(31.36 * 2 ** 30))


def check_process_peak(env, path):
    if not check("reset_peak" in env and "process_peak_gib" in env and "PEAK" in env,
                 "finetune.py has a top-level reset_peak, process_peak_gib and PEAK (the largest peak of the process "
                 "kept across the resets that give each arm its own peak)"):
        return
    env["PEAK"]["bytes"] = 0
    cuda = Cuda()
    cuda.alloc(2.0)                                 # the model loaded
    env["reset_peak"](cuda)                         # the first run's arm
    cuda.alloc(10.67)
    first = round(cuda.max_memory_allocated() / 2 ** 30, 2)
    cuda.alloc(2.0)
    env["reset_peak"](cuda)                         # the second run's arm (it fails early)
    cuda.alloc(4.11)
    second = round(cuda.max_memory_allocated() / 2 ** 30, 2)
    got = env["process_peak_gib"](cuda)
    check(first == 10.67 and second == 4.11 and got == 10.67,
          f"process_peak_gib after a sweep of two arms peaking at 10.67 and 4.11 GiB: {got}, expected 10.67 (the arms "
          f"still read {first} and {second})")
    cuda.alloc(2.0)
    env["reset_peak"](cuda)                         # a third run's arm: a reset that overwrote PEAK would keep 4.11
    cuda.alloc(3.0)
    third = round(cuda.max_memory_allocated() / 2 ** 30, 2)
    got = env["process_peak_gib"](cuda)
    check(third == 3.0 and got == 10.67,
          f"process_peak_gib after a sweep of three arms peaking at 10.67, 4.11 and 3.0 GiB: {got}, expected 10.67 "
          f"(the largest over every reset, not the peak before the last one; the third arm reads {third})")
    cuda.alloc(12.5)
    check(env["process_peak_gib"](cuda) == 12.5, "process_peak_gib counts the peak since the last reset as well")
    tree = ast.parse(path.read_text())
    outside = [c.lineno for f in tree.body if not (isinstance(f, ast.FunctionDef) and f.name == "reset_peak")
               for c in ast.walk(f) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
               and c.func.attr == "reset_peak_memory_stats"]
    check(not outside, f"finetune.py resets the peak only through reset_peak (other resets lose the process peak): "
          f"lines {outside}")
    main = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"), None)
    save = next((n for n in ast.walk(main) if isinstance(n, ast.FunctionDef) and n.name == "save"), None) if main \
        else None
    sets = {ast.unparse(a.targets[0]): a.value for a in ast.walk(save) if isinstance(a, ast.Assign)} if save else {}
    peak = sets.get("results['peak_gpu_gib']")
    check(isinstance(peak, ast.Call) and ast.unparse(peak.func) == "process_peak_gib",
          f"main's save() records results' top-level peak_gpu_gib as process_peak_gib(...): "
          f"{ast.unparse(peak) if peak is not None else None}")
    note = sets.get("results['peak_gpu_gib_is']")
    what = env.get("PROCESS_PEAK", "")
    check(note is not None and ast.unparse(note) == "PROCESS_PEAK" and "largest" in what and "process" in what,
          f"main's save() records peak_gpu_gib_is = PROCESS_PEAK, which says it is the largest peak of the process: "
          f"{ast.unparse(note) if note is not None else None}, {what!r}")
    doc = " ".join((env.get("__doc__") or "").split())
    check("peak_gpu_gib" in doc and "largest" in doc, "finetune.py's docstring describes the top-level peak_gpu_gib")


def check_nofit_peak(env):
    """A run of both arms whose float arm peaks at FIRST GiB and is saved (save() records the process peak then),
    and whose integer arm then peaks at SECOND GiB and does not fit: did_not_fit's record holds the process peak at
    that moment as its top-level peak_gpu_gib, with peak_gpu_gib_is, and did_not_fit.peak_gpu_gib the integer
    arm's own peak (since the last reset)."""
    if "reset_peak" not in env or "process_peak_gib" not in env or "PEAK" not in env:
        return                                      # check_process_peak names what is missing
    for first, second in ((4.11, 10.67), (10.67, 4.11)):
        env["PEAK"]["bytes"] = 0
        cuda = Cuda()
        cuda.alloc(2.0)                             # the model loaded
        env["reset_peak"](cuda)                     # the float arm
        cuda.alloc(first)
        results = dict(model="m", runs=[], peak_gpu_gib=env["process_peak_gib"](cuda),
                       peak_gpu_gib_is=env.get("PROCESS_PEAK"))          # as save() records it
        cuda.alloc(2.0)
        env["reset_peak"](cuda)                     # the integer arm
        cuda.alloc(second)
        rec = env["did_not_fit"](dict(stage="integer arm", results=results), RuntimeError("CUDA out of memory"),
                                 cuda, "CUDA out of memory")
        top, own = rec.get("peak_gpu_gib"), rec["did_not_fit"].get("peak_gpu_gib")
        check(top == max(first, second) and rec.get("peak_gpu_gib_is") == env.get("PROCESS_PEAK")
              and own == second and results["peak_gpu_gib"] == first,
              f"did_not_fit after a saved float arm peaking at {first} GiB and an integer arm at {second}: the "
              f"top-level peak_gpu_gib is the process peak {max(first, second)} with peak_gpu_gib_is, "
              f"did_not_fit.peak_gpu_gib the integer arm's {second}: got {top} and {own}")
    env["PEAK"]["bytes"] = 0


class P:
    def __init__(self, n, size=4, dtype="torch.float32"):
        self.n, self.size, self.dtype = n, size, dtype

    def numel(self):
        return self.n

    def element_size(self):
        return self.size


def safetensors_file(path, tensors):
    """A file with a safetensors header (8 bytes of its length, little-endian, then JSON) and zero bytes."""
    head, at = {"__metadata__": {"format": "pt"}}, 0
    for name, (dtype, n) in tensors.items():
        head[name] = dict(dtype=dtype, shape=[n], data_offsets=[at, at + n])
        at += n
    raw = json.dumps(head).encode()
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(at))
    return path.stat().st_size


def check_hashes(env, path):
    env["state_sha"] = lambda st: ("sha", st)
    env["exported"] = lambda st, fracs, extra: ("exported", st, fracs, extra)
    f = env["arm_exported_sha256"]
    check(f("int", dict(state="m", exported_state="e"), "fr", 2) == ("sha", "e"),
          "arm_exported_sha256: the integer arm hashes its exported_state")
    check(f("fp", dict(state="m"), "fr", 2) == ("sha", ("exported", "m", "fr", 2)),
          "arm_exported_sha256: the float arm hashes exported(state, fracs, extra_bits)")
    arms = calls_in(path, "main", "arm_exported_sha256")
    check(sorted(a for a in arms if a) == ["fp", "int"], f"main records arm_exported_sha256 for both arms: {arms}")


def check_checkpoint(env, tmp):
    d = tmp / "ckpt"
    d.mkdir()
    a = safetensors_file(d / "model-00001-of-00002.safetensors", {"w1": ("BF16", 60), "w2": ("F32", 40)})
    b = safetensors_file(d / "model-00002-of-00002.safetensors", {"w3": ("BF16", 20)})
    (d / "config.json").write_text("{}")
    model = types.SimpleNamespace(parameters=lambda: iter([P(30), P(10), P(10, 8, "torch.float64")]))
    rec = env["checkpoint_record"](d, model)
    want = dict(parameters=50, files=2, file_bytes=a + b, stored_bytes=120,
                stored_bytes_by_dtype={"BF16": 80, "F32": 40}, loaded_bytes=30 * 4 + 10 * 4 + 10 * 8,
                loaded_dtypes=["torch.float32", "torch.float64"])
    check(rec == want, f"checkpoint_record: {rec}, expected {want}")


def check_did_not_fit(env, tmp):
    gib = 2 ** 30
    cuda = types.SimpleNamespace(max_memory_allocated=lambda: 30 * gib, memory_allocated=lambda: 29.5 * gib,
                                 memory_reserved=lambda: 31 * gib,
                                 get_device_properties=lambda i: types.SimpleNamespace(total_memory=31.36 * gib))
    out = tmp / "oom"
    out.mkdir()
    run = dict(out=out, stage="float arm", results=dict(model="m", fp_dtype="float64x", runs=[]),
               current=dict(name="r", args={"train": "mlp@25"}, tensors=["t"], weights=7, arms={"fp": {"x": 1}}))
    rec = env["did_not_fit"](run, RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB"), cuda,
                             "CUDA out of memory")
    want = dict(stage="float arm", message="CUDA out of memory. Tried to allocate 1.00 GiB",
                error_type="RuntimeError", matched="CUDA out of memory", peak_gpu_gib=30.0,
                allocated_gib=29.5, reserved_gib=31.0, total_gib=31.36,
                run=dict(name="r", args={"train": "mlp@25"}, tensors=["t"], weights=7))
    written = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else None
    check(rec.get("did_not_fit") == want and rec.get("model") == "m" and written == rec,
          f"did_not_fit: the record so far plus did_not_fit, written to OUT/results.json: {rec}")
    rec = env["did_not_fit"](dict(stage="setup"), RuntimeError("x"), cuda, "x")
    check(rec["did_not_fit"]["stage"] == "setup" and "run" not in rec["did_not_fit"],
          f"did_not_fit before main knew OUT: returned, nothing written: {rec}")


class OutOfMemoryError(RuntimeError):
    """torch.cuda.OutOfMemoryError's stand-in (a RuntimeError, as torch's is)."""


def stand_in_cuda():
    gib = 2 ** 30
    return types.SimpleNamespace(OutOfMemoryError=OutOfMemoryError, max_memory_allocated=lambda: 30 * gib,
                                 memory_allocated=lambda: 29.5 * gib, memory_reserved=lambda: 31 * gib,
                                 get_device_properties=lambda i: types.SimpleNamespace(total_memory=31.36 * gib))


def entry_point(path):
    """The `if __name__ == "__main__"` block of finetune.py at path compiled, with the top-level functions and
    literal constants it names (and those name, transitively), main and torch excepted."""
    tree = ast.parse(path.read_text())
    main_if = [n for n in tree.body if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)]
    defs = {}
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            defs[n.name] = n
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            try:
                ast.literal_eval(n.value)
            except ValueError:
                continue
            defs[n.targets[0].id] = n
    body = main_if[0].body if main_if else []
    want, seen = [], set()
    todo = [x.id for b in body for x in ast.walk(b) if isinstance(x, ast.Name)]
    while todo:
        name = todo.pop()
        if name in seen or name not in defs or name == "main":
            continue
        seen.add(name)
        want.append(defs[name])
        todo += [x.id for x in ast.walk(defs[name]) if isinstance(x, ast.Name)]
    order = {id(n): i for i, n in enumerate(tree.body)}
    return compile(ast.Module(body=sorted(want, key=lambda n: order[id(n)]) + body, type_ignores=[]), str(path),
                   "exec")


def run_entry(code, tmp, error):
    """Run the entry point with main raising error. Returns (exit status or the exception raised, the printed
    lines, OUT/results.json or None)."""
    out = tmp / f"entry.{len(list(tmp.glob('entry.*')))}"
    out.mkdir()

    def main():
        raise error
    env = dict(__builtins__=builtins, __name__="__main__", json=json, sys=sys, Path=Path, main=main,
               torch=types.SimpleNamespace(cuda=stand_in_cuda()),
               RUN=dict(out=out, stage="integer arm", results=dict(model="m", runs=[]), current=None))
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, env)
        got = 0
    except SystemExit as e:
        got = e.code
    except Exception as e:  # noqa: BLE001
        got = e
    f = out / "results.json"
    return got, buf.getvalue().splitlines(), json.loads(f.read_text()) if f.exists() else None


def check_entry_point(path, tmp):
    code = entry_point(path)
    cases = [(OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of "
                               "31.36 GiB"), "torch.cuda.OutOfMemoryError"),
             (RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"),
              "CUBLAS_STATUS_ALLOC_FAILED"),
             (RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB (raised outside the allocator's type)"),
              "CUDA out of memory")]
    for error, matched in cases:
        got, printed, rec = run_entry(code, tmp, error)
        nofit = (rec or {}).get("did_not_fit") or {}
        check(got == 1 and nofit.get("matched") == matched and nofit.get("message") == str(error)
              and nofit.get("error_type") == type(error).__name__ and nofit.get("stage") == "integer arm"
              and rec.get("model") == "m" and any('"did_not_fit"' in ln for ln in printed),
              f"entry point, {type(error).__name__}({str(error)[:40]!r}...): exit status 1, did_not_fit printed and "
              f"written with matched {matched!r}: got {got!r}, {nofit}")
    for error in (RuntimeError("CUDA error: an illegal memory access was encountered"),
                  ValueError("CUDA out of memory (not a RuntimeError)")):
        got, printed, rec = run_entry(code, tmp, error)
        check(got is error and rec is None,
              f"entry point, {type(error).__name__}({str(error)[:40]!r}...): raised as it is, nothing written "
              f"(a failure, not did_not_fit): got {got!r}, record {rec}")


def parse(env, words):
    return env["make_parser"]().parse_args(["--model", "m", "--out", "o"] + words)


def check_lean_refusal(env):
    f = env["fp_lean_refusal"]
    for words, sweep, want in (
            (["--fp-lean"], [], "--fp-dtype float64x"),
            (["--fp-lean", "--fp-dtype", "float64"], [], "--fp-dtype float64x"),
            (["--fp-lean", "--fp-dtype", "float64x"], [], None),
            (["--fp-dtype", "float64x"], [], None),
            ([], [], None),
            (["--fp-dtype", "float64x"], [["--fp-lean"]], "command line"),
            (["--fp-dtype", "float64x", "--fp-lean"], [["--train", "mlp@3"], ["--train", "mlp@4"]], "one --train"),
            (["--fp-dtype", "float64x", "--fp-lean"], [["--steps", "3"], ["--steps", "4"]], None)):
        args = parse(env, words)
        runs = [parse(env, words + w) for w in sweep] or [args]
        msg = f(args, runs)
        ok = msg is None if want is None else (isinstance(msg, str) and want in msg)
        check(ok, f"fp_lean_refusal {words} sweep {sweep}: {msg!r}, expected {want or 'None'}")


def check_expect(env, tmp):
    f = env["expected_master"]
    ra = parse(env, CHECK_E)
    got = f(RECORD, ra)
    check(isinstance(got, tuple) and got[0] == FP64X_SHA, f"expected_master on {RECORD.relative_to(REPO)} with "
          f"GPU check (e)'s command: {got if isinstance(got, str) else got[0]}")
    recipe = env["RECIPE_ARGS"]
    check({"train", "steps", "lr_codes", "extra_bits", "deadzone_q8", "betas", "data", "fp_dtype", "arm",
           "max_new", "batch_rows"} <= set(recipe) and "fp_lean" not in recipe and "name" not in recipe,
          f"RECIPE_ARGS holds the recipe, not --fp-lean or --name: {recipe}")
    rec = json.loads(RECORD.read_text())
    for key, value in (("steps", "11"), ("train", "mlp@16"), ("deadzone_q8", "0"), ("fp_dtype", "float64")):
        bad = parse(env, CHECK_E + [f"--{key.replace('_', '-')}", value])
        msg = f(RECORD, bad)
        check(isinstance(msg, str) and key in msg, f"expected_master with another {key}: {msg!r}")
    two = dict(rec, runs=rec["runs"] * 2)
    (tmp / "two.json").write_text(json.dumps(two))
    msg = f(tmp / "two.json", ra)
    check(isinstance(msg, str) and "2 float arms" in msg, f"expected_master on a record of two float arms: {msg!r}")
    (tmp / "bad.json").write_text("{")
    msg = f(tmp / "bad.json", ra)
    check(isinstance(msg, str) and "cannot read" in msg, f"expected_master on a file that is not JSON: {msg!r}")
    msg = f(tmp / "missing.json", ra)
    check(isinstance(msg, str) and "cannot read" in msg, f"expected_master on a missing file: {msg!r}")
    s = env["same_start"]
    mine = dict(base_answers=rec["base_answers"], batch=dict(rec["batch"]), fractions=dict(rec["fractions"]))
    check(s(rec, mine) == [], f"same_start: the record's own start: {s(rec, mine)}")
    mine["base_answers"] = dict(rec["base_answers"], edit_train=["another"])
    mine["batch"] = dict(rec["batch"], shape=tuple(rec["batch"]["shape"]))      # a tuple compares as its JSON list
    check(s(rec, mine) == ["base_answers"], f"same_start: other base answers: {s(rec, mine)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finetune", type=Path, default=REPO / "finetune.py")
    try:
        a = ap.parse_args()
    except SystemExit:
        return 2
    for path in (a.finetune, RECORD, REPO / "intft" / "flags.py"):
        if not path.is_file():
            print(f"missing {path}", file=sys.stderr)
            return 2
    flags = load_flags()
    env = dict(__builtins__=builtins, __file__=str(a.finetune), argparse=argparse, Path=Path, ROOT=REPO, json=json,
               flags=flags, add_core_flags=flags.add_core_flags, core_options=flags.core_options, hashlib=hashlib,
               time=time, torch=types.SimpleNamespace(float32="torch.float32", float64="torch.float64"))
    missing = compile_finetune(a.finetune, env)
    if not check(not missing, f"finetune.py has the top-level {missing}"):
        print(f"check_run_record: {len(failures)} failed", flush=True)
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="check_run_record."))
    try:
        for step in (lambda: check_hashes(env, a.finetune), lambda: check_checkpoint(env, tmp),
                     lambda: check_start_weights(env, a.finetune),
                     lambda: check_did_not_fit(env, tmp), lambda: check_entry_point(a.finetune, tmp),
                     lambda: check_lean_refusal(env),
                     lambda: check_expect(env, tmp), lambda: check_process_peak(env, a.finetune),
                     lambda: check_nofit_peak(env)):
            try:
                step()
            except Exception as e:  # noqa: BLE001  (a check that raises is a failure, the others still run)
                check(False, f"raised {type(e).__name__}: {e}")
    finally:
        shutil.rmtree(tmp)
    print(f"check_run_record: {len(failures)} failed" if failures else "check_run_record: all passed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
