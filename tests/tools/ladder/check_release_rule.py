#!/usr/bin/env python3
"""Checks that tools/precision_ladder.py and tools/compare_trained.py count, compare and hash release codes with the
exporter's rule (docs/conventions.md: one rule, stated once in tools/compare_trained.py), halfway values included.

  python3 tests/tools/ladder/check_release_rule.py [--rev REV]               part A only (no numpy here)
  /opt/homebrew/bin/python3.14 tests/tools/ladder/check_release_rule.py [--rev REV]   parts A and B

--rev REV: check the two tools as they are at git revision REV (e.g. core-revision-7, before the rule was shared)
instead of the working tree. intft/ and the stand-ins always come from the working tree.

Part A (standard library): release_code of tools/compare_trained.py, read with ast (so a version that imports torch
at the top can be checked too), against a table worked by hand: master code m at F + E fractional bits -> nearest at
F bits, ties away from zero, then the clamp to [-32768, 32639], for E = 0..3 with halfway values of both signs and
the clamp edges. The same table, and a table of values off the master grid, through the exporters as they are
written: the loop of IntLM.export_state (intft/core.py) and finetune.export_grid with intft.grid.to_grid (read with
ast and run on plain Python numbers in place of tensors).
Part B (numpy; skipped, and said so, when the interpreter has none): the two tools themselves, with the numpy
stand-ins of tests/tools/ladder/standin for torch and safetensors, in a temporary tree: precision_ladder.load_run
of an integer-arm and of a float-arm master file trained with --extra-bits 1 gives the table's codes, no off-grid
weight, and the hashes of its definition; load_checked of a float arm with extra_bits "1" reads it with that E;
values off the master grid are rounded as export_grid rounds them; and compare_trained.py counts a file whose
master values differ from the reference's only below the release grid as identical (one real difference: differ 1).
Nothing in the repository is written; the temporary tree is removed.
Exit status: 0 every check passed (last line says whether part B ran); 1 a check failed (each one printed);
2 a file it needs is missing (or not at REV).
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True                  # loading by path leaves no __pycache__ behind
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STANDIN = HERE / "standin"
CODE_MIN, CODE_MAX = -32768, 32639

# (E, master code m, release code), worked by hand: m / 2^E to the nearest whole number, ties away from zero, then
# clamped to [CODE_MIN, CODE_MAX]. The halfway rows are the ones a ties-to-even rounding (torch.round) gets wrong.
TABLE = [
    (0, 0, 0), (0, 12, 12), (0, -12, -12), (0, 32639, 32639), (0, 32640, 32639), (0, 40000, 32639),
    (0, -32768, -32768), (0, -40000, -32768),
    (1, 0, 0), (1, 1, 1), (1, -1, -1), (1, 2, 1), (1, -2, -1), (1, 3, 2), (1, -3, -2), (1, 4, 2), (1, -4, -2),
    (1, 5, 3), (1, -5, -3), (1, 6, 3), (1, -6, -3), (1, 7, 4), (1, -7, -4),
    (1, 65277, 32639), (1, 65279, 32639), (1, -65535, -32768), (1, -65537, -32768),
    (2, 1, 0), (2, -1, 0), (2, 2, 1), (2, -2, -1), (2, 3, 1), (2, -3, -1), (2, 5, 1), (2, 6, 2), (2, -6, -2),
    (2, 7, 2), (2, 10, 3), (2, -10, -3),
    (3, 3, 0), (3, 4, 1), (3, -4, -1), (3, 5, 1), (3, 11, 1), (3, 12, 2), (3, -12, -2), (3, 20, 3), (3, -20, -3),
]
# (E, x = stored value * 2^(F+E) off the master grid, release code), worked by hand from finetune.export_grid:
# E = 0: intft.grid.to_grid, ties away from zero; E > 0: torch.round (ties to even) to the master grid first.
OFF_TABLE = [
    (0, 2.5, 3), (0, -2.5, -3), (0, 3.5, 4), (0, 0.25, 0), (0, -0.75, -1),
    (1, 2.5, 1), (1, -2.5, -1), (1, 3.5, 2), (1, 0.25, 0), (1, -0.75, -1), (1, 6.5, 3),
]
F = 12                                          # intft.grid.PROJ_F: a layer projection of a zero checkpoint
failures = []


def check(ok, what):
    if not ok:
        failures.append(what)
        print(f"FAIL {what}")
    return ok


def text_of(path, rev):
    """A file's text in the working tree, or at git revision rev."""
    if rev is None:
        return (REPO / path).read_text()
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:{path}"], capture_output=True, text=True)
    if r.returncode:
        raise FileNotFoundError(f"{rev}:{path}: {r.stderr.strip()}")
    return r.stdout


def pieces(src, names, path):
    """A module of the named top-level functions and assignments of src (only those), compiled."""
    tree = ast.parse(src)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t for t in node.targets if isinstance(t, (ast.Name, ast.Tuple))]
            got = {e.id for t in targets for e in (t.elts if isinstance(t, ast.Tuple) else [t])
                   if isinstance(e, ast.Name)}
            if got & names:
                keep.append(node)
    found = {n.name for n in keep if isinstance(n, ast.FunctionDef)} | {
        e.id for n in keep if isinstance(n, ast.Assign) for t in n.targets
        for e in (t.elts if isinstance(t, ast.Tuple) else [t]) if isinstance(e, ast.Name)}
    return compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), names - found


# --------------------------------------------------------------------------- plain numbers in place of tensors
def _x(v):
    return v.x if isinstance(v, Num) else v


class Num:
    """One number with the tensor methods the exporters call."""
    dtype = "float32"

    def __init__(self, x):
        self.x = x

    def detach(self):
        return self

    def double(self):
        return Num(float(self.x))

    float = double

    def abs(self):
        return Num(abs(self.x))

    def clamp(self, lo, hi):
        return Num(min(max(self.x, lo), hi))

    def to(self, *args, **kw):
        return self

    def __mul__(self, o):
        return Num(self.x * _x(o))

    __rmul__ = __mul__

    def __add__(self, o):
        return Num(self.x + _x(o))

    __radd__ = __add__

    def __sub__(self, o):
        return Num(self.x - _x(o))

    def __rshift__(self, o):
        return Num(self.x >> _x(o))

    def __lshift__(self, o):
        return Num(self.x << _x(o))


TORCH = SimpleNamespace(
    sign=lambda v: Num((_x(v) > 0) - (_x(v) < 0)),
    round=lambda v: Num(float(round(_x(v)))),          # Python's round of a float: ties to even, as torch.round
    floor=lambda v: Num(float(math.floor(_x(v)))),
    copysign=lambda a, b: Num(math.copysign(_x(a), _x(b))),
    no_grad=lambda: (lambda f: f), int64="int64", int32="int32")


def exporters():
    """(export_state(m, E), export_grid(x, E), round_half_away(x)) as written in intft/core.py, finetune.py and
    intft/grid.py, on plain numbers: each returns the release code (value * 2^F)."""
    grid_src = (REPO / "intft" / "grid.py").read_text()
    code, missing = pieces(grid_src, {"round_half_away", "codes_for", "to_grid", "CODE_MIN", "CODE_MAX"}, "grid.py")
    if missing:
        raise SystemExit(f"intft/grid.py: no {sorted(missing)}")
    grid = {"torch": TORCH}
    exec(code, grid)  # noqa: S102  (the repository's own functions)
    code, missing = pieces((REPO / "finetune.py").read_text(), {"export_grid"}, "finetune.py")
    if missing:
        raise SystemExit("finetune.py: no export_grid")
    intft = SimpleNamespace(to_grid=grid["to_grid"], grid=SimpleNamespace(CODE_MIN=grid["CODE_MIN"],
                                                                         CODE_MAX=grid["CODE_MAX"]))
    fin = {"torch": TORCH, "intft": intft}
    exec(code, fin)  # noqa: S102

    loop = None                                  # IntLM.export_state: the statements of its loop over the weights
    for node in ast.walk(ast.parse((REPO / "intft" / "core.py").read_text())):
        if isinstance(node, ast.FunctionDef) and node.name == "export_state":
            loop = next((s for s in node.body if isinstance(s, ast.For)), None)
    if loop is None:
        raise SystemExit("intft/core.py: no loop in IntLM.export_state")
    body = compile(ast.Module(body=loop.body, type_ignores=[]), "core.py:export_state", "exec")

    def export_state(m, e):                      # E > 0 only: with E 0 it returns the master codes as they are
        w = SimpleNamespace(codes=lambda: Num(m), f=F + e)   # IntLM keeps a trained weight at F + extra bits
        env = {"torch": TORCH, "self": SimpleNamespace(extra=e), "w": w, "n": "x", "out": {}}
        exec(body, env)  # noqa: S102
        return env["out"]["x"].x * 2.0 ** (w.f - e)

    def export_grid(x, e):
        return fin["export_grid"](Num(x * 2.0 ** -(F + e)), F, e).x * 2.0 ** F

    return export_state, export_grid, lambda x: grid["round_half_away"](Num(x)).x


def part_a(rev):
    src = text_of("tools/compare_trained.py", rev)
    code, missing = pieces(src, {"release_code", "CODE_MIN", "CODE_MAX"}, "compare_trained.py")
    if not check("release_code" not in missing, "tools/compare_trained.py states no release_code (the exporter's "
                 "rule is not stated once for the tools)"):
        return
    env = {}
    exec(code, env)  # noqa: S102
    bad = [(e, m, want, env["release_code"](m, e)) for e, m, want in TABLE if env["release_code"](m, e) != want]
    check(not bad, f"release_code against the hand table: (E, m, want, got) {bad[:6]}")
    halfway = [(e, m) for e, m, want in TABLE if e and m % (1 << e) == 1 << (e - 1) and round(m / 2 ** e) != want]
    check(len(halfway) >= 8, f"the table holds halfway values where ties to even differs ({len(halfway)})")
    export_state, export_grid, round_half_away = exporters()
    bad = [(e, m, want, export_state(m, e)) for e, m, want in TABLE if e and export_state(m, e) != want]
    check(not bad, f"IntLM.export_state as written against the hand table: (E, m, want, got) {bad[:6]}")
    bad = [(e, m, want, export_grid(m, e)) for e, m, want in TABLE if e and export_grid(m, e) != want]
    check(not bad, f"finetune.export_grid as written against the hand table: (E, m, want, got) {bad[:6]}")
    bad = [(e, x, want, export_grid(x, e)) for e, x, want in OFF_TABLE if export_grid(x, e) != want]
    check(not bad, f"finetune.export_grid off the master grid: (E, x, want, got) {bad[:6]}")
    bad = [(x, round_half_away(x)) for x in (0.5, -0.5, 1.5, -1.5, 2.5, -2.5)
           if round_half_away(x) != math.copysign(math.floor(abs(x) + 0.5), x)]
    check(not bad, f"intft.grid.round_half_away: ties away from zero {bad}")
    print(f"part A: release_code, IntLM.export_state and finetune.export_grid on {len(TABLE)} master codes "
          f"({len(halfway)} halfway) and {len(OFF_TABLE)} off-grid values")


# --------------------------------------------------------------------------- part B: the tools on stand-ins
def sha(name, data):
    h = hashlib.sha256()
    h.update(name.encode())
    h.update(data)
    return h.hexdigest()


def part_b(rev, np):
    tmp = Path(tempfile.mkdtemp(prefix="check_release_rule."))
    try:
        (tmp / "intft").mkdir()
        (tmp / "tools").mkdir()
        for f in ("__init__.py", "grid.py"):
            shutil.copy(REPO / "intft" / f, tmp / "intft" / f)
        for f in ("precision_ladder.py", "compare_trained.py"):
            (tmp / "tools" / f).write_text(text_of(f"tools/{f}", rev))
        sys.path.insert(0, str(STANDIN))
        import safetensors.torch as st_torch
        name = "model.layers.0.mlp.gate_proj.weight"
        (tmp / "model").mkdir()
        st_torch.save_file({name: np.zeros((2, 8), np.float32)}, tmp / "model" / "model.safetensors")

        def master_file(path, x, e):           # stored values x * 2^-(F+E) as float32 (exact for these)
            st_torch.save_file({name: (np.asarray(x, np.float64) * 2.0 ** -(F + e)).astype(np.float32)
                                .reshape(2, -1)}, path)
            return path

        spec = importlib.util.spec_from_file_location("ladder_under_check", tmp / "tools" / "precision_ladder.py")
        ladder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ladder)
        ms = [m for e, m, _ in TABLE if e == 1] + [0]          # the clamp edges included; an even count
        want = [w for e, _, w in TABLE if e == 1] + [0]
        path = master_file(tmp / "x1.safetensors", ms, 1)
        fracs = {name: F}
        for arm in ("int", "fp"):
            codes, off, h_codes, h_file = ladder.load_run(path, fracs, arm, 1)
            got = codes[name].numpy().reshape(-1).tolist()
            check(got == want, f"load_run {arm} arm, E 1: codes {got}, the exporter gives {want}")
            check(off == 0, f"load_run {arm} arm, E 1: {off} weights counted off the master grid (none is)")
            check(h_codes == sha(name, np.asarray(want, np.int32).tobytes()),
                  f"load_run {arm} arm: codes sha256 is not names plus release codes as int32")
            data = (np.asarray(ms, np.int32) if arm == "int" else
                    (np.asarray(ms, np.float64) * 2.0 ** -(F + 1)).astype(np.float32)).tobytes()
            check(h_file == sha(name, data), f"load_run {arm} arm: the file hash is not its trainer's")
        r = dict(name="fp32", process="sweep", arm="fp", kind="float32", tensor_file=path, args={"extra_bits": "1"},
                 rec={"sha256_master": sha(name, (np.asarray(ms, np.float64) * 2.0 ** -(F + 1))
                                           .astype(np.float32).tobytes())})
        try:
            got = ladder.load_checked(r, fracs)[0][name].numpy().reshape(-1).tolist()
            check(got == want, f"load_checked of a float arm trained with --extra-bits 1: codes {got}, want {want}")
        except SystemExit as error:
            check(False, f"load_checked of a float arm trained with --extra-bits 1 stopped: {error}")
        for e in (0, 1):
            xs = [x for ee, x, _ in OFF_TABLE if ee == e]
            ws = [w for ee, _, w in OFF_TABLE if ee == e]
            if len(xs) % 2:                    # two rows
                xs, ws = xs + [0.0], ws + [0]
            codes, off, *_ = ladder.load_run(master_file(tmp / f"off{e}.safetensors", xs, e), fracs, "fp", e)
            got = codes[name].numpy().reshape(-1).tolist()
            check(got == ws, f"load_run E {e} off the master grid: codes {got}, export_grid gives {ws}")
            n_off = sum(1 for x in xs if x != int(x))
            check(off == n_off, f"load_run E {e}: {off} weights counted off the master grid, {n_off} are")
        # compare_trained.py: OTHER differs from REF below the release grid only (1 and 2, 3 and 4, -1 and -2 give
        # the same release codes at E 1), and once for real (5 -> 3, 7 -> 4)
        ref = [1, 3, -1, 5, 0, 0, 0, 0]
        other = [2, 4, -2, 7, 0, 0, 0, 0]
        args = [str(master_file(tmp / "ref.safetensors", ref + [0] * 8, 1)),
                str(master_file(tmp / "other.safetensors", other + [0] * 8, 1)), "--base-model", str(tmp / "model")]
        if "--extra-bits" in text_of("tools/compare_trained.py", rev):
            args += ["--extra-bits", "1"]
        env = dict(os.environ, PYTHONPATH=str(STANDIN), PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([sys.executable, "-B", str(tmp / "tools" / "compare_trained.py"), *args],
                           capture_output=True, text=True, env=env)
        if check(p.returncode == 0, f"compare_trained.py exit {p.returncode}: {p.stderr.strip()[-300:]}"):
            row = json.loads(p.stdout)["files"]["other.safetensors"]
            check(row["differ"] == 1, f"compare_trained.py --extra-bits 1: differ {row['differ']}, the release codes "
                                      "differ in 1 weight")
            check(row.get("off_grid", 0) == 0, f"compare_trained.py: off_grid {row.get('off_grid')}")
        print("part B: precision_ladder.load_run, load_checked and compare_trained.py on master files "
              f"({len(ms)} codes at E 1, {len(OFF_TABLE)} off the grid)")
    finally:
        for f in sorted(tmp.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            f.rmdir() if f.is_dir() else f.unlink()
        tmp.rmdir()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rev", default=None, help="check the tools at this git revision (default: the working tree)")
    a = p.parse_args()
    where = f"at {a.rev}" if a.rev else "in the working tree"
    try:
        part_a(a.rev)
        try:
            import numpy as np
        except ModuleNotFoundError:
            np = None
        if np is not None:
            part_b(a.rev, np)
    except FileNotFoundError as error:
        print(f"check_release_rule: missing {error}", file=sys.stderr)
        sys.exit(2)
    if failures:
        print(f"check_release_rule: {len(failures)} failed (tools {where})")
        sys.exit(1)
    print(f"check_release_rule: all passed (tools {where}; "
          + ("parts A and B)" if np is not None else "part A only: part B needs numpy, e.g. "
             "/opt/homebrew/bin/python3.14)"))


if __name__ == "__main__":
    main()
