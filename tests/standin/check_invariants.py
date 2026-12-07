"""Three properties of intft/core.py that no other check states: rshift's tie rule, the width of SiLU's slope,
and a forward pass that does not depend on the rest of the batch.

1. rshift(x, s), documented as "x / 2^s rounded to nearest, ties upward. A negative s shifts left." Over
   every s from -2 to 70 and x of at most 62 bits (the widest value the core allows: need() refuses more),
   with exact halves (k 2^s + 2^(s-1), positive and negative k), their neighbours and random x, on int64
   tensors under the stand-in's traps, the result must equal floor(x / 2^s + 1/2) computed with fractions
   (0 for s > 62, x 2^-s for s <= 0). And the tie rule's one-sided bias: over whole periods of x (s = 1 to
   12), the mean of rshift(x, s) - x / 2^s must be exactly 2^-(s+1). Exact rules from the docstring.
2. SiLU's slope, which layer() caches for the backward pass and layer_back() multiplies with gmul(..., c.slope,
   31, P), declaring 31 bits (and keep() stores it in int32). The statements that compute it are taken from
   the source of IntLM.layer (`sg = ...`, `ba = ...`, `slope = ...`, found with ast, not copied) and run on a
   grid of activations a: steps of 1/4000 over [-30, 30], 20,001 codes around each extreme of SiLU'
   (a = +-2.3994) and +-(2^j - 1) for every width j up to 60, one at a time (where mulsh refuses a width
   with OverflowError, that is a refusal, not a wrong slope; the smallest refused width is printed), for
   frac 16 (the first results' sigmoid and the fine one), 20, 24 and 26. Pass rule: bits(slope) <= 31
   everywhere (from an error analysis: |SiLU'| <= 1.0999, so the slope stays below 1.1 * 2^30 plus a
   rounding error of a few units, inside 2^31), and |slope - 2^30 SiLU'(a)| <= SLOPE_TOL = 64 units of
   2^-30 (the measured value plus a margin: 27.5 with the first results' sigmoid and 12.7 with the fine
   one on revision 8). Then, on the real path, one forward pass with keep=True, every layer trained, of a
   model with wide gate codes must cache every slope as a tensor (not a rounded Kept) of at most 31 bits.
3. Batch independence of the forward pass. rms_fwd's docstring: "With per_row each row takes its pre-shift
   from its own largest value, so a row's result does not depend on the other rows of the tensor." Every
   setting with norm_shift_per_row on (describe(); the default for anything but frac 16, res_frac 16) is
   claimed: each sequence's logits alone (batch of 1) must equal its logits inside batches of 2 and 3, at
   every position, integer for integer, over 4 layouts and 6 settings with the product backends and
   attention forms rotating. The first results' forward (norm_rows off) keeps one pre-shift per tensor and is
   not claimed; how many of its sequences differ is printed for information.

Usage:
    python3 tests/standin/check_invariants.py [--core PATH] [--seed S]

Needs numpy. About 10 s. Exit 0 if every check passes, 1 if one fails.
"""
import argparse
import ast
import math
import random
import sys
import textwrap
import time
from fractions import Fraction
from types import SimpleNamespace

import harness as h

ft = h.ft
SLOPE_TOL = 64                  # units of 2^-P
BASE = dict(seed=1, D=16, H=4, Gk=2, I=32, V=40, L=2)


class Checks:
    def __init__(self):
        self.fails = []

    def __call__(self, name, ok, detail=""):
        print(("ok   " if ok else "FAIL ") + name + (": " + detail if detail else ""))
        if not ok:
            self.fails.append(name)


# ----------------------------------------------------------------------------- 1. rshift
def check_rshift(core, rng, check):
    top = (1 << 62) - 1
    worst = None
    n = 0
    for s in range(-2, 71):
        xs = [0, 1, -1, top, -top]
        if s >= 1:
            half, unit = 1 << (s - 1), 1 << s
            m = top >> s                                            # 0 once s reaches 62
            ks = [0, 1, -1, 2, -2, 7, -8] + ([rng.randint(-m, m) for _ in range(40)] if m else [])
            for k in ks:
                for x in (k * unit + half, k * unit - half, k * unit + half - 1, k * unit + half + 1, k * unit):
                    if -top <= x <= top:
                        xs.append(x)
        else:
            xs = [x >> 2 for x in xs] + [rng.randint(-(top >> 2), top >> 2) for _ in range(40)]
        xs += [rng.randint(-top, top) for _ in range(40)] if s >= 1 else []
        got = core.rshift(ft.tensor(xs, dtype=ft.int64), s).tolist()
        for x, v in zip(xs, got):
            n += 1
            want = math.floor(Fraction(x, 1 << s) + Fraction(1, 2)) if s >= 1 else x << -s
            if v != want and worst is None:
                worst = (x, s, v, want)
    check("rshift: x / 2^s rounded to nearest, ties upward, for x of at most 62 bits and s from -2 to 70",
          worst is None, f"{n} values" if worst is None else
          "first difference: rshift(%d, %d) = %d, wanted %d" % worst)
    bad = []
    for s in range(1, 13):
        xs = list(range(-(4 << s), 4 << s))
        got = core.rshift(ft.tensor(xs, dtype=ft.int64), s).tolist()
        mean = sum(Fraction(v) - Fraction(x, 1 << s) for x, v in zip(xs, got)) / len(xs)
        if mean != Fraction(1, 2 << s):
            bad.append((s, mean))
    check("rshift: mean signed error over whole periods is exactly 2^-(s+1) (ties upward), s = 1..12", not bad,
          "" if not bad else f"s {bad[0][0]}: mean {bad[0][1]}")


# ----------------------------------------------------------------------------- 2. SiLU's slope
def slope_statements(core):
    """The statements of IntLM.layer that assign sg, ba and slope, as one compiled block."""
    src = textwrap.dedent(__import__("inspect").getsource(core.IntLM.layer))
    fn = ast.parse(src).body[0]
    picked = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("sg", "ba", "slope"):
                picked.setdefault(node.targets[0].id, node)
    missing = {"sg", "ba", "slope"} - set(picked)
    if missing:
        raise LookupError("IntLM.layer assigns no " + ", ".join(sorted(missing)))
    block = ast.Module(body=[picked[k] for k in ("sg", "ba", "slope")], type_ignores=[])
    return compile(block, "<IntLM.layer: sg, ba, slope>", "exec"), "\n".join(
        ast.get_source_segment(src, picked[k]) for k in ("sg", "ba", "slope"))


def silu_slope(x):
    s = 1.0 / (1.0 + math.exp(-x)) if x > -700 else 0.0
    return s * (1.0 + x * (1.0 - s))


def check_slope(core, check):
    code, text = slope_statements(core)
    print("   statements under test:\n      " + text.replace("\n", "\n      "))
    tab, P = ft.tensor(core.EXP2, dtype=ft.int64), core.P
    peak = 2.399357280515467                                        # SiLU'' = 0 at +-this
    for A, old in ((16, True), (16, False), (20, False), (24, False), (26, False)):
        av = {round(i * (1 << A) / 4000) for i in range(-120000, 120001)}
        for c in (peak, -peak):
            mid = round(c * (1 << A))
            av.update(range(mid - 10000, mid + 10001))
        av = sorted(av)
        me = SimpleNamespace(tab=tab, old=old)

        def slopes(vals):
            ns = dict(vars(core), self=me, a=ft.tensor(vals, dtype=ft.int64), A=A)
            exec(code, ns)                                          # noqa: S102  (the core's own statements)
            return ns["slope"].tolist()
        sl = slopes(av)
        refused = []                                                # one by one: a refusal is not a wrong slope
        for j in range(1, 61):
            for sign in (1, -1):
                try:
                    sl += slopes([sign * ((1 << j) - 1)])
                    av.append(sign * ((1 << j) - 1))
                except OverflowError:
                    refused.append(j)
        wide = max(abs(v).bit_length() for v in sl)
        err = max(abs(v - silu_slope(a / (1 << A)) * (1 << P)) for a, v in zip(av, sl))
        check(f"SiLU slope, frac {A}{' (first results sigmoid)' if old else ''}: at most 31 bits and within "
              f"{SLOPE_TOL} units of 2^30 SiLU'(a)", wide <= 31 and err <= SLOPE_TOL,
              f"{len(av)} activations, widest {wide} bits, largest error {err:.1f} units"
              + (f"; activations of {min(refused)} bits and more refused (OverflowError)" if refused else ""))
    for frac, res, extra in ((16, None, {}), (24, 32, {}), (26, 32, dict(state={"act": 32}))):
        model, fracs = h.make_model(**dict(BASE, wscale=1.0, nscale=15.9, scales={"gate_proj": 7.9, "up_proj": 7.9}))
        ilm = core.IntLM(model, fracs, h.trained_names(model), gemm="ref", frac=frac, res_frac=res, **extra)
        ids, _ = h.batch(4, 3, 8, 40)
        _, caches = ilm.run(ids, keep=True)                         # every layer trained: every layer cached
        sl = [c.slope for c in caches]
        tensors = all(ft.is_tensor(t) for t in sl)
        wide = max(core.bits(t) if ft.is_tensor(t) else 99 for t in sl)
        check(f"SiLU slope on the forward path, frac {frac} res {res} {extra or ''}: cached as tensors of at "
              "most 31 bits", tensors and wide <= 31, f"widest {wide} bits")


# ----------------------------------------------------------------------------- 3. batch independence
LAYOUTS = [("llama", {}), ("phi3", {}), ("olmo", {}), ("llama", dict(qknorm=True, bias=True, H=4, Gk=1))]
SETTINGS = [(16, 16, True), (20, 28, None), (24, 32, None), (26, 32, None), (12, 20, None), (8, 16, None)]
BACKENDS = [("ref", "int64"), ("int8", "f64"), ("f64", "int64"), ("crt", "f64")]


def check_batch(core, check):
    claimed = differ = 0
    legacy = legacy_differ = 0
    first = None
    i = 0
    for layout, extra in LAYOUTS:
        model, fracs = h.make_model(**dict(BASE, layout=layout, wscale=1.0, nscale=6.0, **extra))
        ids, _ = h.batch(7, 3, 6, 40)
        T = ids.shape[1]
        for frac, res, rows in SETTINGS + [(16, None, None)]:
            gemm, attn = BACKENDS[i % len(BACKENDS)]
            i += 1
            ik = dict(gemm=gemm, attn=attn, frac=frac, res_frac=res)
            if rows is not None:
                ik["norm_rows"] = rows
            ilm = core.IntLM(model, fracs, [], **ik)
            per_row = bool(ilm.describe()["norm_shift_per_row"])

            def logits(batch, b):
                rows_b = ft.tensor(list(range(b * T, (b + 1) * T)))
                return ilm.logits(batch, rows_b).tolist()
            for b in range(3):
                alone = logits(ids[b:b + 1], 0)
                inside = [logits(ids[:2], b) if b < 2 else None, logits(ids, b)]
                same = all(x is None or x == alone for x in inside)
                if per_row:
                    claimed += 1
                    differ += not same
                    if not same and first is None:
                        first = f"{layout}{extra or ''} {ik} sequence {b}"
                else:
                    legacy += 1
                    legacy_differ += not same
    check("forward batch independence where norm_shift_per_row is on: each sequence's logits alone equal "
          "its logits in batches of 2 and 3", claimed and not differ,
          f"{claimed} sequences, {differ} differ" + (f"; first: {first}" if first else ""))
    print(f"     (not claimed) the first results' forward, one pre-shift per tensor: {legacy_differ} of {legacy} "
          "sequences differ alone and in a batch")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", help="core.py to check (default: the working tree's intft/core.py)")
    ap.add_argument("--seed", type=int, default=13, help="seed of the random cases (default 13)")
    args = ap.parse_args()
    t0 = time.time()
    core = h.load_core(args.core)
    check = Checks()
    check_rshift(core, random.Random(args.seed), check)
    check_slope(core, check)
    check_batch(core, check)
    print(f"check_invariants: {'all checks passed' if not check.fails else f'{len(check.fails)} FAILED'}, "
          f"{time.time() - t0:.0f}s")
    return 1 if check.fails else 0


if __name__ == "__main__":
    sys.exit(main())
