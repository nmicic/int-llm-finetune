"""The core's backward pass against the same formulas in unbounded integers without gradient rounding.

Each run trains every projection of a tiny model for one backward pass twice: once with the core as it is,
under the stand-in's int64 range checks, and once with harness.make_ideal's copy (unbounded integers, no
gradient rounding or fitting, products formed whole; the gradient entering the first product, the head's,
gets 300 more bits, the norm backward uses the forward's mantissa and, where the run has grad_bits off the
default forward, the loss probabilities have the run's extra bits). The forward pass of the two must give
the same logits, integer for integer. For every trained matrix it reports "bits": -log2(largest
difference / largest ideal entry). The ideal shares the loss softmax and its "minus one" with the code
under test, so the bits say nothing about the loss gradient's own accuracy (check_units.py checks that).

Without --sweep: a ladder of 12 settings (fractional bits of the activations and residual, gradient width)
on one tiny Llama-layout model; prints the bits per matrix. About 1-2 s.
With --sweep: layouts x weight magnitudes x fractional bits x gradient widths, with the training state,
attention and GEMM backends and extra weight bits rotating through the runs; every --stride-th combination
runs (3780 in all, about 10 minutes; stride 5 gives 756, about 1.5 minutes). Prints the lowest
precision among matrices above the rounding floor.

With --vocab: larger vocabularies, where the loss gradient's tail over the vocabulary adds up. For V in
VOCABS (300, 5,000 and 40,000) x the head as made or with codes over its full range (lm_head x 15.9) x
VOCAB_SETTINGS (frac/res_frac/grad_bits 24/32/32, 20/28/16, 26/32/48 and 16/16/32 with norm_rows on: every
one off the default forward, so the wide loss head is in use), the same comparison runs (the int8 GEMM below
V 6,000, the reference GEMM above, where the stand-in's int8 emulation is slow), together with the same
setting at V 40 as a baseline. Pass rule, for every run: it completed, its forward matched the ideal, at
most n / 1000 gradient entries changed sign against the ideal (n = 4,608; a sign flip needs an entry within
one rounding of zero), and its lowest precision ("worst bits") is at most VOCAB_MARGIN = 2 bits below that of
the V 40 baseline: the vocabulary may not cost precision. The margin is the measured value plus a margin, not
an error analysis: on revision 8 (2026-12-07) every run kept 23.7-28.3 bits (grad_bits 16 and 32) or
41.6-42.8 (grad_bits 48), at most 1.2 bits below its baseline, with no sign flip. About 1 minute.

Both modes count the forms of mm_shift the core used (one product; one operand cut at or above the shift;
one cut below the shift; both cut; refused) and how many pieces the norm backward's row sums took. Exit 0
only if no run raised (a value left int64, a refusal, any other error) and every forward matched the ideal,
and with --vocab every run met the pass rule above; 1 otherwise.

Usage:
    python3 tests/standin/check_ideal.py [--core PATH]
    python3 tests/standin/check_ideal.py --sweep [--stride N] [--core PATH]
    python3 tests/standin/check_ideal.py --vocab [--core PATH]

Needs numpy.
"""
import argparse
import collections
import itertools
import math
import sys
import time
from fractions import Fraction

import harness as h

ft = h.ft
PRE = 300                       # extra bits for the gradient entering the ideal run's first product (the head's)
BASE = dict(seed=1, D=16, H=4, Gk=2, I=32, V=40, L=2)


class Counters:
    """Wraps the core's _cut, mm_shift and _dot_shift to count which form each call took."""

    def __init__(self, core):
        self.count = collections.Counter()
        self._frames = []                                           # cuts made by the innermost counted call
        cut0, mms0, dot0 = core._cut, core.mm_shift, core._dot_shift

        def _cut(x, s):
            caller = sys._getframe(1).f_code.co_name
            if caller in ("mm_shift", "_dot_shift"):                # always inside the wrappers below
                self._frames[-1].append((x, s))
            else:
                self.count[f"cut in {caller}"] += 1
            return cut0(x, s)

        def mm_shift(mm, x, y, sh, bx, by, ld, lim=62, y_fixed=False):
            calls, cuts = [0], []
            who = sys._getframe(1).f_code.co_name

            def counted(u, v):
                calls[0] += 1
                return mm(u, v)
            self._frames.append(cuts)
            try:
                out = mms0(counted, x, y, sh, bx, by, ld, lim, y_fixed)
            except OverflowError:
                self.count[f"mm_shift in {who}: refused"] += 1
                raise
            finally:
                self._frames.pop()
            self.count[f"mm_shift in {who}: {self.form(calls[0], cuts, x, sh)}"] += 1
            return out

        def _dot_shift(d, y, c, sh):
            cuts = []
            self._frames.append(cuts)
            try:
                out = dot0(d, y, c, sh)
            finally:
                self._frames.pop()
            self.count[f"row sum in {len(cuts) + 1} piece(s)"] += 1
            return out

        core._cut, core.mm_shift, core._dot_shift = _cut, mm_shift, _dot_shift

    @staticmethod
    def form(calls, cuts, x, sh):
        if calls == 1:
            return "one product"
        if calls == 4:
            return "both cut"
        (operand, at), = cuts
        side = "x" if operand is x or operand is getattr(x, "x", None) else "y"
        return f"{side} cut at or above the shift" if at >= sh else f"{side} cut below the shift"

    def report(self):
        print("forms used by the core:")
        for k in sorted(self.count):
            print(f"   {self.count[k]:8d}  {k}")


def grads(core, model, fracs, names, ids, labels, ik, ideal=False, wide_head=False):
    """(gradients by name as (codes, exponent), logits codes of every position, loss, the IntLM). The ideal
    takes the forms the actual run takes with grad_bits: the norm backward with the forward's mantissa and,
    with `wide_head`, the loss probabilities with their extra bits."""
    ft.TRAP.mode = "off" if ideal else "raise"
    try:
        ilm = core.IntLM(model, fracs, list(names), **ik)
        if ideal:
            orig, first = ilm.gmm, [True]

            def gmm(g, w):
                if first[0]:
                    first[0] = False
                    g = core.G(g.c << PRE, g.e + PRE)
                return orig(g, w)
            ilm.gmm = gmm

            def rms_back(dy, nw, cache):                            # the wide form: the forward's mantissa
                if nw is None:
                    return core.ln_bwd(dy, cache, ilm.A, 1)
                return core.rms_bwd(dy, nw[0], nw[1], cache, ilm.A, 1)
            ilm.rms_back = rms_back
            if hasattr(ilm, "wide_head"):
                ilm.wide_head = wide_head and not ilm.old
                if ilm.wide_head:                                   # the head's product goes through gprod, not gmm
                    prod = ilm.gprod

                    def gprod(mm, g, y, by, ld, e, fixed=True):
                        if first[0] and y is ilm.head:
                            first[0] = False
                            g = core.G(g.c << PRE, g.e + PRE)
                        return prod(mm, g, y, by, ld, e, fixed)
                    ilm.gprod = gprod
        out = {}

        def sink(w, g):
            out[w.name] = (g.c.a.copy(), g.e)
        loss = ilm.backward(ids, labels, sink)
        B, T = ids.shape
        x, _ = ilm.run(ids)
        z = ilm.head_codes(x[ft.tensor(list(range(B * T)))])[0]
        return out, z.a.tolist(), loss, ilm
    finally:
        ft.TRAP.mode = "raise"


def compare(ga, gi):
    """Per matrix: bits (-log2 of the largest difference over the largest ideal entry; 99 if equal), sign
    flips and the number of entries."""
    res = {}
    for name in gi:
        (ca, ea), (ci, ei) = ga[name], gi[name]
        e = max(ea, ei)
        fa = [int(v) << (e - ea) for v in ca.ravel().tolist()]
        fi = [int(v) << (e - ei) for v in ci.ravel().tolist()]
        top = max(abs(v) for v in fi) or 1
        diff = max(abs(a - b) for a, b in zip(fa, fi))
        flips = sum(1 for a, b in zip(fa, fi) if (a > 0) != (b > 0) or (a < 0) != (b < 0))
        res[name] = dict(bits=(-math.log2(Fraction(diff, top)) if diff else 99.0), flips=flips, n=len(fa))
    return res


def short(name):
    p = name.split(".")
    return p[2] + "." + p[-2].replace("_proj", "")


def run_one(core, ideal, mk, ik, B=2, T=6, bseed=3):
    """One setting: {"error": text} if the core raised, else the comparison with the ideal."""
    model, fracs = h.make_model(**mk)
    V = model.state_dict()["lm_head.weight"].shape[0]
    names = h.trained_names(model)
    ids, labels = h.batch(bseed, B, T, V)
    iki = {**ik, "grad_bits": None}                              # the ideal keeps every bit: no gradient width
    iki.update(attn="int64", gemm="ref")
    try:
        ga, za, _, ilm = grads(core, model, fracs, names, ids, labels, dict(ik))
    except Exception as e:  # noqa: BLE001  (every kind of failure is reported, counted and fails the check)
        return {"error": f"{type(e).__name__}: {str(e)[:220]}"}
    gi, zi, _, _ = grads(ideal, model, fracs, names, ids, labels, iki, ideal=True,
                         wide_head=ik.get("grad_bits") is not None)
    res = compare(ga, gi)
    tops = {}
    for name, (ci, ei) in gi.items():
        m = max(abs(int(v)) for v in ci.ravel().tolist())
        tops[name] = (math.log2(m) - ei) if m else float("-inf")
    best = max(tops.values())
    worst, wname, floor = 99.0, None, 0
    for name, r in res.items():
        if tops[name] < best - 16:                                  # a matrix whose gradient is at the rounding floor
            floor += 1
            continue
        if r["bits"] < worst:
            worst, wname = r["bits"], short(name)
    return dict(forward_same=za == zi, worst=round(worst, 1), wname=wname, floor=floor, shifted=ilm.shifted,
                flips=sum(r["flips"] for r in res.values()), n=sum(r["n"] for r in res.values()),
                per={short(k): round(v["bits"], 1) for k, v in res.items()})


def ladder(core, ideal, counters):
    bad = 0
    for frac, res in ((16, None), (20, 28), (24, 32)):
        for gw in (None, 32, 40, 48):
            r = run_one(core, ideal, dict(BASE), dict(gemm="ref", frac=frac, res_frac=res, grad_bits=gw))
            print(f"frac {frac} res {res} grad_bits {gw}")
            if "error" in r:
                bad += 1
                print("   ERROR", r["error"])
                continue
            bad += not r["forward_same"]
            counters.count["cached activations stored shifted"] += r["shifted"]
            print(f"   forward identical: {r['forward_same']}  worst bits: {min(r['per'].values())}  "
                  f"sign flips: {r['flips']} / {r['n']}")
            print("   ", r["per"])
    return 12, bad


MAGS = [dict(wscale=0.25, nscale=1.0), dict(wscale=1.0, nscale=2.0), dict(wscale=3.0, nscale=6.0),
        dict(wscale=7.9, nscale=15.9, escale=4.0),
        dict(wscale=1.0, nscale=15.9, scales={"q_proj": 0.02, "k_proj": 0.02, "v_proj": 7.9}),
        dict(wscale=0.5, nscale=1.0, spike=(3, 5, 15.5)),
        dict(wscale=1.0, nscale=15.9, scales={"q_proj": 0.05, "k_proj": 7.9}),
        dict(wscale=0.3, nscale=1.0, escale=0.002),
        dict(wscale=0.4, nscale=1.0, scales={"gate_proj": 7.9, "up_proj": 7.9, "gate_up": 7.9})]
LAYOUTS = [("llama", {}), ("phi3", {}), ("olmo", {}), ("llama", dict(qknorm=True, bias=True)),
           ("llama", dict(D=32, H=2, Gk=1, hd=16)), ("llama", dict(H=4, Gk=1)),
           ("llama", dict(D=32, H=2, Gk=1, hd=16, qknorm=True))]
FRACS = [(16, None, None), (16, 16, True), (20, 28, None), (24, 32, None), (26, 32, None), (20, 20, None),
         (24, 24, None), (16, 28, False), (12, 20, None), (8, 16, None)]          # (frac, res_frac, norm_rows)
GWS = [None, 32, 40, 48, 16, 24]
STATES = [None, {"act": 32}, {"act": 32, "delta": 32, "grad": 32, "mom": 32},
          {"act": 32, "delta": 16, "grad": 16, "mom": 32}]
VARIANTS = [("int64", "ref", 0), ("f64", "ref", 0), ("int64", "int8", 7), ("f64", "f64", 12), ("int64", "crt", 3)]


def sweep_cases(stride):
    """(tag, model options, core options) of every stride-th combination of the sweep (check_budget.py runs
    the same ones)."""
    combos = list(itertools.product(range(len(LAYOUTS)), range(len(MAGS)), FRACS, GWS))
    for ci, (li, mi, (frac, res, rows_opt), gw) in enumerate(combos):
        if ci % stride:
            continue
        layout, extra = LAYOUTS[li]
        state = STATES[ci % len(STATES)]
        attn, gemm, xb = VARIANTS[(ci // 3) % len(VARIANTS)]
        mk = dict(BASE, layout=layout, **MAGS[mi])
        mk.update(extra)
        ik = dict(gemm=gemm, frac=frac, res_frac=res, grad_bits=gw, attn=attn, state=state, extra_bits=xb)
        if rows_opt is not None:
            ik["norm_rows"] = rows_opt
        tag = (f"{layout}{extra or ''} mag{mi} frac{frac}/{res}/{rows_opt} gw{gw} state{ci % len(STATES)} "
               f"{attn}/{gemm}/x{xb}")
        yield tag, mk, ik


def sweep(core, ideal, stride, counters):
    n, errors, first, fwd, lows = 0, collections.Counter(), {}, [], []
    for tag, mk, ik in sweep_cases(stride):
        r = run_one(core, ideal, mk, ik)
        n += 1
        if "error" in r:
            kind = r["error"].split(" at ")[0][:110]
            errors[kind] += 1
            first.setdefault(kind, (tag, r["error"]))
        elif not r["forward_same"]:
            fwd.append(tag)
        else:
            lows.append((r["worst"], tag, r["wname"], r["floor"]))
            counters.count["cached activations stored shifted"] += r["shifted"]
    print(f"{n} runs; forward differs from the unbounded forward: {len(fwd)}; runs that raised: {sum(errors.values())}")
    for t in fwd[:10]:
        print("   FORWARD DIFFERS", t)
    if errors:
        print("errors by kind:")
        for kind, c in errors.most_common():
            print(f"   {c:5d}  {kind}\n          first: {first[kind][0]}\n          {first[kind][1]}")
    lows.sort()
    print("lowest precision among matrices above the rounding floor (bits, setting, matrix, matrices at the floor):")
    for r in lows[:10]:
        print("  ", r)
    return n, len(fwd) + sum(errors.values())


VOCABS = (300, 5000, 40000)
VOCAB_HEADS = (None, {"lm_head": 15.9})
VOCAB_SETTINGS = ((24, 32, None, 32), (20, 28, None, 16), (26, 32, None, 48), (16, 16, True, 32))
VOCAB_MARGIN = 2.0          # bits a larger vocabulary may cost against V 40


def vocab(core, ideal, counters):
    """The --vocab runs and their pass rule (see the module docstring)."""
    n = bad = 0
    for heads in VOCAB_HEADS:
        for frac, res, rows, gw in VOCAB_SETTINGS:
            base = None
            for V in (40,) + VOCABS:
                mk = dict(BASE, V=V, scales=heads)
                ik = dict(gemm="int8" if V < 6000 else "ref", frac=frac, res_frac=res, grad_bits=gw)
                if rows is not None:
                    ik["norm_rows"] = rows
                tag = f"V {V} head {'x15.9' if heads else 'as made'} frac {frac}/{res}/{rows} gw {gw}"
                r = run_one(core, ideal, mk, ik)
                if "error" in r:
                    n, bad = n + 1, bad + 1
                    print(f"FAIL {tag}: {r['error']}")
                    continue
                counters.count["cached activations stored shifted"] += r["shifted"]
                if V == 40:
                    base = r["worst"]
                    print(f"     {tag}: baseline worst bits {base} ({r['wname']}), forward identical "
                          f"{r['forward_same']}, sign flips {r['flips']} / {r['n']}")
                    bad += not r["forward_same"]
                    continue
                n += 1
                why = []
                if not r["forward_same"]:
                    why.append("forward differs from the ideal")
                if r["flips"] > r["n"] // 1000:
                    why.append(f"{r['flips']} sign flips > {r['n'] // 1000}")
                if base is not None and r["worst"] < base - VOCAB_MARGIN:
                    why.append(f"worst bits {r['worst']} < baseline {base} - {VOCAB_MARGIN}")
                bad += bool(why)
                print(f"{'FAIL' if why else 'ok  '} {tag}: worst bits {r['worst']} ({r['wname']}), sign flips "
                      f"{r['flips']} / {r['n']}" + (": " + "; ".join(why) if why else ""))
    return n, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", help="core.py to check (default: the working tree's intft/core.py)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--sweep", action="store_true", help="run the sweep instead of the quick ladder")
    mode.add_argument("--vocab", action="store_true", help="run the larger vocabularies instead of the ladder")
    ap.add_argument("--stride", type=int, default=1, help="with --sweep, run every N-th combination (default 1)")
    args = ap.parse_args()
    if args.stride < 1:
        ap.error("--stride must be at least 1")
    t0 = time.time()
    core, ideal = h.load_core(args.core), h.make_ideal(args.core)
    counters = Counters(core)
    if args.vocab:
        n, bad = vocab(core, ideal, counters)
        counters.report()
        print(f"{n} vocabulary runs in {time.time() - t0:.0f}s: " + (
            "all completed, forward identical, no precision lost against V 40" if not bad
            else f"FAILED: {bad} run(s) broke the pass rule"))
        return 1 if bad else 0
    n, bad = sweep(core, ideal, args.stride, counters) if args.sweep else ladder(core, ideal, counters)
    counters.report()
    print(f"{n} runs in {time.time() - t0:.0f}s: " + ("all completed, every forward identical to the ideal" if not bad
                                                      else f"FAILED: {bad} run(s) raised or differ in the forward"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
