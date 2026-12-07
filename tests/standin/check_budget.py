"""The LIMIT budget of the backward pass's gradient products (IntLM.gprod), tested on every product it forms.

The stand-in traps at int64, three bits above LIMIT = 60, so a product that spends one bit too many passes
every other check. This one tests the budget itself. The statements of intft/core.py it tests:
  - the module docstring: "Before every product the gradient is rounded so that the exact sum fits LIMIT =
    60 bits";
  - mm_shift: "`mm(u, v)` must be exact whenever bits(u) + bits(v) + ld <= lim", with lim = LIMIT as gprod
    passes it, and gfit: "One exact product leaves it n = LIMIT - by - ld bits";
  - gprod: a wider gradient "is cut ... and the excess bits are rounded off the exact result".

Part 1, the sweep. IntLM.gprod is wrapped at class level, and so is the product function each call hands it
(the engine's mm, or the attention product in layer_back); the wrapper names its call site (function and
line of intft/core.py). On every combination of tests/standin/check_ideal.py's sweep at the stride (layouts,
weight magnitudes with the spike, fractional bits, gradient widths, states, backends), the core takes one
backward pass training every projection, and for every gprod call:
  - every product it forms, u @ v over k terms, has bits(u) + bits(v) + ld <= LIMIT, where ld is the call's
    declared bit length of the number of terms; (k - 1).bit_length() <= ld and bits(y) <= by, the call's
    declared widths, must hold too;
  - its result's worst case, bits(g.c) + by + ld - sh with sh = g.e + e - result.e (the bits rounded off),
    is at most LIMIT, and so is the result's actual width;
  - it does not refuse (an OverflowError from gprod or the products under it);
  - and no run raises anything else.
The forms are counted per call site by the number of products (one; one operand cut: two; both cut: four),
and the run must reach the both-cut form at least once (gprod's second branch, bg > 2n - 1, which only the
weight gradient reaches): a sweep that never reaches it fails as not covering it.

Part 2, unit cases of IntLM.gprod on a stand-in `self` with grad_bits 48 (or None), one in each branch
(direct with and without grad_bits; one cut next to a weight and next to a tensor, at n + 1 and at 2n - 1
bits; both cut at 2n bits and wider) with random and all-extreme operands: the result must be the exact
product divided by 2^sh and rounded once to nearest, ties upward, with sh >= 0, within the budget above.

Pass rule: no call of part 1 or 2 breaks a rule above, part 1 reached the both-cut form, and every unit case
equals its exact result. The bounds are the code's own claims (LIMIT, the declared widths), not measurements.
Prints, per call site, the calls, the forms and the widest product and result seen.

Usage:
    python3 tests/standin/check_budget.py [--core PATH] [--stride N] [--full]

--stride N runs every N-th combination of the sweep (default 7, 540 runs, about 1 minute; 7 reaches the
both-cut form); --full runs all 3,780 (about 7 minutes). Needs numpy. Exit 0 if the pass rule holds, 1 if
not.
"""
import argparse
import collections
import linecache
import random
import sys
import time
from types import SimpleNamespace

import check_ideal as ci
import harness as h

ft = h.ft
FORMS = {1: "one product", 2: "one operand cut", 4: "both cut"}


class Budget:
    """Wraps core.IntLM.gprod; records each call site's forms and widths and every broken rule."""

    def __init__(self, core):
        self.core, self.limit = core, core.LIMIT
        self.sites, self.broken = {}, []
        orig, budget = core.IntLM.gprod, self

        def gprod(ilm, mm, g, y, by, ld, e, fixed=True):
            f = sys._getframe(1)
            return budget.call(f"{f.f_code.co_name}:{f.f_lineno}", f, orig, ilm, mm, g, y, by, ld, e, fixed)
        core.IntLM.gprod = gprod
        self.orig = orig

    def width(self, x):
        c = self.core
        return c._blen(x.rng) if isinstance(x, (c.Weight, c.Split)) else c.bits(x)

    def terms(self, u, v, out):
        """The number of terms mm(u, v) summed, read from the shapes of u, v and the result: u @ v, or v @ u
        for dv's `lambda u, v: amm(v, u)` (where both readings fit the result, they give the same count)."""
        su = tuple((u.x if isinstance(u, self.core.Split) else u).shape)
        sv, so = tuple(v.shape), tuple(out.shape)
        if su[-1] == sv[-2] and so[-2:] == (su[-2], sv[-1]):
            return su[-1]
        if sv[-1] == su[-2] and so[-2:] == (sv[-2], su[-1]):
            return su[-2]
        return None

    def fail(self, site, text):
        self.broken.append((site, text))

    def call(self, site, frame, orig, ilm, mm, g, y, by, ld, e, fixed):
        s = self.sites.get(site)
        if s is None:
            s = self.sites[site] = dict(text=linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip(),
                                        calls=0, forms=collections.Counter(), product=0, result=0)
        s["calls"] += 1
        lim, bg, wy = self.limit, self.core.bits(g.c), self.width(y)
        if wy > by:
            self.fail(site, f"y has {wy} bits, declared by = {by}")
        widths = []

        def checked(u, v):
            bu, bv = self.width(u), self.width(v)
            widths.append(bu + bv + ld)
            if bu + bv + ld > lim:
                self.fail(site, f"a product of {bu} and {bv} bits over 2^{ld} terms needs {bu + bv + ld} > "
                                f"LIMIT = {lim} bits (gradient {bg} bits, by {by})")
            out = mm(u, v)
            k = self.terms(u, v, out)
            if k is None:
                self.fail(site, "the shapes of u, v and u @ v do not tell the summed axis")
            elif (k - 1).bit_length() > ld:
                self.fail(site, f"{k} summed terms, declared ld = {ld}")
            return out
        try:
            out = orig(ilm, checked, g, y, by, ld, e, fixed)
        except OverflowError as err:
            s["forms"]["refused"] += 1
            self.fail(site, f"refused: {err} (gradient {bg} bits, by {by}, ld {ld}, fixed {fixed})")
            raise
        sh = g.e + e - out.e
        worst = bg + by + ld - sh
        s["forms"][FORMS.get(len(widths), f"{len(widths)} products")] += 1
        s["product"], s["result"] = max([s["product"]] + widths), max(s["result"], worst)
        if sh < 0:
            self.fail(site, f"the result was shifted left by {-sh}")
        if worst > lim:
            self.fail(site, f"the result's worst case {bg} + {by} + {ld} - {sh} = {worst} > LIMIT = {lim} bits")
        if self.core.bits(out.c) > lim:
            self.fail(site, f"the result has {self.core.bits(out.c)} > LIMIT = {lim} bits")
        return out

    def both_cut(self):
        return sum(s["forms"]["both cut"] for s in self.sites.values())

    def report(self):
        print("gprod call sites (calls; forms; widest product and widest result's worst case, in bits):")
        for site, s in sorted(self.sites.items()):
            forms = ", ".join(f"{n} {k}" for k, n in sorted(s["forms"].items()))
            print(f"   {site:18s} {s['calls']:6d}; {forms}; {s['product']} / {s['result']}   {s['text'][:70].rstrip()}")


def sweep(core, stride):
    """Part 1: one backward pass per sweep combination. Returns (runs, runs that raised)."""
    n, raised, first = 0, collections.Counter(), {}
    for tag, mk, ik in ci.sweep_cases(stride):
        model, fracs = h.make_model(**mk)
        V = model.state_dict()["lm_head.weight"].shape[0]
        ids, labels = h.batch(3, 2, 6, V)
        n += 1
        try:
            ilm = core.IntLM(model, fracs, list(h.trained_names(model)), **ik)
            ilm.backward(ids, labels, lambda w, g: None)
        except Exception as e:  # noqa: BLE001  (every failure is counted and fails the check)
            kind = f"{type(e).__name__}: {str(e)[:100]}"
            raised[kind] += 1
            first.setdefault(kind, tag)
    print(f"part 1: {n} backward passes of the sweep (stride {stride}), {sum(raised.values())} raised")
    for kind, c in raised.most_common():
        print(f"   {c:5d}  {kind}\n          first: {first[kind]}")
    return n, sum(raised.values())


def operand(rng, rows, cols, b, extreme):
    """Codes of exactly b bits: random, or every entry +-(2^b - 1) with one sign per row (extreme)."""
    top = (1 << b) - 1
    if extreme:
        return [[top if r % 2 == 0 else -top for _ in range(cols)] for r in range(rows)]
    m = [[rng.randint(-top, top) for _ in range(cols)] for _ in range(rows)]
    m[rng.randrange(rows)][rng.randrange(cols)] = top * rng.choice((1, -1))
    return m


def units(core, budget, seed):
    """Part 2: gprod in each branch against the exact product rounded once. Returns (cases, failures)."""
    rng, n, bad = random.Random(seed), 0, 0
    lim, eng = core.LIMIT, core.Engine("ref")
    k, ld = 16, 4                                                   # 16 summed terms
    for gw, by, bg, fixed in ((None, 20, lim - 20 - 4, True), (48, 20, 30, True),
                              (48, 32, 25, True), (48, 32, 40, True), (48, 32, 47, True),
                              (48, 32, 25, False), (48, 32, 47, False), (48, 32, 48, False),
                              (48, 28, 48, False), (48, 36, 41, False)):
        for extreme in (False, True):
            gc = operand(rng, 3, k, bg, extreme)
            yc = operand(rng, k, 5, by, extreme)
            if extreme:
                yc = [[abs(v) for v in row] for row in yc]          # every term of a row has one sign
            y = core.Weight(ft.tensor(yc, dtype=ft.int64), 3) if fixed else ft.tensor(yc, dtype=ft.int64)
            g = core.G(ft.tensor(gc, dtype=ft.int64), 40)
            n += 1
            case = f"gprod grad_bits {gw}, by {by}, gradient {bg} bits, {'weight' if fixed else 'tensor'}" \
                   f"{', extreme' if extreme else ''}"
            before = len(budget.broken)
            try:                                                    # through the budget's checks, as in part 1
                out = budget.call("unit", sys._getframe(), budget.orig, SimpleNamespace(gw=gw), eng.mm, g, y,
                                  by, ld, 7, fixed)
            except Exception as e:  # noqa: BLE001  (a refusal or a trap fails the case)
                bad += 1
                print(f"FAIL {case}: {type(e).__name__}: {str(e)[:120]}")
                continue
            sh = g.e + 7 - out.e
            exact = [[sum(a * b for a, b in zip(row, col)) for col in zip(*yc)] for row in gc]
            want = [[v if sh == 0 else (v + (1 << (sh - 1))) >> sh for v in row] for row in exact]
            ok = sh >= 0 and out.c.tolist() == want and len(budget.broken) == before
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {case}: shifted by {sh}" +
                  ("" if ok else ", " + ("not the exact product rounded once" if out.c.tolist() != want
                                         else "; ".join(t for _, t in budget.broken[before:]))))
    return n, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", help="core.py to check (default: the working tree's intft/core.py)")
    ap.add_argument("--stride", type=int, default=7, help="run every N-th sweep combination (default 7)")
    ap.add_argument("--full", action="store_true", help="run every sweep combination (--stride 1)")
    ap.add_argument("--seed", type=int, default=5, help="seed of the unit cases' operands (default 5)")
    args = ap.parse_args()
    if args.stride < 1:
        ap.error("--stride must be at least 1")
    t0 = time.time()
    core = h.load_core(args.core)
    budget = Budget(core)
    runs, raised = sweep(core, 1 if args.full else args.stride)
    budget.report()
    broken1, calls = len(budget.broken), sum(s["calls"] for s in budget.sites.values())
    both = budget.both_cut()
    print(f"part 1: both-cut form reached {both} time(s)" + ("" if both else " - NOT COVERED"))
    n, bad = units(core, budget, args.seed)
    shown = collections.Counter(budget.broken[:broken1])
    for (site, text), c in shown.most_common(20):
        print(f"BROKEN {site} ({c}x): {text}")
    ok = not raised and not broken1 and both and not bad
    print(f"check_budget: {runs} backward passes, {calls} gprod calls, {broken1} broken rule(s), {raised} raised; "
          f"{n} unit cases, {bad} failed; {time.time() - t0:.0f}s"
          + ("" if ok else " - FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
