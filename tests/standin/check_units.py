"""Unit checks of the core's primitives on the torch stand-in, against exact arithmetic (decimal, fractions).

Covers exp, softmax and sigmoid in their rounded forms, the loss softmax with its extra bits (softmax_wide:
every entry and every row sum against their bounds, the tail the P-bit form stores as zero, and rows of 2^18
and 2^18 + 1 entries), the masked softmax when every visible score is far below zero, the row sum in pieces
(_dot_shift), the general cut product (mulsh), and the norm backward in its wide form on rows a norm finds
hard. Every integer operation runs under the stand-in's int64 range check, so
a pass also shows that none of these leaves its container on the inputs tried.

Usage:
    python3 tests/standin/check_units.py [--core PATH] [--seed S]

Needs numpy. About 4 s. Exits 0 when every check passes, 1 otherwise.
"""
import argparse
import random
import sys
from decimal import Decimal, getcontext
from fractions import Fraction

import harness as h

ft = h.ft
getcontext().prec = 60

# exp's error beyond its last rounding, relative to the value. The measured worst is about 3.2e-9: the
# 30-bit constant 1/ln 2 adds up to that for arguments above about 20, which is expected.
EXP_LIMIT = 5e-9
WIDE_REL = 2 * EXP_LIMIT        # the loss softmax: exp's error in an entry and in the sum it is divided by


class Checks:
    def __init__(self):
        self.fails = []

    def __call__(self, name, ok, detail=""):
        print(("ok   " if ok else "FAIL ") + name + (": " + detail if detail else ""))
        if not ok:
            self.fails.append(name)


def check_exp(core, tab, rng, check):
    P = core.P
    for a in (16, 20, 24, 26):
        worst, bias, cnt = 0.0, 0.0, 0
        for guard in (2, 12):
            ts = [rng.randrange(0, 40 << a) for _ in range(3000)] + [0, 1, (1 << a) - 1, 1 << a, (30 << a) + 5]
            got = core.exp_neg(ft.tensor(ts, dtype=ft.int64), tab, a, guard).tolist()
            for t, v in zip(ts, got):
                ref = (-Decimal(t) / (1 << a)).exp() * (1 << (P + guard))
                err = float(Decimal(v) - ref)
                worst = max(worst, (abs(err) - 0.51) / float(ref) if ref > 1 else 0.0)
                if ref > 1 << (P + guard - 3):
                    bias, cnt = bias + err / float(ref), cnt + 1
        check(f"exp rounded, {a} bits in", worst < EXP_LIMIT,
              f"error beyond the last rounding at most {worst:.2e} of the value (limit {EXP_LIMIT:.0e}); "
              f"mean error above 1/8: {bias / cnt:+.1e}")
    plain = 0.0
    ts = [rng.randrange(0, 12 << 16) for _ in range(3000)]
    for t, v in zip(ts, core.exp_neg(ft.tensor(ts, dtype=ft.int64), tab, 16).tolist()):
        ref = (-Decimal(t) / (1 << 16)).exp() * (1 << P)
        plain = max(plain, float(abs(Decimal(v) - ref) / ref))
    print(f"     (exp without guard bits: relative error up to {plain:.2e} over arguments up to 12)")


def exact_softmax(P, row, a, visible=None):
    vis = range(len(row)) if visible is None else visible
    top = max(row[j] for j in vis)
    e = {j: (Decimal(row[j] - top) / (1 << a)).exp() for j in vis}
    tot = sum(e.values())
    return [e[j] / tot * (1 << P) if j in e else Decimal(0) for j in range(len(row))]


def check_softmax(core, tab, rng, check):
    P = core.P
    for a in (16, 24):
        worst, sums_ok, worst_plain = 0.0, True, 0.0
        for n in (5, 33, 96):
            rows = [[rng.randrange(-(9 << a), 9 << a) for _ in range(n)] for _ in range(n)]
            s = ft.tensor(rows, dtype=ft.int64)
            mask = ft.ones(n, n, dtype=ft.bool).tril()
            got = core.softmax(s, tab, mask, a, True).tolist()
            plain = core.softmax(s, tab, mask, a).tolist()
            for i in range(n):
                ref = exact_softmax(P, rows[i], a, range(i + 1))
                sums_ok &= sum(got[i]) == 1 << P and all(v == 0 for v in got[i][i + 1:])
                worst = max(worst, max(float(abs(Decimal(v) - r)) for v, r in zip(got[i], ref)))
                worst_plain = max(worst_plain, max(float(abs(Decimal(v) - r)) for v, r in zip(plain[i], ref)))
        check(f"masked softmax rounded, {a} bits in", sums_ok and worst < 40,
              f"rows sum to 2^{P}: {sums_ok}; largest error {worst:.1f} units (plain form {worst_plain:.1f})")
    for vocab in (40, 5000):
        rows = [[rng.randrange(-(14 << 24), 0) for _ in range(vocab)] for _ in range(3)]
        for r in rows:
            r[rng.randrange(vocab)] = 3 << 24
        got = core.softmax(ft.tensor(rows, dtype=ft.int64), tab, None, 24, True).tolist()
        plain = core.softmax(ft.tensor(rows, dtype=ft.int64), tab, None, 24).tolist()
        worst = worst_plain = 0.0
        short = short_plain = 0
        for i in range(3):
            ref = exact_softmax(P, rows[i], 24)
            worst = max(worst, max((float(abs(Decimal(v) - r)) - 0.51) / float(r) for v, r in zip(got[i], ref) if r > 1))
            worst_plain = max(worst_plain, max((float(abs(Decimal(v) - r)) - 0.51) / float(r)
                                               for v, r in zip(plain[i], ref) if r > 1))
            short, short_plain = max(short, abs((1 << P) - sum(got[i]))), max(short_plain, abs((1 << P) - sum(plain[i])))
        check(f"head softmax rounded, {vocab} entries", worst < 5e-9,
              f"error beyond the last rounding at most {worst:.2e} of the probability (plain form {worst_plain:.2e}); "
              f"row sum off by {short} units (plain form {short_plain})")
    for a, score in ((24, -70000), (26, -20000), (20, -2000000), (16, -70000)):
        s = ft.tensor([[score << a, 5 << a], [3 << a, score << a]], dtype=ft.int64)
        mask = ft.ones(2, 2, dtype=ft.bool).tril()
        name = f"masked softmax, visible score {score} at {a} bits"
        try:
            check(name, all(core.softmax(s, tab, mask, a, fine).tolist()[0] == [1 << P, 0] for fine in (False, True)))
        except Exception as e:  # noqa: BLE001  (an overflow or a refusal is a failure of this check)
            check(name, False, f"{type(e).__name__}: {e}")


def check_softmax_wide(core, tab, rng, check):
    """The loss softmax with its extra bits against exact arithmetic. With E the rounded exponentials in units
    of 2^-(P+g), D the exact sum of exponentials relative to the largest, n the entries and U = 2^(P+g), an
    entry p (in units) may be off by
        0.5 (the quotient's rounding) + 0.5 / D (the exponential's rounding, divided by the sum)
        + p * (WIDE_REL + (n / 2 + 2^(g-1)) / (D U))     (exp's own error twice; the sum's and the divisor's rounding)
    and a row's sum by 2^(g-1) / D + n / 2 units. The entries below 2^-(P+1), which the P-bit softmax stores
    as zero, must hold their exact mass within 1e-3. Two more rows of equal logits, with 2^18 and 2^18 + 1
    entries, cover the widest sum the 12 extra bits allow and the first vocabulary that gets 11."""
    if not hasattr(core, "softmax_wide"):
        return
    P = core.P

    def one(rows, a, exact):
        """Worst excess over the bound (units; negative: inside), worst row-sum excess, tail masses."""
        got, g = core.softmax_wide(ft.tensor(rows, dtype=ft.int64), tab, a)
        got, U = got.tolist(), 1 << (P + g)
        worst = wsum = Decimal(-10 ** 9)
        tail_ref = tail_got = Decimal(0)
        for i, row in enumerate(rows):
            ref, D = exact(row)
            n = len(row)
            rel = Decimal(WIDE_REL) + (Decimal(n) / 2 + Decimal(1 << g) / 2) / (D * U)
            for j in range(n):
                p = ref[j] * U
                worst = max(worst, abs(got[i][j] - p) - (Decimal("0.5") + Decimal("0.5") / D + p * rel))
                if ref[j] < Decimal(2) ** -(P + 1):
                    tail_ref, tail_got = tail_ref + p, tail_got + got[i][j]
            wsum = max(wsum, abs(sum(got[i]) - U) - (Decimal(1 << g) / 2 / D + Decimal(n) / 2))
        return g, float(worst), float(wsum), tail_ref, tail_got

    def decimal_row(a):
        def exact(row):
            top = max(row)
            e = [(Decimal(v - top) / (1 << a)).exp() for v in row]
            D = sum(e)
            return [v / D for v in e], D
        return exact

    for a, vocab in ((24, 600), (16, 600), (24, 5000)):
        rows = [[-rng.randrange(0, 30 << a) for _ in range(vocab)] for _ in range(2)]
        for r in rows:
            r[rng.randrange(vocab)] = 0
        g, worst, wsum, tail_ref, tail_got = one(rows, a, decimal_row(a))
        plain = core.softmax(ft.tensor(rows, dtype=ft.int64), tab, None, a, True).tolist()
        kept = sum(1 for row in plain for v in row if v == 0)
        rel = float(abs(tail_got - tail_ref) / tail_ref) if tail_ref else 0.0
        check(f"loss softmax with {g} more bits, {vocab} entries, {a} bits in", worst <= 1e-6 and wsum <= 1 and rel < 1e-3,
              f"entries inside their bound by {-worst:.3f} units of 2^-{P + g}, row sums by {-wsum:.0f}; mass below "
              f"2^-{P + 1}: exact {float(tail_ref) / 2 ** (P + g):.3e}, kept within {rel:.1e} (the {P}-bit form "
              f"stores {kept} entries as zero)")
    for n in (1 << 18, (1 << 18) + 1):
        g, worst, wsum, _, _ = one([[0] * n], 24, lambda row: ([Decimal(1) / len(row)] * len(row), Decimal(len(row))))
        check(f"loss softmax, {n} equal entries ({g} more bits)", worst <= 1e-6 and wsum <= 1,
              f"entries inside their bound by {-worst:.3f} units of 2^-{P + g}, the row sum by {-wsum:.0f}")


def check_softmax_wide_rule(core, tab, rng, check):
    """The loss softmax, integer for integer, against its rule restated in plain integers. With the core's own
    exponentials e (P + g fractional bits, exp_neg's rounded form): the divisor d is their sum divided by 2^g
    and rounded to nearest, ties upward; an entry is floor((e 2^P + floor(d / 2)) / d). check_softmax_wide's
    bound allows 1e-8 for the exponential, which is far more than one unit of the divisor, so a divisor rounded
    down passes it; here it does not. Both kinds of row must occur: divisor rounded up, and not."""
    if not hasattr(core, "softmax_wide"):
        return
    P = core.P
    rows_n = wrong = up = 0
    first = ""
    for a, vocab, count in ((24, 40, 60), (16, 40, 20), (20, 600, 6), (24, 5000, 1)):
        rows = [[-rng.randrange(0, 30 << a) for _ in range(vocab)] for _ in range(count)]
        for r in rows:
            r[rng.randrange(vocab)] = 0
        s = ft.tensor(rows, dtype=ft.int64)
        got, g = core.softmax_wide(s, tab, a)
        e = core.exp_neg(s.amax(-1, keepdim=True) - s, tab, a, g).tolist()
        for i, (row, have) in enumerate(zip(e, got.tolist())):
            total = sum(row)
            d = (total + (1 << (g - 1))) >> g if g else total
            up += d != total >> g
            want = [((v << P) + (d >> 1)) // d for v in row]
            rows_n += 1
            if have != want:
                wrong += 1
                j = next(k for k in range(vocab) if have[k] != want[k])
                first = first or (f"first: {vocab} entries, {a} bits in, row {i}, entry {j}: {have[j]}, "
                                  f"the rule gives {want[j]}")
    check("loss softmax, the rule integer for integer", wrong == 0 and 0 < up < rows_n,
          f"{rows_n} rows, {wrong} other than the rule; the divisor is rounded up in {up} of them. {first}".strip())


def check_softmax_rule(core, tab, rng, check):
    """The rounded softmax (the attention's outside the first results), integer for integer, against its rule
    in plain integers. With the core's own exponentials e (P + g fractional bits, zero where masked): the
    divisor d is their sum divided by 2^g and rounded to nearest, ties upward; an entry is
    floor((e 2^(P-g) + floor(d / 2)) / d); under a mask the first largest entry of a row then takes what is
    left to 2^P. The bounds of check_softmax do not see one unit of the divisor; this does."""
    try:
        core.exp_neg(ft.tensor([[0]], dtype=ft.int64), tab, 24, 12)
    except TypeError:
        return                                           # a core without the rounded forms
    P = core.P
    rows_n = wrong = up = 0
    first = ""
    for a, n, count, masked in ((24, 12, 60, True), (16, 12, 30, True), (24, 300, 6, True), (24, 40, 30, False)):
        rows = [[-rng.randrange(0, 20 << a) for _ in range(n)] for _ in range(count)]
        vis = [[rng.random() < 0.7 for _ in range(n)] for _ in range(count)]
        for r, v in zip(rows, vis):
            v[rng.randrange(n)] = True
        s = ft.tensor(rows, dtype=ft.int64)
        mask = ft.tensor(vis, dtype=ft.bool) if masked else None
        got = core.softmax(s, tab, mask, a, True).tolist()
        g = max(0, min(12, P - (n - 1).bit_length()))
        for i, row in enumerate(rows):
            seen = vis[i] if masked else [True] * n
            low = min(row)
            sc = [v if m else low for v, m in zip(row, seen)]
            top = max(sc)
            e = core.exp_neg(ft.tensor([[top - v for v in sc]], dtype=ft.int64), tab, a, g).tolist()[0]
            e = [v if m else 0 for v, m in zip(e, seen)]
            total = sum(e)
            d = (total + (1 << (g - 1))) >> g if g else total
            up += d != total >> g
            want = [((v << (P - g)) + (d >> 1)) // d for v in e]
            if masked:
                want[want.index(max(want))] += (1 << P) - sum(want)
            rows_n += 1
            if got[i] != want:
                wrong += 1
                j = next(k for k in range(n) if got[i][k] != want[k])
                first = first or (f"first: {n} entries, {a} bits in, {'masked' if masked else 'no mask'}, row {i}, "
                                  f"entry {j}: {got[i][j]}, the rule gives {want[j]}")
    check("rounded softmax, the rule integer for integer", wrong == 0 and 0 < up < rows_n,
          f"{rows_n} rows, {wrong} other than the rule; the divisor is rounded up in {up} of them. {first}".strip())


def check_sigmoid(core, tab, rng, check):
    P = core.P
    for a in (16, 24):
        vs = [rng.randrange(-(30 << a), 30 << a) for _ in range(3000)] + [0, 1, -1]
        got = core.sigmoid(ft.tensor(vs, dtype=ft.int64), tab, a, True).tolist()
        plain = core.sigmoid(ft.tensor(vs, dtype=ft.int64), tab, a).tolist()
        ref = [(1 << P) / (1 + (-Decimal(v) / (1 << a)).exp()) for v in vs]
        worst = max(float(abs(Decimal(v) - r)) for v, r in zip(got, ref))
        worst_plain = max(float(abs(Decimal(v) - r)) for v, r in zip(plain, ref))
        check(f"sigmoid rounded, {a} bits in", worst < 1.5 and all(0 <= v <= 1 << P for v in got),
              f"largest error {worst:.2f} units of 2^-{P} (plain form {worst_plain:.1f})")


def check_row_sum(core, rng, check):
    bad = n = 0
    for _ in range(1500):
        by, dim = rng.randrange(8, 34), rng.choice((3, 16, 64))
        ld = (dim - 1).bit_length()
        c = core.LIMIT - by - ld
        bd = rng.randrange(4, 61)
        sh = rng.randrange(1, 27)
        d = [[rng.choice((-1, 1)) * rng.randrange(1 << (bd - 1)) for _ in range(dim)] for _ in range(3)]
        y = [[rng.choice((-1, 1)) * rng.randrange(1 << (by - 1)) for _ in range(dim)] for _ in range(3)]
        if rng.random() < 0.3:                                      # extremes
            d[0] = [rng.choice((-1, 1)) * ((1 << (bd - 1)) - 1) for _ in range(dim)]
            y[0] = [(1 if v > 0 else -1) * ((1 << (by - 1)) - 1) for v in d[0]]
        want = [(sum(p * q for p, q in zip(r, t)) + (1 << (sh - 1))) >> sh for r, t in zip(d, y)]
        if max(abs(v) for v in want).bit_length() > 61:
            continue
        got = core._dot_shift(ft.tensor(d, dtype=ft.int64), ft.tensor(y, dtype=ft.int64), c, sh).tolist()
        bad += [g[0] for g in got] != want
        n += 1
    check("row sum in pieces", bad == 0, f"{bad} of {n} differ from unbounded integers")


def check_cut_product(core, rng, check):
    """mulsh on operands of exactly bx and by bits. A product must equal the unbounded one; a refusal is an
    error when the result fits (bx + by - s <= 62, s >= 1) and one cut is enough (bx + 2 by <= 123 or
    by + 2 bx <= 123, with lim 62 and one term). Refusals that would need both operands cut are counted only."""
    bad = refused_wrongly = refused_both = n = 0
    for _ in range(4000):
        bx, by = rng.randrange(2, 62), rng.randrange(2, 62)
        s = rng.randrange(0, 61)
        top_x, top_y = (1 << bx) - 1, (1 << by) - 1
        x = [rng.choice((-1, 1)) * rng.randrange(1 << bx) for _ in range(6)] + [top_x, -top_x]
        y = [rng.choice((-1, 1)) * rng.randrange(1 << by) for _ in range(6)] + [top_y, top_y]
        want = [((p * q + (1 << (s - 1))) >> s) if s else p * q for p, q in zip(x, y)]
        fits = bx + by - s <= 62
        try:
            got = core.mulsh(ft.tensor(x, dtype=ft.int64), ft.tensor(y, dtype=ft.int64), s).tolist()
            n += 1
            bad += got != want
        except OverflowError:
            if fits and s >= 1:
                one_cut = bx + 2 * by <= 123 or by + 2 * bx <= 123
                refused_wrongly += one_cut
                refused_both += not one_cut
    check("general cut product", bad == 0 and refused_wrongly == 0,
          f"{n} formed, {bad} wrong, {refused_wrongly} refused where one cut is enough "
          f"({refused_both} refused that would need both operands cut)")


def norm_case(core, pow2, a_in, a_out, dim, wide, rows, seed):
    r = random.Random(seed)
    x = []
    for kind in rows:
        row = [r.randrange(-(8 << a_in), 8 << a_in) for _ in range(dim)]
        if kind == "first":
            row = [v >> 3 for v in row]
            row[0], row[1] = 2500 << a_in, -(800 << a_in)
        elif kind == "one":
            row = [0] * dim
            row[3] = 4000 << a_in
        elif kind == "tiny":
            row = [v >> 12 for v in row]
        elif kind == "zero":
            row = [0] * dim
        elif kind == "large":
            row = [v * 40 for v in row]
        x.append(row)
    g = [r.randrange(1024, 4096) for _ in range(dim)]
    dy = [[r.randrange(-(1 << 43), 1 << 43) for _ in range(dim)] for _ in rows]
    for i, kind in enumerate(rows):
        if kind == "zero":
            dy[i] = [0] * dim                                       # a padded row carries no gradient
    eps = Fraction(1e-5)
    y, cache = core.rms_fwd(ft.tensor(x, dtype=ft.int64), ft.tensor(g, dtype=ft.int64), 11, eps, pow2, a_in, a_out, True)
    back = core.rms_bwd(core.G(ft.tensor(dy, dtype=ft.int64), 40), ft.tensor(g, dtype=ft.int64), 11, cache, a_out, wide)
    got = [[Fraction(v, 1 << back.e) if back.e >= 0 else Fraction(v) * (1 << -back.e) for v in row]
           for row in back.c.tolist()]
    out = {}
    epsd = Decimal(eps.numerator) / Decimal(eps.denominator)
    for i, kind in enumerate(rows):
        xr = [Decimal(v) / (1 << a_in) for v in x[i]]
        rms = (sum(v * v for v in xr) / dim + epsd).sqrt()
        xh = [v / rms for v in xr]
        dn = [Decimal(p) / (1 << 40) * Decimal(q) / 2048 for p, q in zip(dy[i], g)]
        mean = sum(p * q for p, q in zip(dn, xh)) / dim
        ref = [(p - q * mean) / rms for p, q in zip(dn, xh)]
        top = max(abs(v) for v in ref)
        err = max(abs(Decimal(gv.numerator) / Decimal(gv.denominator) - rv) for gv, rv in zip(got[i], ref))
        out[kind] = float(err / top) if top else float(err)
    return out


def check_norm_backward(core, check):
    pow2 = ft.tensor([1 << i for i in range(63)], dtype=ft.int64)
    for a_in, a_out, dim in ((32, 24, 504), (28, 20, 504), (32, 24, 2048)):
        for wide in (None, 32, 40):
            res = norm_case(core, pow2, a_in, a_out, dim, wide, ["plain", "first", "tiny", "one", "large", "zero"], 5)
            limit = 2.0 ** -(a_out - 3) if wide else 1.0
            check(f"norm backward {a_in}->{a_out} bits, width {dim}, wide {wide}",
                  all(v < limit for k, v in res.items() if k != "zero"),
                  ", ".join(f"{k} {v:.1e}" for k, v in res.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", help="core.py to check (default: the working tree's intft/core.py)")
    ap.add_argument("--seed", type=int, default=11, help="seed of the random cases (default 11)")
    args = ap.parse_args()
    core = h.load_core(args.core)
    tab = ft.tensor(core.EXP2, dtype=ft.int64)
    rng = random.Random(args.seed)
    check = Checks()
    check_exp(core, tab, rng, check)
    check_softmax(core, tab, rng, check)
    check_softmax_wide(core, tab, rng, check)
    check_softmax_wide_rule(core, tab, rng, check)
    check_softmax_rule(core, tab, rng, check)
    check_sigmoid(core, tab, rng, check)
    check_row_sum(core, rng, check)
    check_cut_product(core, rng, check)
    check_norm_backward(core, check)
    print("FAILED: " + ", ".join(check.fails) if check.fails else "all unit checks passed")
    return 1 if check.fails else 0


if __name__ == "__main__":
    sys.exit(main())
