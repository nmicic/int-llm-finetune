"""Plain-Python checks of the cut products and the finer norm in intft/core.py. No PyTorch needed.

Part 1 runs the source text of rshift, _cut, mulsh, mm_shift, _combine and rotate from intft/core.py on a
small stand-in for integer tensors that refuses any value outside int64, and compares every result with
unbounded Python integers. The stand-in's matrix product also refuses operands over its bit budget, so a
pass shows that every partial product and every partial sum stays where the code says it does.
Part 2 re-implements, row by row, the norm's forward for non-default settings and compares it with
decimal arithmetic. Part 3 does the same for the wide row sum of the norm's backward.

    python3 tests/review/check5.py [--trials N] [--seed S] [--core PATH]
"""
import argparse
import ast
import math
import random
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 80
P, R, LIMIT = 30, 24, 60
LO, HI = -(1 << 63), (1 << 63) - 1


class T:
    """A vector or matrix of Python integers that behaves like an int64 tensor and checks its range."""

    def __init__(self, v, shape):
        for a in v:
            if not LO <= a <= HI:
                raise ArithmeticError(f"value of {abs(a).bit_length()} bits left int64")
        self.v, self.shape = list(v), tuple(shape)

    def _other(self, o):
        if isinstance(o, T):
            assert o.shape == self.shape, (o.shape, self.shape)
            return o.v
        return [o] * len(self.v)

    def __add__(self, o):
        return T([a + b for a, b in zip(self.v, self._other(o))], self.shape)

    __radd__ = __add__

    def __sub__(self, o):
        return T([a - b for a, b in zip(self.v, self._other(o))], self.shape)

    def __mul__(self, o):
        return T([a * b for a, b in zip(self.v, self._other(o))], self.shape)

    __rmul__ = __mul__

    def __lshift__(self, n):
        return T([a << n for a in self.v], self.shape)

    def __rshift__(self, n):
        return T([a >> n for a in self.v], self.shape)

    def __getitem__(self, key):                                    # x[..., :h] and x[..., h:] on a vector
        assert key[0] is Ellipsis and len(self.shape) == 1
        v = self.v[key[1]]
        return T(v, (len(v),))

    def to(self, _):
        return self


class FakeTorch:
    int64 = "int64"

    @staticmethod
    def is_tensor(x):
        return isinstance(x, T)

    @staticmethod
    def cat(parts, _axis):
        v = [a for p in parts for a in p.v]
        return T(v, (len(v),))

    @staticmethod
    def zeros_like(x):
        return T([0] * len(x.v), x.shape)


class Split:                                                       # never built here; mm_shift only tests for it
    pass


def bits(x):
    return max((abs(a) for a in x.v), default=0).bit_length()


def load(core, names):
    """The named top-level functions of core.py, compiled against the stand-ins above."""
    src = Path(core).read_text()
    env = {"torch": FakeTorch, "bits": bits, "Split": Split, "P": P}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(ast.get_source_segment(src, node), env)
    missing = [n for n in names if n not in env]
    assert not missing, missing
    return env


def rnd(rng, width, exact=False):
    """A random integer of at most `width` bits; with exact, one of the four widest values."""
    if exact:
        return rng.choice([(1 << width) - 1, -((1 << width) - 1), 1 << (width - 1), -(1 << (width - 1))])
    return rng.randint(-((1 << width) - 1), (1 << width) - 1)


def matrix(rng, m, n, width):
    v = [rnd(rng, width) for _ in range(m * n)]
    v[rng.randrange(m * n)] = rnd(rng, width, True)
    return T(v, (m, n))


def part1(env, trials, rng):
    rshift, mulsh, mm_shift, combine, rotate = (env[k] for k in ("rshift", "mulsh", "mm_shift", "_combine", "rotate"))
    calls = [0]

    def product(ld, lim):
        def mm(u, v):
            calls[0] += 1
            if bits(u) + bits(v) + ld > lim:
                raise ArithmeticError(f"a partial product of {bits(u)} and {bits(v)} bits over 2^{ld} terms")
            (m, k), n = u.shape, v.shape[1]
            return T([sum(u.v[i * k + t] * v.v[t * n + j] for t in range(k)) for i in range(m) for j in range(n)], (m, n))
        return mm

    seen = {1: 0, 2: 0, 4: 0, "refused": 0}
    for _ in range(trials):
        k = rng.randint(1, 9)
        ld, lim, fixed = (k - 1).bit_length(), rng.choice((60, 62)), rng.random() < 0.4
        wx, wy, sh = rng.randint(2, 52), rng.randint(2, 52), rng.randint(1, 44)
        x, y = matrix(rng, 2, k, wx), matrix(rng, k, 3, wy)
        calls[0] = 0
        try:
            got = mm_shift(product(ld, lim), x, y, sh, bits(x), bits(y), ld, lim, fixed)
        except OverflowError:
            seen["refused"] += 1
            continue
        want = [(sum(x.v[i * k + t] * y.v[t * 3 + j] for t in range(k)) + (1 << (sh - 1))) >> sh
                for i in range(2) for j in range(3)]
        assert got.v == want, ("mm_shift", wx, wy, k, sh, lim, fixed)
        seen[calls[0]] += 1
    print(f"mm_shift: {trials} cases; one product {seen[1]}, one operand cut {seen[2]}, both cut {seen[4]}, "
          f"refused {seen['refused']}; every result equals the unbounded product")
    assert seen[2] > trials // 20 and seen[4] > trials // 200

    # the widths the backward pass asks for: a gradient of up to 2n - 1 bits where one product takes n
    done = 0
    for _ in range(trials):
        k = rng.randint(1, 9)
        ld, by, gw = (k - 1).bit_length(), rng.randint(8, 40), rng.choice((24, 32, 40, 48))
        n = LIMIT - by - ld
        if n < 8 or n >= gw - 4:
            continue
        bg = rng.randint(n + 1, max(n, min(gw, 2 * n - 1)))
        g, y = matrix(rng, 2, k, bg), matrix(rng, k, 3, by)
        bg, by = bits(g), bits(y)
        if bg <= n:
            continue
        got = mm_shift(product(ld, LIMIT), g, y, bg - n, bg, by, ld, LIMIT, True)
        want = [(sum(g.v[i * k + t] * y.v[t * 3 + j] for t in range(k)) + (1 << (bg - n - 1))) >> (bg - n)
                for i in range(2) for j in range(3)]
        assert got.v == want and bits(got) <= LIMIT + 1, ("gradient product", bg, by, ld, n)
        done += 1
    print(f"gradient products: {done} cases with a gradient wider than one product takes; all exact, none refused")

    refused = 0
    for _ in range(trials):
        wx, wy, s = rng.randint(2, 60), rng.randint(2, 40), rng.randint(1, 40)
        x = T([rnd(rng, wx) for _ in range(5)] + [rnd(rng, wx, True)], (6,))
        y = T([rnd(rng, wy) for _ in range(5)] + [rnd(rng, wy, True)], (6,))
        scalar = rng.random() < 0.3
        yy = y.v[5] if scalar else y
        try:
            got = mulsh(x, yy, s)
        except OverflowError:
            refused += 1
            continue
        want = [(a * b + (1 << (s - 1))) >> s for a, b in zip(x.v, [yy] * 6 if scalar else y.v)]
        assert got.v == want, ("mulsh", wx, wy, s)
    print(f"mulsh: {trials} cases, {refused} refused; every result equals the unbounded product")

    for _ in range(trials):
        w, h = rng.randint(2, 58), rng.randint(1, 4)
        x = T([rnd(rng, w) for _ in range(2 * h - 1)] + [rnd(rng, w, True)], (2 * h,))
        ang = [rng.uniform(0, 6.3) for _ in range(h)]
        c = T([round(math.cos(a) * (1 << P)) for a in ang], (h,))
        s = T([round(math.sin(a) * (1 << P)) for a in ang], (h,))
        if rng.random() < 0.2:
            c, s = T([1 << P] * h, (h,)), T([0] * h, (h,))
        got = rotate(x, c, s)
        want = [(x.v[i] * c.v[i] - x.v[h + i] * s.v[i] + (1 << (P - 1))) >> P for i in range(h)] + \
               [(x.v[h + i] * c.v[i] + x.v[i] * s.v[i] + (1 << (P - 1))) >> P for i in range(h)]
        assert got.v == want, ("rotate", w)
    print(f"rotate: {trials} cases up to 58 bits; every result equals the unbounded form")

    def digits(v, n, w):
        base, half, out = 1 << w, 1 << (w - 1), []
        for i in range(n):
            d = v if i == n - 1 else ((v + half) & (base - 1)) - half
            v = (v - d) >> w
            out.append(d)
        return out

    def count(lo, hi, w):
        base, half, n, span = 1 << w, 1 << (w - 1), 1, 1
        while hi > (half - 1) * span or lo < -half * span:
            n, span = n + 1, span * base + 1
        return n

    worst_old = 0
    for _ in range(trials):
        k, w = rng.randint(2, 96), rng.choice((8, 16))
        cuts = sorted(rng.randint(0, 1 << P) for _ in range(k - 1))
        p = [b - a for a, b in zip([0] + cuts, cuts + [1 << P])]          # a row of probabilities: sums to 2^P
        v = [rnd(rng, 32) for _ in range(k)]
        np_, nv = count(0, max(p), w), count(min(v), max(v), w)
        pl, vl = [digits(a, np_, w) for a in p], [digits(a, nv, w) for a in v]
        parts = [[T([sum(pl[t][i] * vl[t][j] for t in range(k))], (1,)) for j in range(nv)] for i in range(np_)]
        assert combine(parts, w).v[0] == sum(a * b for a, b in zip(p, v))
        acc = {}
        for i in range(np_):
            for j in range(nv):
                acc[i + j] = acc.get(i + j, 0) + parts[i][j].v[0]
        worst_old = max(worst_old, max(abs(a << (w * t)).bit_length() for t, a in acc.items()))
    print(f"_combine: {trials} probability rows times 32-bit values; highest-weight-first stays inside int64 "
          f"(the lowest-first order would have needed up to {worst_old} bits for one term)")


def isqrt_checked(n):
    assert (1 << 60) <= n < (1 << 62), n.bit_length()
    return math.isqrt(n)


def norm_row(x, dim, eps, a_in, a_out, s=None):
    """One row through the non-default branch of rms_fwd; returns the unit-RMS row and 1/rms (R bits)."""
    def ok(v):
        assert LO <= v <= HI, v.bit_length()
        return v
    if s is None:
        s = max(0, max(abs(v) for v in x).bit_length() - 24)
    half = (1 << s) >> 1
    xs = [(v + half) >> s for v in x]
    fine = min(s, 12)
    rho = [((v + ((1 << (s - fine)) >> 1)) >> (s - fine)) - (q << fine) for v, q in zip(x, xs)]
    e = max(1, int(eps * dim * (1 << (2 * a_in))) >> (2 * s))
    ss = ok(sum(ok(q * q) for q in xs)) + (ok(sum(ok(q * r) for q, r in zip(xs, rho))) >> max(0, fine - 1)) + e
    assert ss >= 1
    k = (62 - ss.bit_length()) >> 1
    q = (1 << 61) // isqrt_checked(ok(ss << (2 * k)))
    sh = (57 - a_in + s) - k
    c = math.isqrt(dim << 40)
    assert sh >= 1
    inv = (ok(c * q) + (1 << (sh - 1))) >> sh
    j = (62 - dim.bit_length()) // 2
    m = (ok(math.isqrt(dim << (2 * j)) * q) + (1 << 30)) >> 31
    assert (1 << 29) <= m <= (1 << 31)
    t = max(0, s - 7)
    xt = [(v + ((1 << t) >> 1)) >> t for v in x]
    tot = 30 + j - a_out + s - k - t
    assert tot >= 1, tot
    return [(ok(v * m) + (1 << (tot - 1))) >> tot for v in xt], inv


def part2(trials, rng):
    kinds = ("ordinary", "large", "one value", "first token", "tiny", "zero", "mixed")
    worst = {}
    for _ in range(trials):
        dim = rng.choice((128, 576, 2048, 4096))
        a_in, a_out = rng.choice(((28, 20), (32, 24), (24, 16), (16, 16), (20, 20), (24, 24), (26, 26)))
        eps_f = rng.choice((1e-5, 1e-6))
        kind = rng.choice(kinds)
        if kind == "ordinary":
            xr = [rng.uniform(-8, 8) for _ in range(dim)]
        elif kind == "large":
            xr = [rng.gauss(0, 300) for _ in range(dim)]
        elif kind == "one value":
            xr = [0.0] * dim
            xr[rng.randrange(dim)] = rng.choice((4000.0, -3999.5, 77.25))
        elif kind == "first token":
            xr = [rng.uniform(-1, 1) for _ in range(dim)]
            xr[0], xr[1] = 2500.0, -800.0
        elif kind == "tiny":
            xr = [rng.uniform(-0.002, 0.002) for _ in range(dim)]
        elif kind == "zero":
            xr = [0.0] * dim
        else:
            xr = [rng.gauss(0, 1) * 10 ** rng.uniform(-3, 2) for _ in range(dim)]
        x = [round(v * (1 << a_in)) for v in xr]
        xh, _ = norm_row(x, dim, eps_f, a_in, a_out)
        eps = Decimal(eps_f)
        xd = [Decimal(v) / (1 << a_in) for v in x]
        rms = (sum(v * v for v in xd) / dim + eps).sqrt()
        err = max(abs(Decimal(h) - v / rms * (1 << a_out)) for h, v in zip(xh, xd))
        key = (kind, a_out)
        worst[key] = max(worst.get(key, 0), float(err))
    print("norm forward, non-default branch: largest error of the unit-RMS row in units of 2^-a_out")
    for kind in kinds:
        print(f"  {kind:12s}" + "".join(f"  {b} bits: {worst.get((kind, b), float('nan')):5.2f}" for b in (16, 20, 24, 26)))
    for (kind, b), err in worst.items():                           # a 30-bit mantissa: about 2 units at 24 bits
        assert err < (2.5 if b <= 24 else 10.0), (kind, b, err)


def part3(trials, rng):
    worst, cut_cases = 0.0, 0
    for _ in range(trials):
        dim, a, wide = rng.choice((128, 576, 2048, 4096)), rng.choice((16, 20, 24)), rng.choice((32, 40, 48))
        xr = [rng.gauss(0, 1) for _ in range(dim)]
        if rng.random() < 0.5:
            xr[0] = rng.choice((40.0, -90.0, 300.0))
        x = [round(v * (1 << 28)) for v in xr]
        xh, inv = norm_row(x, dim, 1e-5, 28, a)
        bx, ld = max(abs(v) for v in xh).bit_length(), (dim - 1).bit_length()
        n = LIMIT - bx - ld
        if n < 8 or not n < wide - 4:
            continue
        keep = max(n, min(wide, 2 * n - 1, 61 - bx))
        d = [rnd(rng, keep) for _ in range(dim)]
        d[rng.randrange(dim)] = rnd(rng, keep, True)
        cut = max(abs(v) for v in d).bit_length() - n
        if cut <= 0:
            continue
        hi = [v >> cut for v in d]
        lo = [v - (h << cut) for v, h in zip(d, hi)]
        hs, ls = sum(h * v for h, v in zip(hi, xh)), sum(l * v for l, v in zip(lo, xh))
        for part in (hi, lo):
            acc = 0
            for h, v in zip(part, xh):
                acc += h * v
                assert LO <= h * v <= HI and LO <= acc <= HI
        assert hs.bit_length() + max(0, cut - a) <= 62
        top = hs << (cut - a) if cut >= a else (hs + (1 << (a - cut - 1))) >> (a - cut)
        mean = (top + ((ls + (1 << (a - 1))) >> a)) // dim
        exact = Decimal(sum(v * h for v, h in zip(d, xh))) / (dim << a)
        worst = max(worst, float(abs(Decimal(mean) - exact)))
        for v, h in zip(d, xh):
            assert LO <= (v << a) <= HI and LO <= h * mean <= HI and LO <= (v << a) - h * mean <= HI
        cut_cases += 1
    print(f"norm backward, wide row sum: {cut_cases} rows cut in two; mean off by at most {worst:.2f} units, "
          f"nothing left int64")
    assert cut_cases > 20 and worst < 2.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--core", default=str(Path(__file__).resolve().parents[2] / "intft" / "core.py"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    part1(load(a.core, ("rshift", "_cut", "mulsh", "mm_shift", "_combine", "rotate")), a.trials, rng)
    part2(max(60, a.trials // 20), rng)
    part3(max(200, a.trials // 10), rng)
    print("all checks passed")


if __name__ == "__main__":
    main()
