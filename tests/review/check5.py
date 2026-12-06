"""Plain-Python checks of the cut products and the finer norm in intft/core.py. No PyTorch needed.

Part 1 runs the source text of rshift, _cut, mulsh, mm_shift, _combine and rotate from intft/core.py on a
small stand-in for integer tensors that refuses any value outside int64 and any shift by a count outside
0..63, and compares every result with unbounded Python integers. The stand-in's matrix product also refuses
operands over its bit budget, so a pass shows that every partial product and every partial sum stays where
the code says it does. mm_shift is driven on purpose into each of its forms (one product, possibly with a
left shift; x or y cut at or above the shift; x or y cut below the shift; both cut), and each case must take
the form it was built for.
Part 2 re-implements, row by row, the norm's forward for non-default settings and compares it with
decimal arithmetic. Part 3 runs the source text of _dot_shift (the norm backward's row sum in pieces) on
rows cut into two and three pieces, with general widths and with unit-RMS rows from part 2's norm as in
rms_bwd, against unbounded integers; a row sum's partial sums are range-checked in any order of addition.

    python3 tests/review/check5.py [--trials N] [--seed S] [--core PATH]

Needs only the Python standard library. About 3 s. Exits 0 when every check passes; a failed check raises.
"""
import argparse
import ast
import collections
import math
import random
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 80
P, R, LIMIT = 30, 24, 60
LO, HI = -(1 << 63), (1 << 63) - 1


def _int64(a):
    if not LO <= a <= HI:
        raise ArithmeticError(f"value of {abs(a).bit_length()} bits left int64")
    return a


def _count(n):
    if not 0 <= n <= 63:
        raise ArithmeticError(f"shift by {n}: undefined for int64")
    return n


class T:
    """A vector or matrix of Python integers that behaves like an int64 tensor and checks its range."""

    def __init__(self, v, shape):
        self.v, self.shape = [_int64(a) for a in v], tuple(shape)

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
        return T([a << _count(n) for a in self.v], self.shape)

    def __rshift__(self, n):
        return T([a >> _count(n) for a in self.v], self.shape)

    def sum(self, dim, keepdim):
        """Row sums of a matrix (dim -1, keepdim). Any order of addition keeps every partial sum between the
        sum of the row's negative terms and that of its positive terms, so both of those are checked."""
        assert dim == -1 and keepdim and len(self.shape) == 2
        m, n = self.shape
        rows = [self.v[i * n:(i + 1) * n] for i in range(m)]
        for r in rows:
            _int64(sum(a for a in r if a > 0)), _int64(sum(a for a in r if a < 0))
        return T([sum(r) for r in rows], (m, 1))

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


FORMS = ("one product", "x cut at or above the shift", "x cut below the shift", "y cut at or above the shift",
         "y cut below the shift", "both cut")


def mm_case(rng, form):
    """(k, lim, y_fixed, wx, wy, sh) for which mm_shift must take `form`, from its conditions: one product
    when wx + wy + ld <= lim; else x is cut at a = lim - wy - ld when a >= 1 and wx <= 2a - 1, else y at
    b = lim - wx - ld when y is not fixed, b >= 1 and wy <= 2b - 1; else both, which needs y not fixed,
    a' = min(sh - 1, 59 - wy - ld) >= 1, sh - a' <= 59 - wx - ld and wx + wy + ld + 2 - sh <= lim. Every
    case's result fits: wx + wy + ld - sh <= 62."""
    while True:
        k = rng.randint(1, 9)
        ld, lim, fixed = (k - 1).bit_length(), rng.choice((60, 62)), rng.random() < 0.4
        if form == "one product":                                   # sh <= 0 shifts left
            wx = rng.randint(2, lim - ld - 2)
            wy = rng.randint(2, lim - ld - wx)
            return k, lim, fixed, wx, wy, rng.randint(max(-6, wx + wy + ld - 62), 44)
        if form.startswith("x cut"):
            wy = rng.randint(2, lim - ld - 2)
            a = lim - wy - ld
            wx = rng.randint(a + 1, min(63, 2 * a - 1))
            lo = max(1, wx + wy + ld - 62)
            return k, lim, fixed, wx, wy, rng.randint(lo, a) if "above" in form else rng.randint(max(lo, a + 1), a + 24)
        fixed = False
        if form.startswith("y cut"):                                # the x cut fails: wx >= 2a
            wx = rng.randint(2, 2 * (lim - ld - 1) // 3)
            b = lim - wx - ld
            lo_y, hi_y = max(b + 1, lim - ld - wx // 2), min(63, 2 * b - 1)
            if lo_y > hi_y:
                continue
            wy = rng.randint(lo_y, hi_y)
            lo = max(1, wx + wy + ld - 62)
            return k, lim, fixed, wx, wy, rng.randint(lo, b) if "above" in form else rng.randint(max(lo, b + 1), b + 24)
        wx, wy = rng.randint(20, 58 - ld), rng.randint(20, 58 - ld)
        a, b = lim - wy - ld, lim - wx - ld
        if (a >= 1 and wx <= 2 * a - 1) or (b >= 1 and wy <= 2 * b - 1):
            continue                                                # one cut would do
        lo, hi = max(2, wx + wy + ld + 2 - lim, wx + wy + ld - 62), 118 - wx - wy - 2 * ld
        if lo <= hi:
            return k, lim, fixed, wx, wy, rng.randint(lo, hi)


def part1(env, trials, rng):
    rshift, mulsh, mm_shift, combine, rotate = (env[k] for k in ("rshift", "mulsh", "mm_shift", "_combine", "rotate"))
    calls, cutlog, cut0 = [0], [], env["_cut"]

    def product(ld, lim):
        def mm(u, v):
            calls[0] += 1
            if bits(u) + bits(v) + ld > lim:
                raise ArithmeticError(f"a partial product of {bits(u)} and {bits(v)} bits over 2^{ld} terms")
            (m, k), n = u.shape, v.shape[1]
            return T([sum(u.v[i * k + t] * v.v[t * n + j] for t in range(k)) for i in range(m) for j in range(n)], (m, n))
        return mm

    def recorded_cut(x, s):
        cutlog.append((x, s))
        return cut0(x, s)

    def form_of(x, sh):
        if calls[0] == 1 and not cutlog:
            return "one product"
        if calls[0] == 4 and len(cutlog) == 2:
            return "both cut"
        assert calls[0] == 2 and len(cutlog) == 1, (calls[0], len(cutlog))
        (operand, at), = cutlog
        return ("x" if operand is x else "y") + (" cut at or above the shift" if at >= sh else " cut below the shift")

    def unbounded(x, y, k, sh):
        sums = [sum(x.v[i * k + t] * y.v[t * 3 + j] for t in range(k)) for i in range(2) for j in range(3)]
        return [v << -sh if sh <= 0 else (v + (1 << (sh - 1))) >> sh for v in sums]

    env["_cut"] = recorded_cut
    try:
        aimed = collections.Counter()
        for i in range(trials):
            form = FORMS[i % len(FORMS)]
            k, lim, fixed, wx, wy, sh = mm_case(rng, form)
            ld = (k - 1).bit_length()
            x, y = matrix(rng, 2, k, wx), matrix(rng, k, 3, wy)
            assert (bits(x), bits(y)) == (wx, wy)
            calls[0] = 0
            cutlog.clear()
            got = mm_shift(product(ld, lim), x, y, sh, wx, wy, ld, lim, fixed)
            assert got.v == unbounded(x, y, k, sh), ("mm_shift", form, wx, wy, k, sh, lim, fixed)
            took = form_of(x, sh)
            assert took == form, (form, took, wx, wy, k, sh, lim, fixed)
            aimed[form] += 1
        assert all(aimed[f] >= trials // (2 * len(FORMS)) for f in FORMS), aimed
        print(f"mm_shift, every form on purpose: {trials} cases, each took the form it was built for and equals "
              f"the unbounded product")
        print("   " + "; ".join(f"{f} {aimed[f]}" for f in FORMS))

        seen = collections.Counter()
        for _ in range(trials):
            k = rng.randint(1, 9)
            ld, lim, fixed = (k - 1).bit_length(), rng.choice((60, 62)), rng.random() < 0.4
            wx, wy, sh = rng.randint(2, 52), rng.randint(2, 52), rng.randint(1, 44)
            x, y = matrix(rng, 2, k, wx), matrix(rng, k, 3, wy)
            calls[0] = 0
            cutlog.clear()
            try:
                got = mm_shift(product(ld, lim), x, y, sh, bits(x), bits(y), ld, lim, fixed)
            except OverflowError:
                seen["refused"] += 1
                continue
            assert got.v == unbounded(x, y, k, sh), ("mm_shift", wx, wy, k, sh, lim, fixed)
            seen[form_of(x, sh)] += 1
        print(f"mm_shift, random widths: {trials} cases, every result equals the unbounded product")
        print("   " + "; ".join(f"{f} {seen[f]}" for f in FORMS + ("refused",)))
    finally:
        env["_cut"] = cut0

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


def part3(env, trials, rng):
    """_dot_shift from the source against unbounded integers, on rows cut into two and three pieces.

    General cases: y of `by` bits over `dim` terms, pieces of c = LIMIT - by - ld bits, d as wide as two or
    three pieces take, and every shift from the smallest whose result fits in 60 bits to one past the
    product's width, so that both ways of putting the result together (sh >= c (k - 1) and below) occur.
    Norm cases: y is a block of unit-RMS rows from part 2's norm and d, c and sh are chosen as rms_bwd chooses
    them. Every value and every partial sum must stay inside int64, every shift count inside 0..63, and no
    case may be refused: each result fits."""
    dot_shift, cut0 = env["_dot_shift"], env["_cut"]
    ncut = [0]

    def counted_cut(x, s):
        ncut[0] += 1
        return cut0(x, s)

    def norm_rows(dim, a):
        rows = []
        for kind in rng.sample(("ordinary", "first token", "one value", "tiny", "large"), 3):
            xr = [rng.gauss(0, 1) * (300 if kind == "large" else 1) for _ in range(dim)]
            if kind == "first token":
                xr[0], xr[1] = 2500.0, -800.0
            elif kind == "one value":
                xr = [0.0] * dim
                xr[rng.randrange(dim)] = 4000.0
            elif kind == "tiny":
                xr = [v * 0.002 for v in xr]
            rows.append(norm_row([round(v * (1 << 28)) for v in xr], dim, 1e-5, 28, a)[0])
        return rows

    def case(pieces, general):
        while True:
            if general:
                dim = rng.choice((3, 16, 64, 300))
                ld, by = (dim - 1).bit_length(), rng.randint(4, 50)
                c = LIMIT - by - ld
                lo_d, hi_d = (pieces - 1) * c, min(63, pieces * c - 1)
                if c < 2 or lo_d > hi_d:
                    continue
                bd = rng.randint(lo_d, hi_d)
                y = [rnd(rng, by) for _ in range(3 * dim)]
                y[rng.randrange(dim, 3 * dim)] = rnd(rng, by, True)
                for j in range(dim):                                # row 0 at the largest sum
                    y[j] = rng.choice((1, -1)) * ((1 << by) - 1)
                d = [(1 if v > 0 else -1) * ((1 << bd) - 1) for v in y[:dim]] + [rnd(rng, bd) for _ in range(2 * dim)]
                sh = rng.randint(max(1, bd + by + ld - 60), bd + by + ld + 1)
                return T(d, (3, dim)), T(y, (3, dim)), c, sh, "general"
            dim, a = rng.choice((128, 576, 2048)), rng.choice((16, 20, 24, 26))
            y = [v for r in norm_rows(dim, a) for v in r]
            bx, ld = bits(T(y, (len(y),))), (dim - 1).bit_length()
            n = LIMIT - bx - ld
            lo_d, hi_d = (pieces - 1) * n, min(61 - ld, 60 + a - bx, pieces * n - 1)
            if n < 2 or lo_d > hi_d:
                continue
            bd = rng.randint(lo_d, hi_d)                            # as rms_bwd fits d, then its f more bits
            d = [rnd(rng, bd) for _ in range(3 * dim)]
            d[rng.randrange(3 * dim)] = rnd(rng, bd, True)
            f = max(0, min(8, a - 1, 61 - ld - bd, 60 + a - bx - bd, 60 - (ld + 1) // 2 - bd))
            return T(d, (3, dim)), T(y, (3, dim)), n, a - f, "norm rows"

    seen, worst_shift = collections.Counter(), 0
    env["_cut"] = counted_cut
    try:
        for i in range(trials):
            pieces, general = 2 + i % 2, i % 4 < 2
            d, y, c, sh, kind = case(pieces, general)
            dim = d.shape[1]
            want = [(sum(d.v[r * dim + j] * y.v[r * dim + j] for j in range(dim)) + (1 << (sh - 1))) >> sh
                    for r in range(3)]
            assert max(abs(v) for v in want).bit_length() <= 61, (kind, c, sh)
            ncut[0] = 0
            try:
                got = dot_shift(d, y, c, sh)
            except ArithmeticError as e:                            # OverflowError: refused; else int64 left
                raise AssertionError(f"_dot_shift {kind}: {type(e).__name__}: {e}; bits(d) {bits(d)}, "
                                     f"bits(y) {bits(y)}, dim {dim}, c {c}, sh {sh}") from e
            assert got.v == want, ("_dot_shift", kind, bits(d), bits(y), dim, c, sh)
            assert ncut[0] == 2 * (pieces - 1), (kind, pieces, ncut[0])
            base = c * (pieces - 1)
            worst_shift = max(worst_shift, sh - base)
            seen[(kind, pieces, "sh >= base" if sh >= base else "sh < base")] += 1
    finally:
        env["_cut"] = cut0
    print(f"norm backward, row sum in pieces (_dot_shift): {trials} cases equal the unbounded sums, nothing left "
          f"int64, none refused; largest final shift {worst_shift}")
    for key in sorted(seen):
        print(f"   {key[0]:9s} {key[1]} pieces, {key[2]:10s}: {seen[key]}")
    for pieces in (2, 3):
        for branch in ("sh >= base", "sh < base"):
            assert seen[("general", pieces, branch)] >= trials // 40, (pieces, branch, seen)
        assert sum(v for k, v in seen.items() if k[:2] == ("norm rows", pieces)) >= trials // 8, seen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=4000, help="random cases per check (default 4000)")
    ap.add_argument("--seed", type=int, default=5, help="seed of the random cases (default 5)")
    ap.add_argument("--core", default=str(Path(__file__).resolve().parents[2] / "intft" / "core.py"),
                    help="core.py to check (default: the working tree's intft/core.py)")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    env = load(a.core, ("rshift", "_cut", "need", "mulsh", "mm_shift", "_combine", "rotate", "_dot_shift"))
    part1(env, a.trials, rng)
    part2(max(60, a.trials // 20), rng)
    part3(env, max(400, a.trials // 8), rng)
    print("all checks passed")


if __name__ == "__main__":
    main()
