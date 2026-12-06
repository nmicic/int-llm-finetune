"""Pure-Python emulation of rms_fwd / rms_bwd, G.round_to/fit, gadd, gcat (formulas copied from intft/core.py)."""
import math, random
from fractions import Fraction
A, P, R, LIMIT = 16, 30, 24, 60
random.seed(3)
CAP = [LIMIT]

def rshift(x, s):
    if s <= 0:
        return x << -s if s else x
    if s > 62:
        return 0
    return (x + (1 << (s - 1))) >> s
def bits(v):
    return max((abs(x).bit_length() for x in v), default=0)
def flat(m):
    return [x for r in m for x in r]

class G:
    def __init__(self, c, e): self.c, self.e = c, e            # c: list of rows
    def round_to(self, n):
        assert n >= 2
        b = bits(flat(self.c))
        return G([[rshift(x, b - n) for x in r] for r in self.c], self.e - (b - n)) if b > n else self
    def fit(self, n): return self.round_to(min(n, CAP[0]))
    def val(self): return [[Fraction(x) / Fraction(2) ** self.e if self.e >= 0 else Fraction(x) * 2 ** -self.e for x in r] for r in self.c]

def gadd(a, b):
    a, b = a.fit(LIMIT), b.fit(LIMIT)
    if a.e > b.e: a, b = b, a
    d = b.e - a.e
    up = min(d, LIMIT - bits(flat(a.c)))
    return G([[(x << up) + rshift(y, d - up) for x, y in zip(ra, rb)] for ra, rb in zip(a.c, b.c)], a.e + up)
def gcat(*gs):
    gs = [g.fit(LIMIT) for g in gs]
    e = min(max(g.e for g in gs), min(g.e + LIMIT - bits(flat(g.c)) for g in gs))
    return G([sum(([rshift(x, g.e - e) for x in g.c[i]] for g in gs), []) for i in range(len(gs[0].c))], e)

def isqrt_core(n):
    r = 1 << 31
    for _ in range(6): r = (r + n // r) >> 1
    if r * r > n: r -= 1
    if r * r > n: r -= 1
    if (r + 1) * (r + 1) <= n: r += 1
    return r

def rms_fwd(x, g, gf, eps):
    dim = len(x[0])
    s = max(0, bits(flat(x)) - 24)
    out, xhs, invs = [], [], []
    for row in x:
        xs = [rshift(v, s) for v in row]
        ss = sum(v * v for v in xs) + max(1, int(eps * dim * (1 << (2 * (A - s)))))
        k = (62 - ss.bit_length()) >> 1
        q = (1 << 61) // isqrt_core(ss << (2 * k))
        sh = (57 - A + s) - k
        inv = (math.isqrt(dim << 40) * q + (1 << (sh - 1))) >> sh
        xh = [rshift(v * inv, R) for v in row]
        out.append([rshift(a * b, gf) for a, b in zip(xh, g)]); xhs.append(xh); invs.append(inv)
    return out, (xhs, invs)

def rms_bwd(dy, g, gf, cache):
    xh, inv = cache
    dim = len(xh[0])
    d = dy.fit(LIMIT - bits(g))
    d = G([[a * b for a, b in zip(r, g)] for r in d.c], d.e + gf).fit(LIMIT - bits(flat(xh)) - (dim - 1).bit_length())
    u = []
    for r, xr in zip(d.c, xh):
        mean = rshift(sum(a * b for a, b in zip(r, xr)) // dim, A)
        u.append([(a << A) - b * mean for a, b in zip(r, xr)])
    u = G(u, d.e + A).fit(LIMIT - bits(inv))
    return G([[a * i for a in r] for r, i in zip(u.c, inv)], u.e + R)

def ref_fwd_bwd(xf, gfl, dyf, eps):
    out, grads = [], []
    for row, dr in zip(xf, dyf):
        dim = len(row)
        rms = math.sqrt(sum(v * v for v in row) / dim + eps)
        xh = [v / rms for v in row]
        out.append([a * b for a, b in zip(xh, gfl)])
        dn = [a * b for a, b in zip(dr, gfl)]
        mean = sum(a * b for a, b in zip(dn, xh)) / dim
        grads.append([(a - b * mean) / rms for a, b in zip(dn, xh)])
    return out, grads

dim, rows, gf, eps = 256, 12, 11, Fraction(1e-5)
gw = [random.randint(1024, 4096) for _ in range(dim)]
gfl = [v / 2 ** gf for v in gw]
# rows with very different scales: tiny early-layer-like rows, ordinary rows and one massive row
scales = [0.02, 0.05, 0.3, 1, 1, 3, 3, 10, 10, 30, 30, 2000]
x = [[round(random.gauss(0, sc) * 2 ** A) for _ in range(dim)] for sc in scales]
xf = [[v / 2 ** A for v in r] for r in x]
# upstream gradient rows whose sizes differ (edit rows large, preserve rows small)
dscale = [1, 1, 1e-1, 1e-1, 1e-2, 1e-2, 1e-3, 1e-3, 1e-4, 1e-4, 1e-5, 1e-5]
dy_c = [[round(random.gauss(0, ds) * 2 ** 30) for _ in range(dim)] for ds in dscale]
dyf = [[v / 2 ** 40 for v in r] for r in dy_c]
y, cache = rms_fwd(x, gw, gf, eps)
yr, gr = ref_fwd_bwd(xf, gfl, dyf, float(eps))
print("rms_fwd: shift s =", max(0, bits(flat(x)) - 24), "(set by the largest row for every row)")
for i, sc in enumerate(scales):
    err = max(abs(a / 2 ** A - b) for a, b in zip(y[i], yr[i]))
    mag = max(abs(b) for b in yr[i])
    print("  row scale %-6g max |y - ref| = %.2e (relative to row max %.1e)" % (sc, err, err / mag))
for cap in (LIMIT, 31, 15, 7):
    CAP[0] = cap
    back = rms_bwd(G(dy_c, 40), gw, gf, cache)
    line = []
    for i in range(rows):
        got = [float(Fraction(v) / Fraction(2) ** back.e) for v in back.c[i]]
        num = math.sqrt(sum((a - b) ** 2 for a, b in zip(got, gr[i])))
        den = math.sqrt(sum(b * b for b in gr[i]))
        line.append("%.1e" % (num / den))
    print("rms_bwd, delta cap %2d bits: per-row relative L2 error (upstream row scale 1 .. 1e-5):" % cap, " ".join(line))
CAP[0] = LIMIT
# gadd / gcat exactness when everything fits
bad = 0
for _ in range(3000):
    ea, eb = random.randint(0, 80), random.randint(0, 80)
    ba, bb = random.randint(1, 30), random.randint(1, 30)
    a = G([[random.randint(-(1 << ba), 1 << ba) for _ in range(4)]], ea)
    b = G([[random.randint(-(1 << bb), 1 << bb) for _ in range(4)]], eb)
    s = gadd(a, b)
    exact = [x + y for x, y in zip(a.val()[0], b.val()[0])]
    if abs(ea - eb) + max(ba, bb) + 2 <= LIMIT and s.val()[0] != exact:
        bad += 1
    c = gcat(a, b)
    if abs(ea - eb) + max(ba, bb) + 2 <= LIMIT and c.val()[0] != a.val()[0] + b.val()[0]:
        bad += 1
    assert bits(flat(s.c)) <= 62 and bits(flat(c.c)) <= 62
print("gadd/gcat exact-when-representable failures:", bad)
