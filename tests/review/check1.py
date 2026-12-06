"""Plain-Python re-implementations of scalar pieces of intft/core.py (formulas copied by hand)."""
import math, random, re, time
from decimal import Decimal, getcontext
from fractions import Fraction

A, P, R, LIMIT = 16, 30, 24, 60
MODULI = (128, 127, 125, 121, 113, 109, 107, 103, 101)
getcontext().prec = 60
INV_LN2 = int((Decimal(2) ** P / Decimal(2).ln()).to_integral_value())
EXP2 = [int((Decimal(2) ** (P - Decimal(i) / 1024)).to_integral_value()) for i in range(1025)]
random.seed(1)

def rshift(x, s):
    if s <= 0:
        return x << -s if s else x
    if s > 62:
        return 0
    return (x + (1 << (s - 1))) >> s

# ---- 1. balanced digits
def ndigits(rng, w):
    base, half = 1 << w, 1 << (w - 1)
    n, span = 1, 1
    while rng[1] > (half - 1) * span or rng[0] < -half * span:
        n, span = n + 1, span * base + 1
    return n

def digits(v, n, w):
    base, half = 1 << w, 1 << (w - 1)
    out = []
    for i in range(n):
        if i == n - 1:
            d = v
        else:
            d = ((v + half) & (base - 1)) - half
            v = (v - d) >> w
        out.append(d)
    return out

bad = 0
for w in (8, 16):
    half = 1 << (w - 1)
    for trial in range(200000):
        b = random.randint(1, 61)
        lo, hi = sorted((random.randint(-(1 << b), 1 << b), random.randint(-(1 << b), 1 << b)))
        n = ndigits((lo, hi), w)
        for v in (lo, hi, random.randint(lo, hi)):
            d = digits(v, n, w)
            if any(not -half <= x <= half - 1 for x in d) or sum(x << (w * i) for i, x in enumerate(d)) != v:
                bad += 1
    # exact boundaries of each limb count
    for n in range(1, 8):
        span = sum((1 << w) ** i for i in range(n))
        for v, want in (((half - 1) * span, n), ((half - 1) * span + 1, n + 1), (-half * span, n), (-half * span - 1, n + 1)):
            got = ndigits((min(v, 0), max(v, 0)), w)
            if got != want:
                bad += 1
print("1 digits: failures", bad)
print("  int16 code range [-32768, 32639] ->", ndigits((-32768, 32639), 8), "limbs; 32640 ->", ndigits((0, 32640), 8),
      "; 15-bit cap max 32767/32768 ->", ndigits((-32768, 32767), 8), ndigits((-32768, 32768), 8))
for x in (5, 7, 8, 9):
    print("  extra_bits", x, "weight limbs", ndigits((-32768 << x, 32639 << x), 8), "bits", (32768 << x).bit_length())
for bits_ in (20, 23, 24, 25, 29, 31, 32, 33, 39, 40):
    print("  operand of", bits_, "bits ->", ndigits((-(1 << bits_) + 1, (1 << bits_) - 1), 8), "byte limbs", end=";")
print()
print("  3 byte limbs cover |x| <=", 127 * 65793, "= real", 127 * 65793 / 65536, "at A=16; 4 limbs real", 127 * 16843009 / 65536)

# ---- 2. CRT range and Garner
prod = 1
for p in MODULI:
    prod *= p
print("2 CRT: product of all moduli = 2^%.3f; needs > 2^%d for LIMIT=%d ->" % (math.log2(prod), LIMIT + 1, LIMIT), prod > 1 << (LIMIT + 1))
bad = 0
for trial in range(20000):
    nb = random.randint(2, LIMIT)
    v = random.randint(-(1 << nb) + 1, (1 << nb) - 1)
    mods, pr = [], 1
    for p in MODULI:
        mods.append(p); pr *= p
        if pr > 1 << (nb + 1):
            break
    res = [v % p for p in mods]
    x, m = res[0], mods[0]
    for r, p in zip(res[1:], mods[1:]):
        x = x + (((r - x % p) * pow(m % p, -1, p)) % p) * m
        m *= p
    assert x < 1 << 63
    got = x - m if x > m // 2 else x
    bad += got != v
print("  Garner failures", bad, "; int32 bound int8: 128*128*65536 =", 128 * 128 * 65536, "< 2^31", 128 * 128 * 65536 < 2 ** 31,
      "; crt 127*127*65536 =", 127 * 127 * 65536 < 2 ** 31)

# ---- 3. round_to off-by-one
def round_to(c, n):
    b = abs(c).bit_length()
    return rshift(c, b - n) if b > n else c
ex = (1 << 40) - 1
print("3 round_to: (2^40-1).round_to(33) ->", round_to(ex, 33), "bits", abs(round_to(ex, 33)).bit_length(),
      "; -1021.round_to(7) ->", round_to(-1021, 7), "; 1020.round_to(7) ->", round_to(1020, 7))
# probability for a 7-bit and 15-bit cap, max uniformly distributed in its octave
for n in (7, 15):
    hits = sum(abs(round_to(random.randint(1 << 30, (1 << 31) - 1), n)).bit_length() > n for _ in range(200000))
    print("  cap %d bits: P(code needs %d bits) ~ %.4f" % (n, n + 1, hits / 200000))

# ---- 4. isqrt
def isqrt_core(n):
    r = 1 << 31
    for _ in range(6):
        r = (r + n // r) >> 1
    if r * r > n: r -= 1
    if r * r > n: r -= 1
    if (r + 1) * (r + 1) <= n: r += 1
    return r
bad = 0
cases = [1 << 60, (1 << 60) + 1, (1 << 62) - 1, (1 << 61), (1 << 61) - 1, ((1 << 31) - 1) ** 2, ((1 << 31) - 1) ** 2 - 1, (1 << 30) ** 2 + 2 * (1 << 30)]
cases += [random.randint(1 << 60, (1 << 62) - 1) for _ in range(300000)]
cases += [k * k + d for k in [random.randint(1 << 30, (1 << 31) - 1) for _ in range(50000)] for d in (-1, 0, 1) if (1 << 60) <= k * k + d < (1 << 62)]
for n in cases:
    bad += isqrt_core(n) != math.isqrt(n)
print("4 isqrt failures", bad, "of", len(cases))

# ---- 6. exp_neg
def exp_neg(t):
    z = (min(t, (1 << 31) - 1) * INV_LN2) >> (P + A - 24)
    n, f = z >> 24, z & 0xFFFFFF
    i = f >> 14
    lo = EXP2[i]
    v = lo - (((lo - EXP2[i + 1]) * (f & 0x3FFF)) >> 14)
    return v >> min(n, 31) if n < 31 else 0
worst_abs = worst_rel = 0.0
sumerr = 0.0
N = 200000
for _ in range(N):
    t = random.randint(0, 24 << A)
    e = exp_neg(t) / (1 << P)
    ref = math.exp(-t / (1 << A))
    worst_abs = max(worst_abs, abs(e - ref))
    if t < (8 << A):
        worst_rel = max(worst_rel, abs(e - ref) / ref)
        sumerr += (e - ref) / ref
print("6 exp_neg: max abs err %.3g, max rel err (t<8) %.3g, exp(-t)<2^-30 for t >= %.2f" % (worst_abs, worst_rel, 30 * math.log(2)))
