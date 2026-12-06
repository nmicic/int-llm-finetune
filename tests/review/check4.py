"""(a) Lion with momentum after the gradient becomes exactly zero (fully gated batch); (b) rms_fwd batch dependence."""
import math, random
from fractions import Fraction
random.seed(4)
B1, B2 = 58982, 64881
A, R = 16, 24

def rshift(x, s):
    if s <= 0:
        return x << -s if s else x
    return (x + (1 << (s - 1))) >> s

# (a) wide state: first gradient max at 36 bits, 20 steps of gradient, then zero gradient
n = 20000
g = [int(random.gauss(0, 1) * math.exp(random.gauss(0, 1.5)) * 2 ** 28) for _ in range(n)]
m = [0] * n
def step(m, g, dz):
    c = [B1 * a + (65536 - B1) * b for a, b in zip(m, g)]
    m = [(B2 * a + (65536 - B2) * b + 32768) >> 16 for a, b in zip(m, g)]
    ac = [abs(x) for x in c]
    mean = sum(ac) // len(ac)
    moved = sum(1 for x in ac if x != 0 and not x * 256 < dz * mean)
    return m, moved
for dz in (0, 4096):
    m = [0] * n
    out = []
    for s in range(20):
        m, mv = step(m, g, dz)
    for s in range(5000):
        m, mv = step(m, [0] * n, dz)
        if s in (0, 9, 99, 999, 4999):
            out.append((s + 1, mv, sum(1 for x in m if x != 0)))
    print("(a) deadzone_q8 %d: (steps after the gradient became zero, codes still moved per step, nonzero momentum entries) of %d:" % (dz, n), out)

# (b) rms_fwd: the same row, alone and next to a massive row
def isqrt_core(v):
    return math.isqrt(v)
def rms_rows(x, eps=Fraction(1e-5)):
    dim = len(x[0])
    s = max(0, max(abs(v).bit_length() for r in x for v in r) - 24)
    out = []
    for row in x:
        xs = [rshift(v, s) for v in row]
        ss = sum(v * v for v in xs) + max(1, int(eps * dim * (1 << (2 * (A - s)))))
        k = (62 - ss.bit_length()) >> 1
        q = (1 << 61) // isqrt_core(ss << (2 * k))
        sh = (57 - A + s) - k
        inv = (math.isqrt(dim << 40) * q + (1 << (sh - 1))) >> sh
        out.append([rshift(v * inv, R) for v in row])
    return s, out
dim = 2048
for small, big in ((0.05, 1000.0), (0.05, 8000.0), (0.5, 1000.0)):
    row = [round(random.gauss(0, small) * 2 ** A) for _ in range(dim)]
    massive = [round(random.gauss(0, 1) * 2 ** A) for _ in range(dim)]
    massive[7] = round(big * 2 ** A)
    s1, alone = rms_rows([row])
    s2, both = rms_rows([row, massive])
    diff = sum(a != b for a, b in zip(alone[0], both[0]))
    rms = math.sqrt(sum((v / 2 ** A) ** 2 for v in row) / dim + 1e-5)
    ref = [v / 2 ** A / rms for v in row]
    e1 = max(abs(a / 2 ** A - b) for a, b in zip(alone[0], ref))
    e2 = max(abs(a / 2 ** A - b) for a, b in zip(both[0], ref))
    print("(b) row scale %g with a %g outlier in the batch: shift %d -> %d; %d of %d normalised codes change; max error %.1e -> %.1e" % (small, big, s1, s2, diff, dim, e1, e2))
