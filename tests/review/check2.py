"""More plain-Python checks: momentum EMA dead band, deadzone mean floor, name patterns, rope table cost."""
import math, random, re, time
from decimal import Decimal, getcontext
getcontext().prec = 60
random.seed(2)
B1, B2 = 58982, 64881

def rshift(x, s):
    if s <= 0:
        return x << -s if s else x
    return (x + (1 << (s - 1))) >> s

# ---- 7. EMA dead band: m' = (B2*m + (65536-B2)*g + 32768) >> 16
def ema(m, g):
    return (B2 * m + (65536 - B2) * g + 32768) >> 16
lo = next(g for g in range(0, 1000) if ema(0, g) != 0)
neg = next(g for g in range(0, 1000) if ema(0, -g) != 0)
print("7 EMA: from m=0 the momentum first moves at g >= %d or g <= -%d (65536-B2 = %d)" % (lo, neg, 65536 - B2))
for g in (10, 50, 51, 127, 1000, 100000):
    m = 0
    for _ in range(2000):
        m = ema(m, g)
    print("   constant g=%d -> m settles at %d (%.1f%% of g)" % (g, m, 100 * m / g))
for mbits in (45, 32, 16, 9, 8):
    target, lim = mbits - 9, (1 << (mbits - 1)) - 1
    print("   mom bits %d: first-gradient max gets %d bits, clamp +-%d; EMA dead band 50 units = max * 2^%.1f"
          % (mbits, target, lim, math.log2(50) - target))
# sign of c when m is stuck at 0: c = (65536-B1)*g -> sign(g): momentum has no effect
# a 16-bit run on a synthetic heavy-tailed gradient: share of entries whose momentum ever leaves 0
n = 200000
g0 = [random.gauss(0, 1) * math.exp(random.gauss(0, 1.5)) for _ in range(n)]
mx = max(abs(x) for x in g0)
for mbits in (16, 32):
    target = mbits - 9
    scale = (1 << target) / mx
    gc = [round(x * scale) for x in g0]
    moved = sum(ema(0, x) != 0 for x in gc)
    nz = sum(x != 0 for x in gc)
    print("   synthetic log-normal gradient, mom %d: nonzero codes %.2f%%, momentum leaves 0 after one step for %.3f%%" % (mbits, 100 * nz / n, 100 * moved / n))

# ---- 9. deadzone mean floor
for cap in (7, 15):
    scale = ((1 << cap) - 1) / mx
    c = [abs(round(x * scale)) for x in g0]
    mean_floor = sum(c) // len(c)
    exact = sum(c) / len(c)
    dz = 4096
    moved_floor = sum(1 for x in c if x != 0 and not x * 256 < dz * mean_floor)
    tot, ftot = sum(c), sum(map(abs, g0)) / n
    thr_exact = sum(1 for x in c if x != 0 and not x * 256 * len(c) < dz * tot)
    true_rule = sum(1 for x in g0 if not abs(x) * 256 < dz * ftot)
    print("9 deadzone, %d-bit codes, no momentum: mean|c| = %.3f, floor -> %d; moved with floor mean %d, with exact mean %d, float rule %d of %d"
          % (cap, exact, mean_floor, moved_floor, thr_exact, true_rule, n))

# ---- 8. name patterns
PROJ = re.compile(r"\.(q|k|v|o|gate|up|down)_proj\.weight$")
LAYER = re.compile(r"\.(layers|h|blocks)\.\d+\.")
KINDS = {"mlp": "gate|up|down", "attn": "q|k|v|o", "all": "q|k|v|o|gate|up|down"}
phi3 = ["model.layers.3.self_attn.qkv_proj.weight", "model.layers.3.self_attn.o_proj.weight",
        "model.layers.3.mlp.gate_up_proj.weight", "model.layers.3.mlp.down_proj.weight"]
for name in phi3:
    print("8", name, "-> start fraction", 12 if LAYER.search(name) and PROJ.search(name) else 11)
for kind in KINDS:
    pat = re.compile(rf"\.layers\.(\d+)\.(?:.*\.)?({KINDS[kind]})_proj\.weight$")
    print("  --train %s@3 selects" % kind, [n.split(".")[-2] for n in phi3 if pat.search(n)])

# ---- 11. rope table cost
PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494459")
def _sincos(x):
    x = x % (2 * PI)
    if x > PI:
        x -= 2 * PI
    x2, s, c, n = x * x, x, Decimal(1), 1
    ts, tc, tiny = x, Decimal(1), Decimal(10) ** -45
    while True:
        tc = -tc * x2 / ((2 * n - 1) * (2 * n))
        ts = -ts * x2 / ((2 * n) * (2 * n + 1))
        s, c, n = s + ts, c + tc, n + 1
        if abs(ts) < tiny and abs(tc) < tiny:
            return s, c
def table(length, head_dim, theta=10000.0):
    freq = [Decimal(theta) ** (Decimal(-2 * i) / Decimal(head_dim)) for i in range(head_dim // 2)]
    return [[_sincos(Decimal(t) * w) for w in freq] for t in range(length)]
for length, hd in ((64, 64), (65, 64), (96, 64), (65, 128)):
    t0 = time.perf_counter(); tb = table(length, hd); dt = time.perf_counter() - t0
    print("11 rope_tables(length=%d, head_dim=%d): %.2f s on this CPU (%d sin/cos pairs)" % (length, hd, dt, length * hd // 2))
worst = 0.0
for pos in (1, 7, 39, 63):
    for i in (0, 5, 31):
        s, c = tb[pos][i] if False else _sincos(Decimal(pos) * Decimal(10000.0) ** (Decimal(-2 * i) / Decimal(64)))
        ang = pos * 10000.0 ** (-2 * i / 64)
        worst = max(worst, abs(float(s) - math.sin(ang)), abs(float(c) - math.cos(ang)))
print("   sin/cos vs math: %.2e" % worst)

# ---- 13. dv fold bound
P_, LIMIT = 30, 60
for T, rep in ((54, 8), (96, 8), (64, 7)):
    lt = (T - 1).bit_length()
    do_bits = LIMIT - P_ - 1 - lt
    worst = ((1 << do_bits) - 1) * (1 << P_) * T * rep
    print("13 dv worst case T=%d rep=%d: do %d bits -> |fold(dv)| <= 2^%.2f (int64 holds 2^63)" % (T, rep, do_bits, math.log2(worst)))
