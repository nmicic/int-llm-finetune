"""Integer-only fine-tuning core for Llama-family decoders (Llama, Qwen2 and Qwen3 layouts).

Forward pass, backward pass and optimizer run on integer tensors only.

Formats
  weights       int16 codes on the release grid: value = code * 2^-F, F = 12 for layer projections and
                11 for embedding, head and norm weights (lower when a tensor does not fit)
  activations   `frac` fractional bits, held in int64: 24 by default, 16 (the compact Q16.16 state of the
                release engines) in the first results
  p, sigmoid,   P = 30 fractional bits
  sin, cos
  1/rms, 1/sqrt(head_dim)   R = 24 fractional bits
  gradients     block floating point: one int64 code tensor and one exponent per tensor, value =
                code * 2^-e. Before every product the gradient is rounded so that the exact sum fits
                LIMIT = 60 bits. Products in the backward pass are exact; only that rounding loses bits.

Matrix products are exact integer products. Backends:
  int8   signed-byte limbs through the int8 tensor kernel (torch._int_mm), int32 partial sums
  crt    residues modulo nine coprime moduli up to 128 through the same kernel, then Garner's rule
  f64    16-bit limbs carried in doubles; every partial sum stays below 2^53, so it is exact
  ref    int64 on the CPU
All four return the same integers, so a training run gives the same weights with any of them.

Optimizer ("grid Lion"), per trained matrix with momentum m:
  c = B1*m + (65536-B1)*g;  code -= lr_codes * sign(c);  m = (B2*m + (65536-B2)*g) / 65536
With extra_bits = 0 a step moves an int16 code by -1, 0 or +1, so the trained matrix is a valid
release-format matrix after every step.

Layouts: separate q/k/v/o and gate/up/down projections with weighted RMS norms (Llama, Qwen2.5, Qwen3),
fused qkv and gate_up projections (Phi-3), and layer norms without weights (OLMo).

Narrow state (`state=`): cached activations in int32, gradients as n-bit codes with one exponent per
tensor, momentum in 32 or 16 bits. The wide int64 state is the reference the narrow ones are checked
against, the way the release checked int16 weights against its Q16.48 oracle.

Gated loss (`tau=`): a token contributes a gradient only while its target is not the top choice or its
probability is below its threshold, so training stops by itself once every target is confident enough.

Defaults and the first results (revision 8): DEFAULTS is frac 24, res_frac 32, grad_bits 32. LEGACY is
frac 16, res_frac 16, grad_bits None: the arithmetic of the first results, which IntLM(..., **LEGACY)
reproduces bit for bit. Until revision 7 LEGACY was the default.

Forward precision (`frac=`, `res_frac=`, `norm_rows=`): activations carry `frac` fractional bits, the
residual stream may carry more (the projections that write into it are rounded less), and a norm can
take each row's pre-shift from that row alone. (16, 16, off) is the first results' forward and gives
their weights bit for bit. Any other setting also keeps 1/rms as a mantissa of about 30 bits,
corrects the norm's sum of squares for its pre-shift, uses a 30-bit attention scale, and rounds exp,
sigmoid and softmax to nearest instead of down (exp with its table's curvature term, softmax with 12
more bits in the sum; an attention row then sums to exactly 2^P).

The loss gradient: the probabilities over the vocabulary keep 12 more fractional bits when grad_bits is
set off the first results' forward (softmax_wide), and the head's backward product takes all of them
(with the wide state; a narrow `delta` rounds the loss gradient to its own width first). With P bits
every entry below 2^-(P+1) is zero, and over a large vocabulary that lost tail is the same small vector
on every row, which does not average out. The target's entry is then minus the sum of the row's other
entries instead of p - 1 (revision 8): the divisor of the wide softmax is rounded to P bits, so p - 1
of a confident target would keep 2^-(P+1) resolution, while the other entries are exact to that
relative error. A row of the loss gradient now sums to exactly zero, as the exact one does, and is the
exact row times one factor within 2^-(P+1) of 1, up to the rounding of each entry.

Backward precision (`grad_bits=`): without it (None, the first results) a gradient is rounded before each
product to what one exact product leaves it, which next to a wide activation can be under 20 bits. With
grad_bits it keeps that many bits: the product is formed from cut operands and the exact result is
rounded once. The softmax
backward then subtracts the row mean with 11 to 30 more bits than the gradient has, the norm backward
keeps its row mean 8 bits finer and multiplies by the forward's 1/rms mantissa row by row, and the
rotary step rounds on the gradient's own grid.

Products that do not fit: where an exact product needs more bits than its container, one operand, or
both, is cut into a high and a low part and the result is put together from two or four products
(mm_shift, mulsh, rotate). That gives the integers an unbounded product would give, so it never changes
a result that fitted before.

Speed and memory: the output of the frozen layers below the lowest trained one is reused while the
batch is unchanged; attention products can go through exact float64 products of 16-bit limbs
(`attn="f64"`, the same integers as the broadcast form); an input shared by several projections is
split into limbs once; the backward cache keeps SiLU's slope and unit-RMS rows only.

Floating point is used in three places, none of which feeds the weights: converting checkpoint values
that already lie on the grid to codes, formatting the printed loss, and handing logits or gradients to
the caller for comparison. The "f64" backend is optional. Constant tables (2^-x, 1/ln 2, sine, cosine,
1/sqrt(head_dim)) come from Python's decimal module, so they are the same on every machine.
"""
import hashlib
import math
import time
from decimal import Decimal, getcontext
from fractions import Fraction
from types import SimpleNamespace

import torch
import torch.nn.functional as F

A, P, R, LIMIT = 16, 30, 24, 60
REVISION = 8                               # of this file's arithmetic; describe() records it
DEFAULTS = dict(frac=24, res_frac=32, grad_bits=32)
LEGACY = dict(frac=A, res_frac=A, grad_bits=None)       # the first results: IntLM(..., **LEGACY)
B1, B2 = 58982, 64881                      # Lion betas 0.9 and 0.99 in units of 1/65536
MODULI = (128, 127, 125, 121, 113, 109, 107, 103, 101)

getcontext().prec = 60
INV_LN2 = int((Decimal(2) ** P / Decimal(2).ln()).to_integral_value())
EXP2 = [int((Decimal(2) ** (P - Decimal(i) / 1024)).to_integral_value()) for i in range(1025)]
EXP_CURVE = int((Decimal(2).ln() ** 2 / (2 * 1024 ** 2) * (1 << 36)).to_integral_value())   # (ln 2 / 1024)^2 / 2
PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494459")


# ----------------------------------------------------------------------------- small helpers
def _rng(x):
    lo, hi = torch.stack(torch.aminmax(x)).tolist()                 # one pass, one host sync
    return lo, hi


def _blen(r):
    return max(abs(r[0]), abs(r[1])).bit_length()


def bits(x):
    """Bit length of the largest magnitude in an integer tensor."""
    return _blen(_rng(x)) if x.numel() else 0


def need(n, what):
    if n > 62:
        raise OverflowError(f"{what} needs {n} bits")


def rshift(x, s):
    """x / 2^s rounded to nearest, ties upward. A negative s shifts left."""
    if s <= 0:
        return x << -s if s else x
    if s > 62:
        return torch.zeros_like(x)
    return (x + (1 << (s - 1))) >> s


def _cut(x, s):
    """x = hi * 2^s + lo with 0 <= lo < 2^s."""
    hi = x >> s
    return hi, x - (hi << s)


def mulsh(x, y, s, bx=None, by=None):
    """x * y / 2^s rounded to nearest (ties upward), elementwise and exact; y is a tensor or a Python
    integer, bx and by are the bit lengths when the caller knows them. When the product could leave int64,
    one operand or both are cut into a high and a low part (mm_shift): the high parts' product counts whole
    units and only the rest is rounded, which is the same integer."""
    bx = bits(x) if bx is None else bx
    if by is None:
        by = bits(y) if torch.is_tensor(y) else abs(y).bit_length()
    return mm_shift(lambda u, v: u * v, x, y, s, bx, by, 0)


class G:
    """A gradient in block floating point: value = c * 2^-e. `cap` is the widest code the current
    training state lets a stored gradient keep (LIMIT for the wide state)."""
    __slots__ = ("c", "e")
    cap = LIMIT

    def __init__(self, c, e):
        self.c, self.e = c, e

    def round_to(self, n):
        """Round so that no code needs more than n bits."""
        if n < 2:
            raise OverflowError(f"gradient would keep only {n} bits")
        b = bits(self.c)
        if b <= n:
            return self
        lim = (1 << n) - 1                                          # rounding up may reach 2^n
        return G(rshift(self.c, b - n).clamp(-lim, lim), self.e - (b - n))

    def fit(self, n):
        """Round to n bits or to the state's cap, whichever is narrower."""
        if n < min(8, G.cap):
            raise OverflowError(f"a product budget leaves the gradient only {n} bits")
        return self.round_to(min(n, G.cap))


def gadd(a, b):
    if a is None or b is None:
        return b if a is None else a
    a, b = a.fit(LIMIT), b.fit(LIMIT)
    if a.e > b.e:
        a, b = b, a                               # a has the coarser grid
    d = b.e - a.e
    up = min(d, LIMIT - bits(a.c))                # refine a as far as it fits, round b for the rest
    return G((a.c << up) + rshift(b.c, d - up), a.e + up)


def gcat(*gs):
    """Concatenate gradients along the last axis on one common exponent."""
    gs = [g.fit(LIMIT) for g in gs]
    e = min(max(g.e for g in gs), min(g.e + LIMIT - bits(g.c) for g in gs))
    return G(torch.cat([rshift(g.c, g.e - e) for g in gs], -1), e)


# ----------------------------------------------------------------------------- exact products
def digits(x, rng, w, dtype):
    """Balanced base-2^w digits of an integer tensor, least significant first."""
    base, half = 1 << w, 1 << (w - 1)
    n, span = 1, 1
    while rng[1] > (half - 1) * span or rng[0] < -half * span:
        n, span = n + 1, span * base + 1
    v, out = x.to(torch.int64), []
    for i in range(n):
        if i == n - 1:
            d = v
        else:
            d = ((v + half) & (base - 1)) - half
            v = (v - d) >> w
        out.append(d.to(dtype))
    return out


def _mm8(a, b):
    """int8 [m,k] times int8 [k,n], exact. Pads to shapes the kernel accepts (m and n multiples of 32, k a
    multiple of 8; measured on the RTX 5090) and splits k so that an int32 partial sum cannot saturate."""
    m, k = a.shape
    n = b.shape[1]
    if k > 65536:
        return sum(_mm8(a[:, i:i + 65536], b[i:i + 65536]).to(torch.int64) for i in range(0, k, 65536))
    pm, pk, pn = -m % 32, -k % 8, -n % 32     # cuBLASLt int8 on sm_120 rejects many m, n not multiples of 32
    if pm or pk:
        a = F.pad(a, (0, pk, 0, pm))
    if pk or pn:
        b = F.pad(b, (0, pn, 0, pk))
    return torch._int_mm(a, b)[:m, :n]


def _combine(parts, w):
    """Sum of parts[i][j] * 2^(w (i + j)), highest weight first: every partial sum is then the result
    divided by a power of two, up to one small term, so nothing leaves int64 when the result has a bit
    to spare (every caller keeps it within 62 bits)."""
    acc = {}
    for i, row in enumerate(parts):
        for j, p in enumerate(row):
            p = p.to(torch.int64)
            acc[i + j] = p if i + j not in acc else acc[i + j] + p
    out = None
    for k in sorted(acc, reverse=True):
        out = acc[k] if out is None else (out << w) + acc[k]
    return out


_PROF = None        # seconds per bucket while profiling is on


def set_profile(on):
    """Turn per-bucket timing on or off. Timing synchronises the GPU, so it slows the step down."""
    global _PROF
    _PROF = {} if on else None


def _tic():
    if _PROF is None:
        return 0.0
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def _toc(name, t0):
    if _PROF is not None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        _PROF[name] = _PROF.get(name, 0.0) + time.perf_counter() - t0


class Weight:
    """An integer matrix kept as signed bytes, least significant first; value = code * 2^-f."""

    def __init__(self, codes, f, name=None):
        self.f, self.name, self.trained = f, name, False
        self.m = self.em = None
        self.put(codes)

    def put(self, codes):
        self.rng, self.shape = _rng(codes), tuple(codes.shape)
        self.limbs = digits(codes, self.rng, 8, torch.int8)

    def codes(self):
        out = self.limbs[0].to(torch.int64)
        for i, limb in enumerate(self.limbs[1:], 1):
            out = out + (limb.to(torch.int64) << (8 * i))
        return out


class Split:
    """An activation matrix with its range and, for the int8 backend, its limbs, so that several
    products of the same input share one decomposition."""
    __slots__ = ("x", "rng", "limbs")

    def __init__(self, x, backend):
        self.x, self.rng = x, _rng(x)
        self.limbs = digits(x, self.rng, 8, torch.int8) if backend == "int8" else None


class Engine:
    def __init__(self, backend):
        if backend not in ("int8", "crt", "f64", "ref"):
            raise ValueError(f"unknown product backend {backend}")
        self.backend = backend

    def split(self, x):
        t0 = _tic()
        out = Split(x, self.backend)
        _toc("limbs", t0)
        return out

    def mm(self, a, b, bt=False):
        """Exact a @ b. `a` is int64 [m,k] or a Split of it; `b` is an int64 tensor or a Weight
        (transposed when bt)."""
        sa = a if isinstance(a, Split) else None
        if sa is not None:
            a = sa.x
        ra, wb = (sa.rng if sa is not None else _rng(a)), isinstance(b, Weight)
        rb = b.rng if wb else _rng(b)
        nb = _blen(ra) + _blen(rb) + (a.shape[1] - 1).bit_length()
        if nb > LIMIT:
            raise OverflowError(f"matrix product needs {nb} bits")
        if self.backend == "int8":
            t0 = _tic()
            al = sa.limbs if sa is not None else digits(a, ra, 8, torch.int8)
            bl = [(x.t() if bt else x) for x in b.limbs] if wb else digits(b, rb, 8, torch.int8)
            _toc("limbs", t0)
            t0 = _tic()
            parts = [[_mm8(x, y) for y in bl] for x in al]
            _toc("kernel", t0)
            t0 = _tic()
            out = _combine(parts, 8)
            _toc("combine", t0)
            return out
        bm = b.codes() if wb else b
        if wb and bt:
            bm = bm.t()
        if self.backend == "f64":
            al, bl = digits(a, ra, 16, torch.float64), digits(bm, rb, 16, torch.float64)
            return _combine([[(x @ y).to(torch.int64) for y in bl] for x in al], 16)
        if self.backend == "crt":
            mods, prod = [], 1
            for p in MODULI:
                mods.append(p)
                prod *= p
                if prod > 1 << (nb + 1):
                    break
            res = [torch.remainder(_mm8(torch.remainder(a, p).to(torch.int8),
                                        torch.remainder(bm, p).to(torch.int8)).to(torch.int64), p) for p in mods]
            x, m = res[0], mods[0]
            for r, p in zip(res[1:], mods[1:]):
                x = x + torch.remainder((r - torch.remainder(x, p)) * pow(m % p, -1, p), p) * m
                m *= p
            return torch.where(x > m // 2, x - m, x)
        return (a.cpu() @ bm.cpu()).to(a.device)


def _bmm(x, y):
    """Exact x @ y over the last two axes by broadcasting (integer only), in batch chunks near 1 GB."""
    per = x.shape[-2] * x.shape[-1] * y.shape[-1]
    for n in x.shape[1:-2]:
        per *= n
    step = max(1, (1 << 27) // per)
    return torch.cat([(x[i:i + step].unsqueeze(-1) * y[i:i + step].unsqueeze(-3)).sum(-2)
                      for i in range(0, x.shape[0], step)])


def _fmm(x, y):
    """Exact x @ y over the last two axes through float64: directly when the sums stay below 2^52, else as
    products of balanced 16-bit limbs, whose partial sums stay far below 2^53. Same integers as _bmm."""
    rx, ry = _rng(x), _rng(y)
    if _blen(rx) + _blen(ry) + (x.shape[-1] - 1).bit_length() <= 52:
        return (x.double() @ y.double()).to(torch.int64)
    xl, yl = digits(x, rx, 16, torch.float64), digits(y, ry, 16, torch.float64)
    return _combine([[(a @ b).to(torch.int64) for b in yl] for a in xl], 16)


def mm_shift(mm, x, y, sh, bx, by, ld, lim=62, y_fixed=False):
    """Exact (x @ y) / 2^sh, rounded to nearest (ties upward), also when x @ y itself does not fit.

    `mm(u, v)` must be exact whenever bits(u) + bits(v) + ld <= lim; bx and by are the bit lengths of the
    operands and ld that of the number of summed terms. An operand that is too wide is cut into a high
    and a low part (x = xh 2^a + xl, y = yh 2^b + yl). With one cut at a >= sh, or two with a + b = sh, the
    product of the high parts counts whole units of the result and only the small terms are rounded; with
    one cut at a < sh the low part's product gives its whole multiples of 2^a to the high part's, and what
    it leaves cannot change the rounding. Either way the result is the integer an unbounded product would
    give. `y_fixed` keeps y whole (a Weight); x may be a Split."""
    what = f"a product of {bx} and {by} bits over 2^{ld} terms, shifted by {sh}, does not fit"
    if bx + by + ld <= lim:
        if sh < 0 and bx + by + ld - sh > 62:
            raise OverflowError(what)
        return rshift(mm(x, y), sh)
    if isinstance(x, Split):
        x = x.x
    if sh < 1 or bx + by + ld - sh > 62:
        raise OverflowError(what)
    a = lim - by - ld                                   # the widest low part of x next to the whole of y
    if a >= 1 and bx - a + 1 + by + ld <= lim:
        hi, lo = _cut(x, a)
        if a >= sh:
            return (mm(hi, y) << (a - sh)) + rshift(mm(lo, y), sh)
        return rshift(mm(hi, y) + (mm(lo, y) >> a), sh - a)
    b = lim - bx - ld
    if not y_fixed and b >= 1 and by - b + 1 + bx + ld <= lim:
        hi, lo = _cut(y, b)
        if b >= sh:
            return (mm(x, hi) << (b - sh)) + rshift(mm(x, lo), sh)
        return rshift(mm(x, hi) + (mm(x, lo) >> b), sh - b)
    a = min(sh - 1, 59 - by - ld)                       # cut both: xh @ yh is whole, the rest is rounded together
    b = sh - a
    if y_fixed or a < 1 or b > 59 - bx - ld or bx - a + by - b + 2 + ld > lim:
        raise OverflowError(what)
    xh, xl = _cut(x, a)
    yh, yl = _cut(y, b)
    low = (mm(xh, yl) << a) + (mm(xl, yh) << b) + mm(xl, yl)
    return mm(xh, yh) + rshift(low, sh)


def rotate(x, c, s):
    """Rotary embedding of x [..., head_dim] by cos c and sin s (P fractional bits), rounded to nearest.
    A wide x is cut at bit P; the high part gives whole units, so the result is the same integer."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    if bits(x) <= 31:
        return torch.cat([rshift(x1 * c - x2 * s, P), rshift(x2 * c + x1 * s, P)], -1)
    (h1, l1), (h2, l2) = _cut(x1, P), _cut(x2, P)
    return torch.cat([h1 * c - h2 * s + rshift(l1 * c - l2 * s, P),
                      h2 * c + h1 * s + rshift(l2 * c + l1 * s, P)], -1)


class Kept:
    """A cached activation stored in int32 after a rounding right shift of s bits (narrow state only)."""
    __slots__ = ("v", "s")

    def __init__(self, v, s):
        self.v, self.s = v, s


# ----------------------------------------------------------------------------- integer functions
def exp_neg(t, tab, a=A, guard=None):
    """exp(-t) for t >= 0 with `a` fractional bits. Without `guard`: P fractional bits, rounded down, from a
    table with straight steps (relative error up to 6e-8), the form of the first results. With `guard` the
    result has P + guard fractional bits and is rounded to nearest; the position in the table keeps 30
    fractional bits and every step gets its curvature term (relative error about 1e-9)."""
    t = t.clamp(max=(1 << 31) - 1)
    if guard is None:
        z = (t * INV_LN2) >> (P + a - 24)                           # t / ln 2 with 24 fractional bits
        n, f = z >> 24, z & 0xFFFFFF
        i = f >> 14
        lo = tab[i]
        v = lo - (((lo - tab[i + 1]) * (f & 0x3FFF)) >> 14)
        return torch.where(n < 31, v >> n.clamp(max=31), torch.zeros_like(v))
    z = (t * INV_LN2 + (1 << (a - 1))) >> a                         # t / ln 2 with P fractional bits
    n, f = z >> P, z & ((1 << P) - 1)
    i, u = f >> 20, f & 0xFFFFF
    lo = tab[i]
    v = lo - (((lo - tab[i + 1]) * u + (1 << 19)) >> 20)            # the chord of 2^-x over one step lies above
    v = v - (((lo >> 12) * ((u * ((1 << 20) - u)) >> 26) * EXP_CURVE + (1 << 37)) >> 38)   # the curve by this much
    n = n.clamp(max=P + guard + 2)
    return ((v << guard) + ((torch.ones_like(n) << n) >> 1)) >> n


def softmax(s, tab, mask=None, a=A, fine=False):
    """Softmax over the last axis: scores with `a` fractional bits in, probabilities with P bits out. The
    default rounds down twice (the first results). `fine` carries up to 12 more bits of every exponential
    into the sum and rounds the division to nearest; under a mask (attention) the largest probability of a
    row also takes what the rounding left over, so that the row sums to exactly 2^P."""
    if mask is not None:
        s = torch.where(mask, s, s.amin(-1, keepdim=True))          # the row's largest score is then a visible one
    t = s.amax(-1, keepdim=True) - s
    if not fine:
        e = exp_neg(t, tab, a)
        if mask is not None:
            e = e * mask
        return torch.div(e << P, e.sum(-1, keepdim=True), rounding_mode="floor")
    n = s.shape[-1]
    g = max(0, min(12, P - (n - 1).bit_length()))                   # the sum stays below 2^60
    e = exp_neg(t, tab, a, g)
    if mask is not None:
        e = e * mask
    d = rshift(e.sum(-1, keepdim=True), g)                          # at least 2^P: the largest entry is 2^(P + g)
    p = torch.div((e << (P - g)) + (d >> 1), d, rounding_mode="floor")
    if mask is not None and n <= 1 << 15:                           # the largest entry is far above the remainder
        col = torch.arange(n, device=p.device)
        first = torch.where(p == p.amax(-1, keepdim=True), col, n).amin(-1, keepdim=True)
        p = p + (col == first) * ((1 << P) - p.sum(-1, keepdim=True))
    return p


def softmax_wide(s, tab, a=A):
    """Softmax over the last axis with P + g fractional bits, rounded to nearest (g = 12, less above 2^18
    entries): the exponentials of softmax's rounded form, divided in two steps. Returns the probabilities
    and g. For the loss gradient over a vocabulary, where the entries below 2^-P add up."""
    g = max(0, min(12, P - (s.shape[-1] - 1).bit_length()))
    e = exp_neg(s.amax(-1, keepdim=True) - s, tab, a, g)
    d = rshift(e.sum(-1, keepdim=True), g)                          # the sum with P fractional bits, at least 2^P
    e = e << (P - g)
    q = torch.div(e, d, rounding_mode="floor")                      # the first P bits of e / d
    e = ((e - q * d) << g) + (d >> 1)                               # the remainder gives g more, rounded
    return (q << g) + torch.div(e, d, rounding_mode="floor"), g


def sigmoid(v, tab, a=A, fine=False):
    """1 / (1 + exp(-v)) with P fractional bits; `fine` rounds to nearest (see exp_neg)."""
    if fine:
        d = exp_neg(v.abs(), tab, a, 2) + (1 << (P + 2))            # 1 + exp(-|v|) with P + 2 bits
        pos = torch.div((d >> 1) + (1 << (2 * P + 2)), d, rounding_mode="floor")
    else:
        e = exp_neg(v.abs(), tab, a)
        pos = torch.div(torch.full_like(e, 1 << (2 * P)), (1 << P) + e, rounding_mode="floor")
    return torch.where(v >= 0, pos, (1 << P) - pos)


def isqrt(n):
    """Floor square root for 2^60 <= n < 2^62: Newton from above, then an exact correction."""
    r = torch.full_like(n, 1 << 31)
    for _ in range(6):
        r = (r + torch.div(n, r, rounding_mode="floor")) >> 1
    r = torch.where(r * r > n, r - 1, r)
    r = torch.where(r * r > n, r - 1, r)
    return torch.where((r + 1) * (r + 1) <= n, r + 1, r)


def rms_fwd(x, g, gf, eps, pow2, a_in=A, a_out=A, per_row=False):
    """RMS norm over the last axis: y = x / sqrt(mean(x^2) + eps) * g, for x with a_in fractional bits and y
    with a_out. Returns y and what the backward pass needs. With per_row each row takes its pre-shift from
    its own largest value, so a row's result does not depend on the other rows of the tensor.

    (a_in, a_out, per_row) = (16, 16, off) is the forward of the first results: one pre-shift for the
    tensor and 1/rms with R fractional bits. Any other setting keeps 1/rms as a mantissa of about 30 bits,
    takes the row itself to 31 bits, and corrects the sum of squares for the rounding of its 24-bit
    pre-shift, so a row with one very large value comes out as accurate as an ordinary one."""
    dim = x.shape[-1]
    e = int(eps * dim * (1 << (2 * a_in)))
    need(e.bit_length() + 1, "the norm's eps")
    need(49 + (dim - 1).bit_length(), "the norm's sum of squares")   # rows of 24-bit values: widths up to 8192
    old = (a_in, a_out, bool(per_row)) == (A, A, False)
    if old:
        s = max(0, bits(x) - 24)
        xs, e = rshift(x, s), max(1, e >> (2 * s))
        ss = (xs * xs).sum(-1, keepdim=True) + e
    else:
        top = x.abs().amax(-1, keepdim=True) if per_row else x.abs().amax()
        s = ((top.unsqueeze(-1) >= pow2).sum(-1) - 24).clamp(min=0)
        one = torch.ones_like(s)
        xs = (x + ((one << s) >> 1)) >> s
        fine = s.clamp(max=12)                                      # what the pre-shift rounded off, 12 bits deep
        rho = ((x + ((one << (s - fine)) >> 1)) >> (s - fine)) - (xs << fine)
        e = (torch.full_like(s, e) >> (2 * s).clamp(max=62)).clamp(min=1)
        ss = (xs * xs).sum(-1, keepdim=True) + ((xs * rho).sum(-1, keepdim=True) >> (fine - 1).clamp(min=0)) + e
    k = (62 - (ss.unsqueeze(-1) >= pow2).sum(-1)) >> 1              # 2^60 <= ss * 4^k < 2^62
    q = torch.div(torch.full_like(ss, 1 << 61), isqrt(ss << (2 * k)), rounding_mode="floor")
    sh = (57 - a_in + s) - k
    c = math.isqrt(dim << 40)
    inv = (c * q + (torch.ones_like(sh) << (sh - 1))) >> sh        # 1/rms with R bits
    if old:
        xh = rshift(x * inv, R + a_in - a_out)
        return rshift(xh * g, gf), (xh, inv)
    j = (62 - dim.bit_length()) // 2                                # sqrt(dim) * 2^j has 31 bits
    m = rshift(math.isqrt(dim << (2 * j)) * q, 31).clamp(max=(1 << 31) - 1)   # 1/rms: a mantissa of 30 or 31 bits
    t = (s - 7).clamp(min=0)                                        # the row itself to at most 31 bits
    xt = (x + ((one << t) >> 1)) >> t
    tot = 30 + j - a_out + s - k - t
    if int(tot.min()) < 1:
        raise OverflowError("the norm's output shift is not positive")
    xh = (xt * m + (torch.ones_like(tot) << (tot - 1))) >> tot
    return rshift(xh * g, gf), (xh, inv, m, (30 + j - a_in) + s - k)   # 1/rms = m / 2^(the last entry), row by row


def _dot_shift(d, y, c, sh):
    """sum_j d_j y_j / 2^sh over the last axis, rounded to nearest (ties upward), for d of any width: d is cut
    into pieces of c bits whose sums with y fit, and the total is put together as a number in base 2^c with
    the rounding bit added at its place, so only the result itself has to fit. Exact."""
    k = max(1, -(-(bits(d) + 1) // c))                              # the top piece is signed, the others lie in [0, 2^c)
    if k == 1:
        return rshift((d * y).sum(-1, keepdim=True), sh)
    if sh < 1:
        raise OverflowError("a row sum of a cut operand needs a right shift")
    low, carry, rest = [], 0, d
    for p in range(k - 1):
        rest, piece = _cut(rest, c)
        v = (piece * y).sum(-1, keepdim=True) + carry
        if 0 <= sh - 1 - c * p < c:
            v = v + (1 << (sh - 1 - c * p))
        carry, digit = _cut(v, c)
        low.append(digit)
    base = c * (k - 1)                                              # total + half = top 2^base + sum low[p] 2^(c p)
    top = (rest * y).sum(-1, keepdim=True) + carry
    if sh - 1 >= base:
        top = top + (1 << (sh - 1 - base))
    if sh >= base:
        return top >> (sh - base)
    need(bits(top) + base - sh, "a row sum")
    out = top << (base - sh)
    for p in range(k - 2, -1, -1):
        if c * p >= sh:
            out = out + (low[p] << (c * p - sh))
        elif c * (p + 1) > sh:
            out = out + (low[p] >> (sh - c * p))
    return out


def _mul_room(by):
    """The widest x whose product with a y of `by` bits mulsh can form and round to LIMIT bits."""
    return max(122 - 2 * by, 89 - by)


def rms_bwd(dy, g, gf, cache, a=A, wide=None):
    """dx = (dn - xh * mean(dn * xh)) / rms with dn = dy * g; exact for the eps form as well. `a` is the
    number of fractional bits of the cached unit-RMS rows.

    Without `wide` (the first results): the gradient is rounded to what one exact row sum leaves it, the
    mean to the gradient's own grid, and 1/rms has R fractional bits. With `wide` the gradient keeps that
    many bits: the row sum is formed in pieces, the mean keeps up to 8 more bits, the products are cut where
    they have to be, and 1/rms is the forward's mantissa with its row's exponent when the cache has it; the
    rows are then put on one exponent, the row with the largest 1/rms unrounded."""
    xh = cache[0]
    dim = xh.shape[-1]
    bx, ld = bits(xh), (dim - 1).bit_length()
    d = dy.fit(LIMIT - bits(g))
    d = G(d.c * g, d.e + gf)
    n = LIMIT - bx - ld
    if wide is None:
        inv = cache[1]
        d = d.fit(n)
        mean = rshift(torch.div((d.c * xh).sum(-1, keepdim=True), dim, rounding_mode="floor"), a)
        u = G((d.c << a) - xh * mean, d.e + a).fit(LIMIT - bits(inv))
        return G(u.c * inv, u.e + R)
    m, ex = (cache[2], cache[3]) if len(cache) == 4 else (cache[1], None)
    d = d.fit(min(max(n, wide), 61 - ld, 60 + a - bx))
    bd = bits(d.c)
    # f more bits for the mean: |mean| <= max |d| (unit-RMS rows), and xh * mean reaches sqrt(dim) / 2 times that
    f = max(0, min(8, a - 1, 61 - ld - bd, 60 + a - bx - bd, 60 - (ld + 1) // 2 - bd))
    num = _dot_shift(d.c, xh, n, a - f)
    mean = torch.div(num + dim // 2, dim, rounding_mode="floor")
    u = (d.c << f) - mulsh(mean, xh, a, None, bx)
    bu, bm = bits(u), bits(m)
    room = _mul_room(bm)
    if bu > room:
        u, f, bu = rshift(u, bu - room), f - (bu - room), room
    cut = max(0, bu + bm - LIMIT)
    w = mulsh(u, m, cut, bu, bm)
    if ex is None:                                                  # the first results' cache: 1/rms with R bits
        return G(w, d.e + f + R - cut)
    low = int(ex.min())
    t = ex - low                                                    # a row with a smaller 1/rms moves right;
    up = min(max(0, LIMIT - bits(w)), int(t.max()))                 # first everything moves left as far as that needs
    nl, nr = (up - t).clamp(min=0), (t - up).clamp(min=0, max=62)
    return G(((w << nl) + ((torch.ones_like(nr) << nr) >> 1)) >> nr, d.e + f + low - cut + up)


def _centre(x):
    dim = x.shape[-1]
    return x - torch.div(x.sum(-1, keepdim=True) + dim // 2, dim, rounding_mode="floor")


def ln_fwd(x, eps, pow2, a_in=A, a_out=A, per_row=False):
    """Layer norm without weights (OLMo): subtract the mean, then scale to unit RMS."""
    return rms_fwd(_centre(x), torch.ones(1, dtype=torch.int64, device=x.device), 0, eps, pow2, a_in, a_out, per_row)


def ln_bwd(dy, cache, a=A, wide=None):
    d = rms_bwd(dy, torch.ones(1, dtype=torch.int64, device=dy.c.device), 0, cache, a, wide)
    d = d.fit(LIMIT - (d.c.shape[-1] - 1).bit_length())
    return G(_centre(d.c), d.e)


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


def rope_tables(length, head_dim, theta, dev):
    """cos and sin of position * theta^(-2i/head_dim) with P fractional bits, shape [length, head_dim/2]."""
    freq = [Decimal(theta) ** (Decimal(-2 * i) / Decimal(head_dim)) for i in range(head_dim // 2)]
    table = [[_sincos(Decimal(t) * w) for w in freq] for t in range(length)]
    pick = lambda j: torch.tensor([[int((v[j] * (1 << P)).to_integral_value()) for v in row] for row in table],
                                  dtype=torch.int64, device=dev)
    return pick(1), pick(0)


# ----------------------------------------------------------------------------- the model
class IntLM:
    """Integer copy of a causal LM whose weights were already snapped to the release grid."""

    def __init__(self, model, fracs, train_names, gemm="int8", extra_bits=0, state=None, betas=(B1, B2),
                 frac=DEFAULTS["frac"], res_frac="auto", norm_rows=None, attn="int64", prefix=True,
                 grad_bits=DEFAULTS["grad_bits"]):
        """`state` narrows the stored training state: "act": 32 keeps cached activations in int32;
        "delta": n and "grad": n keep activation and weight gradients as n-bit signed codes with one
        exponent per tensor; "mom": n keeps momentum in n bits. The default (64 everywhere) is the wide
        reference state. `betas` are the momentum constants in 1/65536; (0, 0) means no momentum.
        `frac` is the number of fractional bits of activations, `res_frac` that of the residual stream
        ("auto": frac + 8, at most 32, as on the command line; None: the same as frac, which is how
        results recorded before revision 8 wrote it) and `norm_rows` gives every row of a norm its own
        pre-shift (default: on unless frac and res_frac are both 16); frac 16, res_frac 16, norm_rows off is
        the forward of the
        first results. `grad_bits` is the width a gradient keeps through a backward product (None:
        what one exact product leaves it, the backward of the first results). The defaults are DEFAULTS;
        **LEGACY gives the first results' arithmetic. `attn` forms attention
        products by broadcasting ("int64") or through exact float64 limb products ("f64"); both give the
        same integers. `prefix` reuses the output of the frozen layers below the lowest trained one while
        the batch is unchanged."""
        cfg, sd = model.config, model.state_dict()
        first = "model.layers.0."
        fused = first + "self_attn.qkv_proj.weight" in sd            # Phi-3: q, k, v in one matrix; gate, up in one
        plain = first + "input_layernorm.weight" not in sd           # OLMo: layer norms without weights
        wanted = ["model.embed_tokens.weight", "lm_head.weight", first + "self_attn.o_proj.weight",
                  first + "mlp.down_proj.weight"]
        wanted += [first + "self_attn.qkv_proj.weight", first + "mlp.gate_up_proj.weight"] if fused else \
                  [first + "self_attn.q_proj.weight", first + "mlp.gate_proj.weight"]
        missing = [n for n in wanted if n not in sd]
        if missing or (plain and getattr(cfg, "model_type", "") != "olmo"):
            raise NotImplementedError("layout not supported: " + (", ".join(missing) or "norms without weights"))
        if getattr(cfg, "clip_qkv", None) is not None or getattr(cfg, "rope_scaling", None) is not None:
            raise NotImplementedError("clip_qkv and scaled rotary embeddings are not supported")
        if attn not in ("int64", "f64"):
            raise ValueError(f"unknown attention product form {attn}")
        self.dev = sd["model.embed_tokens.weight"].device
        self.eng, self.extra = Engine(gemm), extra_bits
        if not 8 <= frac <= 26:                                      # exp_neg clamps its argument at 2^31
            raise ValueError("frac must be between 8 and 26")
        if grad_bits is not None and not 16 <= grad_bits <= 48:
            raise ValueError("grad_bits must be between 16 and 48")
        if res_frac == "auto":
            res_frac = min(frac + 8, 32)
        self.A, self.RB = frac, (frac if res_frac is None else res_frac)
        self.rows = (self.A != A or self.RB != A) if norm_rows is None else bool(norm_rows)
        self.old = self.A == A and self.RB == A and not self.rows   # the forward of the first results
        self.SB = R if self.old else P                              # fractional bits of 1/sqrt(head_dim)
        self.gw, self.shifted = grad_bits, 0
        self.wide_head = not self.old and self.gw is not None       # loss probabilities with P + 12 bits
        self.attn, self.use_prefix, self.prefix, self.gate = attn, prefix, None, None
        self.state = {"act": 64, "delta": 64, "grad": 64, "mom": 64, **(state or {})}
        self.dcap = LIMIT if self.state["delta"] >= 64 else self.state["delta"] - 1
        self.gcap = LIMIT if self.state["grad"] >= 64 else self.state["grad"] - 1
        self.mbits = 45 if self.state["mom"] >= 64 else self.state["mom"]
        self.mtype = torch.int64 if self.mbits > 32 else torch.int32 if self.mbits > 16 else torch.int16
        (self.b1, self.b2), self.active, self.full_loss, self.clamped = betas, 0, 0.0, 0
        if (self.b1 or self.b2) and self.state["mom"] < 24:
            raise ValueError("momentum narrower than 24 bits cannot hold the average (results/state-ladder)")
        if getattr(cfg, "hidden_act", "silu") != "silu" or getattr(cfg, "partial_rotary_factor", 1.0) != 1.0:
            raise NotImplementedError("only SiLU and full rotary embeddings are supported")
        self.L, self.D = cfg.num_hidden_layers, cfg.hidden_size
        self.H, self.Gk = cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", None) or self.D // self.H
        self.eps, self.theta = Fraction(getattr(cfg, "rms_norm_eps", 1e-5)), cfg.rope_theta
        self.att_scale = int((Decimal(1 << self.SB) / Decimal(self.hd).sqrt()).to_integral_value())
        self.tab = torch.tensor(EXP2, dtype=torch.int64, device=self.dev)
        self.pow2 = torch.tensor([1 << i for i in range(63)], dtype=torch.int64, device=self.dev)
        self.cos = self.sin = None
        train, self.trained, used = set(train_names), {}, set()

        def codes(name):
            used.add(name)
            f = fracs[name] if name in fracs else fracs["model.embed_tokens.weight"]   # tied head
            w = sd[name].double()
            c = torch.round(w * (1 << f))
            if not bool((c * 2.0 ** -f == w).all()):
                raise ValueError(f"{name} is not on its 2^-{f} grid; snap the model first")
            return c.to(torch.int64), f

        def mat(name):
            if name not in sd:
                return None
            c, f = codes(name)
            if name not in train:
                return Weight(c, f, name)
            w = Weight(c << extra_bits, f + extra_bits, name)
            w.trained, w.lo, w.hi = True, -32768 << extra_bits, 32639 << extra_bits
            self.trained[name] = w
            return w

        vec = lambda name: codes(name) if name in sd else None       # (codes, fractional bits) or None

        c, f = codes("model.embed_tokens.weight")
        self.emb, self.emb_f = c.to(torch.int16), f
        if not max(self.A, f) <= self.RB <= 32:
            raise ValueError(f"res_frac must be between {max(self.A, f)} (frac and the embedding's bits) and 32")
        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}."
            a, m = p + "self_attn.", p + "mlp."
            self.layers.append(SimpleNamespace(
                n1=vec(p + "input_layernorm.weight"), n2=vec(p + "post_attention_layernorm.weight"),
                q=mat(a + "q_proj.weight"), k=mat(a + "k_proj.weight"), v=mat(a + "v_proj.weight"),
                qkv=mat(a + "qkv_proj.weight"), o=mat(a + "o_proj.weight"),
                qb=vec(a + "q_proj.bias"), kb=vec(a + "k_proj.bias"), vb=vec(a + "v_proj.bias"),
                qkvb=vec(a + "qkv_proj.bias"), ob=vec(a + "o_proj.bias"),
                qn=vec(a + "q_norm.weight"), kn=vec(a + "k_norm.weight"),
                gate=mat(m + "gate_proj.weight"), up=mat(m + "up_proj.weight"), gu=mat(m + "gate_up_proj.weight"),
                down=mat(m + "down_proj.weight"), gb=vec(m + "gate_proj.bias"), ub=vec(m + "up_proj.bias"),
                gub=vec(m + "gate_up_proj.bias"), db=vec(m + "down_proj.bias")))
        self.fn = vec("model.norm.weight")
        self.head = Weight(*codes("lm_head.weight"), "lm_head.weight")
        if train - set(self.trained):
            raise KeyError("only layer projections can be trained: " + ", ".join(sorted(train - set(self.trained))))
        self.low = min((int(n.split(".")[2]) for n in self.trained), default=self.L)
        left = [n for n in sd if n not in used and "inv_freq" not in n and "rotary" not in n]
        if left:
            raise NotImplementedError("tensors the integer model does not use: " + ", ".join(left[:6]))

    # ---- forward
    def rms(self, x, nw, a_in):
        """Norm of x (a_in fractional bits); the result has self.A fractional bits."""
        if nw is None:
            return ln_fwd(x, self.eps, self.pow2, a_in, self.A, self.rows)
        return rms_fwd(x, nw[0], nw[1], self.eps, self.pow2, a_in, self.A, self.rows)

    def rms_back(self, dy, nw, cache):
        if nw is None:
            return ln_bwd(dy, cache, self.A, self.gw)
        return rms_bwd(dy, nw[0], nw[1], cache, self.A, self.gw)

    def renorm(self, nw, cache):
        """A norm's output again, from its cached unit-RMS rows."""
        return cache[0] if nw is None else rshift(cache[0] * nw[0], nw[1])

    def keep(self, x):
        """A cached activation in the state's container. A value too wide for int32 is stored rounded,
        together with its shift."""
        if self.state["act"] >= 64:
            return x
        cut = bits(x) - 31
        if cut <= 0:
            return x.to(torch.int32)
        self.shifted += 1
        lim = (1 << 31) - 1
        return Kept(rshift(x, cut).clamp(-lim, lim).to(torch.int32), cut)

    def wide(self, v):
        """A cached entry back in int64."""
        if isinstance(v, Kept):
            return v.v.to(torch.int64) << v.s
        if torch.is_tensor(v):
            return v.to(torch.int64)
        return v and tuple(self.wide(t) for t in v)

    def lin(self, x, w, b=None, out=None):
        """x (self.A fractional bits, or a Split of it) through the weight w; the result has `out`
        fractional bits, self.A unless given. A product over the limit is cut (mm_shift)."""
        out = self.A if out is None else out
        x = x if isinstance(x, Split) else self.eng.split(x)
        y = mm_shift(lambda u, v: self.eng.mm(u, v, bt=True), x, w, w.f + self.A - out, _blen(x.rng),
                     _blen(w.rng), (w.shape[1] - 1).bit_length(), LIMIT, True)
        return y if b is None else y + rshift(b[0], b[1] - out)

    def amm(self, x, y):
        """Exact x @ y over the last two axes for attention."""
        return _fmm(x, y) if self.attn == "f64" else _bmm(x, y)

    def rope_tab(self, length):
        if self.cos is None or self.cos.shape[0] < length:
            self.cos, self.sin = rope_tables(max(length, 64), self.hd, self.theta, self.dev)
        return self.cos[:length, None, :], self.sin[:length, None, :]

    def rope(self, x):                                              # x is [B, T, heads, head_dim]
        return rotate(x, *self.rope_tab(x.shape[1]))

    def rope_back(self, g):
        c, s = self.rope_tab(g.c.shape[1])
        if self.gw is not None and bits(g.c) > 30:                  # wider than one product takes: rotate back and
            return G(rotate(g.c, c, -s), g.e)                       # round on the gradient's own grid
        g = g.fit(30)
        h = g.c.shape[-1] // 2
        x1, x2 = g.c[..., :h], g.c[..., h:]
        return G(torch.cat([x1 * c + x2 * s, x2 * c - x1 * s], -1), g.e + P)

    def layer(self, ly, x, B, T, keep):
        H, Gk, d, A = self.H, self.Gk, self.hd, self.A
        rep = H // Gk
        n1, c1 = self.rms(x, ly.n1, self.RB)
        n1 = self.eng.split(n1)                                     # one limb split for q, k and v
        if ly.qkv is not None:
            qkv = self.lin(n1, ly.qkv, ly.qkvb)
            q, k, v = qkv[:, :H * d], qkv[:, H * d:(H + Gk) * d], qkv[:, (H + Gk) * d:]
        else:
            q, k, v = self.lin(n1, ly.q, ly.qb), self.lin(n1, ly.k, ly.kb), self.lin(n1, ly.v, ly.vb)
        q, k, v = q.reshape(B, T, H, d), k.reshape(B, T, Gk, d), v.reshape(B, T, Gk, d)
        cq = ck = None
        if ly.qn is not None:
            q, cq = self.rms(q, ly.qn, A)
            k, ck = self.rms(k, ly.kn, A)
        q, k = self.rope(q), self.rope(k)
        bq, bk, bv = bits(q), bits(k), bits(v)
        qh = q.permute(0, 2, 1, 3)                                  # [B, H, T, d]
        kh = k.repeat_interleave(rep, 2).permute(0, 2, 1, 3)
        vh = v.repeat_interleave(rep, 2).permute(0, 2, 1, 3)
        t0 = _tic()
        raw = mm_shift(self.amm, qh, kh.transpose(-1, -2), A, bq, bk, (d - 1).bit_length())
        mask = torch.ones(T, T, dtype=torch.bool, device=self.dev).tril()
        p = softmax(mulsh(raw, self.att_scale, self.SB), self.tab, mask, A, not self.old)   # [B, H, T, T]
        if P + bv <= 62:                                            # a row of p sums to at most 2^P
            o = rshift(self.amm(p, vh), P)
        else:                                                       # v = hi 2^P + lo: p @ hi counts whole units
            hi, lo = _cut(vh, P)
            o = self.amm(p, hi) + rshift(self.amm(p, lo), P)
        _toc("attention", t0)
        o = o.permute(0, 2, 1, 3).reshape(B * T, H * d)
        x2 = x + self.lin(o, ly.o, ly.ob, self.RB)
        n2, c2 = self.rms(x2, ly.n2, self.RB)
        n2 = self.eng.split(n2)                                     # one limb split for gate and up
        if ly.gu is not None:
            gu = self.lin(n2, ly.gu, ly.gub)
            a, u = gu[:, :gu.shape[1] // 2], gu[:, gu.shape[1] // 2:]
        else:
            a, u = self.lin(n2, ly.gate, ly.gb), self.lin(n2, ly.up, ly.ub)
        sg = sigmoid(a, self.tab, A, not self.old)
        ba = bits(a)
        act = mulsh(a, sg, P, ba, P + 1)                            # SiLU
        hm = mulsh(act, u, A)
        x3 = x2 + self.lin(hm, ly.down, ly.db, self.RB)
        if not keep:
            return x3, None
        slope = sg + mulsh(a, rshift(sg * ((1 << P) - sg), P), A, ba, P - 1)     # SiLU'(a) with P bits
        k32, half = self.keep, lambda t: t and (self.keep(t[0]),) + tuple(t[1:])
        return x3, SimpleNamespace(c1=half(c1), qh=k32(qh), kh=k32(kh), vh=k32(vh), cq=half(cq), ck=half(ck),
                                   p=k32(p), o=k32(o), c2=half(c2), u=k32(u), slope=k32(slope), act=k32(act),
                                   hm=k32(hm))

    def run(self, ids, keep=False):
        B, T = ids.shape
        start, x = 0, None
        reuse = keep and self.use_prefix and 0 < self.low < self.L
        hit = self.prefix if reuse else None
        if hit is not None and hit[0].shape == ids.shape and hit[0].device == ids.device and torch.equal(hit[0], ids):
            start, x = self.low, hit[1]                             # frozen layers: same batch, same output
        if x is None:
            x = self.emb[ids.reshape(-1)].to(torch.int64) << (self.RB - self.emb_f)
        caches = [None] * start
        for i in range(start, self.L):
            if reuse and start == 0 and i == self.low:
                self.prefix = (ids.clone(), x)
            x, c = self.layer(self.layers[i], x, B, T, keep and i >= self.low)   # cache only what backward visits
            caches.append(c)
        return x, caches

    def head_codes(self, x):
        xn, c = self.rms(x, self.fn, self.RB)
        return self.lin(xn, self.head), c

    # ---- backward
    def gfit(self, g, by, ld, both=False):
        """Round a gradient before a product with an operand of `by` bits summed over 2^ld terms. One exact
        product leaves it n = LIMIT - by - ld bits. With grad_bits, where n is more than 4 bits short of
        it, the gradient keeps grad_bits and gprod or gmul rounds after the product: at most 2n - 1 bits
        next to an operand that stays whole (a weight), and at most 28 + n - ld / 2 where the other operand
        is a tensor that can be cut as well (`both`)."""
        n = LIMIT - by - ld
        if self.gw is not None and n < self.gw - 4:
            cap = max(2 * n - 1, 28 + n - (ld + 1) // 2) if both else 2 * n - 1
            n = max(n, min(self.gw, cap))
        return g.fit(n)

    def gprod(self, mm, g, y, by, ld, e, fixed=True):
        """mm(g.c, y) as a gradient with exponent g.e + e. A gradient wider than one product takes (gfit)
        is cut, alone or (not `fixed`) together with y, and the excess bits are rounded off the exact result."""
        n = LIMIT - by - ld
        bg = n if self.gw is None else bits(g.c)
        if bg <= n:
            return G(mm(g.c, y), g.e + e)
        sh = bg - n if bg <= 2 * n - 1 else bg - n + 2             # cutting both operands takes two more bits
        return G(mm_shift(mm, g.c, y, sh, bg, by, ld, LIMIT, fixed), g.e + e - sh)

    def gmul(self, g, y, by, e):
        """Elementwise g.c * y as a gradient with exponent g.e + e, rounded after the product when wide."""
        n = LIMIT - by
        bg = n if self.gw is None else bits(g.c)
        if bg <= n:
            return G(g.c * y, g.e + e)
        return G(mulsh(g.c, y, bg - n, bg, by), g.e + e - (bg - n))

    def gmm(self, g, w):
        """Gradient rows [n, out] times a weight [out, in]."""
        by, ld = _blen(w.rng), (g.c.shape[1] - 1).bit_length()
        return self.gprod(self.eng.mm, self.gfit(g, by, ld), w, by, ld, w.f)

    def gtx(self, g, x):
        """Weight gradient: g^T [out, n] times x [n, in], x with self.A fractional bits."""
        by, ld = bits(x), (x.shape[0] - 1).bit_length()
        g = self.gfit(g, by, ld, True)
        return self.gprod(self.eng.mm, G(g.c.t().contiguous(), g.e), x, by, ld, self.A, False)

    def layer_back(self, ly, dx, c, B, T, sink, last):
        H, Gk, d, A = self.H, self.Gk, self.hd, self.A
        rep, lt, ldd = H // Gk, (T - 1).bit_length(), (d - 1).bit_length()
        rb = (rep - 1).bit_length()
        c = SimpleNamespace(**{name: self.wide(v) for name, v in vars(c).items()})
        # MLP: x3 = x2 + down(silu(gate(n2)) * up(n2))
        dh = self.gmm(dx, ly.down)
        if ly.down.trained:
            sink(ly.down, self.gtx(dx, c.hm))
        bm = max(bits(c.u), bits(c.act))
        dh = self.gfit(dh, bm, 0)
        du = self.gmul(dh, c.act, bm, A)
        dact = self.gfit(self.gmul(dh, c.u, bm, A), 31, 0)
        da = self.gmul(dact, c.slope, 31, P)
        stop = last and not any(w.trained for w in (ly.q, ly.k, ly.v, ly.qkv, ly.o) if w is not None)
        mlp = [w for w in (ly.gate, ly.up, ly.gu) if w is not None]
        n2 = self.renorm(ly.n2, c.c2) if any(w.trained for w in mlp) else None
        if ly.gu is not None:
            dgu = gcat(da, du)
            dn2 = None if stop else self.gmm(dgu, ly.gu)
            if ly.gu.trained:
                sink(ly.gu, self.gtx(dgu, n2))
        else:
            dn2 = None if stop else gadd(self.gmm(da, ly.gate), self.gmm(du, ly.up))
            if ly.gate.trained:
                sink(ly.gate, self.gtx(da, n2))
            if ly.up.trained:
                sink(ly.up, self.gtx(du, n2))
        if stop:
            return None
        dx2 = gadd(dx, self.rms_back(dn2, ly.n2, c.c2))
        # attention: x2 = x + o(sum_j p[i,j] v[j])
        do = self.gmm(dx2, ly.o)
        if ly.o.trained:
            sink(ly.o, self.gtx(dx2, c.o))
        t0 = _tic()
        do = self.gfit(G(do.c.view(B, T, H, d).permute(0, 2, 1, 3), do.e), P + 1, lt)
        dv = self.gprod(lambda u, v: self.amm(v, u), do, c.p.transpose(-1, -2), P + 1, lt, P)   # sum over i
        bv = bits(c.vh)
        do = self.gfit(do, bv, ldd)
        dp = self.gprod(self.amm, do, c.vh.transpose(-1, -2), bv, ldd, A)
        n = LIMIT - P - 1 - lt
        if self.gw is None:
            dp = dp.fit(n)
            pm = rshift((c.p * dp.c).sum(-1, keepdim=True), P)
            ds = G(c.p * (dp.c - pm), dp.e + P).fit(LIMIT - self.att_scale.bit_length())      # softmax
            dr = G(ds.c * self.att_scale, ds.e + self.SB)
        else:
            # ds = p (dp - sum_k p_k dp_k). On a row with one probability near 1 the two terms almost cancel,
            # so the row mean keeps f more bits than dp. A row of p sums to at most 2^P, so the sums of
            # p * hi and p * lo fit for dp = hi 2^cut + lo with hi of 29 bits.
            dp = dp.fit(max(n, self.gw))
            cut = max(0, bits(dp.c) - 29)
            f = P - cut
            if cut:
                hi, lo = _cut(dp.c, cut)
                pm = (c.p * hi).sum(-1, keepdim=True) + rshift((c.p * lo).sum(-1, keepdim=True), cut)
            else:
                pm = (c.p * dp.c).sum(-1, keepdim=True)
            ds = G(mulsh((dp.c << f) - pm, c.p, P + 1, None, P + 1), dp.e + f - 1)
            bs = self.att_scale.bit_length()
            dr = self.gmul(self.gfit(ds, bs, 0), self.att_scale, bs, self.SB)
        bqk = max(bits(c.kh), bits(c.qh))
        dr = self.gfit(dr, bqk, lt + rb)
        dq = self.gprod(self.amm, dr, c.kh, bqk, lt + rb, A)                                # sum over j
        dk = self.gprod(self.amm, G(dr.c.transpose(-1, -2), dr.e), c.qh, bqk, lt + rb, A)   # sum over i
        _toc("attention", t0)

        def fold(g):                                                # query heads -> kv heads
            g = g.round_to(63 - rb)                                 # the sum over the heads stays inside int64
            return G(g.c.reshape(B, Gk, rep, T, d).sum(2).permute(0, 2, 1, 3), g.e)

        dq, dk, dv = G(dq.c.permute(0, 2, 1, 3), dq.e), fold(dk), fold(dv)
        dq, dk = self.rope_back(dq), self.rope_back(dk)
        if ly.qn is not None:
            dq, dk = self.rms_back(dq, ly.qn, c.cq), self.rms_back(dk, ly.kn, c.ck)
        flat = lambda g: G(g.c.reshape(B * T, -1), g.e)
        dq, dk, dv = flat(dq), flat(dk), flat(dv)
        att = [w for w in (ly.q, ly.k, ly.v, ly.qkv) if w is not None]
        n1 = self.renorm(ly.n1, c.c1) if any(w.trained for w in att) else None
        if ly.qkv is not None:
            dqkv = gcat(dq, dk, dv)
            dn1 = None if last else self.gmm(dqkv, ly.qkv)
            if ly.qkv.trained:
                sink(ly.qkv, self.gtx(dqkv, n1))
        else:
            dn1 = None if last else gadd(gadd(self.gmm(dq, ly.q), self.gmm(dk, ly.k)), self.gmm(dv, ly.v))
            for w, g in ((ly.q, dq), (ly.k, dk), (ly.v, dv)):
                if w.trained:
                    sink(w, self.gtx(g, n1))
        return None if last else gadd(dx2, self.rms_back(dn1, ly.n1, c.c1))

    def backward(self, ids, labels, sink, tau=None):
        """Sum of token cross-entropies. Labels follow the usual convention: aligned with ids, -100 where
        ignored, and the logits at position t are scored against labels[t + 1]. With `tau` (int64, aligned
        with labels, P fractional bits) a token counts only while its target is not the top choice or its
        probability is below its threshold. Calls sink(weight, gradient). A batch in which no position has a
        label is refused (ValueError) before the forward pass."""
        G.cap, A = self.dcap, self.A
        self.shifted = 0
        B, T = ids.shape
        want = torch.full_like(labels, -100)                        # position t predicts labels[t + 1]
        want[:, :-1] = labels[:, 1:]
        rows = (want.reshape(-1) >= 0).nonzero().squeeze(1)
        if not len(rows):
            raise ValueError("no label to score: every label after the first position is -100")
        x, caches = self.run(ids, keep=True)
        tgt = want.reshape(-1)[rows]
        xn, cn = self.rms(x[rows], self.fn, self.RB)
        z = self.lin(xn, self.head)
        if self.wide_head:
            pr, extra = softmax_wide(z, self.tab, A)
        else:
            pr, extra = softmax(z, self.tab, None, A, not self.old), 0
        zf = z.double() / (1 << A)                                  # printed loss only, never fed back
        nll = torch.logsumexp(zf, -1) - zf.gather(1, tgt[:, None]).squeeze(1)
        dz = pr.clone()
        # the target's entry: p - 1 in the first results; with the wide probabilities minus the sum of the
        # row's other entries, so that the row sums to exactly zero and the entry keeps their precision
        dz[torch.arange(len(rows), device=self.dev), tgt] -= pr.sum(-1) if self.wide_head else 1 << (P + extra)
        self.active, self.full_loss, self.clamped, self.gate = len(rows), float(nll.sum()), 0, None
        if tau is not None:
            if self.b1 or self.b2:
                raise ValueError("the gated loss needs betas (0, 0): momentum keeps moving weights at zero gradient")
            lim = torch.zeros_like(tau)
            lim[:, :-1] = tau[:, 1:]
            # a token is done when its target is the top choice and at least as probable as its threshold
            on = (pr.gather(1, tgt[:, None]).squeeze(1) < (lim.reshape(-1)[rows] << extra)) | (z.argmax(-1) != tgt)
            self.gate = on                                          # the driver may save it (--save-gate)
            dz, nll, self.active = dz * on[:, None], nll * on, int(on.sum())
        if extra:                                                   # all of its bits go through the head's product
            by, ld = _blen(self.head.rng), (dz.shape[1] - 1).bit_length()
            g = self.gprod(self.eng.mm, G(dz, P + extra).fit(LIMIT), self.head, by, ld, self.head.f)
        else:
            g = self.gmm(G(dz, P), self.head)
        g = self.rms_back(g, self.fn, cn).fit(max(40, self.gw or 0))
        full = torch.zeros(B * T, self.D, dtype=torch.int64, device=self.dev)
        full[rows] = g.c
        dx = G(full, g.e)
        for i in range(self.L - 1, self.low - 1, -1):
            dx = self.layer_back(self.layers[i], dx, caches[i], B, T, sink, i == self.low)
            caches[i] = None
        return float(nll.sum())

    # ---- optimizer
    def lion(self, w, g, lr_codes, deadzone_q8):
        t0 = _tic()
        g = g.round_to(self.gcap)                                   # the stored gradient width
        if not (self.b1 or self.b2):                                # no momentum: threshold the gradient itself
            c = g.c
        else:
            target, lim = self.mbits - 9, (1 << (self.mbits - 1)) - 1
            if w.em is None:                                        # momentum scale, fixed at the first gradient
                w.em = g.e - (bits(g.c) - target)
                w.m = torch.zeros(g.c.shape, dtype=self.mtype, device=self.dev)
            sh = g.e - w.em
            if sh >= 0:
                gc = rshift(g.c, sh).clamp(-lim, lim)
            elif sh <= -(self.mbits - 1):
                gc = torch.sign(g.c) * lim
            else:
                cap = (1 << (self.mbits - 1 + sh)) - 1
                gc = g.c.clamp(-cap, cap) << -sh
            self.clamped += int((gc.abs() >= lim).sum())
            m = w.m.to(torch.int64)
            c = self.b1 * m + (65536 - self.b1) * gc
            w.m = ((self.b2 * m + (65536 - self.b2) * gc + 32768) >> 16).to(self.mtype)
        u = torch.sign(c)
        if deadzone_q8:
            ac = c.abs()
            ac = ac >> max(0, bits(ac) - 34)
            cut = (deadzone_q8 * int(ac.sum()) - 1) // (256 * ac.numel())   # |c| * 256 * n < dz * sum|c|, exactly
            u = torch.where(ac <= cut, torch.zeros_like(u), u)
        w.put((w.codes() - lr_codes * u).clamp(w.lo, w.hi))         # the limbs are the only copy of the codes
        moved = int((u != 0).sum())
        _toc("optimizer", t0)
        return moved

    # ---- public interface
    @torch.no_grad()
    def train_step(self, ids, labels, lr_codes=1, deadzone_q8=0, tau=None):
        """One step. With profiling on (set_profile) the result has seconds per bucket under "profile"."""
        moved = [0]
        if _PROF is not None:
            _PROF.clear()

        def sink(w, g):
            moved[0] += self.lion(w, g, lr_codes, deadzone_q8)

        loss = self.backward(ids, labels, sink, tau)
        out = {"loss": loss, "full_loss": self.full_loss, "moved": moved[0], "active": self.active,
               "clamped": self.clamped, "cache_shifts": self.shifted}
        if _PROF is not None:
            out["profile"] = dict(_PROF)
        return out

    @torch.no_grad()
    def loss_and_grads(self, ids, labels, tau=None):
        """Loss and weight gradients as float64 (for comparison with autograd), in the state's gradient
        width; nothing is updated."""
        out = {}

        def sink(w, g):
            g = g.round_to(self.gcap)
            out[w.name] = torch.ldexp(g.c.double(), torch.tensor(-g.e, device=self.dev))

        return self.backward(ids, labels, sink, tau), out

    @torch.no_grad()
    def logits(self, ids, rows):
        """Logits at the flat positions `rows` (batch_index * T + t) as float64, for comparison only."""
        x, _ = self.run(ids)
        return self.head_codes(x[rows])[0].double() / (1 << self.A)

    @torch.no_grad()
    def generate(self, prompts, max_new, eos_ids):
        """Greedy continuation of each prompt (lists of token ids) with the integer forward pass."""
        seqs, new, done = [list(p) for p in prompts], [[] for _ in prompts], [False] * len(prompts)
        for _ in range(max_new):
            live = [i for i, d in enumerate(done) if not d]
            if not live:
                break
            T = max(len(seqs[i]) for i in live)
            ids = torch.zeros(len(live), T, dtype=torch.long, device=self.dev)
            for r, i in enumerate(live):
                ids[r, :len(seqs[i])] = torch.tensor(seqs[i], device=self.dev)
            x, _ = self.run(ids)
            rows = torch.tensor([r * T + len(seqs[i]) - 1 for r, i in enumerate(live)], device=self.dev)
            nxt = self.head_codes(x[rows])[0].argmax(-1).tolist()
            for r, i in enumerate(live):
                seqs[i].append(nxt[r])
                new[i].append(nxt[r])
                done[i] = nxt[r] in eos_ids
        return new

    def master_state(self):
        """Trained matrices as float32, exactly the integer values (F + extra_bits fractional bits)."""
        return {n: (w.codes().double() * 2.0 ** -w.f).float() for n, w in self.trained.items()}

    def export_state(self):
        """Trained matrices as float32 on the release grid. With extra_bits > 0 the codes are rounded back
        to nearest, ties away from zero, which is the rule the grid itself uses."""
        if not self.extra:
            return self.master_state()
        out = {}
        for n, w in self.trained.items():
            c = w.codes()
            c = torch.sign(c) * ((c.abs() + (1 << (self.extra - 1))) >> self.extra)
            out[n] = (c.clamp(-32768, 32639).double() * 2.0 ** -(w.f - self.extra)).float()
        return out

    def set_trained(self, state):
        """Load trained matrices given as grid values (for example the float arm's result); clears momentum."""
        for n, v in state.items():
            w = self.trained[n]
            c = torch.round(v.double() * (1 << w.f))
            if not bool((c * 2.0 ** -w.f == v.double()).all()):
                raise ValueError(f"{n} is not on the 2^-{w.f} grid")
            w.m = w.em = None
            w.put(c.to(torch.int64))
        self.prefix = None

    def sha256(self):
        """SHA-256 over the names and the trained codes as little-endian int32."""
        h = hashlib.sha256()
        for n in sorted(self.trained):
            h.update(n.encode())
            h.update(self.trained[n].codes().to(torch.int32).cpu().numpy().tobytes())
        return h.hexdigest()

    def describe(self):
        vocabulary = self.head.shape[0]
        wide = max(0, min(12, P - (vocabulary - 1).bit_length())) if self.wide_head else 0   # softmax_wide's g
        return {"core_revision": REVISION, "first_results_arithmetic": self.old and self.gw is None,
                "activation_fraction_bits": self.A, "residual_fraction_bits": self.RB, "norm_shift_per_row": self.rows,
                "probability_fraction_bits": P, "loss_probability_fraction_bits": P + wide,
                "loss_gradient_rows_sum_to_zero": self.wide_head,
                "inverse_rms_fraction_bits": R, "product_bit_limit": LIMIT,
                "attention_scale_fraction_bits": self.SB, "gradient_bits": self.gw,
                "lion_betas_q16": [self.b1, self.b2], "product_backend": self.eng.backend,
                "attention_products": self.attn, "prefix_cache": self.use_prefix, "state_bits": self.state,
                "extra_bits": self.extra, "trained_matrices": len(self.trained),
                "trained_weights": sum(w.shape[0] * w.shape[1] for w in self.trained.values()),
                "lowest_trained_layer": self.low, "layers": self.L, "hidden": self.D, "heads": self.H,
                "kv_heads": self.Gk, "head_dim": self.hd}


# ----------------------------------------------------------------------------- self-test
def selftest(dev="cuda"):
    """Check the integer primitives against exact or float64 references. Returns the largest errors."""
    G.cap = LIMIT
    gen = torch.Generator().manual_seed(7)
    rnd = lambda lo, hi, *shape: torch.randint(lo, hi, shape, generator=gen, dtype=torch.int64)
    out = {}
    a, b = rnd(-(1 << 30), 1 << 30, 33, 40), rnd(-32768, 32640, 40, 24)
    ref = a @ b
    backends = ("f64", "ref") if str(dev) == "cpu" else ("int8", "crt", "f64", "ref")
    for be in backends:
        eng = Engine(be)
        w = Weight(b.t().contiguous().to(dev), 12)
        if not torch.equal(eng.mm(a.to(dev), b.to(dev)).cpu(), ref) or \
           not torch.equal(eng.mm(a.to(dev), w, bt=True).cpu(), ref) or \
           not torch.equal(eng.mm(ref.t().contiguous().to(dev)[:, :33] >> 32, a.to(dev)).cpu(),
                           (ref.t()[:, :33] >> 32) @ a):
            raise AssertionError(f"backend {be} is not exact")
    out["products"] = "exact for " + ", ".join(backends)
    n = rnd(1 << 60, 1 << 62, 4096)
    if isqrt(n.to(dev)).cpu().tolist() != [math.isqrt(v) for v in n.tolist()]:
        raise AssertionError("isqrt")
    tab = torch.tensor(EXP2, dtype=torch.int64, device=dev)
    pow2 = torch.tensor([1 << i for i in range(63)], dtype=torch.int64, device=dev)
    t = rnd(0, 24 << A, 4096)
    out["exp"] = float((exp_neg(t.to(dev), tab).cpu().double() / (1 << P) - torch.exp(-t.double() / (1 << A))).abs().max())
    x = rnd(-(8 << A), 8 << A, 64, 504)
    xf = x.double() / (1 << A)
    out["softmax"] = float((softmax(x.to(dev), tab).cpu().double() / (1 << P) - torch.softmax(xf, -1)).abs().max())
    out["sigmoid"] = float((sigmoid(x.to(dev), tab).cpu().double() / (1 << P) - torch.sigmoid(xf)).abs().max())
    g = rnd(1024, 4096, 504)
    eps = Fraction(1e-5)
    y, cache = rms_fwd(x.to(dev), g.to(dev), 11, eps, pow2)
    xr = xf.clone().requires_grad_(True)
    yr = xr * torch.rsqrt((xr * xr).mean(-1, keepdim=True) + 1e-5) * (g.double() / 2048)
    out["rms_forward"] = float((y.cpu().double() / (1 << A) - yr).abs().max())
    dy = rnd(-(1 << 29), 1 << 29, 64, 504)
    (yr * dy.double() * 2.0 ** -40).sum().backward()
    back = rms_bwd(G(dy.to(dev), 40), g.to(dev), 11, cache)
    got = torch.ldexp(back.c.cpu().double(), torch.tensor(-back.e))
    out["rms_backward_relative"] = float((got - xr.grad).abs().max() / xr.grad.abs().max())
    y, cache = ln_fwd(x.to(dev), eps, pow2)
    xr = xf.clone().requires_grad_(True)
    yr = F.layer_norm(xr, (504,), None, None, 1e-5)
    out["layernorm_forward"] = float((y.cpu().double() / (1 << A) - yr).abs().max())
    (yr * dy.double() * 2.0 ** -40).sum().backward()
    back = ln_bwd(G(dy.to(dev), 40), cache)
    got = torch.ldexp(back.c.cpu().double(), torch.tensor(-back.e))
    out["layernorm_backward_relative"] = float((got - xr.grad).abs().max() / xr.grad.abs().max())
    both = gcat(G(dy.to(dev)[:, :8], 40), G(dy.to(dev)[:, 8:16] >> 9, 31))
    if not torch.equal(torch.ldexp(both.c.cpu().double(), torch.tensor(-both.e))[:, 8:],
                       (dy[:, 8:16] >> 9).double() * 2.0 ** -31):
        raise AssertionError("gcat")
    back = rms_bwd(G(dy.to(dev), 40), g.to(dev), 11, rms_fwd(x.to(dev), g.to(dev), 11, eps, pow2)[1], wide=40)
    xr = xf.clone().requires_grad_(True)
    yr = xr * torch.rsqrt((xr * xr).mean(-1, keepdim=True) + 1e-5) * (g.double() / 2048)
    (yr * dy.double() * 2.0 ** -40).sum().backward()
    got = torch.ldexp(back.c.cpu().double(), torch.tensor(-back.e))
    out["rms_backward_wide_relative"] = float((got - xr.grad).abs().max() / xr.grad.abs().max())
    y, _ = rms_fwd((x << 12).to(dev), g.to(dev), 11, eps, pow2, 28, 20, True)
    yf = xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + 1e-5) * (g.double() / 2048)
    out["rms_forward_rows_20_bits"] = float((y.cpu().double() / (1 << 20) - yf).abs().max())
    # rows a norm finds hard: large, one value only, a first-token row, tiny, zero
    hard = rnd(-(8 << 28), 8 << 28, 8, 504)
    hard[0] *= 40
    hard[1] = 0
    hard[1, 3] = 4000 << 28
    hard[2] >>= 3
    hard[2, 0], hard[2, 1] = 2500 << 28, -(800 << 28)
    hard[3] >>= 12
    hard[4] = 0
    hf = hard.double() / (1 << 28)
    yf = hf * torch.rsqrt((hf * hf).mean(-1, keepdim=True) + 1e-5) * (g.double() / 2048)
    for a_in, a_out, rows in ((28, 20, True), (32, 24, True), (28, 20, False), (16, 16, True)):
        y, _ = rms_fwd(rshift(hard, 28 - a_in).to(dev), g.to(dev), 11, eps, pow2, a_in, a_out, rows)
        if a_in == 16:                                               # 16 input bits: compare with what it was given
            h16 = rshift(hard, 12).double() / (1 << 16)
            ref = h16 * torch.rsqrt((h16 * h16).mean(-1, keepdim=True) + 1e-5) * (g.double() / 2048)
        else:
            ref = yf
        name = f"rms_hard_rows_{a_in}_{a_out}" + ("" if rows else "_one_shift")
        out[name] = float((y.cpu().double() / (1 << a_out) - ref).abs().max())
    # operands too wide for one product: the cut products must give the integers of unbounded arithmetic
    def big(xa, ya, sh):
        xa, ya = xa.tolist(), ya.tolist()
        return [[(sum(r[k] * ya[k][j] for k in range(len(ya))) + (1 << (sh - 1))) >> sh for j in range(len(ya[0]))]
                for r in xa]

    xw, wt = rnd(-(1 << 44), 1 << 44, 9, 40), rnd(-32768, 32640, 24, 40)
    want = big(xw, wt.t(), 12)
    for be in backends:
        eng = Engine(be)
        w = Weight(wt.to(dev), 12)
        got = mm_shift(lambda u, v: eng.mm(u, v, bt=True), eng.split(xw.to(dev)), w, 12, bits(xw), _blen(w.rng), 6,
                       LIMIT, True)
        if got.cpu().tolist() != want:
            raise AssertionError(f"cut product, backend {be}")
    for mm in (_bmm, _fmm):
        for wx, wy in ((31, 31), (37, 37), (30, 37)):                # cut x, cut both, cut y
            x4, y4 = rnd(-(1 << wx), 1 << wx, 2, 2, 5, 8), rnd(-(1 << wy), 1 << wy, 2, 2, 8, 4)
            got = mm_shift(mm, x4.to(dev), y4.to(dev), 24, bits(x4), bits(y4), 3).cpu().reshape(4, 5, 4).tolist()
            if got != [big(x4[i, j], y4[i, j], 24) for i in range(2) for j in range(2)]:
                raise AssertionError(f"cut attention product {wx} by {wy} bits")
    xm, ym = rnd(-(1 << 45), 1 << 45, 64, 33), rnd(-(1 << 30), 1 << 30, 64, 33)
    want = [[(p * q + (1 << 29)) >> 30 for p, q in zip(r, t)] for r, t in zip(xm.tolist(), ym.tolist())]
    if mulsh(xm.to(dev), ym.to(dev), 30).cpu().tolist() != want:
        raise AssertionError("mulsh")
    xm, ym = rnd(-(1 << 57), 1 << 57, 64), rnd(-(1 << 29), 1 << 29, 64)          # one cut below the shift
    if mulsh(xm.to(dev), ym.to(dev), 40).cpu().tolist() != [(p * q + (1 << 39)) >> 40 for p, q in zip(xm.tolist(), ym.tolist())]:
        raise AssertionError("mulsh, cut below the shift")
    xm, ym = rnd(-(1 << 47), 1 << 47, 5, 504), rnd(-(1 << 29), 1 << 29, 5, 504)   # a row sum in three pieces
    want = [[(sum(p * q for p, q in zip(r, t)) + (1 << 25)) >> 26] for r, t in zip(xm.tolist(), ym.tolist())]
    if _dot_shift(xm.to(dev), ym.to(dev), LIMIT - 30 - 9, 26).cpu().tolist() != want:
        raise AssertionError("row sum in pieces")
    out["cut_products"] = "exact for " + ", ".join(backends) + ", int64 and f64 attention forms, mulsh, row sums"
    # the rounded forms of exp, softmax and sigmoid (every setting but the first results')
    t8 = rnd(0, 8 << 24, 4096)
    ref = torch.exp(-t8.double() / (1 << 24))
    out["exp_rounded_relative"] = float(((exp_neg(t8.to(dev), tab, 24, 12).cpu().double() / (1 << (P + 12)) - ref).abs() / ref).max())
    x24 = x << 8                                                    # the same scores with 24 fractional bits
    out["softmax_rounded"] = float((softmax(x24.to(dev), tab, None, 24, True).cpu().double() / (1 << P)
                                    - torch.softmax(xf, -1)).abs().max())
    out["sigmoid_rounded"] = float((sigmoid(x24.to(dev), tab, 24, True).cpu().double() / (1 << P) - torch.sigmoid(xf)).abs().max())
    tri = torch.ones(64, 64, dtype=torch.bool).tril()
    pm = softmax(x24[:, :64].to(dev), tab, tri.to(dev), 24, True).cpu()
    if not bool((pm.sum(-1) == 1 << P).all()) or bool((pm * ~tri).any()):
        raise AssertionError("a masked softmax row does not sum to 2^P")
    out["softmax_masked_rounded"] = float((pm.double() / (1 << P)
                                           - torch.softmax(xf[:, :64].masked_fill(~tri, float("-inf")), -1)).abs().max())
    pw, extra = softmax_wide(x24.to(dev), tab, 24)
    out["softmax_wide"] = float((pw.cpu().double() / (1 << (P + extra)) - torch.softmax(xf, -1)).abs().max())
    tail = -rnd(21 << 24, 30 << 24, 8, 4096)                         # a vocabulary whose tail lies below 2^-P
    tail[:, 0] = 0
    ref = torch.softmax(tail.double() / (1 << 24), -1)
    low = ref < 2.0 ** -(P + 1)
    pw, extra = softmax_wide(tail.to(dev), tab, 24)
    got = pw.cpu().double() / (1 << (P + extra))
    out["softmax_wide_tail_relative"] = float((((got - ref) * low).sum(-1).abs() / (ref * low).sum(-1)).max())
    if extra != 12 or not bool(low[:, 1:].any()):
        raise AssertionError("softmax_wide: the test rows have no tail below 2^-P")
    far = torch.tensor([[-70000 << 24, 5 << 24], [3 << 24, -70000 << 24]])       # every visible score far below zero
    for fine in (False, True):
        if softmax(far.to(dev), tab, tri[:2, :2].to(dev), 24, fine).cpu().tolist()[0] != [1 << P, 0]:
            raise AssertionError("masked softmax with scores far below zero")
    # the norm backward in its wide form on the hard rows, row by row
    dyh = rnd(-(1 << 43), 1 << 43, 8, 504)
    back = rms_bwd(G(dyh.to(dev), 40), g.to(dev), 11, rms_fwd((hard << 4).to(dev), g.to(dev), 11, eps, pow2, 32, 24, True)[1], 24, 40)
    hr = hf.clone().requires_grad_(True)
    yr = hr * torch.rsqrt((hr * hr).mean(-1, keepdim=True) + 1e-5) * (g.double() / 2048)
    (yr * dyh.double() * 2.0 ** -40).sum().backward()
    got = torch.ldexp(back.c.cpu().double(), torch.tensor(-back.e))
    out["rms_backward_wide_hard_rows"] = float(((got - hr.grad).abs().amax(-1) / hr.grad.abs().amax(-1)).max())
    a4, b4 = rnd(-(1 << 30), 1 << 30, 3, 4, 6, 8), rnd(-(1 << 26), 1 << 26, 3, 4, 8, 5)
    if not torch.equal(_fmm(a4.to(dev), b4.to(dev)).cpu(), a4 @ b4) or not torch.equal(_bmm(a4.to(dev), b4.to(dev)).cpu(), a4 @ b4):
        raise AssertionError("attention products")
    cos, sin = rope_tables(40, 64, 10000.0, dev)
    ct, st = cos.cpu().tolist(), sin.cpu().tolist()
    for width in (20, 40):                                           # one product, and the cut form
        xr4 = rnd(-(1 << width), 1 << width, 2, 40, 3, 64)
        got = rotate(xr4.to(dev), cos[:40, None, :], sin[:40, None, :]).cpu()
        for b_, t_, h_, i_ in ((0, 1, 0, 0), (1, 7, 2, 5), (0, 39, 1, 31), (1, 20, 0, 17)):
            x1, x2, cc, sn = int(xr4[b_, t_, h_, i_]), int(xr4[b_, t_, h_, 32 + i_]), ct[t_][i_], st[t_][i_]
            if int(got[b_, t_, h_, i_]) != (x1 * cc - x2 * sn + (1 << 29)) >> 30 or \
               int(got[b_, t_, h_, 32 + i_]) != (x2 * cc + x1 * sn + (1 << 29)) >> 30:
                raise AssertionError(f"rotate, {width} bits")
    worst = 0.0
    for pos in (1, 7, 39):
        for i in (0, 5, 31):
            ang = pos * 10000.0 ** (-2 * i / 64)
            worst = max(worst, abs(int(cos[pos, i]) / (1 << P) - math.cos(ang)), abs(int(sin[pos, i]) / (1 << P) - math.sin(ang)))
    out["rope"] = worst
    limits = {"exp": 1e-6, "softmax": 1e-6, "sigmoid": 1e-6, "rms_forward": 3e-4, "rms_backward_relative": 1e-3, "layernorm_forward": 3e-4,
              "layernorm_backward_relative": 1e-3, "rms_forward_rows_20_bits": 3e-6, "rope": 1e-8,
              "rms_backward_wide_relative": 1e-5, "rms_hard_rows_28_20": 3e-6, "rms_hard_rows_32_24": 5e-7,
              "rms_hard_rows_16_16": 6e-5,                             # the one-shift case is reported only
              "exp_rounded_relative": 5e-9, "softmax_rounded": 4e-9, "sigmoid_rounded": 2e-9,
              "softmax_masked_rounded": 2e-8, "rms_backward_wide_hard_rows": 2e-8,
              "softmax_wide": 2e-9, "softmax_wide_tail_relative": 1e-3}
    bad = {k: out[k] for k, v in limits.items() if not out[k] <= v}
    if bad:
        raise AssertionError(f"primitive error above its limit: {bad}")
    return out
