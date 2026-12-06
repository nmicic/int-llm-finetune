"""Integer-only fine-tuning core for Llama-family decoders (Llama, Qwen2 and Qwen3 layouts).

Forward pass, backward pass and optimizer run on integer tensors only.

Formats
  weights       int16 codes on the release grid: value = code * 2^-F, F = 12 for layer projections and
                11 for embedding, head and norm weights (lower when a tensor does not fit)
  activations   A = 16 fractional bits (the compact Q16.16 state of the release engines), held in int64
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

Floating point is used in three places, none of which feeds the weights: converting checkpoint values
that already lie on the grid to codes, formatting the printed loss, and handing logits or gradients to
the caller for comparison. The "f64" backend is optional. Constant tables (2^-x, 1/ln 2, sine, cosine,
1/sqrt(head_dim)) come from Python's decimal module, so they are the same on every machine.
"""
import hashlib
import math
from decimal import Decimal, getcontext
from fractions import Fraction
from types import SimpleNamespace

import torch
import torch.nn.functional as F

A, P, R, LIMIT = 16, 30, 24, 60
B1, B2 = 58982, 64881                      # Lion betas 0.9 and 0.99 in units of 1/65536
MODULI = (128, 127, 125, 121, 113, 109, 107, 103, 101)

getcontext().prec = 60
INV_LN2 = int((Decimal(2) ** P / Decimal(2).ln()).to_integral_value())
EXP2 = [int((Decimal(2) ** (P - Decimal(i) / 1024)).to_integral_value()) for i in range(1025)]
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
    acc = {}
    for i, row in enumerate(parts):
        for j, p in enumerate(row):
            p = p.to(torch.int64)
            acc[i + j] = p if i + j not in acc else acc[i + j] + p
    out = None
    for s, v in acc.items():
        v = v << (w * s) if s else v
        out = v if out is None else out + v
    return out


class Weight:
    """An integer matrix kept as signed bytes, least significant first; value = code * 2^-f."""

    def __init__(self, codes, f, name=None):
        self.f, self.name, self.trained = f, name, False
        self.p = self.m = self.em = None
        self.put(codes)

    def put(self, codes):
        self.rng = _rng(codes)
        self.limbs = digits(codes, self.rng, 8, torch.int8)

    def codes(self):
        out = self.limbs[0].to(torch.int64)
        for i, limb in enumerate(self.limbs[1:], 1):
            out = out + (limb.to(torch.int64) << (8 * i))
        return out


class Engine:
    def __init__(self, backend):
        if backend not in ("int8", "crt", "f64", "ref"):
            raise ValueError(f"unknown product backend {backend}")
        self.backend = backend

    def mm(self, a, b, bt=False):
        """Exact a @ b. `a` is int64 [m,k]; `b` is an int64 tensor or a Weight (transposed when bt)."""
        ra, wb = _rng(a), isinstance(b, Weight)
        rb = b.rng if wb else _rng(b)
        nb = _blen(ra) + _blen(rb) + (a.shape[1] - 1).bit_length()
        if nb > LIMIT:
            raise OverflowError(f"matrix product needs {nb} bits")
        if self.backend == "int8":
            al = digits(a, ra, 8, torch.int8)
            bl = [(x.t() if bt else x) for x in b.limbs] if wb else digits(b, rb, 8, torch.int8)
            return _combine([[_mm8(x, y) for y in bl] for x in al], 8)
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


def _bsum(a, b, dim):
    """Sum over `dim` of the broadcast product, in batch chunks so the product stays near 1 GB."""
    per = 1
    for x, y in zip(a.shape[1:], b.shape[1:]):
        per *= max(x, y)
    step = max(1, (1 << 27) // per)
    return torch.cat([(a[i:i + step] * b[i:i + step]).sum(dim) for i in range(0, a.shape[0], step)])


# ----------------------------------------------------------------------------- integer functions
def exp_neg(t, tab):
    """exp(-t) with P fractional bits, for t >= 0 with A fractional bits."""
    z = (t.clamp(max=(1 << 31) - 1) * INV_LN2) >> (P + A - 24)      # t / ln 2 with 24 fractional bits
    n, f = z >> 24, z & 0xFFFFFF
    i = f >> 14
    lo = tab[i]
    v = lo - (((lo - tab[i + 1]) * (f & 0x3FFF)) >> 14)
    return torch.where(n < 31, v >> n.clamp(max=31), torch.zeros_like(v))


def softmax(s, tab, mask=None):
    """Softmax over the last axis: scores with A fractional bits in, probabilities with P bits out."""
    if mask is not None:
        s = torch.where(mask, s, torch.full_like(s, -(1 << 40)))
    e = exp_neg(s.max(-1, keepdim=True).values - s, tab)
    if mask is not None:
        e = e * mask
    return torch.div(e << P, e.sum(-1, keepdim=True), rounding_mode="floor")


def sigmoid(a, tab):
    e = exp_neg(a.abs(), tab)
    pos = torch.div(torch.full_like(e, 1 << (2 * P)), (1 << P) + e, rounding_mode="floor")
    return torch.where(a >= 0, pos, (1 << P) - pos)


def isqrt(n):
    """Floor square root for 2^60 <= n < 2^62: Newton from above, then an exact correction."""
    r = torch.full_like(n, 1 << 31)
    for _ in range(6):
        r = (r + torch.div(n, r, rounding_mode="floor")) >> 1
    r = torch.where(r * r > n, r - 1, r)
    r = torch.where(r * r > n, r - 1, r)
    return torch.where((r + 1) * (r + 1) <= n, r + 1, r)


def rms_fwd(x, g, gf, eps, pow2):
    """RMS norm over the last axis: y = x / sqrt(mean(x^2) + eps) * g. Returns y and what the backward pass needs."""
    dim = x.shape[-1]
    s = max(0, bits(x) - 24)
    xs = rshift(x, s)
    ss = (xs * xs).sum(-1, keepdim=True) + max(1, int(eps * dim * (1 << (2 * (A - s)))))
    k = (62 - (ss.unsqueeze(-1) >= pow2).sum(-1)) >> 1              # 2^60 <= ss * 4^k < 2^62
    q = torch.div(torch.full_like(ss, 1 << 61), isqrt(ss << (2 * k)), rounding_mode="floor")
    sh = (57 - A + s) - k
    inv = (math.isqrt(dim << 40) * q + (torch.ones_like(sh) << (sh - 1))) >> sh    # 1/rms with R bits
    xh = rshift(x * inv, R)
    return rshift(xh * g, gf), (xh, inv)


def rms_bwd(dy, g, gf, cache):
    """dx = (dn - xh * mean(dn * xh)) / rms with dn = dy * g; exact for the eps form as well."""
    xh, inv = cache
    dim = xh.shape[-1]
    d = dy.fit(LIMIT - bits(g))
    d = G(d.c * g, d.e + gf).fit(LIMIT - bits(xh) - (dim - 1).bit_length())
    mean = rshift(torch.div((d.c * xh).sum(-1, keepdim=True), dim, rounding_mode="floor"), A)
    u = G((d.c << A) - xh * mean, d.e + A).fit(LIMIT - bits(inv))
    return G(u.c * inv, u.e + R)


def _centre(x):
    dim = x.shape[-1]
    return x - torch.div(x.sum(-1, keepdim=True) + dim // 2, dim, rounding_mode="floor")


def ln_fwd(x, eps, pow2):
    """Layer norm without weights (OLMo): subtract the mean, then scale to unit RMS."""
    return rms_fwd(_centre(x), torch.ones(1, dtype=torch.int64, device=x.device), 0, eps, pow2)


def ln_bwd(dy, cache):
    d = rms_bwd(dy, torch.ones(1, dtype=torch.int64, device=dy.c.device), 0, cache)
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

    def __init__(self, model, fracs, train_names, gemm="int8", extra_bits=0, state=None, betas=(B1, B2)):
        """`state` narrows the stored training state: "act": 32 keeps cached activations in int32;
        "delta": n and "grad": n keep activation and weight gradients as n-bit signed codes with one
        exponent per tensor; "mom": n keeps momentum in n bits. The default (64 everywhere) is the wide
        reference state. `betas` are the momentum constants in 1/65536; (0, 0) means no momentum."""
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
        self.dev = sd["model.embed_tokens.weight"].device
        self.eng, self.extra = Engine(gemm), extra_bits
        self.state = {"act": 64, "delta": 64, "grad": 64, "mom": 64, **(state or {})}
        self.dcap = LIMIT if self.state["delta"] >= 64 else self.state["delta"] - 1
        self.gcap = LIMIT if self.state["grad"] >= 64 else self.state["grad"] - 1
        self.mbits = 45 if self.state["mom"] >= 64 else self.state["mom"]
        self.mtype = torch.int64 if self.mbits > 32 else torch.int32 if self.mbits > 16 else torch.int16
        self.ptype = torch.int32 if extra_bits else torch.int16
        (self.b1, self.b2), self.active, self.full_loss, self.clamped = betas, 0, 0.0, 0
        if (self.b1 or self.b2) and self.state["mom"] < 24:
            raise ValueError("momentum narrower than 24 bits cannot hold the average (results/state-ladder)")
        if getattr(cfg, "hidden_act", "silu") != "silu" or getattr(cfg, "partial_rotary_factor", 1.0) != 1.0:
            raise NotImplementedError("only SiLU and full rotary embeddings are supported")
        self.L, self.D = cfg.num_hidden_layers, cfg.hidden_size
        self.H, self.Gk = cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", None) or self.D // self.H
        self.eps, self.theta = Fraction(getattr(cfg, "rms_norm_eps", 1e-5)), cfg.rope_theta
        self.att_scale = int((Decimal(1 << R) / Decimal(self.hd).sqrt()).to_integral_value())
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
            w.trained, w.p = True, (c << extra_bits).to(self.ptype)
            w.lo, w.hi = -32768 << extra_bits, 32639 << extra_bits
            self.trained[name] = w
            return w

        vec = lambda name: codes(name) if name in sd else None

        def bias(name):
            if name not in sd:
                return None
            c, f = codes(name)
            return rshift(c, f - A)

        c, f = codes("model.embed_tokens.weight")
        self.emb, self.emb_f = c.to(torch.int16), f
        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}."
            a, m = p + "self_attn.", p + "mlp."
            self.layers.append(SimpleNamespace(
                n1=vec(p + "input_layernorm.weight"), n2=vec(p + "post_attention_layernorm.weight"),
                q=mat(a + "q_proj.weight"), k=mat(a + "k_proj.weight"), v=mat(a + "v_proj.weight"),
                qkv=mat(a + "qkv_proj.weight"), o=mat(a + "o_proj.weight"),
                qb=bias(a + "q_proj.bias"), kb=bias(a + "k_proj.bias"), vb=bias(a + "v_proj.bias"),
                qkvb=bias(a + "qkv_proj.bias"), ob=bias(a + "o_proj.bias"),
                qn=vec(a + "q_norm.weight"), kn=vec(a + "k_norm.weight"),
                gate=mat(m + "gate_proj.weight"), up=mat(m + "up_proj.weight"), gu=mat(m + "gate_up_proj.weight"),
                down=mat(m + "down_proj.weight"), gb=bias(m + "gate_proj.bias"), ub=bias(m + "up_proj.bias"),
                gub=bias(m + "gate_up_proj.bias"), db=bias(m + "down_proj.bias")))
        self.fn = vec("model.norm.weight")
        self.head = Weight(*codes("lm_head.weight"), "lm_head.weight")
        if train - set(self.trained):
            raise KeyError("only layer projections can be trained: " + ", ".join(sorted(train - set(self.trained))))
        self.low = min((int(n.split(".")[2]) for n in self.trained), default=self.L)
        left = [n for n in sd if n not in used and "inv_freq" not in n and "rotary" not in n]
        if left:
            raise NotImplementedError("tensors the integer model does not use: " + ", ".join(left[:6]))

    # ---- forward
    def rms(self, x, nw):
        return ln_fwd(x, self.eps, self.pow2) if nw is None else rms_fwd(x, nw[0], nw[1], self.eps, self.pow2)

    def rms_back(self, dy, nw, cache):
        return ln_bwd(dy, cache) if nw is None else rms_bwd(dy, nw[0], nw[1], cache)

    def keep(self, x):
        """A cached activation in the state's container."""
        if self.state["act"] >= 64:
            return x
        if bits(x) > 31:
            raise OverflowError("a cached activation does not fit int32")
        return x.to(torch.int32)

    def lin(self, x, w, b=None):
        y = rshift(self.eng.mm(x, w, bt=True), w.f)
        return y if b is None else y + b

    def rope_tab(self, length):
        if self.cos is None or self.cos.shape[0] < length:
            self.cos, self.sin = rope_tables(max(length, 64), self.hd, self.theta, self.dev)
        return self.cos[:length, None, :], self.sin[:length, None, :]

    def rope(self, x):                                              # x is [B, T, heads, head_dim]
        c, s = self.rope_tab(x.shape[1])
        h = x.shape[-1] // 2
        x1, x2 = x[..., :h], x[..., h:]
        return torch.cat([rshift(x1 * c - x2 * s, P), rshift(x2 * c + x1 * s, P)], -1)

    def rope_back(self, g):
        g = g.fit(30)
        c, s = self.rope_tab(g.c.shape[1])
        h = g.c.shape[-1] // 2
        x1, x2 = g.c[..., :h], g.c[..., h:]
        return G(torch.cat([x1 * c + x2 * s, x2 * c - x1 * s], -1), g.e + P)

    def layer(self, ly, x, B, T, keep):
        H, Gk, d = self.H, self.Gk, self.hd
        rep = H // Gk
        n1, c1 = self.rms(x, ly.n1)
        if ly.qkv is not None:
            qkv = self.lin(n1, ly.qkv, ly.qkvb)
            q, k, v = qkv[:, :H * d], qkv[:, H * d:(H + Gk) * d], qkv[:, (H + Gk) * d:]
        else:
            q, k, v = self.lin(n1, ly.q, ly.qb), self.lin(n1, ly.k, ly.kb), self.lin(n1, ly.v, ly.vb)
        q, k, v = q.reshape(B, T, H, d), k.reshape(B, T, Gk, d), v.reshape(B, T, Gk, d)
        cq = ck = None
        if ly.qn is not None:
            q, cq = self.rms(q, ly.qn)
            k, ck = self.rms(k, ly.kn)
        q, k = self.rope(q), self.rope(k)
        qh = q.permute(0, 2, 1, 3)                                  # [B, H, T, d]
        kh = k.repeat_interleave(rep, 2).permute(0, 2, 1, 3)
        vh = v.repeat_interleave(rep, 2).permute(0, 2, 1, 3)
        need(bits(qh) + bits(kh) + (d - 1).bit_length(), "attention scores")
        raw = rshift(_bsum(qh.unsqueeze(3), kh.unsqueeze(2), -1), A)
        need(bits(raw) + self.att_scale.bit_length(), "attention scale")
        mask = torch.ones(T, T, dtype=torch.bool, device=self.dev).tril()
        p = softmax(rshift(raw * self.att_scale, R), self.tab, mask)             # [B, H, T, T]
        need(P + 1 + bits(vh) + (T - 1).bit_length(), "attention output")
        o = rshift(_bsum(p.unsqueeze(-1), vh.unsqueeze(2), 3), P)
        o = o.permute(0, 2, 1, 3).reshape(B * T, H * d)
        x2 = x + self.lin(o, ly.o, ly.ob)
        n2, c2 = self.rms(x2, ly.n2)
        if ly.gu is not None:
            gu = self.lin(n2, ly.gu, ly.gub)
            a, u = gu[:, :gu.shape[1] // 2], gu[:, gu.shape[1] // 2:]
        else:
            a, u = self.lin(n2, ly.gate, ly.gb), self.lin(n2, ly.up, ly.ub)
        sg = sigmoid(a, self.tab)
        act = rshift(a * sg, P)                                     # SiLU
        need(bits(act) + bits(u), "MLP product")
        hm = rshift(act * u, A)
        x3 = x2 + self.lin(hm, ly.down, ly.db)
        if not keep:
            return x3, None
        k32, half = self.keep, lambda t: t and (self.keep(t[0]), t[1])
        return x3, SimpleNamespace(n1=k32(n1), c1=half(c1), qh=k32(qh), kh=k32(kh), vh=k32(vh), cq=half(cq),
                                   ck=half(ck), p=k32(p), o=k32(o), n2=k32(n2), c2=half(c2), a=k32(a), u=k32(u),
                                   sg=k32(sg), act=k32(act), hm=k32(hm))

    def run(self, ids, keep=False):
        B, T = ids.shape
        x = self.emb[ids.reshape(-1)].to(torch.int64) << (A - self.emb_f)
        caches = []
        for i, ly in enumerate(self.layers):
            x, c = self.layer(ly, x, B, T, keep and i >= self.low)   # cache only what the backward pass visits
            caches.append(c)
        return x, caches

    def head_codes(self, x):
        xn, c = self.rms(x, self.fn)
        return rshift(self.eng.mm(xn, self.head, bt=True), self.head.f), c

    # ---- backward
    def gmm(self, g, w):
        """Gradient rows [n, out] times a weight [out, in]."""
        g = g.fit(LIMIT - _blen(w.rng) - (g.c.shape[1] - 1).bit_length())
        return G(self.eng.mm(g.c, w), g.e + w.f)

    def gtx(self, g, x):
        """Weight gradient: g^T [out, n] times x [n, in]."""
        g = g.fit(LIMIT - bits(x) - (x.shape[0] - 1).bit_length())
        return G(self.eng.mm(g.c.t().contiguous(), x), g.e + A)

    def layer_back(self, ly, dx, c, B, T, sink, last):
        H, Gk, d = self.H, self.Gk, self.hd
        rep, lt = H // Gk, (T - 1).bit_length()
        wide = lambda v: v.to(torch.int64) if torch.is_tensor(v) else v and tuple(wide(t) for t in v)
        c = SimpleNamespace(**{name: wide(v) for name, v in vars(c).items()})
        # MLP: x3 = x2 + down(silu(gate(n2)) * up(n2))
        dh = self.gmm(dx, ly.down)
        if ly.down.trained:
            sink(ly.down, self.gtx(dx, c.hm))
        dh = dh.fit(LIMIT - max(bits(c.u), bits(c.act)))
        du = G(dh.c * c.act, dh.e + A)
        dact = G(dh.c * c.u, dh.e + A).fit(LIMIT - 31)
        slope = c.sg + rshift(c.a * rshift(c.sg * ((1 << P) - c.sg), P), A)      # SiLU'(a) with P bits
        da = G(dact.c * slope, dact.e + P)
        stop = last and not any(w.trained for w in (ly.q, ly.k, ly.v, ly.qkv, ly.o) if w is not None)
        if ly.gu is not None:
            dgu = gcat(da, du)
            dn2 = None if stop else self.gmm(dgu, ly.gu)
            if ly.gu.trained:
                sink(ly.gu, self.gtx(dgu, c.n2))
        else:
            dn2 = None if stop else gadd(self.gmm(da, ly.gate), self.gmm(du, ly.up))
            if ly.gate.trained:
                sink(ly.gate, self.gtx(da, c.n2))
            if ly.up.trained:
                sink(ly.up, self.gtx(du, c.n2))
        if stop:
            return None
        dx2 = gadd(dx, self.rms_back(dn2, ly.n2, c.c2))
        # attention: x2 = x + o(sum_j p[i,j] v[j])
        do = self.gmm(dx2, ly.o)
        if ly.o.trained:
            sink(ly.o, self.gtx(dx2, c.o))
        do = G(do.c.view(B, T, H, d).permute(0, 2, 1, 3), do.e).fit(LIMIT - P - 1 - lt)
        dv = G(_bsum(c.p.unsqueeze(-1), do.c.unsqueeze(3), 2), do.e + P)                    # sum over i
        do = do.fit(LIMIT - bits(c.vh) - (d - 1).bit_length())
        dp = G(_bsum(do.c.unsqueeze(3), c.vh.unsqueeze(2), -1), do.e + A).fit(LIMIT - P - 1 - lt)
        pm = rshift((c.p * dp.c).sum(-1, keepdim=True), P)
        ds = G(c.p * (dp.c - pm), dp.e + P).fit(LIMIT - self.att_scale.bit_length())      # softmax
        dr = G(ds.c * self.att_scale, ds.e + R)
        dr = dr.fit(LIMIT - max(bits(c.kh), bits(c.qh)) - lt - (rep - 1).bit_length())
        dq = G(_bsum(dr.c.unsqueeze(-1), c.kh.unsqueeze(2), 3), dr.e + A)                   # sum over j
        dk = G(_bsum(dr.c.unsqueeze(-1), c.qh.unsqueeze(3), 2), dr.e + A)                   # sum over i
        fold = lambda g: G(g.c.reshape(B, Gk, rep, T, d).sum(2).permute(0, 2, 1, 3), g.e)   # query heads -> kv heads
        dq, dk, dv = G(dq.c.permute(0, 2, 1, 3), dq.e), fold(dk), fold(dv)
        dq, dk = self.rope_back(dq), self.rope_back(dk)
        if ly.qn is not None:
            dq, dk = self.rms_back(dq, ly.qn, c.cq), self.rms_back(dk, ly.kn, c.ck)
        flat = lambda g: G(g.c.reshape(B * T, -1), g.e)
        dq, dk, dv = flat(dq), flat(dk), flat(dv)
        if ly.qkv is not None:
            dqkv = gcat(dq, dk, dv)
            dn1 = None if last else self.gmm(dqkv, ly.qkv)
            if ly.qkv.trained:
                sink(ly.qkv, self.gtx(dqkv, c.n1))
        else:
            dn1 = None if last else gadd(gadd(self.gmm(dq, ly.q), self.gmm(dk, ly.k)), self.gmm(dv, ly.v))
            for w, g in ((ly.q, dq), (ly.k, dk), (ly.v, dv)):
                if w.trained:
                    sink(w, self.gtx(g, c.n1))
        return None if last else gadd(dx2, self.rms_back(dn1, ly.n1, c.c1))

    def backward(self, ids, labels, sink, tau=None):
        """Sum of token cross-entropies. Labels follow the usual convention: aligned with ids, -100 where
        ignored, and the logits at position t are scored against labels[t + 1]. With `tau` (int64, aligned
        with labels, P fractional bits) a token counts only while its target probability is below its
        threshold. Calls sink(weight, gradient)."""
        G.cap = self.dcap
        B, T = ids.shape
        x, caches = self.run(ids, keep=True)
        want = torch.full_like(labels, -100)                        # position t predicts labels[t + 1]
        want[:, :-1] = labels[:, 1:]
        rows = (want.reshape(-1) >= 0).nonzero().squeeze(1)
        tgt = want.reshape(-1)[rows]
        xn, cn = self.rms(x[rows], self.fn)
        z = rshift(self.eng.mm(xn, self.head, bt=True), self.head.f)
        pr = softmax(z, self.tab)
        zf = z.double() / (1 << A)                                  # printed loss only, never fed back
        nll = torch.logsumexp(zf, -1) - zf.gather(1, tgt[:, None]).squeeze(1)
        dz = pr.clone()
        dz[torch.arange(len(rows), device=self.dev), tgt] -= 1 << P
        self.active, self.full_loss, self.clamped = len(rows), float(nll.sum()), 0
        if tau is not None:
            if self.b1 or self.b2:
                raise ValueError("the gated loss needs betas (0, 0): momentum keeps moving weights at zero gradient")
            lim = torch.zeros_like(tau)
            lim[:, :-1] = tau[:, 1:]
            # a token is done when its target is the top choice and at least as probable as its threshold
            on = (pr.gather(1, tgt[:, None]).squeeze(1) < lim.reshape(-1)[rows]) | (z.argmax(-1) != tgt)
            dz, nll, self.active = dz * on[:, None], nll * on, int(on.sum())
            self.gate = on                                          # for finetune.py --save-gate (not used here)
        g = self.rms_back(self.gmm(G(dz, P), self.head), self.fn, cn).fit(40)
        full = torch.zeros(B * T, self.D, dtype=torch.int64, device=self.dev)
        full[rows] = g.c
        dx = G(full, g.e)
        for i in range(self.L - 1, self.low - 1, -1):
            dx = self.layer_back(self.layers[i], dx, caches[i], B, T, sink, i == self.low)
            caches[i] = None
        return float(nll.sum())

    # ---- optimizer
    def lion(self, w, g, lr_codes, deadzone_q8):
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
        w.p = (w.p.to(torch.int64) - lr_codes * u).clamp(w.lo, w.hi).to(self.ptype)
        w.put(w.p)
        return int((u != 0).sum())

    # ---- public interface
    @torch.no_grad()
    def train_step(self, ids, labels, lr_codes=1, deadzone_q8=0, tau=None):
        moved = [0]

        def sink(w, g):
            moved[0] += self.lion(w, g, lr_codes, deadzone_q8)

        loss = self.backward(ids, labels, sink, tau)
        return {"loss": loss, "full_loss": self.full_loss, "moved": moved[0], "active": self.active,
                "clamped": self.clamped}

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
        return self.head_codes(x[rows])[0].double() / (1 << A)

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
        return {n: (w.p.double() * 2.0 ** -w.f).float() for n, w in self.trained.items()}

    def export_state(self):
        """Trained matrices as float32 on the release grid. With extra_bits > 0 the codes are rounded back
        to nearest, ties away from zero, which is the rule the grid itself uses."""
        if not self.extra:
            return self.master_state()
        out = {}
        for n, w in self.trained.items():
            c = w.p.to(torch.int64)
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
            w.p, w.m, w.em = c.to(self.ptype), None, None
            w.put(w.p)

    def sha256(self):
        """SHA-256 over the names and the trained codes as little-endian int32."""
        h = hashlib.sha256()
        for n in sorted(self.trained):
            h.update(n.encode())
            h.update(self.trained[n].p.to(torch.int32).cpu().numpy().tobytes())
        return h.hexdigest()

    def describe(self):
        return {"activation_fraction_bits": A, "probability_fraction_bits": P, "inverse_rms_fraction_bits": R,
                "product_bit_limit": LIMIT, "lion_betas_q16": [self.b1, self.b2],
                "product_backend": self.eng.backend, "state_bits": self.state, "extra_bits": self.extra,
                "trained_matrices": len(self.trained),
                "trained_weights": sum(w.p.numel() for w in self.trained.values()),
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
    cos, sin = rope_tables(40, 64, 10000.0, dev)
    worst = 0.0
    for pos in (1, 7, 39):
        for i in (0, 5, 31):
            ang = pos * 10000.0 ** (-2 * i / 64)
            worst = max(worst, abs(int(cos[pos, i]) / (1 << P) - math.cos(ang)), abs(int(sin[pos, i]) / (1 << P) - math.sin(ang)))
    out["rope"] = worst
    limits = {"exp": 1e-6, "softmax": 1e-6, "sigmoid": 1e-6, "rms_forward": 3e-4, "rms_backward_relative": 1e-3, "layernorm_forward": 3e-4,
              "layernorm_backward_relative": 1e-3, "rope": 1e-8}
    bad = {k: out[k] for k, v in limits.items() if not out[k] <= v}
    if bad:
        raise AssertionError(f"primitive error above its limit: {bad}")
    return out
