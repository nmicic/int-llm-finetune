"""Shared helpers for the stand-in checks: load intft/core.py on faketorch, build tiny models and batches.

What it is
  `load_core(path)` imports a core.py (by default the working tree's intft/core.py) as a fresh module on the
  torch stand-in; `load_rev(rev)` does the same for the version committed at a git revision (`git show
  REV:intft/core.py` into a temporary directory that is removed afterwards). `make_ideal(path)` gives a copy
  whose integers are unbounded and whose gradients are never rounded: the reference the checks compare with.
  `make_model` builds a tiny decoder (Llama, Phi-3 or OLMo layout) whose weights lie exactly on their grids.

What it is not
  A test by itself, or a loader of real checkpoints. Importing it installs faketorch as `torch` for the rest
  of the process, so it cannot share a process with real PyTorch.
"""
import importlib.util
import itertools
import random
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import faketorch as ft

ft.install()

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CORE = REPO / "intft" / "core.py"
_serial = itertools.count()


def load_core(path=None):
    """A core.py (default: the working tree's intft/core.py) as a new module object, separate from any other
    load of the same file, so that a check can patch it."""
    path = Path(path) if path else DEFAULT_CORE
    spec = importlib.util.spec_from_file_location(f"intft_core_{next(_serial)}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_rev(rev):
    """intft/core.py as committed at git revision `rev`, loaded from a temporary copy that is then removed."""
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:intft/core.py"], check=True,
                         capture_output=True, text=True).stdout
    with tempfile.TemporaryDirectory(prefix="intft-core-") as tmp:
        path = Path(tmp) / "core.py"
        path.write_text(src)
        return load_core(path)


def make_ideal(path=None):
    """A copy of the core with the same formulas in unbounded integers and no gradient rounding.

    Run it with faketorch.TRAP.mode = "off". The bit budget becomes 10^5, gradients are never rounded or fitted,
    products are formed whole and rounded once, and rshift rounds exactly for any shift (the real one may return
    zero beyond 62, which is right only for values inside int64)."""
    m = load_core(path)
    m.LIMIT = 10 ** 5
    m.G.cap = m.LIMIT
    m.G.round_to = lambda self, n: self
    m.G.fit = lambda self, n: self
    m.need = lambda n, what: None

    def rshift(x, s):
        if s <= 0:
            return x << -s if s else x
        return (x + (1 << (s - 1))) >> s

    def mm_shift(mm, x, y, sh, bx, by, ld, lim=62, y_fixed=False):
        return rshift(mm(x, y), sh)

    def mulsh(x, y, s, bx=None, by=None):
        return rshift(x * y, s)

    def rotate(x, c, s):
        h = x.shape[-1] // 2
        x1, x2 = x[..., :h], x[..., h:]
        return ft.cat([rshift(x1 * c - x2 * s, m.P), rshift(x2 * c + x1 * s, m.P)], -1)

    m.rshift, m.mm_shift, m.mulsh, m.rotate = rshift, mm_shift, mulsh, rotate
    if hasattr(m, "_mul_room"):
        m._mul_room = lambda by: 10 ** 6
    return m


def grid(rng, shape, f, scale, bits=16):
    """Float tensor of values exactly on the 2^-f grid, |code| < 2^(bits-1), roughly normal with std `scale`."""
    n = 1
    for s in shape:
        n *= s
    lim = (1 << (bits - 1)) - 130
    vals = [max(-lim, min(lim, round(rng.gauss(0, scale) * (1 << f)))) / (1 << f) for _ in range(n)]
    return ft.tensor(vals, dtype=ft.float64).reshape(*shape)


def make_model(seed=0, D=16, H=4, Gk=2, hd=None, I=32, V=40, L=2, layout="llama", eps=1e-5, theta=10000.0,
               wscale=0.25, escale=1.0, nscale=1.0, bias=False, qknorm=False, spike=None, scales=None, fbits=None):
    """A tiny decoder as (model, fracs), for IntLM(model, fracs, names, ...).

    layout: "llama" (separate projections, weighted RMS norms), "phi3" (fused qkv and gate_up) or "olmo" (layer
    norms without weights). wscale, escale and nscale set the spread of the projections, the embedding and the
    norm weights (norm weights centre on nscale); `scales` overrides the spread of every tensor whose name
    contains a key, `fbits` its fractional bits; `spike=(token, column, value)` puts one large value into the
    embedding. Every weight is a multiple of 2^-f inside int16 codes."""
    rng = random.Random(seed)
    hd = hd or D // H
    sd, fracs = {}, {}

    def put(name, shape, f, scale, mean=0.0):
        for key, val in (scales or {}).items():
            if key in name:
                scale = val
        for key, val in (fbits or {}).items():
            if key in name:
                f = val
        t = grid(rng, shape, f, scale)
        if mean:
            vals = [round((v + mean) * (1 << f)) / (1 << f) for v in t.a.ravel().tolist()]
            t = ft.tensor(vals, dtype=ft.float64).reshape(*shape)
        sd[name], fracs[name] = t, f

    put("model.embed_tokens.weight", (V, D), 11, escale)
    if spike:
        tok, col, val = spike
        sd["model.embed_tokens.weight"][tok, col] = float(val)
    for i in range(L):
        p = f"model.layers.{i}."
        if layout != "olmo":
            put(p + "input_layernorm.weight", (D,), 11, 0.2 * nscale, nscale)
            put(p + "post_attention_layernorm.weight", (D,), 11, 0.2 * nscale, nscale)
        if layout == "phi3":
            put(p + "self_attn.qkv_proj.weight", ((H + 2 * Gk) * hd, D), 12, wscale)
            put(p + "mlp.gate_up_proj.weight", (2 * I, D), 12, wscale)
        else:
            put(p + "self_attn.q_proj.weight", (H * hd, D), 12, wscale)
            put(p + "self_attn.k_proj.weight", (Gk * hd, D), 12, wscale)
            put(p + "self_attn.v_proj.weight", (Gk * hd, D), 12, wscale)
            put(p + "mlp.gate_proj.weight", (I, D), 12, wscale)
            put(p + "mlp.up_proj.weight", (I, D), 12, wscale)
            if bias:
                for nm, n in (("q", H * hd), ("k", Gk * hd), ("v", Gk * hd)):
                    put(p + f"self_attn.{nm}_proj.bias", (n,), 12, 0.1)
        if qknorm:
            put(p + "self_attn.q_norm.weight", (hd,), 11, 0.2, 1.0)
            put(p + "self_attn.k_norm.weight", (hd,), 11, 0.2, 1.0)
        put(p + "self_attn.o_proj.weight", (D, H * hd), 12, wscale)
        put(p + "mlp.down_proj.weight", (D, I), 12, wscale)
    if layout != "olmo":
        put("model.norm.weight", (D,), 11, 0.2 * nscale, nscale)
    put("lm_head.weight", (V, D), 11, 0.5)
    cfg = SimpleNamespace(num_hidden_layers=L, hidden_size=D, num_attention_heads=H, num_key_value_heads=Gk,
                          rms_norm_eps=eps, rope_theta=theta, hidden_act="silu",
                          model_type="olmo" if layout == "olmo" else "llama")
    if hd != D // H:
        cfg.head_dim = hd
    return SimpleNamespace(config=cfg, state_dict=lambda: sd), fracs


def batch(seed, B, T, V, nolabel=1):
    """Token ids [B, T] and labels, the first `nolabel` positions of each row unlabelled (-100)."""
    rng = random.Random(seed)
    ids = [[rng.randrange(V) for _ in range(T)] for _ in range(B)]
    labels = [[(-100 if t < nolabel else ids[b][t]) for t in range(T)] for b in range(B)]
    return ft.tensor(ids, dtype=ft.int64), ft.tensor(labels, dtype=ft.int64)


def trained_names(model, layers="all"):
    """The projection weights of every layer, or of the layers in the set `layers`."""
    out = []
    for n in model.state_dict():
        if ".layers." in n and n.endswith("proj.weight"):
            if layers == "all" or int(n.split(".")[2]) in layers:
                out.append(n)
    return out
