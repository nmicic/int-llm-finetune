"""The core's forward and backward passes against a real-valued float64 reference of the same model.

Every other stand-in check compares the core with integers (an earlier revision, the unbounded ideal, a rule of
its own text). This one compares it with the real-valued model the integers stand for: a float64 numpy
implementation of the decoder written here from the model's definition (RMS or layer norm, rotary
embedding, grouped attention with a causal softmax, SiLU-gated MLP, cross-entropy summed over the labelled
positions, labels shifted by one), on the same tiny models (harness.make_model, 2 layers, batch 2 x 6: Llama
layout; Llama with q/k/v biases, q/k norms, one kv head and head_dim 6; Phi-3's fused layout; OLMo's layer
norms without weights and head_dim 8) and the same weights, which lie exactly on their grids. Its gradients
are complex-step derivatives (the weight entry w + 10^-30 i, the derivative is Im(loss) / 10^-30: no
cancellation, exact to float64 rounding), so the reference has no backward pass of its own to get wrong.
Parts:

1. Reference sanity. Complex step against central differences (h = 10^-6) on 3 entries of each kind of
   matrix of one model: they must agree to 10^-6 relative (error analysis: the central difference's error
   is O(h^2) and O(10^-16 / h), both below 10^-9 here; a reference that is not analytic, an abs() say, breaks
   the complex step by far more).
2. Forward. For every layout and SETTINGS (frac, res_frac, grad_bits, norm_rows, state; the product backends
   and attention forms rotating), the core's logits at every position against the reference's: the largest
   difference in units of 2^-frac must be at most FWD_TOL. The measured value plus a margin, not an error
   analysis (there are a few dozen roundings and a table per layer): see FWD_TOL below.
3. Backward. The same runs train every projection; every entry of every trained matrix (20,352
   complex-step passes, each memoised across the settings) is compared with its complex-step derivative.
   Measure: the largest difference over the matrix's largest integer gradient, in units of 2^-frac; it
   must be at most GRAD_TOL (measured plus a margin). A wrong exponent anywhere in the backward pass is off
   by a factor of two at least, 2^(frac-1) units.
4. Stages of one layer (the port of rev5's fwd_softmax, mlp_stage and stage_fwd), from the forward's own
   integers (the caches of run(keep=True) and the arguments and results of the core's softmax and sigmoid,
   recorded as they are called), each against the exact value of its own inputs, for every layer of every
   wide-state run:
     scores    s against q.k / sqrt(head_dim): at most 1/2 + (1/2) c + |q.k| / 2^frac |c - 1/sqrt(d)| units of
               2^-frac, c = att_scale / 2^SB (error analysis: q.k is rounded once, then multiplied by c and
               rounded once; reached exactly at a double tie when c = 1/2; 10^-12 relative slack for the
               float64 evaluation of the bound);
     softmax   p against softmax(s) of the integer scores: at most SOFTMAX_TOL units of 2^-30 (measured plus a
               margin; the exponential table and the division);
     p v       o against p v: at most 1/2 unit of 2^-frac (error analysis: one rounding to nearest; mm_shift
               forms the exact product);
     sigmoid   the gate's sigmoid against sigma(a): at most SIGMOID_TOL units of 2^-30 (measured plus a margin);
     SiLU      act against a sigmoid(a) with the integer sigmoid: at most 1/2 unit of 2^-frac (one rounding);
     product   hm against act u: at most 1/2 unit of 2^-frac (one rounding).
   The bounds for the first results' forward (frac 16, res_frac 16, norm_rows off: the coarse softmax and
   sigmoid) and for the fine forward are separate entries of SOFTMAX_TOL and SIGMOID_TOL.

Measured on revision 8 (2026-12-07), with the margins the constants below state. Not ported from rev/t_fwd2:
the inverse RMS's width R is a constant of the core (24), not a setting; part 2 covers its effect at every
frac. --verbose prints every run's forward and backward measure.

Usage:
    python3 tests/standin/check_float_ref.py [--core PATH] [--seed S] [--verbose]

Needs numpy. About 10 s. Exit 0 if every part passes, 1 if one fails.
"""
import argparse
import math
import random
import sys
import time

import numpy as np

import harness as h

ft = h.ft
BASE = dict(seed=5, D=16, H=4, Gk=2, I=32, V=40, L=2, wscale=0.5)
# head_dim 4 (an exact 1/sqrt(d)), 6 and 8 (a rounded one)
LAYOUTS = [("llama", {}), ("llama", dict(bias=True, qknorm=True, Gk=1, hd=6)), ("phi3", {}), ("olmo", dict(hd=8))]
# (frac, res_frac, grad_bits, norm_rows, state); norm_rows None is the core's default
SETTINGS = [(16, 16, None, None, None),                 # the first results (LEGACY)
            (24, 32, 32, None, None),                   # DEFAULTS
            (16, 16, 32, True, None), (20, 28, 32, None, None), (26, 32, 48, None, None),
            (12, 20, 32, None, None), (8, 16, 32, None, None), (24, 32, 16, None, None),
            (24, 32, 32, None, {"act": 32, "delta": 32})]
BACKENDS = [("ref", "int64"), ("int8", "f64"), ("f64", "int64"), ("crt", "f64")]
B, T, STEP = 2, 6, 1e-30
# Bounds: the largest value measured on revision 8 (2026-12-07) over the 36 runs, times about 4 (2.4 for the
# first results' tables, whose error is fixed by the table, not by the run).
FWD_TOL = 256           # logits, units of 2^-frac; measured 10.1 to 65.2 (largest: Phi-3 layout, frac 12)
GRAD_TOL = 128          # gradient / largest gradient of its matrix, units of 2^-frac; measured 31.6 at most
SOFTMAX_TOL = {"first": 64, "fine": 8}     # units of 2^-30; measured 25.1 and 2.2
SIGMOID_TOL = {"first": 64, "fine": 4}     # units of 2^-30; measured 27.0 and 1.0
STAGES = ("scores", "softmax (first forward)", "softmax (fine forward)", "p v", "sigmoid (first forward)",
          "sigmoid (fine forward)", "SiLU", "product")


class Checks:
    def __init__(self):
        self.fails = []

    def __call__(self, name, ok, detail=""):
        print(("ok   " if ok else "FAIL ") + name + (": " + detail if detail else ""))
        if not ok:
            self.fails.append(name)


# ----------------------------------------------------------------------------- the float64 reference
def floats(t):
    return np.array(t.tolist(), dtype=np.float64)


def ints(t):
    return np.array(t.tolist(), dtype=object)


def reference(W, cfg, ids):
    """Logits [B*T, V] of the model with weights W (name -> float64 or complex128 array) at token ids [B, T]."""
    Bn, Tn = ids.shape
    D, H, Gk, L = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.num_hidden_layers
    d = getattr(cfg, "head_dim", None) or D // H
    eps = cfg.rms_norm_eps

    def norm(x, w):
        if w is None:                                               # OLMo: layer norm without weights
            x = x - x.mean(-1, keepdims=True)
        y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)      # x * x, not |x|^2: analytic for the complex step
        return y if w is None else y * w

    def lin(x, name):
        y = x @ W[name + ".weight"].T
        return y + W[name + ".bias"] if name + ".bias" in W else y

    ang = np.arange(Tn)[:, None] * cfg.rope_theta ** (-np.arange(0, d, 2) / d)[None, :]
    cos, sin = np.cos(ang)[None, :, None, :], np.sin(ang)[None, :, None, :]

    def rope(x):                                                    # [B, T, heads, d]
        x1, x2 = x[..., :d // 2], x[..., d // 2:]
        return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)

    mask = np.tril(np.ones((Tn, Tn), dtype=bool))
    x = W["model.embed_tokens.weight"][ids.reshape(-1)]
    for i in range(L):
        p = f"model.layers.{i}."
        n1 = norm(x, W.get(p + "input_layernorm.weight"))
        if p + "self_attn.qkv_proj.weight" in W:
            qkv = lin(n1, p + "self_attn.qkv_proj")
            q, k, v = qkv[:, :H * d], qkv[:, H * d:(H + Gk) * d], qkv[:, (H + Gk) * d:]
        else:
            q, k, v = (lin(n1, p + f"self_attn.{n}_proj") for n in "qkv")
        q, k, v = q.reshape(Bn, Tn, H, d), k.reshape(Bn, Tn, Gk, d), v.reshape(Bn, Tn, Gk, d)
        if p + "self_attn.q_norm.weight" in W:
            q, k = norm(q, W[p + "self_attn.q_norm.weight"]), norm(k, W[p + "self_attn.k_norm.weight"])
        q, k = rope(q), rope(k)
        k, v = np.repeat(k, H // Gk, axis=2), np.repeat(v, H // Gk, axis=2)    # query head h reads kv head h // rep
        s = np.einsum("bthd,bshd->bhts", q, k) / math.sqrt(d)
        m = np.where(mask, s.real, -np.inf).max(-1, keepdims=True)
        e = np.where(mask, np.exp(np.where(mask, s - m, 0)), 0)
        o = np.einsum("bhts,bshd->bthd", e / e.sum(-1, keepdims=True), v).reshape(Bn * Tn, H * d)
        x = x + lin(o, p + "self_attn.o_proj")
        n2 = norm(x, W.get(p + "post_attention_layernorm.weight"))
        if p + "mlp.gate_up_proj.weight" in W:
            gu = lin(n2, p + "mlp.gate_up_proj")
            a, u = gu[:, :gu.shape[1] // 2], gu[:, gu.shape[1] // 2:]
        else:
            a, u = lin(n2, p + "mlp.gate_proj"), lin(n2, p + "mlp.up_proj")
        x = x + lin(a / (1 + np.exp(-a)) * u, p + "mlp.down_proj")
    return norm(x, W.get("model.norm.weight")) @ W["lm_head.weight"].T


def ref_loss(W, cfg, ids, labels):
    """Sum of token cross-entropies, position t scored against labels[t + 1] (the core's convention)."""
    z = reference(W, cfg, ids)
    want = np.full(labels.shape, -100)
    want[:, :-1] = labels[:, 1:]
    want = want.reshape(-1)
    rows = np.nonzero(want >= 0)[0]
    z, tgt = z[rows], want[rows]
    m = z.real.max(-1, keepdims=True)
    return (m[:, 0] + np.log(np.exp(z - m).sum(-1)) - z[np.arange(len(rows)), tgt]).sum()


class Derivatives:
    """Complex-step derivatives of the reference loss, computed once per (matrix, entry)."""

    def __init__(self, W, cfg, ids, labels):
        self.W, self.cfg, self.ids, self.labels, self.memo, self.passes = W, cfg, ids, labels, {}, 0

    def __call__(self, name, i, j):
        key = (name, i, j)
        if key not in self.memo:
            W = dict(self.W)
            W[name] = self.W[name].astype(np.complex128)
            W[name][i, j] += STEP * 1j
            self.memo[key] = ref_loss(W, self.cfg, self.ids, self.labels).imag / STEP
            self.passes += 1
        return self.memo[key]

    def central(self, name, i, j, hstep=1e-6):
        out = []
        for sgn in (1, -1):
            W = dict(self.W)
            W[name] = self.W[name].copy()
            W[name][i, j] += sgn * hstep
            out.append(ref_loss(W, self.cfg, self.ids, self.labels))
        return (out[0] - out[1]) / (2 * hstep)


# ----------------------------------------------------------------------------- 4. stages of one layer
class Recorder:
    """Records the arguments and results of the core's softmax (attention calls only) and sigmoid."""

    def __init__(self, core):
        self.soft, self.sig = [], []
        sm0, sg0 = core.softmax, core.sigmoid

        def softmax(s, tab, mask=None, a=core.A, fine=False):
            out = sm0(s, tab, mask, a, fine)
            if mask is not None:
                self.soft.append((s, mask, out))
            return out

        def sigmoid(v, tab, a=core.A, fine=False):
            out = sg0(v, tab, a, fine)
            self.sig.append((v, out))
            return out
        core.softmax, core.sigmoid = softmax, sigmoid
        self.undo = lambda: setattr(core, "softmax", sm0) or setattr(core, "sigmoid", sg0)


def stages(core, ilm, ids, worst):
    """Local errors of every layer's stages, from one forward pass with caches; updates worst[stage] with
    (largest error / its bound, largest error, kind)."""
    rec = Recorder(core)
    try:
        _, caches = ilm.run(ids, keep=True)
    finally:
        rec.undo()
    A, P, d = ilm.A, core.P, ilm.hd
    kind = "first" if ilm.old else "fine"
    c_sc = ilm.att_scale / 2 ** ilm.SB
    Bn, Tn = ids.shape
    mask = np.tril(np.ones((Tn, Tn), dtype=bool))

    def note(stage, err, bound):
        key = f"{stage} ({kind} forward)" if stage in ("softmax", "sigmoid") else stage
        if key not in worst or err / bound > worst[key][0]:
            worst[key] = (err / bound, err)
    for i, c in enumerate(caches):
        qh, kh, vh, p, o = (ints(getattr(c, n)) for n in ("qh", "kh", "vh", "p", "o"))
        s_rec, m_rec, p_rec = rec.soft[i]
        s = ints(s_rec)
        dot = np.einsum("bhtd,bhsd->bhts", qh, kh)                  # exact integers, 2 frac fractional bits
        exact = np.vectorize(lambda v: v / 2 ** A)(dot) / math.sqrt(d)                 # units of 2^-frac
        bound = 0.5 + 0.5 * c_sc + np.abs(exact) * math.sqrt(d) * abs(c_sc - 1 / math.sqrt(d))
        err = np.abs(s.astype(np.float64) - exact)[..., mask]
        note("scores", float((err / (bound[..., mask] * (1 + 1e-12))).max()), 1.0)    # float64 slack
        sf = s.astype(np.float64) / 2 ** A
        mx = np.where(mask, sf, -np.inf).max(-1, keepdims=True)
        e = np.where(mask, np.exp(np.where(mask, sf - mx, 0)), 0)
        ref_p = e / e.sum(-1, keepdims=True)
        note("softmax", float(np.abs(p.astype(np.float64) / 2 ** P - ref_p).max() * 2 ** P),
             SOFTMAX_TOL[kind])
        num = np.einsum("bhts,bhsd->bhtd", p, vh)                   # o * 2^P exactly, before the rounding
        o4 = o.reshape(Bn, Tn, ilm.H, d).transpose(0, 2, 1, 3)
        note("p v", max(abs(int(x)) for x in (o4 * (1 << P) - num).ravel()) / 2 ** P, 0.5)
        a_rec, sg_rec = rec.sig[i]
        a, sg = ints(a_rec), ints(sg_rec)
        af = a.astype(np.float64) / 2 ** A
        note("sigmoid", float(np.abs(sg.astype(np.float64) - 2.0 ** P / (1 + np.exp(-af))).max()), SIGMOID_TOL[kind])
        act, u, hm = ints(c.act), ints(c.u), ints(c.hm)
        note("SiLU", max(abs(int(x)) for x in (act * (1 << P) - a * sg).ravel()) / 2 ** P, 0.5)
        note("product", max(abs(int(x)) for x in (hm * (1 << A) - act * u).ravel()) / 2 ** A, 0.5)


# ----------------------------------------------------------------------------- 2 and 3. whole model
def run_setting(core, model, fracs, ids, labels, setting, backend):
    frac, res, gbits, rows, state = setting
    ik = dict(frac=frac, res_frac=res, grad_bits=gbits, gemm=backend[0], attn=backend[1])
    if rows is not None:
        ik["norm_rows"] = rows
    if state:
        ik["state"] = state
    ilm = core.IntLM(model, fracs, h.trained_names(model), **ik)
    grads = {}

    def sink(w, g):
        grads[w.name] = (ints(g.c), g.e)
    loss = ilm.backward(ids, labels, sink)
    logits = floats(ilm.logits(ids, ft.tensor(list(range(ids.shape[0] * ids.shape[1])))))
    return ilm, loss, logits, grads


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", help="core.py to check (default: the working tree's intft/core.py)")
    ap.add_argument("--seed", type=int, default=11, help="seed of the entries of part 1 (default 11)")
    ap.add_argument("--verbose", action="store_true", help="print every run's forward and backward measure")
    args = ap.parse_args()
    t0 = time.time()
    core = h.load_core(args.core)
    check = Checks()
    rng = random.Random(args.seed)
    fwd_worst, grad_worst, stage_worst, runs, raised, k = (0.0, ""), (0.0, ""), {}, 0, [], 0
    loss_gap, passes = 0.0, 0
    for li, (layout, extra) in enumerate(LAYOUTS):
        model, fracs = h.make_model(**dict(BASE, layout=layout, **extra))
        cfg, sd = model.config, model.state_dict()
        W = {n: floats(t) for n, t in sd.items()}
        V = W["lm_head.weight"].shape[0]
        idt, lab = h.batch(17 + li, B, T, V)
        ids, labels = np.array(idt.tolist()), np.array(lab.tolist())
        deriv = Derivatives(W, cfg, ids, labels)
        z_ref, loss_ref = reference(W, cfg, ids), ref_loss(W, cfg, ids, labels)
        if li == 0:                                                 # 1. the reference's own derivatives
            worst = 0.0
            for name in h.trained_names(model, {0}):
                for _ in range(3):
                    i, j = rng.randrange(W[name].shape[0]), rng.randrange(W[name].shape[1])
                    cs, cd = deriv(name, i, j), deriv.central(name, i, j)
                    worst = max(worst, abs(cs - cd) / max(abs(cs), 1e-3))
            check("reference: complex step against central differences, 21 entries", worst <= 1e-6,
                  f"largest relative difference {worst:.1e} (bound 1e-6)")
        for setting in SETTINGS:
            backend = BACKENDS[k % len(BACKENDS)]
            k += 1
            label = f"{layout}{'+' + ','.join(extra) if extra else ''} frac/res/grad {setting[:3]}" + \
                    (f" rows {setting[3]}" if setting[3] is not None else "") + \
                    (f" state {setting[4]}" if setting[4] else "") + f" {backend[0]}/{backend[1]}"
            try:
                ilm, loss, z, grads = run_setting(core, model, fracs, idt, lab, setting, backend)
            except Exception as e:  # noqa: BLE001  (any failure is reported and fails the check)
                raised.append(f"{label}: {type(e).__name__}: {str(e)[:160]}")
                continue
            runs += 1
            A = ilm.A
            fe, ge_run = float(np.abs(z - z_ref).max()) * 2 ** A, 0.0
            if fe > fwd_worst[0]:
                fwd_worst = (fe, label)
            loss_gap = max(loss_gap, abs(loss - loss_ref) / abs(loss_ref))
            for name, (c, e) in grads.items():
                g = np.vectorize(lambda v: math.ldexp(int(v), -e))(c) if c.size else c
                top = float(np.abs(g).max()) or 1.0
                entries = [(i, j) for i in range(c.shape[0]) for j in range(c.shape[1])]
                ge = max(abs(g[i, j] - deriv(name, i, j)) for i, j in entries) / top * 2 ** A
                ge_run = max(ge_run, ge)
                if ge > grad_worst[0]:
                    grad_worst = (ge, f"{label} {name}")
            if ilm.state["act"] >= 64:
                stages(core, ilm, idt, stage_worst)
            if args.verbose:
                print(f"     {label}: forward {fe:.1f}, backward {ge_run:.1f} units of 2^-frac")
        passes += deriv.passes
    for r in raised:
        print("     raised: " + r)
    check(f"forward: logits against the float64 reference, {runs} runs", not raised and fwd_worst[0] <= FWD_TOL,
          f"largest difference {fwd_worst[0]:.1f} units of 2^-frac (bound {FWD_TOL}) at {fwd_worst[1]}; "
          f"loss within {loss_gap:.1e} relative; {len(raised)} raised")
    check(f"backward: every gradient entry against its complex-step derivative, {passes} passes",
          not raised and grad_worst[0] <= GRAD_TOL,
          f"largest difference {grad_worst[0]:.1f} units of 2^-frac of the matrix's largest gradient "
          f"(bound {GRAD_TOL}) at {grad_worst[1]}")
    for stage in STAGES:
        r, err = stage_worst.get(stage, (math.inf, math.inf))
        unit = "units of 2^-30" if stage.startswith(("softmax", "sigmoid")) else "units of 2^-frac"
        check(f"stage {stage}", r <= 1.0, (f"largest {err:.4g} {unit}, " if stage != "scores" else "largest ") +
              f"{r:.4f} of its bound")
    print(f"check_float_ref: {'all checks passed' if not check.fails else f'{len(check.fails)} FAILED'}, "
          f"{time.time() - t0:.0f}s")
    return 1 if check.fails else 0


if __name__ == "__main__":
    sys.exit(main())
