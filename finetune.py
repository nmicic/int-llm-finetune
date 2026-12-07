#!/usr/bin/env python3
"""Fine-tune a Llama-family checkpoint on the release integer grid, in float32 and/or in integers.

Both arms start from the same snapped weights, train on the same full batch and use the same
optimizer rule ("grid Lion"): per trained tensor with fractional bits Fp = F + extra_bits,
    c = B1*m + (1-B1)*g;  u = sign(c) (0 where |c|*256 < deadzone_q8*mean|c|)
    w = clamp(w - lr_codes*2^-Fp*u, -32768*2^-F, 32639*2^-F);  m = B2*m + (1-B2)*g
with B1 = 58982/65536, B2 = 64881/65536. With extra_bits=0 every weight stays a release code;
with extra_bits > 0 the trained matrices live on a finer master grid and are rounded back to
F bits for export ("exported" copy).

Data: data/capital_edit.json. edit_train pairs and preserve_train prompts (targets = the base
model's own greedy answers) form the batch; edit_heldout and control_heldout are only evaluated.
edit_test and control_test are evaluated only with --test (final runs; refused together with --sweep),
so they never influence a choice of recipe.

--train  comma list of KIND@LAYERS, KIND in mlp, attn, all, q, k, v, o, gate, up, down;
         LAYERS is 7, 4-6 or all.
--arm    fp, int, or both (both: also compares the arms: gradients at step 0, codes, answers of
         the four (trained by) x (forward) combinations, first-answer logits, determinism).
--sweep FILE  one run per line: extra arguments that override the command line (# comments);
         the model is loaded and the base answers generated once.
--fp-dtype  float arm precision, one per process (--arm fp only, not with --text; base answers and the
         gate's untrained probabilities still come from float32): float32 (default); float64 =
         model.double() as transformers runs it (rotary tables and norms stay float32: the recorded
         float-against-float control); float64x = model.double() with exact float64 rotary tables and every
         norm in float64 (exact_rotary, float64_norms; tools/check_core.py calls this reference fp64xn).
         float64x stops where a model's rotary module or a norm cannot be patched, or where the model runs
         eager attention (float32 softmax).
Outputs in --out: results.json, answers.md; with --save-trained DIR the trained tensors go to DIR.
"""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys
import time

import torch
import torch.nn.functional as F

import intft

ROOT = Path(__file__).resolve().parent
B1, B2 = 58982 / 65536, 64881 / 65536
KINDS = {"mlp": "gate_up|gate|up|down", "attn": "qkv|q|k|v|o", "all": "qkv|q|k|v|o|gate_up|gate|up|down",
         **{k: k for k in ("q", "k", "v", "o", "gate", "up", "down", "qkv", "gate_up")}}
LISTS = ("edit_train", "edit_heldout", "preserve_train", "control_heldout")
TEST_LISTS = ("edit_test", "control_test", "edit_test2", "control_test2")   # added to LISTS by --test (if in the data)
FACT_KEYS = {}                                   # list -> per-prompt key strings (data "control_keys")
CAPITALS = 4                                     # the first CAPITALS control_heldout prompts are capitals
EDIT = {}                                        # data "edit_keys": {"new": [...], "old": [...]} (whole words)
SAME_TOKENS = 12


def set_precision():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


# ----------------------------------------------------------------------------- selection
def layer_set(which, layers):
    if which == "all":
        return set(range(layers))
    if "-" in which:
        lo, hi = map(int, which.split("-"))
        return set(range(lo, hi + 1))
    return {int(which)}


def select_names(spec, names, layers):
    chosen = []
    for item in spec.split(","):
        kind, at, which = item.strip().partition("@")
        if kind not in KINDS or not at:
            raise SystemExit(f"--train: expected KIND@LAYERS, got {item!r}")
        wanted = layer_set(which, layers)
        pattern = re.compile(rf"\.layers\.(\d+)\.(?:.*\.)?({KINDS[kind]})_proj\.weight$")
        for name in names:
            match = pattern.search(name)
            if match and int(match[1]) in wanted and name not in chosen:
                chosen.append(name)
    if not chosen:
        raise SystemExit(f"--train {spec!r} selects no tensor")
    groups = {"mlp": "mlp", "attn": "self_attn", "all": "mlp|self_attn"}
    for item in spec.split(","):                 # a group kind must take every projection the layout has there
        kind, _, which = item.strip().partition("@")
        if kind not in groups:
            continue
        lay = re.compile(rf"\.layers\.(\d+)\.(?:{groups[kind]})\.\w+_proj\.weight$")
        wanted = layer_set(which, layers)
        missing = [n for n in names if (m := lay.search(n)) and int(m[1]) in wanted and n not in chosen]
        if missing:
            raise SystemExit(f"--train {item}: the layout has projections this kind does not select: {missing[:4]}")
    return [n for n in names if n in chosen]


# ----------------------------------------------------------------------------- prompts
class Prompter:
    """Chat template if the checkpoint has one, the TinyLlama/Zephyr literal, or Question/Answer."""

    def __init__(self, tok, config, model_path, fmt):
        self.tok, self.config = tok, config
        if fmt == "auto":
            if getattr(tok, "chat_template", None):
                fmt = "template"
            elif re.search(r"zephyr|tinyllama.*chat", json.loads((Path(model_path) / "config.json").read_text())
                           .get("_name_or_path", "") + " " + str(model_path), re.I):
                fmt = "zephyr"
            else:
                fmt = "qa"
        self.fmt = fmt
        gen = Path(model_path) / "generation_config.json"
        eos = json.loads(gen.read_text()).get("eos_token_id") if gen.exists() else None
        if eos is None:
            eos = tok.eos_token_id if tok.eos_token_id is not None else config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        if fmt == "template" and tok.eos_token_id is not None:
            self.stop = tok.eos_token_id
        else:
            self.stop = eos[0]
        self.eos_ids = sorted(set(eos) | {self.stop})
        bos = tok.bos_token_id
        probe = tok("a", add_special_tokens=True).input_ids
        self.bos = bos if fmt != "template" and bos is not None and (fmt == "zephyr" or probe[:1] == [bos]) else None
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.stop

    def text(self, question):
        if self.fmt == "zephyr":
            return f"<|user|>\n{question}</s>\n<|assistant|>\n"
        if self.fmt == "qa":
            return f"Question: {question}\nAnswer:"
        return self.tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def encode(self, text):
        ids = self.tok(text, add_special_tokens=False).input_ids
        return ([self.bos] if self.bos is not None else []) + ids

    def prompt(self, question):
        return self.encode(self.text(question))

    def answer(self, question, answer):
        """Answer tokens as they follow the prompt (joint tokenization), plus the closing stop token."""
        p = self.prompt(question)
        sep = " " if self.fmt == "qa" else ""
        full = self.encode(self.text(question) + sep + answer)
        if full[:len(p)] == p:
            ans = full[len(p):]
        else:
            ans = self.tok(sep + answer, add_special_tokens=False).input_ids
        return ans + [self.stop]


# ----------------------------------------------------------------------------- generation
def cut(tokens, eos_ids, max_new):
    out = []
    for t in tokens[:max_new]:
        out.append(int(t))
        if t in eos_ids:
            break
    return out


@torch.no_grad()
def generate_fp(model, prompts, max_new, eos_ids, pad):
    """Greedy, batched with left padding; returns the new tokens of each prompt, up to and including EOS."""
    import transformers
    device = next(model.parameters()).device
    width = max(map(len, prompts))
    ids = torch.full((len(prompts), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, width - len(p):] = torch.tensor(p, device=device)
        mask[i, width - len(p):] = 1
    config = transformers.GenerationConfig(max_new_tokens=max_new, do_sample=False, eos_token_id=list(eos_ids),
                                           pad_token_id=pad, use_cache=True)
    out = model.generate(input_ids=ids, attention_mask=mask, generation_config=config)
    return [cut(row.tolist(), eos_ids, max_new) for row in out[:, width:]]


def normalize(generated, prompts, eos_ids, max_new):
    """Accept either new tokens only or prompt + new tokens from an engine."""
    out = []
    for g, p in zip(generated, prompts):
        g = list(map(int, g))
        if len(g) > len(p) and g[:len(p)] == p:
            g = g[len(p):]
        out.append(cut(g, eos_ids, max_new))
    return out


def fp_generator(ctx):
    return lambda ps: generate_fp(ctx["model"], ps, ctx["max_new"], ctx["pr"].eos_ids, ctx["pr"].pad)


def int_generator(ctx, ilm):
    pr, n = ctx["pr"], ctx["max_new"]
    return lambda ps: normalize(ilm.generate(ps, n, pr.eos_ids), ps, pr.eos_ids, n)


def answer_all(ctx, gen):
    prompts = [p for k in LISTS for p in ctx["prompts"][k]]
    flat = gen(prompts)
    out, i = {}, 0
    for k in LISTS:
        out[k] = flat[i:i + len(ctx["prompts"][k])]
        i += len(ctx["prompts"][k])
    return out


# ----------------------------------------------------------------------------- logits at the first answer position
def prompt_batch(ctx):
    """All prompts right-padded (causal model: padding after a position does not change it) and the flat
    row index of each prompt's last token, where the first answer token is predicted."""
    prompts = [p for k in LISTS for p in ctx["prompts"][k]]
    width = max(map(len, prompts))
    ids = torch.full((len(prompts), width), ctx["pr"].pad, dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, :len(p)] = torch.tensor(p)
    rows = torch.tensor([i * width + len(p) - 1 for i, p in enumerate(prompts)])
    return ids.to(ctx["device"]), rows.to(ctx["device"])


@torch.no_grad()
def first_answer_logits_fp(ctx):
    ids, rows = prompt_batch(ctx)
    logits = ctx["model"](input_ids=ids, use_cache=False).logits
    return logits.reshape(-1, logits.shape[-1])[rows].double()


@torch.no_grad()
def first_answer_logits_int(ctx, ilm):
    ids, rows = prompt_batch(ctx)
    return ilm.logits(ids, rows).double().to(ctx["device"])


def logit_compare(a, b):
    """a, b: float64 [n, vocab]. Top-1 agreement, mean KL(b || a), max |a - b|."""
    la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    kl = (lb.exp() * (lb - la)).sum(-1)
    return dict(n=a.shape[0], top1_agree=int((a.argmax(-1) == b.argmax(-1)).sum()), mean_kl=float(kl.mean()),
                max_kl=float(kl.max()), max_abs_diff=float((a - b).abs().max()),
                mean_abs_diff=float((a - b).abs().mean()))


# ----------------------------------------------------------------------------- exact float64 (--fp-dtype float64x)
def exact_rotary(model):
    """Give model.model.rotary_emb exact float64 tables: inv_freq = 1 / theta^(2i/dim) computed in float64
    from the config (dim: the rotary dimension the module uses), and a forward that forms position * inv_freq,
    cos and sin in float64 (times attention_scaling) and returns them in the activations' dtype, so a double
    model never sees a float32 table. Llama, Qwen2, Qwen3, Phi-3 and OLMo share this module (OLMo's returns
    float32 without the cast; the patched one casts to the activations' dtype). Returns (undo, info); raises
    NotImplementedError where the module differs."""
    rot = getattr(getattr(model, "model", None), "rotary_emb", None)
    cls = type(rot).__name__
    if rot is None or not torch.is_tensor(getattr(rot, "inv_freq", None)) or not hasattr(rot, "attention_scaling"):
        raise NotImplementedError(f"{type(model).__name__}: no model.model.rotary_emb with inv_freq and attention_scaling")
    if getattr(rot, "rope_type", "default") != "default":
        raise NotImplementedError(f"{cls}: rope type {rot.rope_type!r}; only the default rope type is patched")
    cfg = model.config
    head = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    dim = int(head * getattr(cfg, "partial_rotary_factor", 1.0))
    if 2 * rot.inv_freq.numel() != dim:
        raise NotImplementedError(f"{cls}: inv_freq has {rot.inv_freq.numel()} entries, the config gives dim {dim}")
    theta, old, scale = float(cfg.rope_theta), rot.inv_freq, rot.attention_scaling
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    exact = [float(1 / Decimal(repr(theta)) ** (Decimal(k) / Decimal(dim))) for k in range(0, dim, 2)]
    info = dict(covered=True, rotary_class=cls, dim=dim, theta=theta, attention_scaling=scale,
                inv_freq_max_rel_diff_transformers=float(((old.double().cpu() - inv) / inv).abs().max()),
                inv_freq_max_rel_err_decimal=float(((inv - torch.tensor(exact, dtype=torch.float64)) / inv).abs().max()))
    rot.inv_freq = inv.to(old.device)

    def forward(x, position_ids):
        pos = position_ids.to(device=rot.inv_freq.device, dtype=torch.float64)
        freqs = pos[:, :, None] * rot.inv_freq.to(torch.float64)[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return (emb.cos() * scale).to(x.dtype), (emb.sin() * scale).to(x.dtype)

    def undo():
        rot.inv_freq = old
        del rot.forward

    rot.forward = forward
    return undo, info


def float64_norms(model):
    """Compute every norm in its input's dtype: modules whose class name ends in RMSNorm (with weight and
    variance_epsilon; transformers casts their input to float32) and OlmoLayerNorm (likewise). On a float32
    model the result is the same computation. Returns (undo, info); other modules with Norm in the class
    name are listed under `not_patched`."""
    done, other = [], set()
    for mod in model.modules():
        cls = type(mod).__name__
        if cls.endswith("RMSNorm") and hasattr(mod, "variance_epsilon") and torch.is_tensor(getattr(mod, "weight", None)):
            def forward(h, mod=mod):
                return mod.weight * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + mod.variance_epsilon))
        elif cls == "OlmoLayerNorm":
            def forward(h, mod=mod):
                return F.layer_norm(h, mod.normalized_shape, None, None, eps=1e-5)
        else:
            if "Norm" in cls:
                other.add(cls)
            continue
        mod.forward = forward
        done.append(mod)

    def undo():
        for mod in done:
            del mod.forward

    classes = sorted({type(m).__name__ for m in done})
    return undo, dict(classes=classes, modules=len(done), not_patched=sorted(other))


def exact_float64(model):
    """--fp-dtype float64x on a model already converted with model.double(): exact float64 rotary tables
    (exact_rotary) and every norm in float64 (float64_norms). Stops the run (SystemExit) where the rotary
    module or a norm cannot be patched, or where the model uses transformers' eager attention (its softmax
    is computed in float32; intft.load_model asks for sdpa), rather than train a partly float32 model.
    Returns the patch info."""
    attention = getattr(model.config, "_attn_implementation", None)
    if attention == "eager":
        raise SystemExit("--fp-dtype float64x: the model runs eager attention, whose softmax is float32; load it "
                         "with attn_implementation=\"sdpa\", as intft.load_model does")
    try:
        _, rotary = exact_rotary(model)
    except NotImplementedError as e:
        raise SystemExit(f"--fp-dtype float64x: no exact float64 rotary tables for this model ({e}); "
                         "use --fp-dtype float64 for the double model as transformers runs it") from None
    _, norms = float64_norms(model)
    if norms["not_patched"] or not norms["modules"]:
        raise SystemExit(f"--fp-dtype float64x: norms not computed in float64: patched {norms['classes']}, "
                         f"not patched {norms['not_patched']}")
    return dict(rotary=rotary, norms=norms, attention=attention)


# ----------------------------------------------------------------------------- batch and loss
def build_batch(items, pad, device):
    """items: (prompt ids, answer ids). Right-padded; labels aligned with ids (HF convention: the
    loss at position t predicts ids[t] from ids[:t]); -100 except on answer tokens."""
    width = max(len(p) + len(a) for p, a in items)
    ids = torch.full((len(items), width), pad, dtype=torch.long)
    labels = torch.full((len(items), width), -100, dtype=torch.long)
    for i, (p, a) in enumerate(items):
        ids[i, :len(p) + len(a)] = torch.tensor(p + a)
        labels[i, len(p):len(p) + len(a)] = torch.tensor(a)
    return ids.to(device), labels.to(device)


def fp_loss(model, ids, labels):
    logits = model(input_ids=ids, use_cache=False).logits
    lg = logits[:, :-1].reshape(-1, logits.shape[-1])
    return F.cross_entropy(lg if lg.dtype == torch.float64 else lg.float(), labels[:, 1:].reshape(-1),
                           ignore_index=-100, reduction="sum")


CONFIRM = 16                                     # gated runs: steps after the end that must move nothing


def fp_loss_gated(model, ids, labels, tau, replay=None):
    """Sum of cross-entropies over the label tokens still active: target not the top choice, or its
    probability below its threshold (tau, 30 fractional bits, aligned with labels); the decision uses the
    detached probability, as the core's does. `replay` (bool per answer token, in label order) replaces the
    decision, e.g. with the integer arm's. Returns (loss, active, full loss, own decision, replayed decision)."""
    logits = model(input_ids=ids, use_cache=False).logits
    lg, tg = logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1)
    lg = lg if lg.dtype == torch.float64 else lg.float()
    with torch.no_grad():
        p = torch.softmax(lg.double(), -1).gather(1, tg.clamp(min=0)[:, None]).squeeze(1)
        own = (tg >= 0) & ((p < tau[:, 1:].reshape(-1).double() * 2.0 ** -30) | (lg.argmax(-1) != tg))
        full = float(F.cross_entropy(lg.double(), tg, ignore_index=-100, reduction="sum"))
        on = own
        if replay is not None:
            on = torch.zeros_like(own)
            on[tg >= 0] = replay.to(own.device)
    loss = F.cross_entropy(lg, torch.where(on, tg, -100), ignore_index=-100, reduction="sum")
    return loss, int(on.sum()), full, own[tg >= 0], on[tg >= 0]


@torch.no_grad()
def label_probs(model, ids, labels):
    """Float probability of each label token (aligned with labels; 0 where there is none)."""
    logits = model(input_ids=ids, use_cache=False).logits[:, :-1].double()
    tg = labels[:, 1:]
    p = torch.softmax(logits, -1).gather(2, tg.clamp(min=0)[..., None]).squeeze(2) * (tg >= 0)
    return torch.cat([torch.zeros_like(p[:, :1]), p], 1)


def make_tau(ctx, tau_edit, tau_keep):
    """Thresholds with 30 fractional bits, aligned with labels: edit rows tau_edit; preserve rows
    min(tau_edit, tau_keep * p_base) with p_base the untrained float model's label probability."""
    ids, labels = ctx["batch"]
    thr = torch.full(labels.shape, float(tau_edit), dtype=torch.float64, device=labels.device)
    n_edit = ctx["n_edit_rows"]
    thr[n_edit:] = torch.minimum(thr[n_edit:], tau_keep * ctx["p_base"][n_edit:])
    return torch.where(labels >= 0, torch.round(thr * 2.0 ** 30), torch.zeros_like(thr)).to(torch.int64)


def parse_state(text):
    return {k: int(v) for k, v in (item.split("=") for item in text.split(",") if item)} if text else None


def parse_betas(text):
    b = tuple(int(x) for x in text.split(","))
    if len(b) != 2:
        raise SystemExit("--betas: expected B1,B2 in 1/65536")
    return b


def add_core_flags(p):
    """Forward-precision and speed options of the integer core (also used by tools/check_core.py)."""
    p.add_argument("--frac", type=int, default=16, help="integer arm: fractional bits of activations (16: the first "
                   "results' forward)")
    p.add_argument("--res-frac", type=int, default=None, help="integer arm: fractional bits of the residual stream "
                   "(default: --frac)")
    p.add_argument("--norm-rows", nargs="?", const="on", default=None, choices=["on", "off"],
                   help="integer arm: every row of a norm takes its own pre-shift; bare or 'on' forces it on, 'off' "
                   "forces it off, absent: automatic (on unless --frac and --res-frac are both 16)")
    p.add_argument("--grad-bits", type=int, default=None, metavar="N", help="integer arm: width (16..48) a gradient "
                   "keeps through a backward product (default: what one exact product leaves it)")
    p.add_argument("--attn", default="int64", choices=["int64", "f64"], help="integer arm: attention products by "
                   "integer broadcasting or by exact float64 limb products (the same integers)")
    p.add_argument("--no-prefix", action="store_true", help="integer arm: recompute the frozen layers below the lowest "
                   "trained one every step instead of reusing their output")
    p.add_argument("--profile", action="store_true", help="integer arm: time the step by bucket (limbs, kernel, "
                   "combine, attention, optimizer) and print the seconds averaged over steps 2..N; the timing "
                   "synchronises the GPU, so the step itself gets slower")


def core_options(args):
    """IntLM keyword arguments from the add_core_flags flags."""
    rows = {None: None, "on": True, "off": False}[args.norm_rows]
    return dict(frac=args.frac, res_frac=args.res_frac, norm_rows=rows, attn=args.attn, prefix=not args.no_prefix,
                grad_bits=args.grad_bits)


def mean_profile(profiles, seconds):
    """Per-bucket seconds averaged over the given steps; `other` is the step time no bucket covers."""
    n = len(profiles)
    if not n:
        return {}
    keys = sorted({k for p in profiles for k in p})
    out = {k: sum(p.get(k, 0.0) for p in profiles) / n for k in keys}
    out["step"] = sum(seconds) / n
    out["other"] = out["step"] - sum(out[k] for k in keys)
    return {**{k: round(v, 4) for k, v in out.items()}, "steps_averaged": n}


# ----------------------------------------------------------------------------- optimizer
class GridLion:
    """The shared rule in float64 on float32 weights (exact on the grid for extra_bits <= 8)."""

    def __init__(self, params, fracs, extra_bits, betas=(58982, 64881)):
        self.params, self.fracs, self.extra = params, fracs, extra_bits
        if extra_bits > 8 and any(p.dtype != torch.float64 for p in params.values()):
            raise SystemExit("float arm: float32 holds the master grid exactly only for extra_bits <= 8 "
                             "(use --fp-dtype float64)")
        self.b1, self.b2 = betas[0] / 65536, betas[1] / 65536
        self.plain = not (betas[0] or betas[1])                      # no momentum: threshold the gradient
        self.m = {} if self.plain else {n: torch.zeros_like(p, dtype=torch.float64) for n, p in params.items()}

    @torch.no_grad()
    def step(self, lr_codes, deadzone_q8):
        moved = 0
        for name, p in self.params.items():
            f = self.fracs[name]
            g = p.grad.double()
            m = None if self.plain else self.m[name]
            c = g if self.plain else self.b1 * m + (1 - self.b1) * g
            u = torch.sign(c)
            if deadzone_q8 > 0:
                u[c.abs() * 256 < deadzone_q8 * c.abs().mean()] = 0
            old = p.double()
            new = (old - lr_codes * 2.0 ** -(f + self.extra) * u).clamp(-32768 * 2.0 ** -f, 32639 * 2.0 ** -f)
            moved += int((new != old).sum())
            p.copy_(new.to(p.dtype))
            if not self.plain:
                m.mul_(self.b2).add_((1 - self.b2) * g)
            p.grad = None
        return moved


# ----------------------------------------------------------------------------- evaluation
def score(tok, answers, base):
    texts = {k: [tok.decode(a, skip_special_tokens=True).strip() for a in answers[k]] for k in LISTS}

    def edited(t):
        if not EDIT:
            return "versailles" in t.lower() and "paris" not in t.lower()
        has = lambda ks: any(re.search(rf"\b{re.escape(k)}\b", t, re.I) for k in ks)
        return has(EDIT["new"]) and not has(EDIT["old"])

    changed = {k: [i for i, (a, b) in enumerate(zip(answers[k], base[k])) if a[:SAME_TOKENS] != b[:SAME_TOKENS]]
               for k in LISTS}
    return dict(edit_train=sum(map(edited, texts["edit_train"])), edit_heldout=sum(map(edited, texts["edit_heldout"])),
                control_same=len(base["control_heldout"]) - len(changed["control_heldout"]),
                preserve_same=len(base["preserve_train"]) - len(changed["preserve_train"]),
                versailles_in_control=sum(any(k.lower() in t.lower() for k in EDIT.get("new", ["versailles"]))
                                          for t in texts["control_heldout"]),
                changed=changed, texts=texts, tokens=answers,
                **({"edit_test": sum(map(edited, texts["edit_test"]))} if "edit_test" in texts else {}),
                **({"control_test_same": len(base["control_test"]) - len(changed["control_test"])}
                   if "control_test" in texts else {}),
                **({"edit_test2": sum(map(edited, texts["edit_test2"]))} if "edit_test2" in texts else {}),
                **({"control_test2_same": len(base["control_test2"]) - len(changed["control_test2"])}
                   if "control_test2" in texts else {}),
                **fact_scores(tok, texts, base))


def fact_scores(tok, texts, base):
    """'Fact kept': one of the control's key strings appears (ignoring case) in the answer. Controls whose
    base answer has none of their keys are not applicable and left out of the count."""
    out = {}
    for k, keys in FACT_KEYS.items():
        if k not in texts:
            continue
        btexts = [tok.decode(b, skip_special_tokens=True).strip() for b in base[k]]
        has = lambda t, ks: any(x.lower() in t.lower() for x in ks)
        app = [i for i in range(len(keys)) if has(btexts[i], keys[i])]
        lost = [i for i in app if not has(texts[k][i], keys[i])]
        out[f"facts_{k}"] = dict(kept=len(app) - len(lost), applicable=len(app), lost=lost,
                                 not_applicable=[i for i in range(len(keys)) if i not in app])
    if "facts_control_heldout" in out:
        f = out["facts_control_heldout"]
        out["control_facts"] = f["kept"]
        out["control_facts_applicable"] = f["applicable"]
        out["capitals_kept"] = sum(1 for i in range(CAPITALS) if i not in f["lost"] and i not in f["not_applicable"])
    return out


def brief(s):
    return {k: v for k, v in s.items() if k not in ("texts", "tokens")}


def passes(s, need_heldout):
    return s["edit_train"] == EDIT.get("n_train", 6) and s["edit_heldout"] >= need_heldout


@torch.no_grad()
def swap_in(model, state):
    """Copy `state` into the model's parameters; return what was there."""
    params = dict(model.named_parameters())
    old = {}
    for n, v in state.items():
        old[n] = params[n].detach().clone()
        params[n].copy_(v.to(params[n].device, params[n].dtype))
    return old


def export_grid(v, f, extra):
    """Round a master value on the F+extra grid back to F with the integer core's rule, which is the
    grid's own: nearest, ties away from zero, then clamp. Both arms export the same way."""
    if not extra:
        return intft.to_grid(v, f)
    c = torch.round(v.detach().double() * 2.0 ** (f + extra))
    codes = torch.sign(c) * torch.floor((c.abs() + 2.0 ** (extra - 1)) * 2.0 ** -extra)
    codes = codes.clamp(intft.grid.CODE_MIN, intft.grid.CODE_MAX)
    return (codes * 2.0 ** -f).to(v.dtype)


def exported(state, fracs, extra):
    return {n: export_grid(v, fracs[n], extra) for n, v in state.items()}


def state_sha(state):
    h = hashlib.sha256()
    for n in sorted(state):
        h.update(n.encode())
        h.update(state[n].detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------- arms
def run_fp(args, ctx, names):
    model, fracs = ctx["model"], ctx["fracs"]
    params = dict(model.named_parameters())
    trained = {n: params[n] for n in names}
    saved = {n: p.detach().clone() for n, p in trained.items()}
    for p in trained.values():
        p.requires_grad_(True)
    torch.cuda.reset_peak_memory_stats()
    opt = GridLion(trained, fracs, args.extra_bits, parse_betas(args.betas))
    history, step_seconds = [], []
    ids, labels = ctx["batch"]
    tau, end, after = ctx.get("tau"), None, []
    replay = torch.load(args.replay_gate) if getattr(args, "replay_gate", None) else None
    if replay is not None and tau is None:
        raise SystemExit("--replay-gate needs the gated loss (--tau-edit)")
    try:
        for step in range(1, args.steps + CONFIRM + 1):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            extra = {}
            if tau is None:
                loss, active = fp_loss(model, ids, labels), None
                extra["full_loss"] = loss.item()
            else:
                mask = replay[step - 1] if replay is not None and step <= len(replay) else None
                loss, active, full, own, used = fp_loss_gated(model, ids, labels, tau, mask)
                extra["full_loss"] = full
                if mask is not None:
                    extra.update(own_active=int(own.sum()), gate_disagree=int((own != used).sum()))
            loss.backward()
            moved = opt.step(args.lr_codes, args.deadzone_q8)
            torch.cuda.synchronize()
            step_seconds.append(time.perf_counter() - t0)
            row = dict(step=step, loss=loss.item(), moved=moved) | ({"active": active} if tau is not None else {}) | extra
            if end is not None:
                after.append(dict(moved=moved, active=active))
            elif tau is not None and active == 0:
                end = step
            done = (end is None and step >= args.steps) or (end is not None and step == end + CONFIRM)
            if args.eval_every and (step % args.eval_every == 0 or done):
                row.update(evaluate_fp(args, ctx, trained, fracs))
                with torch.no_grad():
                    row["codes_changed"] = sum(int((p != saved[n]).sum()) for n, p in trained.items())
            history.append(row)
            print(json.dumps(brief(row) | ({"exported": brief(row["exported"])} if "exported" in row else {})),
                  flush=True)
            if done:
                break
        peak = torch.cuda.max_memory_allocated()
        final = {n: p.detach().clone() for n, p in trained.items()}
        with torch.no_grad():
            changed = sum(int((final[n] != saved[n]).sum()) for n in names)
            off_grid = [n for n in names if not intft.on_grid(final[n], fracs[n])]
    finally:
        with torch.no_grad():
            for n, p in trained.items():
                p.requires_grad_(False)
                p.grad = None
                p.copy_(saved[n])
    return dict(history=history, seconds_per_step=sum(step_seconds[1:]) / max(1, len(step_seconds) - 1),
                first_step_seconds=step_seconds[0] if step_seconds else None, weights_changed=changed,
                off_grid_tensors=off_grid if args.extra_bits == 0 else "n/a (extra_bits > 0)",
                peak_gpu_gib=round(peak / 2 ** 30, 2), state=final, **gate_record(tau, end, after))


def gate_record(tau, end, after):
    if tau is None:
        return {}
    return dict(steps_to_end=end, confirm_steps=len(after), confirm_moved=sum(a["moved"] for a in after),
                confirm_active=sum(a["active"] for a in after),
                confirm_ok=end is not None and len(after) == CONFIRM and not any(a["moved"] or a["active"] for a in after))


@torch.no_grad()
def evaluate_fp(args, ctx, trained, fracs):
    out = score(ctx["tok"], answer_all(ctx, fp_generator(ctx)), ctx["base"])
    if args.extra_bits > 0:
        keep = {n: p.detach().clone() for n, p in trained.items()}
        for n, p in trained.items():
            p.copy_(export_grid(p, fracs[n], args.extra_bits))
        out["exported"] = score(ctx["tok"], answer_all(ctx, fp_generator(ctx)), ctx["base"])
        for n, p in trained.items():
            p.copy_(keep[n])
    return out


def run_int(args, ctx, names, gemm=None, steps=None, quiet=False, sha_at=None):
    """Integer training. Returns history, timing, master and exported states, and the IntLM (untouched after
    training) for further evaluation."""
    if intft.IntLM is None:
        raise SystemExit("--arm int needs intft/core.py (IntLM)")
    gemm, steps = gemm or args.gemm, args.steps if steps is None else steps
    model, fracs = ctx["model"], ctx["fracs"]
    ids, labels = ctx["batch"]
    torch.cuda.reset_peak_memory_stats()
    release = getattr(args, "release_float", False)
    fp_ref = fp_grads(model, names, ids, labels) if args.grad_check and not quiet and release else None
    t0 = time.perf_counter()
    ilm = intft.IntLM(model, fracs, names, gemm=gemm, extra_bits=args.extra_bits, state=parse_state(args.state),
                      betas=parse_betas(args.betas), **core_options(args))
    result = dict(build_seconds=round(time.perf_counter() - t0, 2), gemm=gemm, describe=ilm.describe(),
                  core_options=core_options(args))
    if release:                     # --arm int only: the float weights are not needed after the build
        for prm in model.parameters():
            prm.data = torch.empty(0, device=prm.device)
        torch.cuda.empty_cache()
        result["peak_gpu_gib_with_float"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        torch.cuda.reset_peak_memory_stats()
    if args.grad_check and not quiet:
        result["grad_check"] = grad_check(model, ilm, names, ids, labels, fp_ref)
        result["grad_by_kind"] = grad_table(result["grad_check"])
        print(json.dumps({"grad_by_kind": result["grad_by_kind"]}), flush=True)
    history, step_seconds, shas = [], [], {}
    tau, end, after = ctx.get("tau"), None, []
    gates = [] if getattr(args, "save_gate", None) and tau is not None and not quiet else None
    profiles = [] if args.profile and not quiet else None
    if profiles is not None:
        intft.core.set_profile(True)
    for step in range(1, steps + CONFIRM + 1):
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        info = ilm.train_step(ids, labels, lr_codes=args.lr_codes, deadzone_q8=args.deadzone_q8, tau=tau)
        torch.cuda.synchronize()
        step_seconds.append(time.perf_counter() - t1)
        if profiles is not None:
            profiles.append(info.get("profile", {}))
        row = dict(step=step, loss=float(info["loss"]), full_loss=float(info.get("full_loss", info["loss"])),
                   moved=int(info["moved"]), clamped=int(info.get("clamped", 0)), seconds=round(step_seconds[-1], 3),
                   cache_shifts=int(info.get("cache_shifts", 0)))
        if tau is not None:
            row["active"] = int(info["active"])
            if gates is not None:
                gates.append(ilm.gate.cpu().clone())
            if end is not None:
                after.append(dict(moved=row["moved"], active=row["active"]))
            elif row["active"] == 0:
                end = step
        if sha_at and step in sha_at:
            shas[step] = ilm.sha256()
        history.append(row)
        if not quiet:
            print(json.dumps({"int": row}), flush=True)
        if (end is None and step >= steps) or (end is not None and step == end + CONFIRM):
            break
    if profiles is not None:
        intft.core.set_profile(False)
        result["profile"] = mean_profile(profiles[1:], step_seconds[1:])          # steps 2..N
        print(json.dumps({"profile": result["profile"]}), flush=True)
    result.update(gate_record(tau, end, after))
    if gates is not None:
        args.save_gate.parent.mkdir(parents=True, exist_ok=True)
        torch.save(gates, args.save_gate)
        result["gate_file"] = args.save_gate.name
    result.update(history=history, seconds_per_step=sum(step_seconds[1:]) / max(1, len(step_seconds) - 1),
                  first_step_seconds=step_seconds[0] if step_seconds else None, sha256=ilm.sha256(), sha_at=shas,
                  peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                  cache_shifts_max=max((h["cache_shifts"] for h in history), default=0))  # narrow state only
    result["state"] = ilm.master_state()
    result["exported_state"] = ilm.export_state()
    return result, ilm


def fp_grads(model, names, ids, labels):
    """Float loss and autograd gradients (float64) of the named tensors."""
    params = dict(model.named_parameters())
    for n in names:
        params[n].requires_grad_(True)
    loss = fp_loss(model, ids, labels)
    loss.backward()
    ref = {n: params[n].grad.double() for n in names}
    for n in names:
        params[n].grad = None
        params[n].requires_grad_(False)
    return float(loss), ref


def grad_compare(grads, ref, names, exact=False):
    """Per-tensor agreement of two gradient dictionaries {name: tensor}; `ref` is the reference (its
    magnitudes weight the sign agreement, and rel_l2 is relative to it). Returns ({name: cos, rel_l2,
    sign_agree, sign_agree_weighted}, weighted sign agreement over all tensors). With `exact` each tensor
    also gets one_minus_cos = |a/|a| - b/|b||^2 / 2 in float64, which has no cancellation near cos = 1."""
    tensors, agree_w, total_w = {}, 0.0, 0.0
    for n in names:
        r = ref[n].double()
        g = grads[n].to(r.device).double()
        same = torch.sign(g) == torch.sign(r)
        w = r.abs()
        tensors[n] = dict(cos=float((g * r).sum() / (g.norm() * r.norm()).clamp(min=1e-300)),
                          rel_l2=float((g - r).norm() / r.norm().clamp(min=1e-300)),
                          sign_agree=float(same.double().mean()),
                          sign_agree_weighted=float((w * same).sum() / w.sum().clamp(min=1e-300)))
        if exact:
            gu, ru = g / g.norm().clamp(min=1e-300), r / r.norm().clamp(min=1e-300)
            tensors[n]["one_minus_cos"] = float(((gu - ru) ** 2).sum() / 2)
        agree_w += float((w * same).sum())
        total_w += float(w.sum())
    return tensors, agree_w / max(total_w, 1e-300)


def grad_check(model, ilm, names, ids, labels, fp_ref=None, int_grads=None):
    """Integer gradients against autograd; fp_ref = fp_grads(...) computed earlier (e.g. before the float
    model was released) or None to compute it now. A dict passed as int_grads receives the integer
    gradients (float64), for further comparisons."""
    loss, ref = fp_ref or fp_grads(model, names, ids, labels)
    iloss, grads = ilm.loss_and_grads(ids, labels)
    if int_grads is not None:
        int_grads.update(grads)
    tensors, weighted = grad_compare(grads, ref, names)
    return dict(fp_loss=float(loss), int_loss=float(iloss), tensors=tensors, sign_agree_weighted_all=weighted)


def grad_table(check):
    """{layer.kind: [cos, weighted sign agreement, plain sign agreement, rel L2]}"""
    out = {}
    for n, v in check["tensors"].items():
        m = re.search(r"\.layers\.(\d+)\..*?(\w+)_proj\.weight$", n)
        key = f"{m[1]}.{m[2]}" if m else n
        out[key] = [round(v["cos"], 6), round(v["sign_agree_weighted"], 4), round(v["sign_agree"], 4),
                    round(v["rel_l2"], 5)]
    return out


# ----------------------------------------------------------------------------- the comparison of the two arms
def code_compare(a, b, fracs, extra, base=None):
    """a, b: {name: float32 tensor} on the 2^-(F+extra) grid. Share of identical codes and histogram of a - b;
    with `base` (the untrained tensors) also the share identical among the codes that moved in a or b."""
    total = same = moved = moved_a = moved_b = 0
    hist = {}
    for n in a:
        s = 2.0 ** (fracs[n] + extra)
        d = (torch.round(a[n].double() * s) - torch.round(b[n].double().to(a[n].device) * s)).to(torch.int64)
        if base is not None:
            bn = base[n].double().to(a[n].device)
            ma, mb = a[n].double() != bn, b[n].double().to(a[n].device) != bn
            moved, moved_a, moved_b = moved + int((ma | mb).sum()), moved_a + int(ma.sum()), moved_b + int(mb.sum())
        total += d.numel()
        same += int((d == 0).sum())
        dc = d.clamp(-6, 6)
        vals, counts = torch.unique(dc, return_counts=True)
        for v, c in zip(vals.tolist(), counts.tolist()):
            key = str(v) if abs(v) < 6 else ("<=-6" if v < 0 else ">=6")
            hist[key] = hist.get(key, 0) + c
    order = sorted(hist, key=lambda k: -7 if k == "<=-6" else 7 if k == ">=6" else int(k))
    out = dict(total=total, identical=same, identical_share=same / max(total, 1), hist={k: hist[k] for k in order})
    if base is not None:
        out.update(moved_first=moved_a, moved_second=moved_b, moved_either=moved, identical_of_moved=moved - (total - same),
                   identical_share_of_moved=(moved - (total - same)) / moved if moved else None)
    return out


def compare_arms(args, ctx, names, fp_res, int_res, ilm, noise_floor):
    """Exported copies: answers of (trained by) x (forward), first-answer logits, codes."""
    fracs, model = ctx["fracs"], ctx["model"]
    fp_exp = exported(fp_res["state"], fracs, args.extra_bits)
    int_exp = int_res["exported_state"]
    params = dict(model.named_parameters())                  # run_fp restored the untrained weights
    base = {n: params[n].detach() for n in names}
    out = dict(codes_master=code_compare(int_res["state"], fp_res["state"], fracs, args.extra_bits, base),
               codes_exported=code_compare(int_exp, fp_exp, fracs, 0, base), noise_floor_untrained=noise_floor)
    print(json.dumps({"codes_master": out["codes_master"], "codes_exported": out["codes_exported"]}), flush=True)
    combos, logits = {}, {}
    for trained_by, state in (("int", int_exp), ("fp", fp_exp)):
        old = swap_in(model, state)
        t0 = time.perf_counter()
        combos[f"{trained_by}-trained/fp-forward"] = score(ctx["tok"], answer_all(ctx, fp_generator(ctx)), ctx["base"])
        logits[f"{trained_by}/fp"] = first_answer_logits_fp(ctx)
        swap_in(model, old)
        ilm.set_trained(state)
        combos[f"{trained_by}-trained/int-forward"] = score(ctx["tok"], answer_all(ctx, int_generator(ctx, ilm)),
                                                            ctx["base"])
        logits[f"{trained_by}/int"] = first_answer_logits_int(ctx, ilm)
        print(json.dumps({trained_by: {k: brief(v) for k, v in combos.items() if k.startswith(trained_by)},
                          "seconds": round(time.perf_counter() - t0, 1)}), flush=True)
    out["answers"] = combos
    out["logits"] = {
        "int-trained/int-forward vs fp-trained/fp-forward": logit_compare(logits["int/int"], logits["fp/fp"]),
        "int-trained: int-forward vs fp-forward": logit_compare(logits["int/int"], logits["int/fp"]),
        "fp-trained: int-forward vs fp-forward": logit_compare(logits["fp/int"], logits["fp/fp"]),
        "fp-forward: int-trained vs fp-trained": logit_compare(logits["int/fp"], logits["fp/fp"])}
    print(json.dumps({"logits": out["logits"], "noise_floor": noise_floor}), flush=True)
    out["exported_sha256"] = dict(int=state_sha(int_exp), fp=state_sha(fp_exp))
    out["_states"] = dict(int=int_exp, fp=fp_exp)
    return out


def determinism(args, ctx, names, gemms, steps):
    out = []
    for g in gemms:
        t0 = time.perf_counter()
        try:
            res, ilm = run_int(args, ctx, names, gemm=g, steps=steps, quiet=True)
            out.append(dict(gemm=g, steps=steps, sha256=res["sha256"], seconds_per_step=round(res["seconds_per_step"], 3),
                            losses=[round(h["loss"], 4) for h in res["history"]], cache_shifts_max=res["cache_shifts_max"]))
            del ilm, res
        except Exception as e:  # noqa: BLE001
            out.append(dict(gemm=g, steps=steps, error=f"{type(e).__name__}: {e}"))
        out[-1]["seconds"] = round(time.perf_counter() - t0, 1)
        torch.cuda.empty_cache()
        print(json.dumps({"determinism": out[-1]}), flush=True)
    shas = {r.get("sha256") for r in out if "sha256" in r}
    return dict(runs=out, all_equal=len(shas) == 1 and all("sha256" in r for r in out))


# ----------------------------------------------------------------------------- reporting
def summary_row(name, args, names, numel, arm, res, need_heldout):
    hist = [h for h in res["history"] if "edit_train" in h]
    first = next((h for h in hist if passes(h, need_heldout)), None)
    row = dict(run=name, arm=arm, train=args.train, tensors=len(names), weights=numel, extra_bits=args.extra_bits,
               lr_codes=args.lr_codes, deadzone_q8=args.deadzone_q8, steps=args.steps,
               seconds_per_step=round(res["seconds_per_step"], 4),
               losses=[round(h["loss"], 3) for h in res["history"]],
               first_pass_step=first["step"] if first else None,
               first_pass_control_same=first["control_same"] if first else None,
               first_pass_preserve_same=first["preserve_same"] if first else None,
               moved=[h["moved"] for h in res["history"]],
               curve_fields=["step", "loss", "edit_train", "edit_heldout", "control_same", "preserve_same",
                             "codes_changed", "control_changed", "control_facts", "control_facts_applicable",
                             "capitals_kept", "facts_lost"],
               curve=[[h["step"], round(h["loss"], 2), h["edit_train"], h["edit_heldout"], h["control_same"],
                       h["preserve_same"], h.get("codes_changed"), h["changed"]["control_heldout"],
                       h.get("control_facts"), h.get("control_facts_applicable"), h.get("capitals_kept"),
                       h.get("facts_control_heldout", {}).get("lost")] for h in hist])
    if args.extra_bits > 0 and arm == "fp":
        row["exported_curve"] = [[h["step"], h["exported"]["edit_train"], h["exported"]["edit_heldout"],
                                  h["exported"]["control_same"], h["exported"]["preserve_same"],
                                  h["exported"]["changed"]["control_heldout"]] for h in hist]
        efirst = next((h for h in hist if passes(h["exported"], need_heldout)), None)
        row["exported_first_pass_step"] = efirst["step"] if efirst else None
        row["exported_first_pass_control_same"] = efirst["exported"]["control_same"] if efirst else None
    return row


def md_table(ctx, columns):
    """columns: {header: {list: [texts]}}"""
    lines = []
    base_texts = ctx["base_texts"]
    for k in LISTS:
        heads = ["prompt", "base"] + list(columns)
        lines.append(f"\n### {k}\n\n| " + " | ".join(heads) + " |\n|" + "---|" * len(heads))
        for i, q in enumerate(ctx["questions"][k]):
            cells = [q, base_texts[k][i]] + [columns[c][k][i] for c in columns]
            lines.append("| " + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in cells) + " |")
    return lines


def write_answers(path, ctx, runs):
    lines = [f"# Answers\n\nModel: `{ctx['model_name']}`, format `{ctx['pr'].fmt}`, greedy, "
             f"{ctx['max_new']} new tokens.\n"]
    for run in runs:
        if "compare" in run:
            cmp = run["compare"]
            lines.append(f"\n## {run['name']}: exported copies, (trained by) x (forward)\n")
            for k, s in cmp["answers"].items():
                n = {q: len(v) for q, v in ctx["questions"].items()}
                extra = ""
                if "control_facts" in s:
                    extra += f", control facts kept {s['control_facts']}/{s['control_facts_applicable']}"
                if "edit_test" in s:
                    ft = s.get("facts_control_test", {})
                    extra += (f"; test: edit {s['edit_test']}/{n['edit_test']}, controls unchanged "
                              f"{s['control_test_same']}/{n['control_test']}, facts kept {ft.get('kept')}/{ft.get('applicable')}")
                lines.append(f"- {k}: edit {s['edit_train']}/{n['edit_train']}, held-out {s['edit_heldout']}/{n['edit_heldout']}, "
                             f"controls unchanged {s['control_same']}/{n['control_heldout']}, preserve unchanged "
                             f"{s['preserve_same']}/{n['preserve_train']}{extra}")
            lines += md_table(ctx, {k: s["texts"] for k, s in cmp["answers"].items()})
            continue
        for arm, res in run["arms"].items():
            evals = [h for h in res["history"] if "texts" in h]
            if not evals:
                continue
            last = evals[-1]
            lines.append(f"\n## {run['name']} / {arm}: `--train {run['args']['train']}` step {last['step']}, "
                         f"loss {last['loss']:.3f}; edit {last['edit_train']}/6, held-out {last['edit_heldout']}/5, "
                         f"controls unchanged {last['control_same']}/10, preserve unchanged {last['preserve_same']}/"
                         f"{len(ctx['questions']['preserve_train'])}, control facts kept {last.get('control_facts')}/"
                         f"{last.get('control_facts_applicable')}\n")
            cols = {"trained": last["texts"]}
            if "exported" in last:
                cols["exported"] = last["exported"]["texts"]
            lines += md_table(ctx, cols)
    path.write_text("\n".join(lines) + "\n")


def strip_heavy(obj):
    """Without the tensors and token lists a result carries; a text entry of the same name stays (the
    recorded --state argument)."""
    if isinstance(obj, dict):
        return {k: strip_heavy(v) for k, v in obj.items()
                if k not in ("state", "exported_state", "tokens", "_states") or isinstance(v, str)}
    if isinstance(obj, list):
        return [strip_heavy(v) for v in obj]
    return obj


# ----------------------------------------------------------------------------- text mode
CODE_SAMPLE = ["model.layers.0.self_attn.q_proj.weight", "model.layers.10.mlp.gate_proj.weight",
               "model.layers.21.mlp.down_proj.weight", "model.layers.21.self_attn.o_proj.weight"]


def text_stream(tok, path, need):
    """Raw tokenisation of a UTF-8 text with one BOS at the start, no chat format."""
    text = Path(path).read_text(encoding="utf-8")
    ids = [tok.bos_token_id] + tok.encode(text, add_special_tokens=False)
    if len(ids) < need:
        raise SystemExit(f"--text: {len(ids)} tokens, need {need}")
    return ids, len(text.encode("utf-8"))


def run_text(args):
    """Ordinary next-token training on consecutive windows of a text, one arm per process. Step s trains on
    windows (s-1)*W .. s*W-1 from the start of the stream; the held-out set is the last W windows, never
    trained. Losses are the mean per predicted token (W * (L - 1) predictions per batch)."""
    model, tok = intft.load_model(args.model, args.device)
    fracs = intft.snap_to_grid(model)
    names = select_names(args.train, [n for n, _ in model.named_parameters()], model.config.num_hidden_layers)
    W, L = args.windows, args.window_len
    stream, nbytes = text_stream(tok, args.text, (args.steps + 1) * W * L)
    dev = args.device
    batch = lambda s: torch.tensor(stream[(s - 1) * W * L:s * W * L], device=dev).view(W, L)
    held = torch.tensor(stream[-W * L:], device=dev).view(W, L)
    npred = W * (L - 1)
    params = dict(model.named_parameters())
    numel = sum(params[n].numel() for n in names)
    info = dict(model=args.model.name, arm=args.arm, train=args.train, matrices=len(names), weights=numel,
                extra_bits=args.extra_bits, lr_codes=args.lr_codes, deadzone_q8=args.deadzone_q8, windows=W,
                window_len=L, steps=args.steps, tokens_per_step=W * L, predicted_per_step=npred,
                text_bytes=nbytes, text_sha256=hashlib.sha256(Path(args.text).read_bytes()).hexdigest(),
                text_tokens=len(stream), trained_tokens=args.steps * W * L, heldout_first_token=len(stream) - W * L,
                torch=torch.__version__, device=torch.cuda.get_device_name())
    print(json.dumps(info), flush=True)
    rows = torch.tensor([b * L + t for b in range(W) for t in range(L - 1)], device=dev)
    tgt = held[:, 1:].reshape(-1)
    torch.cuda.reset_peak_memory_stats()
    if args.arm == "fp":
        trained = {n: params[n] for n in names}
        for p in trained.values():
            p.requires_grad_(True)
        opt = GridLion(trained, fracs, args.extra_bits, parse_betas(args.betas))

        def heldout():
            with torch.no_grad():
                return fp_loss(model, held, held).item() / npred

        def step(ids):
            loss = fp_loss(model, ids, ids)
            loss.backward()
            return loss.item() / npred, opt.step(args.lr_codes, args.deadzone_q8)

        def codes(n):
            return torch.round(params[n].detach().double() * 2.0 ** (fracs[n] + args.extra_bits)).to(torch.int32)
    else:
        ilm = intft.IntLM(model, fracs, names, gemm=args.gemm, extra_bits=args.extra_bits, state=parse_state(args.state),
                          betas=parse_betas(args.betas), **core_options(args))
        info["core_options"] = core_options(args)
        profiles = []
        if args.profile:
            intft.core.set_profile(True)
        if args.release_float:                                      # the integer copy is all this arm needs
            for prm in model.parameters():
                prm.data = torch.empty(0, device=prm.device)
            del params
            torch.cuda.empty_cache()
            info["peak_gpu_gib_with_float"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            torch.cuda.reset_peak_memory_stats()                    # peak_gpu_gib: training after the release

        def heldout():
            z = ilm.logits(held, rows)
            return float((torch.logsumexp(z, -1) - z.gather(1, tgt[:, None]).squeeze(1)).sum()) / npred

        def step(ids):
            r = ilm.train_step(ids, ids, lr_codes=args.lr_codes, deadzone_q8=args.deadzone_q8)
            info["cache_shifts_max"] = max(info.get("cache_shifts_max", 0), int(r.get("cache_shifts", 0)))
            if args.profile:
                profiles.append(r.get("profile", {}))
            return r["loss"] / npred, r["moved"]

        def codes(n):
            return ilm.trained[n].codes().to(torch.int32)
    every = args.eval_every or args.steps
    history, held_rows, secs = [], [dict(step=0, loss=heldout())], []
    print(json.dumps({"heldout": held_rows[-1]}), flush=True)
    for s in range(1, args.steps + 1):
        ids = batch(s)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss, moved = step(ids)
        torch.cuda.synchronize()
        secs.append(time.perf_counter() - t0)
        history.append(dict(step=s, loss=loss, moved=int(moved), seconds=round(secs[-1], 3)))
        print(json.dumps(history[-1]), flush=True)
        if s % every == 0 or s == args.steps:
            held_rows.append(dict(step=s, loss=heldout()))
            print(json.dumps({"heldout": held_rows[-1]}), flush=True)
    sps = sum(secs[1:]) / max(1, len(secs) - 1)
    info.update(history=history, heldout=held_rows, seconds_per_step=round(sps, 4),
                first_step_seconds=round(secs[0], 3), tokens_per_second=round(W * L / sps, 1),
                peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
    if args.arm == "int":
        info.update(sha256=ilm.sha256(), describe=ilm.describe())
        if args.profile:
            intft.core.set_profile(False)
            info["profile"] = mean_profile(profiles[1:], secs[1:])                # steps 2..N
            print(json.dumps({"profile": info["profile"]}), flush=True)
    if args.save_codes:
        args.save_codes.mkdir(parents=True, exist_ok=True)
        sample = {n: codes(n).cpu() for n in CODE_SAMPLE if n in names}
        torch.save(sample, args.save_codes / f"codes.{args.arm}.pt")
        info["saved_codes"] = sorted(sample)
    (args.out / f"text.{args.arm}.json").write_text(json.dumps(info, indent=1) + "\n")


# ----------------------------------------------------------------------------- setup and main
def setup(model_path, fmt, data_path, max_new, device="cuda", batch_rows=0):
    """Load and snap the model, encode the prompts, make the base answers and the training batch."""
    t0 = time.perf_counter()
    model, tok = intft.load_model(model_path, device)
    load_seconds = time.perf_counter() - t0
    fracs = intft.snap_to_grid(model)
    pr = Prompter(tok, model.config, model_path, fmt)
    data = json.loads(Path(data_path).read_text())
    questions = {"edit_train": [q for q, _ in data["edit_train"]], "edit_heldout": data["edit_heldout"],
                 "preserve_train": data["preserve_train"], "control_heldout": data["control_heldout"]}
    questions.update({k: data[k] for k in TEST_LISTS if k in LISTS})
    FACT_KEYS.clear()
    FACT_KEYS.update({k: v for k, v in data.get("control_keys", {}).items() if k in LISTS})
    EDIT.clear()
    if "edit_keys" in data:
        EDIT.update(data["edit_keys"], n_train=len(data["edit_train"]))
    prompts = {k: [pr.prompt(q) for q in v] for k, v in questions.items()}
    ctx = dict(model=model, tok=tok, fracs=fracs, pr=pr, prompts=prompts, questions=questions, device=device,
               model_name=Path(model_path).name, max_new=max_new, names=[n for n, _ in model.named_parameters()],
               load_seconds=load_seconds, data=data)
    t0 = time.perf_counter()
    base = answer_all(ctx, fp_generator(ctx))
    ctx["base_seconds"] = time.perf_counter() - t0
    ctx["base"] = base
    items = [(prompts["edit_train"][i], pr.answer(q, a)) for i, (q, a) in enumerate(data["edit_train"])]
    items += [(prompts["preserve_train"][i], base["preserve_train"][i]) for i in range(len(prompts["preserve_train"]))]
    if batch_rows:
        items = items[:batch_rows]
    ctx["items"] = items
    ctx["batch"] = build_batch(items, pr.pad, device)
    ctx["n_edit_rows"] = min(len(items), len(data["edit_train"]))
    ctx["p_base"] = label_probs(model, *ctx["batch"])               # untrained float model, for --tau-keep
    ctx["base_texts"] = {k: [tok.decode(a, skip_special_tokens=True).strip() for a in base[k]] for k in LISTS}
    print(f"loaded {model_path} in {load_seconds:.1f}s; format {pr.fmt}; fractions {intft.fraction_summary(fracs)}; "
          f"batch {tuple(ctx['batch'][0].shape)}, {int((ctx['batch'][1] != -100).sum())} answer tokens; "
          f"base answers in {ctx['base_seconds']:.1f}s", flush=True)
    for k in LISTS:
        for q, t in zip(questions[k], ctx["base_texts"][k]):
            print(f"  [{k}] {q} -> {t!r}", flush=True)
    return ctx


def make_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "data" / "capital_edit.json")
    p.add_argument("--format", default="auto", choices=["auto", "template", "zephyr", "qa"])
    p.add_argument("--train", default="mlp@20")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--lr-codes", type=int, default=1)
    p.add_argument("--extra-bits", type=int, default=0)
    p.add_argument("--deadzone-q8", type=int, default=0)
    p.add_argument("--arm", default="fp", choices=["fp", "int", "both"])
    p.add_argument("--gemm", default="int8")
    p.add_argument("--eval-every", type=int, default=2, help="FP arm: evaluate every N steps (0: never)")
    p.add_argument("--max-new", type=int, default=24)
    p.add_argument("--need-heldout", type=int, default=4, help="edit_heldout hits required for a pass")
    p.add_argument("--name", default=None, help="run label (default: from the arguments)")
    p.add_argument("--sweep", type=Path, help="file with one run per line (arguments that override these)")
    p.add_argument("--grad-check", action="store_true", help="int arm: compare gradients with autograd at step 0")
    p.add_argument("--determinism", default="", help="int arm: comma list of product backends to retrain with "
                                                     "and compare sha256 of the trained codes, e.g. int8,crt,f64")
    p.add_argument("--determinism-steps", type=int, default=0, help="steps for --determinism (0: --steps)")
    p.add_argument("--save-trained", type=Path, metavar="DIR",
                   help="write the trained tensors per run and arm, master and exported copies (safetensors), to DIR")
    p.add_argument("--save-master-only", action="store_true", help="with --save-trained: write the master copies "
                   "only (DIR/NAME.ARM.master.safetensors; with --extra-bits 0 the exported copy holds the same codes)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-rows", type=int, default=0, help="train on the first N batch rows only (0: all), "
                   "e.g. when the full batch does not fit in GPU memory")
    p.add_argument("--test", action="store_true", help="also evaluate edit_test and control_test (final runs only)")
    p.add_argument("--state", default="", help="integer arm: narrow training state, e.g. act=32,delta=16,grad=8,mom=32 "
                   "(default: the wide int64 state)")
    p.add_argument("--betas", default="58982,64881", help="Lion betas B1,B2 in 1/65536 for both arms; 0,0: no momentum")
    p.add_argument("--tau-edit", type=float, default=None, help="gated loss: an edit token counts while its probability "
                   "is below this")
    p.add_argument("--tau-keep", type=float, default=0.9, help="gated loss: a preserve token counts while its "
                   "probability is below min(tau-edit, this * its untrained probability)")
    p.add_argument("--text", type=Path, help="text mode: next-token training on this plain UTF-8 text, one arm "
                   "(--arm fp or int); --eval-every sets the held-out evaluations")
    p.add_argument("--windows", type=int, default=8, help="text mode: windows per batch and in the held-out set")
    p.add_argument("--window-len", type=int, default=96, help="text mode: tokens per window")
    p.add_argument("--release-float", action="store_true", help="integer arm (text mode, or edit mode with one --arm int run): free the float model "
                   "once the integer copy is built")
    p.add_argument("--save-gate", type=Path, metavar="FILE", help="gated loss, integer arm: write the active-token "
                   "mask of every step (torch list of bool tensors, answer tokens in label order)")
    p.add_argument("--replay-gate", type=Path, metavar="FILE", help="gated loss, float arm: use these masks "
                   "(from --save-gate) instead of its own decisions; logs where its own would differ")
    p.add_argument("--fp-dtype", default="float32", choices=["float32", "float64", "float64x"], help="float arm "
                   "precision, one per process, --arm fp only (float64: model.double() as transformers runs it, "
                   "rotary tables and norms in float32, the float-against-float control; float64x: model.double() "
                   "with exact float64 rotary tables and float64 norms, tools/check_core.py's fp64xn)")
    p.add_argument("--max-logit-gap", type=float, default=0.05, help="refuse to train the integer arm when the "
                   "untrained integer and float first-answer logits differ by more than this")
    p.add_argument("--save-codes", type=Path, metavar="DIR", help="text mode: write four sample matrices' master codes "
                   "(int32) to DIR/codes.ARM.pt for the arm comparison")
    add_core_flags(p)
    return p


def main():
    global LISTS
    parser = make_parser()
    args = parser.parse_args()
    if args.test and args.sweep:
        raise SystemExit("--test is for final runs only; the test lists must not influence a sweep")
    if args.test:
        LISTS = LISTS + tuple(k for k in TEST_LISTS if k in json.loads(args.data.read_text()))
    set_precision()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.text:
        if args.arm == "both":
            raise SystemExit("--text runs one arm per process: --arm fp or --arm int")
        if args.fp_dtype != "float32":
            raise SystemExit("--fp-dtype: not available with --text (the text run's float arm is float32)")
        return run_text(args)
    started = time.time()
    ctx = setup(args.model, args.format, args.data, args.max_new, args.device, args.batch_rows)
    model, tok, fracs, pr = ctx["model"], ctx["tok"], ctx["fracs"], ctx["pr"]
    layers = model.config.num_hidden_layers
    if args.sweep:
        lines = [ln.split("#")[0].strip() for ln in args.sweep.read_text().splitlines()]
        run_args = [parser.parse_args(sys.argv[1:] + shlex.split(ln)) for ln in lines if ln]
    else:
        run_args = [args]
    if any(ra.fp_dtype != args.fp_dtype or (ra.fp_dtype != "float32" and ra.arm != "fp") for ra in run_args):
        raise SystemExit(f"--fp-dtype {args.fp_dtype}: one float precision per process, --arm fp only "
                         "(give --fp-dtype on the command line, not in a --sweep line)")
    float64x = None
    if args.fp_dtype != "float32":                  # after setup: base answers and p_base come from float32
        model.double()
        if args.fp_dtype == "float64x":
            float64x = exact_float64(model)
            print(json.dumps({"float64x": float64x}), flush=True)
    params = dict(model.named_parameters())
    results = dict(model=str(args.model.name), format=pr.fmt, prompt_example=pr.text(ctx["questions"]["edit_train"][0]),
                   prompt_ids_example=ctx["prompts"]["edit_train"][0], eos_ids=pr.eos_ids, stop=pr.stop,
                   torch=torch.__version__, device=torch.cuda.get_device_name(), load_seconds=ctx["load_seconds"],
                   base_generation_seconds=ctx["base_seconds"], fractions=intft.fraction_summary(fracs),
                   base_answers=ctx["base_texts"], fp_dtype=args.fp_dtype,
                   **({"float64x": float64x} if float64x else {}),
                   batch=dict(shape=list(ctx["batch"][0].shape), answer_tokens=int((ctx["batch"][1] != -100).sum()),
                              edit_targets=[tok.decode(a) for _, a in ctx["items"][:len(ctx["data"]["edit_train"])]]),
                   runs=[], summary=[])
    runs = []

    def save():
        results["runs"] = strip_heavy(runs)
        results["seconds"] = round(time.time() - started, 1)
        results["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        (args.out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
        write_answers(args.out / "answers.md", ctx, runs)

    for i, ra in enumerate(run_args):
        sel = select_names(ra.train, ctx["names"], layers)
        numel = sum(params[n].numel() for n in sel)
        name = ra.name or (f"{ra.train}_s{ra.steps}_lr{ra.lr_codes}_x{ra.extra_bits}_dz{ra.deadzone_q8}")
        print(f"=== run {i + 1}/{len(run_args)} {name}: {len(sel)} tensors, {numel} weights", flush=True)
        run = dict(name=name, args={k: str(v) for k, v in vars(ra).items()}, tensors=sel, weights=numel, arms={})
        ctx["tau"] = None if ra.tau_edit is None else make_tau(ctx, ra.tau_edit, ra.tau_keep)
        runs.append(run)
        fp_res = int_res = ilm = None
        noise = None
        if args.release_float and not args.text and (ra.arm != "int" or ra.determinism or len(run_args) > 1):
            raise SystemExit("--release-float: one run with --arm int only (the float weights are freed)")
        if ra.arm in ("both", "int") and intft.IntLM is not None:
            # noise floor: untrained model, integer forward against float forward; also the layout guard
            probe = intft.IntLM(model, fracs, sel, gemm=ra.gemm, extra_bits=ra.extra_bits, **core_options(ra))
            noise = logit_compare(first_answer_logits_int(ctx, probe), first_answer_logits_fp(ctx))
            run["noise_floor_untrained"] = noise
            print(json.dumps({"noise_floor_untrained": noise}), flush=True)
            del probe
            torch.cuda.empty_cache()
            if noise["max_abs_diff"] > ra.max_logit_gap:
                raise SystemExit(f"untrained integer and float first-answer logits differ by {noise['max_abs_diff']:.4f} "
                                 f"> {ra.max_logit_gap}: the integer model does not match this layout")
        if ra.arm in ("fp", "both"):
            fp_res = run_fp(ra, ctx, sel)
            fp_res["sha256_master"] = state_sha(fp_res["state"])
            run["arms"]["fp"] = fp_res
            results["summary"].append(summary_row(name, ra, sel, numel, "fp", fp_res, ra.need_heldout))
            save()
        if ra.arm in ("int", "both"):
            det_steps = ra.determinism_steps or ra.steps
            try:
                int_res, ilm = run_int(ra, ctx, sel, sha_at={det_steps})
            except Exception as e:  # noqa: BLE001  (a sweep records the failure and goes on with the next run)
                if len(run_args) == 1:
                    raise
                run["error"] = f"{type(e).__name__}: {e}"
                print(json.dumps({"error": run["error"]}), flush=True)
                torch.cuda.empty_cache()
                save()
                continue
            run["arms"]["int"] = int_res
            results["summary"].append(dict(run=name, arm="int", train=ra.train, weights=numel, gemm=ra.gemm,
                                           extra_bits=ra.extra_bits, steps=ra.steps,
                                           seconds_per_step=round(int_res["seconds_per_step"], 4),
                                           losses=[round(h["loss"], 3) for h in int_res["history"]]))
            save()
            if ra.arm == "int":
                s = score(tok, answer_all(ctx, int_generator(ctx, ilm)), ctx["base"])
                if ra.extra_bits:
                    ilm.set_trained(int_res["exported_state"])
                    run["int_exported_int_forward"] = score(tok, answer_all(ctx, int_generator(ctx, ilm)), ctx["base"])
                int_res["history"][-1].update(s)
            save()
        if fp_res is not None and int_res is not None:
            run["compare"] = compare_arms(ra, ctx, sel, fp_res, int_res, ilm, noise)
            save()
        if ra.determinism and ilm is not None:
            det_steps = ra.determinism_steps or ra.steps
            del ilm
            ilm = None
            torch.cuda.empty_cache()
            det = determinism(ra, ctx, sel, ra.determinism.split(","), det_steps)
            sha = int_res["sha_at"].get(det_steps)
            if sha is None and int_res.get("confirm_ok"):          # ended by itself: the final codes are the codes
                sha = int_res["sha256"]
            det["main_run"] = dict(gemm=ra.gemm, steps=det_steps, sha256=sha, steps_to_end=int_res.get("steps_to_end"))
            det["all_equal_with_main"] = det["all_equal"] and det["runs"][0].get("sha256") == det["main_run"]["sha256"]
            run["determinism"] = det
            save()
        if ra.save_trained:
            import safetensors.torch
            for arm, res in run["arms"].items():
                args.save_trained.mkdir(parents=True, exist_ok=True)
                base = args.save_trained / re.sub(r"[^A-Za-z0-9_.-]", "_", name)
                kinds = (("master", res["state"]),)
                if not ra.save_master_only:
                    kinds += (("exported", res.get("exported_state") or exported(res["state"], ctx["fracs"], ra.extra_bits)),)
                for kind, st in kinds:
                    safetensors.torch.save_file({n: t.contiguous().cpu() for n, t in st.items()},
                                                f"{base}.{arm}.{kind}.safetensors")
        for res in run["arms"].values():
            res.pop("state", None)
            res.pop("exported_state", None)
        if "compare" in run:
            run["compare"].pop("_states", None)
        ilm = None
        torch.cuda.empty_cache()
        save()
    print("=== summary")
    for row in results["summary"]:
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
