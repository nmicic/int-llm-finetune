"""The exact float64 reference (finetune.py --fp-dtype float64x), built in this one place.

model.double() alone leaves float32 in three places of a transformers model: the rotary tables (inv_freq is
computed in float32, and the module forms cos and sin from it), the norms (RMSNorm casts its input to float32)
and the softmax of eager attention. exact_float64 replaces the first two and refuses the third, so the
reference is float64 throughout.

  exact_rotary(model)   exact float64 rotary tables; returns (undo, info)
  float64_norms(model)  every norm in its input's dtype; returns (undo, info)
  exact_float64(model)  on a model already converted with model.double(): refuses eager attention, then both
                        patches; returns dict(rotary=..., norms=..., attention=...), the record finetune.py writes
  lean_float64(model, trained, logits)
                        the same reference with less memory (finetune.py --fp-lean): on the float32 model, every
                        frozen torch.nn.Linear keeps its float32 weight and bias and converts them to float64
                        (exactly) where they are used, refusing an input that is not float64; everything else is
                        converted as model.double() converts it; then exact_float64; then lean_checks. Returns its
                        record (reference LEAN)

Each raises Unsupported where the model cannot get its part; the message is the reason, and nothing it patched
stays patched (lean_float64 leaves the model partly converted: its caller stops the run). Unsupported is a
NotImplementedError, so a caller that catches that keeps working.

The record's names of the two forms of float64x (finetune.py writes them as `reference`, next to fp_dtype). Both
say what float64x is; they differ in how the frozen projection weights are stored, and both compute the same float64
products (GPU check (e) of tests/tools/flags/README.md compares the lean form's trained hash with the full form's):
"""
FULL = ("float64x: float64 arithmetic throughout, the rotary tables computed exactly and the norms in float64; "
        "every weight stored as float64")
LEAN = ("float64x: float64 arithmetic throughout, the rotary tables computed exactly and the norms in float64; "
        "the frozen projection weights stored as float32 and converted to float64, exactly, where they are used")
from decimal import Decimal

import torch
import torch.nn.functional as F


class Unsupported(NotImplementedError):
    """The model cannot get the exact float64 reference. str() is the reason; `part` is what failed:
    "attention", "rotary" or "norms"; for lean_float64 also "dtype", "parameters", "modules" or "logits"."""

    def __init__(self, reason, part):
        super().__init__(reason)
        self.part = part


def exact_rotary(model):
    """Give model.model.rotary_emb exact float64 tables: inv_freq = 1 / theta^(2i/dim) computed in float64
    from the config (dim: the rotary dimension the module uses), and a forward that forms position * inv_freq,
    cos and sin in float64 (times attention_scaling) and returns them in the activations' dtype, so a double
    model never sees a float32 table. Llama, Qwen2, Qwen3, Phi-3 and OLMo share this module (OLMo's returns
    float32 without the cast; the patched one casts to the activations' dtype). Returns (undo, info); raises
    Unsupported, before changing anything, where the module differs."""
    rot = getattr(getattr(model, "model", None), "rotary_emb", None)
    cls = type(rot).__name__
    if rot is None or not torch.is_tensor(getattr(rot, "inv_freq", None)) or not hasattr(rot, "attention_scaling"):
        raise Unsupported(f"{type(model).__name__}: no model.model.rotary_emb with inv_freq and attention_scaling",
                          "rotary")
    if getattr(rot, "rope_type", "default") != "default":
        raise Unsupported(f"{cls}: rope type {rot.rope_type!r}; only the default rope type is patched", "rotary")
    cfg = model.config
    head = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    dim = int(head * getattr(cfg, "partial_rotary_factor", 1.0))
    if 2 * rot.inv_freq.numel() != dim:
        raise Unsupported(f"{cls}: inv_freq has {rot.inv_freq.numel()} entries, the config gives dim {dim}", "rotary")
    theta, old, scale = float(cfg.rope_theta), rot.inv_freq, rot.attention_scaling
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    exact = torch.tensor([float(1 / Decimal(repr(theta)) ** (Decimal(k) / Decimal(dim))) for k in range(0, dim, 2)],
                         dtype=torch.float64)
    info = dict(covered=True, rotary_class=cls, dim=dim, theta=theta, attention_scaling=scale,
                inv_freq_max_rel_diff_transformers=float(((old.double().cpu() - inv) / inv).abs().max()),
                inv_freq_max_rel_err_decimal=float(((inv - exact) / inv).abs().max()))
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
    model the result is the same computation. Returns (undo, info). Raises Unsupported, after undoing its
    patches, where another module has Norm in its class name or no module was patched."""
    done, other = [], set()
    for mod in model.modules():
        cls = type(mod).__name__
        if (cls.endswith("RMSNorm") and hasattr(mod, "variance_epsilon")
                and torch.is_tensor(getattr(mod, "weight", None))):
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
    if other or not done:
        undo()
        raise Unsupported(f"norms not computed in float64: patched {classes}, not patched {sorted(other)}", "norms")
    return undo, dict(classes=classes, modules=len(done), not_patched=sorted(other))


def exact_float64(model):
    """The reference of --fp-dtype float64x on a model already converted with model.double(): exact float64 rotary
    tables (exact_rotary) and every norm in float64 (float64_norms). Raises Unsupported, leaving the model as it
    was, where the model uses transformers' eager attention (its softmax is computed in float32;
    intft.load_model asks for sdpa) or where the rotary module or a norm cannot be patched, rather than give a
    partly float32 reference. Returns the patch info."""
    attention = getattr(model.config, "_attn_implementation", None)
    if attention == "eager":
        raise Unsupported("the model runs eager attention, whose softmax is float32", "attention")
    undo_rotary, rotary = exact_rotary(model)
    try:
        _, norms = float64_norms(model)
    except Unsupported:
        undo_rotary()
        raise
    return dict(rotary=rotary, norms=norms, attention=attention)


def _cast_at_use(name, mod):
    """The forward of the frozen torch.nn.Linear `name` kept in float32: F.linear with its weight and bias converted
    to float64 for this call (exact: every float32 is a float64; the copy is freed after the call, or kept by
    autograd where the input needs a gradient, as a stored float64 weight would be used). An input that is not
    float64 is refused (TypeError naming the module and the dtype): the reference never computes a product in
    another precision, and a mixed call would otherwise be PyTorch's dtype error without the module's name."""
    def forward(x):
        if x.dtype != torch.float64:
            raise TypeError(f"{name}: the lean float64 reference (frozen Linear kept in float32) takes a float64 "
                            f"input, got {x.dtype}")
        bias = mod.bias
        return F.linear(x, mod.weight.to(torch.float64), None if bias is None else bias.to(torch.float64))
    return forward


def lean_float64(model, trained, logits):
    """The float64x reference of exact_float64 with the frozen projection weights stored as float32, on the
    float32 model as loaded (not converted with model.double()). trained: the names of the parameters the run
    trains; logits(model): the logits of a forward on the run's batch (run under torch.no_grad here).

    1. Every module except a frozen torch.nn.Linear (that exact class, whose weight and bias are not trained) has
       its own floating parameters and floating buffers converted to float64, as model.double() converts them:
       the embeddings, a head tied to them, the norm weights, the rotary buffers, the trained projections (with
       their bias) and any other module, a subclass of Linear included.
    2. Every frozen Linear whose weight is still not float64 keeps its weight and bias as they are and gets a
       forward computing F.linear(x, weight.to(float64), bias.to(float64)), which refuses an input that is not
       float64 (TypeError naming the module): the same float64 product as a stored float64 weight, since float32
       converts to float64 exactly. A frozen Linear whose weight became float64 in step 1 (tied to a converted
       parameter) has its own parameters converted and no patch.
    3. exact_float64(model): exact rotary tables and float64 norms (its refusals: attention, rotary, norms).
    4. lean_checks: the model's dtype, every parameter, every module and the logits are as a float64 reference
       needs them.
    Raises Unsupported (part "parameters") before any change where a trained name is not a parameter of the
    model; any later refusal leaves the model partly converted. Returns dict(reference=LEAN, float64x=exact_float64's
    record, kept=dict(modules, weights, dtypes): the patched Linears and the parameters they keep,
    float64_weights: the number of float64 parameters)."""
    named = list(model.named_parameters())
    name_of = {id(p): n for n, p in named}
    missing = sorted(set(trained) - set(name_of.values()))
    if missing:
        raise Unsupported(f"trained parameters not in the model: {missing}", "parameters")
    trained = set(trained)

    def own(mod):
        return list(mod.named_parameters(recurse=False))

    def frozen_linear(mod):
        return type(mod) is torch.nn.Linear and not any(name_of.get(id(p)) in trained for _, p in own(mod))

    def convert(mod):
        for _, p in own(mod):
            if p.is_floating_point():
                p.data = p.data.to(torch.float64)
        for name, b in mod.named_buffers(recurse=False):
            if b is not None and b.is_floating_point():
                setattr(mod, name, b.to(torch.float64))

    kept = []
    for name, mod in model.named_modules():
        if frozen_linear(mod):
            kept.append((name, mod))
        else:
            convert(mod)
    patched = []
    for name, mod in kept:
        if mod.weight.dtype == torch.float64:
            convert(mod)
            continue
        mod.forward = _cast_at_use(name, mod)
        patched.append((name, mod))
    exact = exact_float64(model)
    lean_checks(model, patched, logits)
    weights = [p for _, m in patched for _, p in own(m)]
    return dict(reference=LEAN, float64x=exact,
                kept=dict(modules=len(patched), weights=sum(p.numel() for p in weights),
                          dtypes=sorted({str(p.dtype) for p in weights})),
                float64_weights=sum(p.numel() for _, p in model.named_parameters() if p.dtype == torch.float64))


def lean_checks(model, patched, logits):
    """Refuse a lean float64 reference that is not one (Unsupported, its part): "dtype" where model.dtype (the
    dtype transformers gives the inputs and the masks) is not float64; "parameters" where a floating parameter
    is not float64 and is not the weight or bias of a patched Linear (patched: (name, module) pairs); "modules"
    where a module other than a patched torch.nn.Linear holds a parameter that is floating and not float64;
    "logits" where the logits of the forward on the run's batch (logits(model), under torch.no_grad) are not
    float64."""
    f64 = torch.float64
    if model.dtype != f64:
        raise Unsupported(f"the model's dtype is {model.dtype} after the conversion, not float64", "dtype")
    ids = {id(m) for _, m in patched}
    allowed = {id(p) for _, m in patched for _, p in m.named_parameters(recurse=False)}
    left = [n for n, p in model.named_parameters() if p.is_floating_point() and p.dtype != f64 and id(p) not in allowed]
    if left:
        raise Unsupported(f"{len(left)} floating parameters not float64 outside the patched projections: {left[:4]}",
                          "parameters")
    other = sorted({type(m).__name__ for n, m in model.named_modules() if id(m) not in ids
                    and any(p.is_floating_point() and p.dtype != f64 for _, p in m.named_parameters(recurse=False))})
    if other:
        raise Unsupported(f"modules other than the patched projections hold parameters not float64: {other}",
                          "modules")
    with torch.no_grad():
        out = logits(model)
    dtype = out.dtype
    del out
    if dtype != f64:
        raise Unsupported(f"the logits of a forward on the run's batch are {dtype}, not float64", "logits")
