#!/usr/bin/env python3
"""Checks the refusals of intft/floatref.py (the exact float64 reference) and finetune.py's messages for them,
without torch: a stand-in torch module that knows only what the refusals touch (is_tensor, a tensor's numel).

  python3 tests/tools/flags/check_floatref.py

Checks:
  - exact_rotary raises Unsupported (part "rotary", a NotImplementedError) for a model without rotary_emb, a rope
    type other than default and an inv_freq of the wrong size, and changes nothing;
  - float64_norms patches *RMSNorm (with variance_epsilon and a tensor weight) and OlmoLayerNorm, its undo
    removes the patches, and it raises Unsupported (part "norms"), with nothing left patched, where another
    module has Norm in its class name or no module was patched;
  - exact_float64 refuses eager attention before patching anything, undoes the rotary patch when the norms
    fail, and returns dict(rotary, norms, attention);
  - finetune.py's FLOAT64X_EXIT (read with ast) turns each refusal into the message the trainer printed before
    intft/floatref.py existed (the texts below are copied from finetune.py at commit 8f39eb3), and each refusal
    of the lean form into "--fp-dtype float64x --fp-lean: " and the reason;
  - lean_float64 (--fp-lean): every torch.nn.Linear (that exact class) whose weight is not trained keeps its
    float32 weight and bias and gets a forward that computes F.linear(x, weight.to(float64), bias.to(float64))
    and refuses an input that is not float64 with an error naming the module (the stand-in F.linear raises on
    mixed dtypes, as PyTorch's does, so a forward that converted to the input's dtype instead would run in
    float32 unnoticed and fail here);
    everything else is converted as model.double() converts it: embeddings, norm weights, floating buffers (not
    integer ones), the trained projections (with their bias), a subclass of Linear, and a head tied to the
    embedding (a Linear whose weight is then float64: converted, not patched); exact_float64 runs after the
    conversion; it returns the record (reference wording LEAN, the Linears and weights kept, the float64
    weights); FULL and LEAN are the record's wordings;
  - its refusals, each Unsupported with its part: a trained name the model lacks ("parameters", before any
    change), a model whose dtype is not float64 afterwards ("dtype"), a floating parameter left outside float64
    that is not a patched Linear's ("parameters"), another module holding float32 parameters ("modules"),
    logits of the forward on the run's batch that are not float64 ("logits"), and exact_float64's own (eager
    attention: "attention");
  - finetune.py's float_reference (compiled from its text with stand-ins): --fp-dtype float64x without --fp-lean
    still calls model.double() then exact_float64 and records FULL; float64 calls model.double() alone; float32
    changes nothing; --fp-lean calls lean_float64 (no model.double()) with the trained names and the batch.
The numbers of the patched rotary tables and norms need torch: GPU check (c) of tests/tools/flags/README.md; that
the lean form trains to the full form's codes: GPU check (e).
Exit status: 0 every check passed; 1 a check failed (each failure is printed); 2 a file it needs is missing.
"""
import ast
import contextlib
import importlib.util
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True                  # loading by path leaves no __pycache__ behind
REPO = Path(__file__).resolve().parents[3]
FLOATREF_PY = REPO / "intft" / "floatref.py"
FINETUNE_PY = REPO / "finetune.py"
failures = []


def check(ok, what):
    if not ok:
        failures.append(what)
        print(f"FAIL {what}", flush=True)
    return ok


class Tensor:
    """A placeholder tensor: its size, dtype and whether it is floating; to() gives a new one unless the dtype is
    the same (as torch's), and assigning .data takes the dtype of the value (p.data = p.data.to(...))."""

    def __init__(self, n, dtype="float32", floating=True):
        self.n, self.dtype, self.floating = n, dtype, floating

    def numel(self):
        return self.n

    def is_floating_point(self):
        return self.floating

    def to(self, dtype):
        return self if dtype == self.dtype else Tensor(self.n, dtype, self.floating)

    def double(self):
        return self.to("float64") if self.floating else self

    @property
    def data(self):
        return self

    @data.setter
    def data(self, value):
        self.dtype = value.dtype


class Module:
    """A stand-in torch.nn.Module: own parameters and buffers by name; assigning to a buffer's name replaces it."""

    def __init__(self, **params):
        self.__dict__["_parameters"], self.__dict__["_buffers"] = dict(params), {}
        self.__dict__.update(params)

    def __setattr__(self, name, value):
        if name in self._buffers:
            self._buffers[name] = value
        self.__dict__[name] = value

    def buffer(self, name, value):
        self._buffers[name] = value
        self.__dict__[name] = value
        return self

    def named_parameters(self, recurse=True):
        return iter(self._parameters.items())

    def parameters(self, recurse=True):
        return iter(self._parameters.values())

    def named_buffers(self, recurse=True):
        return iter(list(self._buffers.items()))


class Linear(Module):
    def __init__(self, n=6, bias=False):
        super().__init__(weight=Tensor(n), bias=Tensor(2) if bias else None)
        self._parameters = {k: v for k, v in self._parameters.items() if v is not None}


LINEAR_CALLS = []


def linear(x, w, b=None):
    """torch.nn.functional.linear: refuses mixed dtypes as PyTorch does (RuntimeError), records the call."""
    if w.dtype != x.dtype or (b is not None and b.dtype != x.dtype):
        raise RuntimeError(f"expected m1 and m2 to have the same dtype, but got: {x.dtype} != {w.dtype}"
                           + ("" if b is None else f" (bias {b.dtype})"))
    LINEAR_CALLS.append((x, w, b))
    return Tensor(1, x.dtype)


def stand_in_torch():
    torch = types.ModuleType("torch")
    torch.is_tensor = lambda x: isinstance(x, Tensor)
    torch.float64, torch.float32 = "float64", "float32"
    torch.no_grad = contextlib.nullcontext
    nn = types.ModuleType("torch.nn")
    nn.Linear, nn.Module = Linear, Module
    functional = types.ModuleType("torch.nn.functional")
    functional.linear = linear
    torch.nn, nn.functional = nn, functional
    sys.modules.update({"torch": torch, "torch.nn": nn, "torch.nn.functional": functional})


def load_floatref():
    stand_in_torch()
    spec = importlib.util.spec_from_file_location("intft_floatref_under_test", FLOATREF_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def module_class(name):
    return type(name, (), {})


class Model:
    def __init__(self, mods=(), rotary=None, attention="sdpa", head=64, rope_type="default"):
        self.mods = list(mods)
        self.model = types.SimpleNamespace(rotary_emb=rotary) if rotary is not None else types.SimpleNamespace()
        self.config = types.SimpleNamespace(_attn_implementation=attention, head_dim=head, hidden_size=head * 4,
                                            num_attention_heads=4, rope_theta=10000.0)
        if rotary is not None:
            rotary.rope_type = rope_type

    def modules(self):
        return iter(self.mods)


def rms(name="LlamaRMSNorm"):
    mod = module_class(name)()
    mod.weight, mod.variance_epsilon = Tensor(8), 1e-6
    return mod


def rotary(n=32):
    rot = module_class("LlamaRotaryEmbedding")()
    rot.inv_freq, rot.attention_scaling = Tensor(n), 1.0
    return rot


def patched(mods):
    return [type(m).__name__ for m in mods if "forward" in vars(m)]


def refusal(call, *args):
    try:
        call(*args)
    except Exception as e:  # noqa: BLE001
        return e
    return None


def check_floatref(fr):
    e = refusal(fr.exact_rotary, Model())
    check(isinstance(e, fr.Unsupported) and isinstance(e, NotImplementedError) and e.part == "rotary",
          f"no rotary_emb: Unsupported rotary, a NotImplementedError: {e!r}")
    rot = rotary()
    e = refusal(fr.exact_rotary, Model(rotary=rot, rope_type="llama3"))
    check(isinstance(e, fr.Unsupported) and e.part == "rotary" and "llama3" in str(e) and "forward" not in vars(rot),
          f"rope type llama3: refused, nothing patched: {e!r}")
    rot = rotary(16)
    e = refusal(fr.exact_rotary, Model(rotary=rot))
    check(isinstance(e, fr.Unsupported) and "inv_freq has 16 entries" in str(e) and rot.inv_freq.n == 16
          and "forward" not in vars(rot), f"inv_freq of the wrong size: refused, nothing changed: {e!r}")

    mods = [rms(), rms("Qwen3RMSNorm"), module_class("OlmoLayerNorm")(), module_class("Linear")()]
    undo, info = fr.float64_norms(Model(mods))
    check(patched(mods) == ["LlamaRMSNorm", "Qwen3RMSNorm", "OlmoLayerNorm"]
          and info == dict(classes=["LlamaRMSNorm", "OlmoLayerNorm", "Qwen3RMSNorm"], modules=3, not_patched=[]),
          f"norms patched: {patched(mods)} {info}")
    undo()
    check(patched(mods) == [], "the norms' undo removes every patch")
    mods = [rms(), module_class("LayerNorm")(), module_class("GemmaRMSNorm")()]       # Gemma's: no weight here
    e = refusal(fr.float64_norms, Model(mods))
    check(isinstance(e, fr.Unsupported) and e.part == "norms" and patched(mods) == []
          and str(e) == "norms not computed in float64: patched ['LlamaRMSNorm'], not patched "
                        "['GemmaRMSNorm', 'LayerNorm']", f"an unpatched norm: refused, nothing left: {e!r}")
    e = refusal(fr.float64_norms, Model([module_class("Linear")()]))
    check(isinstance(e, fr.Unsupported) and str(e) == "norms not computed in float64: patched [], not patched []",
          f"no norm at all: refused: {e!r}")

    rot, mods = rotary(), [rms()]
    e = refusal(fr.exact_float64, Model(mods, rotary=rot, attention="eager"))
    check(isinstance(e, fr.Unsupported) and e.part == "attention" and patched(mods) == []
          and "forward" not in vars(rot),
          f"eager attention: refused before any patch: {e!r}")
    calls = []
    real = fr.exact_rotary
    fr.exact_rotary = lambda model: (lambda: calls.append("undo"), dict(covered=True))
    try:
        e = refusal(fr.exact_float64, Model([rms(), module_class("LayerNorm")()], rotary=rotary()))
        check(isinstance(e, fr.Unsupported) and e.part == "norms" and calls == ["undo"],
              f"norms refused after the rotary patch: the rotary patch is undone: {e!r} {calls}")
        mods = [rms()]
        out = fr.exact_float64(Model(mods, rotary=rotary()))
        check(out == dict(rotary=dict(covered=True), attention="sdpa",
                          norms=dict(classes=["LlamaRMSNorm"], modules=1, not_patched=[])),
              f"exact_float64 returns the record: {out}")
    finally:
        fr.exact_rotary = real


class LeanModel:
    """A stand-in transformers model for lean_float64: named modules (the model itself first, as torch's),
    parameters once each by their first name (as torch's), dtype the first floating parameter's (as
    transformers'), the attention implementation in the config."""

    def __init__(self, mods, attention="sdpa"):
        self.mods = list(mods)
        self.config = types.SimpleNamespace(_attn_implementation=attention)

    def named_modules(self):
        return iter([("", self)] + self.mods)

    def modules(self):
        return iter([self] + [m for _, m in self.mods])

    def named_parameters(self, recurse=True):
        if not recurse:
            return iter(())
        seen, out = set(), []
        for name, mod in self.mods:
            for k, p in mod.named_parameters(recurse=False):
                if id(p) not in seen:
                    seen.add(id(p))
                    out.append((f"{name}.{k}", p))
        return iter(out)

    def parameters(self, recurse=True):
        return (p for _, p in self.named_parameters(recurse))

    def named_buffers(self, recurse=True):
        return iter(())

    @property
    def dtype(self):
        return next(p.dtype for _, p in self.named_parameters() if p.is_floating_point())


def lean_model(tied=False, sub=True):
    """embed, a rotary module (float and int64 buffers), a layer with q_proj (frozen, with bias), down_proj
    (trained, with bias), a subclass of Linear, a norm, and lm_head (its own weight, or the embedding's)."""
    embed = Module(weight=Tensor(10))
    rot = Module().buffer("inv_freq", Tensor(4)).buffer("positions", Tensor(4, "int64", floating=False))
    norm = type("LlamaRMSNorm", (Module,), {})(weight=Tensor(8))
    norm.variance_epsilon = 1e-6
    head = Linear(10)
    if tied:
        head.weight = head._parameters["weight"] = embed.weight
    mods = [("model.embed_tokens", embed), ("model.rotary_emb", rot),
            ("model.layers.0.self_attn.q_proj", Linear(6, bias=True)),
            ("model.layers.0.mlp.down_proj", Linear(12, bias=True)), ("model.norm", norm), ("lm_head", head)]
    if sub:
        mods.insert(4, ("model.layers.0.mlp.gate_proj", type("Linear8", (Linear,), {})(6)))
    return LeanModel(mods)


TRAINED = ["model.layers.0.mlp.down_proj.weight"]


def dtypes(m):
    return {n: p.dtype for n, p in m.named_parameters()}


def patched_forward(m):
    return [n for n, mod in m.mods if "forward" in vars(mod)]


def with_exact(fr, stub):
    """Run with floatref.exact_float64 replaced by stub (lean_float64 calls it by its module-level name)."""
    real = fr.exact_float64
    fr.exact_float64 = stub
    return real


FULL = ("float64x: float64 arithmetic throughout, the rotary tables computed exactly and the norms in float64; "
        "every weight stored as float64")
LEAN = ("float64x: float64 arithmetic throughout, the rotary tables computed exactly and the norms in float64; "
        "the frozen projection weights stored as float32 and converted to float64, exactly, where they are used")


def has_lean(fr):
    return check(all(hasattr(fr, k) for k in ("LEAN", "FULL", "lean_float64", "lean_checks")),
                 "intft/floatref.py has LEAN, FULL, lean_float64 and lean_checks")


def check_lean(fr):
    if not has_lean(fr):
        return
    check(fr.LEAN == LEAN and fr.FULL == FULL, f"record wordings: {fr.LEAN!r} {fr.FULL!r}")
    for tied in (False, True):
        m, seen, logits = lean_model(tied=tied), [], []
        real = with_exact(fr, lambda model: seen.append(dict(dtypes(model))) or dict(exact=True))
        try:
            info = fr.lean_float64(m, TRAINED, lambda model: logits.append(model) or Tensor(1, "float64"))
        except Exception as e:  # noqa: BLE001
            check(False, f"lean_float64 (tied {tied}) raised {e!r}")
            continue
        finally:
            fr.exact_float64 = real
        d = dtypes(m)
        kept = {"model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.q_proj.bias"}
        if not tied:
            kept.add("lm_head.weight")
        check({n for n, t in d.items() if t == "float32"} == kept and set(d.values()) == {"float32", "float64"},
              f"tied {tied}: float32 kept exactly by the frozen Linears' weight and bias: {d}")
        check(d["model.layers.0.mlp.down_proj.bias"] == "float64" and d["model.layers.0.mlp.gate_proj.weight"]
              == "float64" and d["model.embed_tokens.weight"] == "float64" and d["model.norm.weight"] == "float64",
              f"tied {tied}: trained projection with its bias, Linear subclass, embedding, norm converted: {d}")
        rot = dict(m.mods)["model.rotary_emb"]
        check(rot.inv_freq.dtype == "float64" and rot._buffers["inv_freq"].dtype == "float64"
              and rot.positions.dtype == "int64", f"tied {tied}: floating buffers converted, integer ones not")
        want = ["model.layers.0.self_attn.q_proj"] + ([] if tied else ["lm_head"])
        check(patched_forward(m) == want, f"tied {tied}: forward patched on {patched_forward(m)}, expected {want}")
        check(seen == [d], f"tied {tied}: exact_float64 ran once, after the conversion: {seen}")
        check(logits == [m], f"tied {tied}: the logits were taken once, of the converted model")
        q = dict(m.mods)["model.layers.0.self_attn.q_proj"]
        LINEAR_CALLS.clear()
        x = Tensor(3, "float64")
        y = q.forward(x)
        call = LINEAR_CALLS[0] if LINEAR_CALLS else (None, None, None)
        check(len(LINEAR_CALLS) == 1 and call[0] is x and call[1].dtype == "float64" and call[2].dtype == "float64"
              and q.weight.dtype == "float32" and q.bias.dtype == "float32" and y.dtype == "float64",
              f"tied {tied}: the patched forward is F.linear(x, weight.to(float64), bias.to(float64)), the stored "
              f"weight and bias stay float32: {call}")
        LINEAR_CALLS.clear()
        try:
            q.forward(Tensor(3, "float32"))
            raised = None
        except Exception as e:  # noqa: BLE001
            raised = e
        check(raised is not None and not isinstance(raised, RuntimeError) and not LINEAR_CALLS
              and "model.layers.0.self_attn.q_proj" in str(raised) and "float32" in str(raised),
              f"tied {tied}: a float32 input is refused before F.linear, with an error naming the module and the "
              f"dtype (got {raised!r}, F.linear calls {len(LINEAR_CALLS)})")
        if not tied:
            LINEAR_CALLS.clear()
            dict(m.mods)["lm_head"].forward(x)
            check(len(LINEAR_CALLS) == 1 and LINEAR_CALLS[0][2] is None, "a Linear without bias: F.linear(..., None)")
        n_kept = 6 + 2 + (0 if tied else 10)
        n64 = sum(p.numel() for _, p in m.named_parameters() if p.dtype == "float64")
        check(info.get("reference") == fr.LEAN and info.get("float64x") == dict(exact=True)
              and info.get("kept") == dict(modules=len(want), weights=n_kept, dtypes=["float32"])
              and info.get("float64_weights") == n64, f"tied {tied}: the record: {info}")


def check_lean_refusals(fr):
    if not hasattr(fr, "lean_float64") or not hasattr(fr, "lean_checks"):
        return
    m = lean_model()
    real = with_exact(fr, lambda model: dict(exact=True))
    try:
        e = refusal(fr.lean_float64, m, ["model.layers.9.mlp.down_proj.weight"], lambda model: Tensor(1, "float64"))
        check(isinstance(e, fr.Unsupported) and e.part == "parameters"
              and "model.layers.9.mlp.down_proj.weight" in str(e)
              and set(dtypes(m).values()) == {"float32"} and patched_forward(m) == [],
              f"a trained name the model lacks: refused (parameters) before any change: {e!r}")
        m = lean_model()
        m.mods.insert(0, ("model.proj_in", Linear(4)))         # the first parameter, kept float32
        e = refusal(fr.lean_float64, m, TRAINED, lambda model: Tensor(1, "float64"))
        check(isinstance(e, fr.Unsupported) and e.part == "dtype" and "float32" in str(e),
              f"a model whose dtype stays float32: refused (dtype): {e!r}")
        e = refusal(fr.lean_float64, lean_model(), TRAINED, lambda model: Tensor(1, "float32"))
        check(isinstance(e, fr.Unsupported) and e.part == "logits" and "float32" in str(e),
              f"float32 logits on the run's batch: refused (logits): {e!r}")
    finally:
        fr.exact_float64 = real
    m = lean_model(sub=False)                                   # the real exact_float64 refuses before patching
    e = refusal(fr.lean_float64, LeanModel(m.mods, attention="eager"), TRAINED, lambda model: Tensor(1, "float64"))
    check(isinstance(e, fr.Unsupported) and e.part == "attention", f"eager attention: exact_float64's refusal: {e!r}")
    # the remaining two on a model put together by hand: lean_float64 itself never leaves them
    m = lean_model(sub=False)
    for _, mod in m.mods:
        for k, p in mod.named_parameters():
            p.data = p.data.to("float64")
    q = dict(m.mods)["model.layers.0.self_attn.q_proj"]
    q.weight.data = q.weight.data.to("float32")
    e = refusal(fr.lean_checks, m, [], lambda model: Tensor(1, "float64"))
    check(isinstance(e, fr.Unsupported) and e.part == "parameters"
          and "model.layers.0.self_attn.q_proj.weight" in str(e),
          f"a float32 parameter outside the patched Linears: refused (parameters): {e!r}")
    other = type("Conv1D", (Module,), {})(weight=q.weight)
    m.mods.append(("model.extra", other))
    e = refusal(fr.lean_checks, m, [("model.layers.0.self_attn.q_proj", q)], lambda model: Tensor(1, "float64"))
    check(isinstance(e, fr.Unsupported) and e.part == "modules" and "Conv1D" in str(e),
          f"another module holding float32 parameters: refused (modules): {e!r}")
    m.mods.pop()
    e = refusal(fr.lean_checks, m, [("model.layers.0.self_attn.q_proj", q)], lambda model: Tensor(1, "float64"))
    check(e is None, f"the same model with the module removed passes the checks: {e!r}")


def float_reference_from(fr, calls):
    """finetune.py's float_reference compiled from its text, with stand-ins that record what it calls."""
    for node in ast.parse(FINETUNE_PY.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name == "float_reference":
            env = dict(json=types.SimpleNamespace(dumps=lambda x: "{}"), floatref=fr, print=lambda *a, **k: None,
                       REFERENCE=dict(float32="float32 reference", float64="float64 reference"),
                       exact_float64=lambda model: calls.append("exact_float64") or dict(exact=True),
                       lean_float64=lambda model, trained, ids: calls.append(("lean_float64", trained, ids))
                       or dict(reference=fr.LEAN, float64x=dict(exact=True), kept={}))
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(FINETUNE_PY), "exec"), env)
            return env["float_reference"]
    return None


def check_float_reference(fr):
    if not hasattr(fr, "LEAN"):
        return
    calls = []
    fref = float_reference_from(fr, calls)
    check(fref is not None, "finetune.py has a top-level float_reference")
    if fref is None:
        return
    model = types.SimpleNamespace(double=lambda: calls.append("double"))
    for dtype, lean, want_calls, want in (
            ("float64x", False, ["double", "exact_float64"], dict(reference=fr.FULL, float64x=dict(exact=True))),
            ("float64", False, ["double"], dict(reference="float64 reference")),
            ("float32", False, [], dict(reference="float32 reference")),
            ("float64x", True, [("lean_float64", ["w"], "ids")],
             dict(reference=fr.LEAN, float64x=dict(exact=True), float64x_lean=dict(kept={})))):
        calls.clear()
        args = types.SimpleNamespace(fp_dtype=dtype, fp_lean=lean)
        try:
            out = fref(args, model, ["w"], "ids")
        except Exception as e:  # noqa: BLE001
            out = repr(e)
        check(calls == want_calls and out == want, f"float_reference {dtype} lean {lean}: calls {calls}, record {out}")


def float64x_exit():
    tree = ast.parse(FINETUNE_PY.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["FLOAT64X_EXIT"]:
            return {kw.arg: ast.literal_eval(kw.value) for kw in node.value.keywords}
    return None


def check_messages(fr):
    exits = float64x_exit()
    check(exits is not None and set(exits) == {"attention", "rotary", "norms", "dtype", "parameters", "modules",
                                                "logits"}, f"finetune.py FLOAT64X_EXIT: {exits}")
    if not exits:
        return
    e = refusal(fr.exact_float64, Model([rms()], rotary=rotary(), attention="eager"))
    check(exits[e.part].format(e) == "--fp-dtype float64x: the model runs eager attention, whose softmax is "
          "float32; load it with attn_implementation=\"sdpa\", as intft.load_model does",
          f"eager attention message: {exits[e.part].format(e)}")
    e = refusal(fr.exact_float64, Model([rms()]))
    check(exits[e.part].format(e) == f"--fp-dtype float64x: no exact float64 rotary tables for this model ({e}); "
          "use --fp-dtype float64 for the double model as transformers runs it",
          f"rotary message: {exits[e.part].format(e)}")
    classes, not_patched = ["LlamaRMSNorm"], ["LayerNorm"]
    e = refusal(fr.float64_norms, Model([rms(), module_class("LayerNorm")()]))
    check(exits[e.part].format(e) == f"--fp-dtype float64x: norms not computed in float64: patched {classes}, "
          f"not patched {not_patched}", f"norms message: {exits[e.part].format(e)}")
    for part in ("dtype", "parameters", "modules", "logits"):
        e = fr.Unsupported("the reason", part)
        check(exits.get(part, "").format(e) == "--fp-dtype float64x --fp-lean: the reason",
              f"{part} message: {exits.get(part, '').format(e)!r}")
    source = FINETUNE_PY.read_text(encoding="utf-8")
    check("floatref.exact_float64(model)" in source and "FLOAT64X_EXIT[e.part].format(e)" in source,
          "finetune.py's exact_float64 calls floatref.exact_float64 and exits with FLOAT64X_EXIT")
    check("floatref.lean_float64(model, trained, logits)" in source,
          "finetune.py's lean_float64 calls floatref.lean_float64 (and exits with FLOAT64X_EXIT)")


def main():
    if sys.argv[1:]:
        print(__doc__, file=sys.stderr)
        return 2
    for path in (FLOATREF_PY, FINETUNE_PY):
        if not path.is_file():
            print(f"missing {path}", file=sys.stderr)
            return 2
    fr = load_floatref()
    check_floatref(fr)
    check_messages(fr)
    check_lean(fr)
    check_lean_refusals(fr)
    check_float_reference(fr)
    print(f"check_floatref: {len(failures)} failed" if failures else "check_floatref: all passed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
