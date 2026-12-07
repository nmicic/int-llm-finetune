"""Stand-ins for torch, transformers, finetune.py and intft, so that the float64-reference code of
tools/check_core.py, tools/probe_backward.py and tools/tail_mass.py, and the argument handling of those tools and
of tools/probe_ranges.py and memory_report.py, run on a machine without torch.

Used by check_float_refs.py, check_determinism_settings.py and check_tool_refusals.py in this folder
(README.md). Nothing here computes a model. A pass returns, in place of gradients and logits, the state of the
stand-in model it ran on, and that state decides which name a reference may carry:
  dtype      "float32" until model.double(), then "float64"
  rotary     True while model.model.rotary_emb has a patched forward (intft/floatref.py's exact tables)
  norms      the norm classes with a patched forward; unpatched: those without
  attention  model.config._attn_implementation
  softmax    the dtype torch.nn.functional.softmax returns for a float64 input asked for float32 (probe_backward's
             SoftmaxProbe changes it to float64 for its eager64 source)

The real intft/floatref.py and intft/flags.py are loaded by their paths on top of the stand-in torch, so the
patches, their refusals and the core flags are the real ones. finetune.py's exact_float64, FLOAT64X_EXIT, LISTS,
parse_betas and parse_state, and intft/core.py's A, P, R, LIMIT, REVISION, DEFAULTS and LEGACY, are read from those
files' own text (ast), not copied. tools/determinism.py loads on them too (check_determinism_settings.py); its runs
need torch. finetune.select_names is a stand-in: every tensor, or finetune's SystemExit message for a --train
that selects none when the namespace's train_refused is set.

The stand-in torch knows only what those files and the tools' float sections touch: a list-backed Tensor of one or
two dimensions (elementwise arithmetic and comparisons, abs, max, sum, double, to, reshape, nonzero, squeeze,
tolist, indexing of a 1-D tensor, slices of a 2-D one and row-slice assignment); torch.arange, tensor, zeros, empty,
maximum, no_grad, get_num_threads; torch.cuda without a device (no-ops, zero bytes, a fixed name); nn.Linear and
nn.functional.softmax (its input in the dtype it is asked for).

  install()             puts the stand-ins in sys.modules; returns a namespace with torch, floatref, flags, ft,
                        intft, REPO and the scenario switches (next_model, build_fails, selftest_fails,
                        train_refused)
  load_tool(path, name) loads a tool by its path under a module name of its own
  model(...)            a stand-in model (scenario arguments in its docstring)
  context(model)        the ctx finetune.setup would return for it
  top_level(path, names), function_from(path, name)
                        a file's top-level values or one of its functions, read from its text
"""
import ast
import contextlib
import importlib.util
import operator
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True                  # loading by path leaves no __pycache__ behind
REPO = Path(__file__).resolve().parents[3]
FLOAT_DTYPES = ("float32", "float64")


# ----------------------------------------------------------------------------- torch
class Tensor:
    """A flat list of values with a shape of one or two dimensions (shape () for a reduction)."""

    __hash__ = object.__hash__

    def __init__(self, values, shape=None, dtype="float32", device="cpu"):
        self.v = list(values)
        self.shape = tuple(shape) if shape is not None else (len(self.v),)
        self.dtype, self.device = dtype, device
        self.is_cuda = False

    def numel(self):
        return len(self.v)

    def dim(self):
        return len(self.shape)

    def __len__(self):
        return self.shape[0]

    def __repr__(self):
        return f"Tensor({self.v!r}, shape={self.shape}, dtype={self.dtype})"

    def _values(self, other):
        if isinstance(other, Tensor):
            if other.numel() == 1:
                return other.v * self.numel()
            if other.numel() != self.numel():
                raise ValueError(f"stand-in Tensor: {other.numel()} values against {self.numel()}")
            return other.v
        return [other] * self.numel()

    def _dtype(self, other):
        if isinstance(other, Tensor) and "float64" in (self.dtype, other.dtype):
            return "float64"
        return self.dtype

    def _binary(self, other, fn, dtype=None, reverse=False):
        if isinstance(other, Tensor) and other.numel() > self.numel() == 1:
            return other._binary(self, fn, dtype, not reverse)
        pairs = zip(self._values(other), self.v) if reverse else zip(self.v, self._values(other))
        return Tensor([fn(x, y) for x, y in pairs], self.shape, dtype or self._dtype(other), self.device)

    def __add__(self, o):
        return self._binary(o, operator.add)

    def __radd__(self, o):
        return self._binary(o, operator.add, reverse=True)

    def __sub__(self, o):
        return self._binary(o, operator.sub)

    def __rsub__(self, o):
        return self._binary(o, operator.sub, reverse=True)

    def __mul__(self, o):
        return self._binary(o, operator.mul)

    def __rmul__(self, o):
        return self._binary(o, operator.mul, reverse=True)

    def __truediv__(self, o):
        return self._binary(o, operator.truediv)

    def __rtruediv__(self, o):
        return self._binary(o, operator.truediv, reverse=True)

    def __pow__(self, o):
        return self._binary(o, operator.pow)

    def __rpow__(self, o):
        return self._binary(o, operator.pow, reverse=True)

    def __mod__(self, o):
        return self._binary(o, operator.mod)

    def __eq__(self, o):
        return self._binary(o, operator.eq, "bool")

    def __ne__(self, o):
        return self._binary(o, operator.ne, "bool")

    def __lt__(self, o):
        return self._binary(o, operator.lt, "bool")

    def __invert__(self):
        return Tensor([not x for x in self.v], self.shape, "bool", self.device)

    def __neg__(self):
        return Tensor([-x for x in self.v], self.shape, self.dtype, self.device)

    def _scalar(self, value, dtype=None):
        return Tensor([value], (), dtype or self.dtype, self.device)

    def abs(self):
        return Tensor([abs(x) for x in self.v], self.shape, self.dtype, self.device)

    def max(self):
        return self._scalar(max(self.v))

    def sum(self):
        return self._scalar(sum(self.v), "int64" if self.dtype in ("bool", "int64") else self.dtype)

    def mean(self):
        return self._scalar(sum(self.v) / len(self.v), "float32" if self.dtype in ("bool", "int64") else self.dtype)

    def _one(self):
        if self.numel() != 1:
            raise ValueError(f"stand-in Tensor: {self.numel()} values, not one")
        return self.v[0]

    def __float__(self):
        return float(self._one())

    def __int__(self):
        return int(self._one())

    def __bool__(self):
        return bool(self._one())

    def item(self):
        return self._one()

    def to(self, *args, **kw):
        dtype = kw.get("dtype") or next((x for x in args if x in FLOAT_DTYPES + ("bool", "int64")), None)
        device = kw.get("device") or next((x for x in args if x not in FLOAT_DTYPES + ("bool", "int64")), None)
        t = Tensor(self.v, self.shape, dtype or self.dtype, device or self.device)
        return t

    def double(self):
        return self.to("float64")

    def float(self):
        return self.to("float32")

    def cpu(self):
        return self.to(device="cpu")

    def clone(self):
        return Tensor(self.v, self.shape, self.dtype, self.device)

    def reshape(self, *shape):
        if shape in ((-1,), ((-1,),)):
            return Tensor(self.v, (self.numel(),), self.dtype, self.device)
        raise NotImplementedError(f"stand-in Tensor: reshape{shape}")

    def nonzero(self):
        idx = [i for i, x in enumerate(self.v) if x]
        return Tensor(idx, (len(idx), 1), "int64", self.device)

    def squeeze(self, dim):
        if self.dim() == 2 and self.shape[dim] == 1:
            return Tensor(self.v, (self.shape[1 - dim],), self.dtype, self.device)
        return self

    def tolist(self):
        if self.dim() != 1:
            raise NotImplementedError("stand-in Tensor: tolist of a 1-D tensor only")
        return list(self.v)

    def __getitem__(self, key):
        if self.dim() == 1 and isinstance(key, int):
            return self.v[key]
        if self.dim() == 2 and isinstance(key, tuple) and all(isinstance(k, slice) for k in key):
            rows, cols = range(self.shape[0])[key[0]], range(self.shape[1])[key[1]]
            return Tensor([self.v[r * self.shape[1] + c] for r in rows for c in cols], (len(rows), len(cols)),
                          self.dtype, self.device)
        raise NotImplementedError(f"stand-in Tensor: index {key!r} of shape {self.shape}")

    def __setitem__(self, key, value):
        row, cols = key
        width = self.shape[1]
        for c in range(width)[cols]:
            self.v[row * width + c] = value


def _shape(dims):
    return tuple(dims[0]) if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else tuple(dims)


def _zeros(*dims, dtype="float32", device="cpu"):
    shape = _shape(dims)
    n = 1
    for d in shape:
        n *= d
    return Tensor([False if dtype == "bool" else 0] * n, shape, dtype, device)


def _arange(start, end=None, step=1, dtype=None, device="cpu"):
    if end is None:
        start, end = 0, start
    values = list(range(start, end, step))
    if dtype in FLOAT_DTYPES:
        values = [float(x) for x in values]
    return Tensor(values, None, dtype or "int64", device)


def _maximum(a, b):
    return a._binary(b, max)


class Linear:
    """torch.nn.Linear, as an isinstance target only."""


def _softmax(input, dim=None, _stacklevel=3, dtype=None):
    return input.to(dtype) if dtype is not None else input


def stand_in_torch():
    torch = types.ModuleType("torch")
    torch.__version__ = "stand-in"
    torch.Tensor = Tensor
    torch.float32, torch.float64, torch.bool, torch.int64 = "float32", "float64", "bool", "int64"
    torch.is_tensor = lambda x: isinstance(x, Tensor)
    torch.arange = _arange
    torch.tensor = lambda values, dtype=None, device="cpu": Tensor(values, None, dtype or "float32", device)
    torch.zeros = _zeros
    torch.empty = _zeros
    torch.maximum = _maximum
    torch.no_grad = contextlib.nullcontext
    torch.get_num_threads = lambda: 1
    torch.cuda = types.SimpleNamespace(reset_peak_memory_stats=lambda *a: None, empty_cache=lambda: None,
                                       max_memory_allocated=lambda *a: 0, memory_allocated=lambda *a: 0,
                                       get_device_name=lambda *a: "stand-in device", is_available=lambda: False)
    nn = types.ModuleType("torch.nn")
    functional = types.ModuleType("torch.nn.functional")
    nn.Linear, nn.functional = Linear, functional
    functional.softmax = _softmax
    torch.nn = nn
    sys.modules.update({"torch": torch, "torch.nn": nn, "torch.nn.functional": functional})
    return torch


# ----------------------------------------------------------------------------- models
def module(name, **attrs):
    """An instance of a new class called `name` with the given attributes."""
    m = type(name, (), {})()
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


class Rotary:
    """model.model.rotary_emb of transformers' Llama: inv_freq of dim / 2 entries and attention_scaling."""

    def __init__(self, dim, theta, rope_type):
        self.inv_freq = Tensor([1.0 / theta ** (k / dim) for k in range(0, dim, 2)])
        self.attention_scaling, self.rope_type = 1.0, rope_type


Rotary.__name__ = "LlamaRotaryEmbedding"


class Model:
    """A stand-in transformers model (see model())."""

    def __init__(self, layers, rotary, norms, attention, rope_type, head_dim=8, heads=4):
        self.config = types.SimpleNamespace(_attn_implementation=attention, head_dim=head_dim,
                                            hidden_size=head_dim * heads, num_attention_heads=heads,
                                            rope_theta=10000.0, num_hidden_layers=layers)
        self.model = types.SimpleNamespace()
        if rotary:
            self.model.rotary_emb = Rotary(head_dim, self.config.rope_theta, rope_type)
        self.norms = []
        for name in norms:
            attrs = dict(weight=Tensor([1.0] * head_dim), variance_epsilon=1e-6) if name.endswith("RMSNorm") else {}
            self.norms.append(module(name, **attrs))
        self.attention = [module("LlamaAttention", config=self.config) for _ in range(layers)]
        self.params = [types.SimpleNamespace(device="cpu", data=None)]
        self.dtype = "float32"

    def modules(self):
        rot = getattr(self.model, "rotary_emb", None)
        return iter([self] + ([rot] if rot is not None else []) + self.norms + self.attention)

    def parameters(self):
        return iter(self.params)

    def double(self):
        self.dtype = "float64"
        return self

    def set_attn_implementation(self, impl):
        self.config._attn_implementation = impl

    def get_output_embeddings(self):
        return types.SimpleNamespace(weight=Tensor([0.0] * 64, (16, 4), self.dtype))

    def state(self):
        """What a pass on the model would compute with (module docstring)."""
        rot = getattr(self.model, "rotary_emb", None)
        probe = sys.modules["torch"].nn.functional.softmax(Tensor([0.0], None, "float64"), dim=-1, dtype="float32")
        return dict(dtype=self.dtype, rotary=rot is not None and "forward" in vars(rot),
                    norms=sorted(type(m).__name__ for m in self.norms if "forward" in vars(m)),
                    unpatched=sorted(type(m).__name__ for m in self.norms if "forward" not in vars(m)),
                    attention=self.config._attn_implementation, softmax=probe.dtype)


def model(layers=2, rotary=True, norms=("LlamaRMSNorm",), attention="sdpa", rope_type="default"):
    """A stand-in model. rotary False: no model.model.rotary_emb; rope_type other than "default": a rotary module
    floatref refuses; norms: class names (an *RMSNorm gets weight and variance_epsilon; LayerNorm is a norm
    floatref does not patch); attention: config._attn_implementation as loaded."""
    return Model(layers, rotary, norms, attention, rope_type)


def context(m, rows=2, width=6):
    """The ctx finetune.setup returns, for the stand-in model m: a batch of `rows` rows of `width` tokens whose
    first row is padded after four tokens; the last token of a row is its answer."""
    lengths = [4] + [width] * (rows - 1)
    ids = Tensor([1 + (i * width + t) % 7 for i in range(rows) for t in range(width)], (rows, width), "int64")
    labels = Tensor([(1 if t == n - 1 else -100) for n in lengths for t in range(width)], (rows, width), "int64")
    names = [f"model.layers.{i}.self_attn.v_proj.weight" for i in range(m.config.num_hidden_layers)]
    return dict(model=m, batch=(ids, labels), prompts=(ids, labels), names=names,
                items=[([1] * (n - 1), [1]) for n in lengths], fracs={}, pr=types.SimpleNamespace(fmt="plain"),
                base_texts=[], base={}, tok=None)


# ----------------------------------------------------------------------------- finetune.py and intft
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_tool(path, name):
    """A tool loaded by its path under its own module name, so the old and the new copy of a file can both load."""
    return load(Path(path), name)


def float64x_exit():
    """finetune.py's FLOAT64X_EXIT, read with ast."""
    tree = ast.parse((REPO / "finetune.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "FLOAT64X_EXIT" for t in node.targets):
            call = node.value
            return {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    raise RuntimeError("finetune.py has no FLOAT64X_EXIT")


def top_level(path, names):
    """{name: value} of the top-level assignments of `names` in the file at path, evaluated in order with only
    literals, names assigned before and dict(...) (e.g. core.py's A and LEGACY = dict(frac=A, ...)); the file is
    not imported, so its imports (torch) are not needed."""
    env = {}
    for node in ast.parse(Path(path).read_text()).body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = eval(compile(ast.Expression(node.value), str(path), "eval"), {"__builtins__": {"dict": dict}},
                         dict(env))
        except Exception:  # noqa: BLE001  (needs more than literals and earlier names, e.g. a Path: skipped)
            continue
        for t in node.targets:
            if isinstance(t, ast.Tuple) and all(isinstance(e, ast.Name) for e in t.elts):
                env.update((e.id, v) for e, v in zip(t.elts, value))
            elif isinstance(t, ast.Name):
                env[t.id] = value
    missing = [n for n in names if n not in env]
    if missing:
        raise RuntimeError(f"{path}: no top-level {missing} made of literals")
    return {n: env[n] for n in names}


def function_from(path, name):
    """The top-level function `name` of the file at path, compiled from its own source alone (it may use only
    builtins), so that the real code runs without importing the file."""
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            env = {}
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), env)
            return env[name]
    raise RuntimeError(f"{path}: no function {name}")


def stand_in_finetune(flags, floatref, ns):
    ft = types.ModuleType("finetune")
    ft.ROOT = REPO
    ft.LISTS = top_level(REPO / "finetune.py", ["LISTS"])["LISTS"]
    ft.parse_betas = function_from(REPO / "finetune.py", "parse_betas")
    ft.parse_state = function_from(REPO / "finetune.py", "parse_state")
    ft.add_core_flags, ft.core_options = flags.add_core_flags, flags.core_options
    ft.exact_rotary, ft.float64_norms = floatref.exact_rotary, floatref.float64_norms
    exits = float64x_exit()

    def exact_float64(m):                       # finetune.exact_float64: Unsupported stops the run
        try:
            return floatref.exact_float64(m)
        except floatref.Unsupported as e:
            raise SystemExit(exits[e.part].format(e)) from None

    ft.exact_float64 = exact_float64
    ft.set_precision = lambda: None
    ft.setup = lambda *a, **k: context(ns.next_model())

    def select_names(spec, names, layers):
        if ns.train_refused:                    # finetune.select_names's message for a selection that is empty
            raise SystemExit(f"--train {spec!r} selects no tensor")
        return list(names)

    ft.select_names = select_names
    ft.prompt_batch = lambda ctx: ctx["prompts"]
    ft.fp_grads = lambda m, names, ids, labels: (1.0, {n: m.state() for n in names})
    ft.first_answer_logits_fp = lambda ctx: ctx["model"].state()
    ft.first_answer_logits_int = lambda ctx, ilm: "int"
    ft.logit_compare = lambda a, b: dict(n=1, top1_agree=int(a == b), mean_kl=0.0, max_kl=0.0, max_abs_diff=0.0,
                                         mean_abs_diff=0.0)       # finetune.logit_compare's keys
    ft.grad_compare = lambda a, b, names, exact=False: (
        {n: dict(one_minus_cos=0.0, rel_l2=0.0, sign_agree=1.0, sign_agree_weighted=1.0) for n in names}, 1.0)

    def grad_check(m, ilm, names, ids, labels, fp_ref=None, int_grads=None):
        if int_grads is not None:
            int_grads.update({n: "int" for n in names})
        return dict(fp_loss=1.0, int_loss=1.0, tensors={})

    ft.grad_check = grad_check
    ft.grad_table = lambda check: {}
    return ft


def stand_in_intft(flags, floatref, ns):
    intft = types.ModuleType("intft")
    intft.__path__ = []
    core = types.ModuleType("intft.core")
    core.__file__ = str(REPO / "intft" / "core.py")
    for k, v in top_level(core.__file__, ["A", "P", "R", "LIMIT", "REVISION", "DEFAULTS", "LEGACY"]).items():
        setattr(core, k, v)                     # intft/core.py's own values, read from its text

    def bits(x):
        raise NotImplementedError("stand-in intft.core.bits: needs torch")

    core.bits = bits
    core._PROF = {}
    core.set_profile = lambda on: None

    def selftest(device):
        if ns.selftest_fails:
            raise AssertionError("stand-in self-test failure")
        return dict(passed=True)

    core.selftest = selftest

    class IntLM:
        def __init__(self, m, fracs, names, gemm="int8", extra_bits=0, state=None, **options):
            if ns.build_fails:
                raise ValueError("stand-in build refused")
            self.options, self.low, self.shifted = options, 0, 0

        def describe(self):
            o = self.options
            return dict(core_revision=core.REVISION, activation_fraction_bits=o["frac"],
                        residual_fraction_bits=o["res_frac"], gradient_bits=o["grad_bits"],
                        first_results_arithmetic=False, loss_probability_fraction_bits=42,
                        loss_gradient_rows_sum_to_zero=True, state_bits=None)

    intft.IntLM, intft.core, intft.floatref, intft.flags = IntLM, core, floatref, flags
    core.IntLM = IntLM
    intft.fraction_summary = lambda fracs: {}
    return intft


def install():
    """Put the stand-ins in sys.modules (module docstring). The namespace returned also carries the scenario:
    next_model (a function returning the model finetune.setup gives), build_fails, selftest_fails and
    train_refused."""
    ns = types.SimpleNamespace(REPO=REPO, next_model=model, build_fails=False, selftest_fails=False,
                               train_refused=False)
    ns.torch = stand_in_torch()
    ns.transformers = types.ModuleType("transformers")
    ns.transformers.__version__ = "stand-in"
    ns.flags = load(REPO / "intft" / "flags.py", "intft.flags")
    ns.floatref = load(REPO / "intft" / "floatref.py", "intft.floatref")
    ns.ft = stand_in_finetune(ns.flags, ns.floatref, ns)
    ns.intft = stand_in_intft(ns.flags, ns.floatref, ns)
    sys.modules.update({"transformers": ns.transformers, "finetune": ns.ft, "intft": ns.intft,
                        "intft.core": ns.intft.core, "intft.floatref": ns.floatref, "intft.flags": ns.flags})
    return ns
