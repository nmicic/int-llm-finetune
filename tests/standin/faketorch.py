"""A stand-in for torch on numpy object arrays of Python integers, for checking intft/core.py without PyTorch.

What it is
  Integer tensors hold unbounded Python integers. After every operation each result is checked against its
  dtype (int8, int16, int32 or int64): a value outside the dtype raises OverflowTrap where torch would wrap
  around without a word. A shift by a negative count, or by 64 or more, raises as well (torch leaves it
  undefined). Float tensors hold Python floats; a float64 matrix product must have integer-valued operands
  and raises unless every partial sum stays within 2^53, so a float product that passes is exact.
  torch._int_mm is emulated with its operand rules (int8 operands, m and n multiples of 32, k a multiple
  of 8, an int32 result). With TRAP.mode = "off" the range checks and the 64-bit shift limit are dropped
  and integers are unbounded: that is how the "ideal" copy of the core runs (harness.make_ideal).

What it is not
  PyTorch. It covers only what intft/core.py calls, on one CPU "device", slowly, without autograd. It
  assumes torch's semantics instead of testing them: arithmetic right shifts on signed integers, floor
  division and remainder rounding toward minus infinity (torch.div(..., rounding_mode="floor"), //, %),
  integer type promotion and numpy-style broadcasting. A pass shows that the core's integer arithmetic is
  exact and stays inside its containers for the inputs tried; it says nothing about the GPU kernels, the
  float64 backend's rounding on real hardware, or speed.

Use: `import faketorch; faketorch.install()` before the first `import torch` (harness.py does this).
"""
import builtins
import math
import sys
import traceback
import types

import numpy as np


class OverflowTrap(ArithmeticError):
    """A value left its dtype, a shift count was out of range, or a float product was not exact."""


class _Trap:
    mode = "raise"          # "raise": check every integer result; "off": unbounded integers, no checks


TRAP = _Trap()


class DType:
    def __init__(self, name, kind, bits):
        self.name, self.kind, self.bits = name, kind, bits

    def __repr__(self):
        return "torch." + self.name


int8, int16, int32, int64 = (DType(f"int{b}", "i", b) for b in (8, 16, 32, 64))
long = int64
float64 = DType("float64", "f", 64)
float32 = float64                  # the core uses float32 only to hand values to the caller
bool = DType("bool", "b", 1)       # noqa: A001  (shadows the builtin inside this module only)


def _where():
    """The innermost frames outside this module, for error messages."""
    frames = [f for f in traceback.extract_stack()[:-3] if not f.filename.endswith("faketorch.py")]
    return " < ".join(f"{f.filename.split('/')[-1]}:{f.lineno}:{f.name}" for f in frames[-4:][::-1])


def _check(a, dt, what):
    if dt.kind != "i" or TRAP.mode == "off" or a.size == 0:
        return a
    lo, hi = -(1 << (dt.bits - 1)), (1 << (dt.bits - 1)) - 1
    mn, mx = a.min(), a.max()
    if mn < lo or mx > hi:
        worst = max(abs(int(mn)), abs(int(mx))).bit_length()
        raise OverflowTrap(f"{what}: value of {worst} bits left {dt.name} at {_where()}")
    return a


def _obj(x):
    """numpy object array of Python scalars from anything array-like."""
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return x
        return np.array(x.tolist(), dtype=object).reshape(x.shape)
    return np.array(x, dtype=object)


def _promote(a, b):
    kinds = {a.kind, b.kind}
    if "f" in kinds:
        return float64
    if kinds == {"b"}:
        return bool
    if a.kind == "i" and b.kind == "i":
        return a if a.bits >= b.bits else b
    return a if a.kind == "i" else b


class Tensor:
    __array_priority__ = 1e6
    __slots__ = ("a", "dtype", "device")

    def __init__(self, a, dtype, device="cpu", what="new"):
        a = np.asarray(a).astype(np.bool_) if dtype.kind == "b" else _obj(a)
        self.a, self.dtype, self.device = _check(a, dtype, what), dtype, device

    # ---- basics
    @property
    def shape(self):
        return tuple(self.a.shape)

    def numel(self):
        return int(self.a.size)

    def __len__(self):
        return self.a.shape[0]

    def tolist(self):
        return self.a.tolist()

    def item(self):
        return self.a.item()

    def __int__(self):
        return int(self.a.item())

    def __index__(self):
        return int(self.a.item())

    def __float__(self):
        return float(self.a.item())

    def __bool__(self):
        return builtins.bool(self.a.item())

    def __repr__(self):
        return f"tensor({self.a!r}, {self.dtype})"

    def _ints(self):
        """Object array of Python ints (a bool tensor becomes 0/1)."""
        if self.dtype.kind == "b":
            return np.array(self.a.astype(np.int64).tolist(), dtype=object).reshape(self.a.shape)
        return self.a

    def _vals(self):
        return self.a if self.dtype.kind == "f" else self._ints()

    def to(self, x, *_, **__):
        if not isinstance(x, DType):
            return self                                             # a device
        if x is self.dtype:
            return self
        if x.kind == "b":
            return Tensor(np.array(self._ints().tolist()) != 0, bool, self.device)
        if x.kind == "f":
            src = self._ints()
            return Tensor(np.array([float(v) for v in src.ravel().tolist()], dtype=object).reshape(src.shape), x,
                          self.device)
        if self.dtype.kind == "f":                                  # float to integer truncates, as in torch
            vals = [int(v) for v in self.a.ravel().tolist()]
            return Tensor(np.array(vals, dtype=object).reshape(self.a.shape), x, self.device, f"to({x.name})")
        return Tensor(self._ints(), x, self.device, f"to({x.name})")

    def double(self):
        return self.to(float64)

    def float(self):
        return self.to(float64)

    def cpu(self):
        return self

    def contiguous(self):
        return self

    def clone(self):
        return Tensor(self.a.copy(), self.dtype, self.device)

    def numpy(self):
        kinds = {8: np.int8, 16: np.int16, 32: np.int32, 64: np.int64}
        return np.array(self.a.tolist(), dtype=kinds[self.dtype.bits])

    # ---- arithmetic
    def _bin(self, o, fn, what, rev=False, dtype=None):
        if isinstance(o, Tensor):
            b, bd = o._vals(), o.dtype
        else:
            b = o
            bd = float64 if isinstance(o, float) else (self.dtype if self.dtype.kind != "b" else int64)
        a = self._vals()
        r = fn(b, a) if rev else fn(a, b)
        dt = dtype or _promote(self.dtype, bd)
        if dt.kind == "b":
            dt = int64
        return Tensor(r if isinstance(r, np.ndarray) else np.array(r, dtype=object), dt, self.device, what)

    def __add__(self, o):
        return self._bin(o, lambda x, y: x + y, "add")

    __radd__ = __add__

    def __sub__(self, o):
        return self._bin(o, lambda x, y: x - y, "sub")

    def __rsub__(self, o):
        return self._bin(o, lambda x, y: x - y, "sub", rev=True)

    def __mul__(self, o):
        return self._bin(o, lambda x, y: x * y, "mul")

    __rmul__ = __mul__

    def __neg__(self):
        return self._bin(-1, lambda x, y: x * y, "neg")

    def __truediv__(self, o):
        return self._bin(o, lambda x, y: x / y, "truediv", dtype=float64)

    def __floordiv__(self, o):
        return self._bin(o, lambda x, y: x // y, "floordiv")

    def __mod__(self, o):
        return self._bin(o, lambda x, y: x % y, "mod")

    @staticmethod
    def _shift_check(counts, what):
        c = counts._ints() if isinstance(counts, Tensor) else np.array(counts, dtype=object)
        if c.size:
            mn, mx = c.min(), c.max()
            if mn < 0 or (mx > 63 and TRAP.mode != "off"):
                raise OverflowTrap(f"{what}: shift count in [{mn}, {mx}] at {_where()}")

    def __lshift__(self, o):
        self._shift_check(o, "lshift")
        return self._bin(o, lambda x, y: x << y, "lshift")

    def __rlshift__(self, o):
        self._shift_check(self, "lshift")
        return self._bin(o, lambda x, y: x << y, "lshift", rev=True)

    def __rshift__(self, o):
        self._shift_check(o, "rshift")
        return self._bin(o, lambda x, y: x >> y, "rshift")

    def __and__(self, o):
        if self.dtype.kind == "b" and isinstance(o, Tensor) and o.dtype.kind == "b":
            return Tensor(self.a & o.a, bool, self.device)
        return self._bin(o, lambda x, y: x & y, "and")

    def __or__(self, o):
        if self.dtype.kind == "b" and isinstance(o, Tensor) and o.dtype.kind == "b":
            return Tensor(self.a | o.a, bool, self.device)
        return self._bin(o, lambda x, y: x | y, "or")

    def __invert__(self):
        assert self.dtype.kind == "b"
        return Tensor(~self.a, bool, self.device)

    def _cmp(self, o, fn):
        b = o._vals() if isinstance(o, Tensor) else o
        return Tensor(np.asarray(fn(self._vals(), b)).astype(np.bool_), bool, self.device)

    def __eq__(self, o):
        return self._cmp(o, lambda x, y: x == y)

    def __ne__(self, o):
        return self._cmp(o, lambda x, y: x != y)

    def __lt__(self, o):
        return self._cmp(o, lambda x, y: x < y)

    def __le__(self, o):
        return self._cmp(o, lambda x, y: x <= y)

    def __gt__(self, o):
        return self._cmp(o, lambda x, y: x > y)

    def __ge__(self, o):
        return self._cmp(o, lambda x, y: x >= y)

    __hash__ = object.__hash__

    def __matmul__(self, o):
        x, y = self.a, o.a
        if self.dtype.kind != "f" and o.dtype.kind != "f":
            return Tensor(np.matmul(self._ints(), o._ints()), int64, self.device, "matmul")
        xi = np.array([int(v) for v in x.ravel().tolist()], dtype=object).reshape(x.shape)
        yi = np.array([int(v) for v in y.ravel().tolist()], dtype=object).reshape(y.shape)
        if any(float(p) != q for p, q in zip(xi.ravel().tolist(), x.ravel().tolist())) or \
           any(float(p) != q for p, q in zip(yi.ravel().tolist(), y.ravel().tolist())):
            raise OverflowTrap(f"float matmul of non-integers at {_where()}")
        r = np.matmul(xi, yi)
        worst = np.matmul(np.abs(xi), np.abs(yi))                   # bounds every partial sum
        if TRAP.mode != "off" and worst.size and worst.max() > (1 << 53):
            raise OverflowTrap(f"float64 matmul not exact: partial sums up to {int(worst.max()).bit_length()} "
                               f"bits at {_where()}")
        return Tensor(np.array([float(v) for v in r.ravel().tolist()], dtype=object).reshape(r.shape), float64,
                      self.device)

    # ---- shape
    def unsqueeze(self, d):
        return Tensor(np.expand_dims(self.a, d), self.dtype, self.device)

    def squeeze(self, d=None):
        return Tensor(np.squeeze(self.a, d), self.dtype, self.device)

    def reshape(self, *s):
        if len(s) == 1 and isinstance(s[0], (tuple, list)):
            s = tuple(s[0])
        return Tensor(self.a.reshape(s), self.dtype, self.device)

    view = reshape

    def permute(self, *d):
        return Tensor(np.transpose(self.a, d), self.dtype, self.device)

    def transpose(self, i, j):
        return Tensor(np.swapaxes(self.a, i, j), self.dtype, self.device)

    def t(self):
        return Tensor(self.a.T, self.dtype, self.device)

    def repeat_interleave(self, n, dim):
        return Tensor(np.repeat(self.a, n, axis=dim), self.dtype, self.device)

    def tril(self):
        return Tensor(np.tril(self.a), self.dtype, self.device)

    def _key(self, k):
        if isinstance(k, tuple):
            return tuple(self._key(i) for i in k)
        if isinstance(k, Tensor):
            return k.a if k.dtype.kind == "b" else np.array(k.a.tolist(), dtype=np.int64).reshape(k.a.shape)
        return k

    def __getitem__(self, k):
        r = self.a[self._key(k)]
        if not isinstance(r, np.ndarray):
            r = np.array(r, dtype=object if self.dtype.kind != "b" else np.bool_)
        return Tensor(r, self.dtype, self.device)

    def __setitem__(self, k, v):
        if isinstance(v, Tensor):
            v = v._ints() if self.dtype.kind != "b" and v.dtype.kind != "f" else v.a
        a = self.a.copy()
        a[self._key(k)] = v
        self.a = _check(a, self.dtype, "setitem")

    # ---- reductions
    def sum(self, dim=None, keepdim=False):
        a = self._vals()
        dt = float64 if self.dtype.kind == "f" else int64
        if dim is None:
            return Tensor(np.array(builtins.sum(a.ravel().tolist()), dtype=object), dt, self.device, "sum")
        r = a.sum(axis=dim, keepdims=keepdim)
        return Tensor(r if isinstance(r, np.ndarray) else np.array(r, dtype=object), dt, self.device, "sum")

    def _red(self, fn, afn, dim, keepdim):
        a = self._vals()
        if dim is None:
            return Tensor(np.array(fn(a.ravel().tolist()), dtype=object), self.dtype, self.device)
        r = afn(a, axis=dim, keepdims=keepdim)
        return Tensor(r if isinstance(r, np.ndarray) else np.array(r, dtype=object), self.dtype, self.device)

    def amax(self, dim=None, keepdim=False):
        return self._red(builtins.max, np.max, dim, keepdim)

    def amin(self, dim=None, keepdim=False):
        return self._red(builtins.min, np.min, dim, keepdim)

    def max(self, dim=None, keepdim=False):
        """Without dim the largest value; with dim (values, indices) as in torch (older cores use .values)."""
        if dim is None:
            return self._red(builtins.max, np.max, None, False)
        idx = self.argmax(dim)
        return types.SimpleNamespace(values=self.amax(dim, keepdim), indices=idx.unsqueeze(dim) if keepdim else idx)

    def min(self):
        return self._red(builtins.min, np.min, None, False)

    def argmax(self, dim=-1):
        flat = np.moveaxis(self._vals(), dim, -1)
        out = np.empty(flat.shape[:-1], dtype=object)
        for idx in np.ndindex(*flat.shape[:-1]):
            row = flat[idx].tolist()
            out[idx] = row.index(builtins.max(row))                 # the first largest, as in torch
        return Tensor(out, int64, self.device)

    def all(self):
        return Tensor(np.array(builtins.bool(np.all(self.a))), bool, self.device)

    def any(self):
        hit = np.any(self.a) if self.dtype.kind == "b" else np.any(self.a != 0)
        return Tensor(np.array(builtins.bool(hit)), bool, self.device)

    def abs(self):
        return Tensor(np.abs(self.a), self.dtype, self.device, "abs")

    def clamp(self, min=None, max=None):                            # noqa: A002  (torch's argument names)
        a = self.a
        if min is not None:
            m = min._ints() if isinstance(min, Tensor) else min
            a = np.where(a < m, m, a)
        if max is not None:
            m = max._ints() if isinstance(max, Tensor) else max
            a = np.where(a > m, m, a)
        return Tensor(_obj(a), self.dtype, self.device, "clamp")

    def nonzero(self):
        return Tensor(np.argwhere(self.a if self.dtype.kind == "b" else self.a != 0), int64, self.device)

    def gather(self, dim, index):
        idx = np.array(index.a.tolist(), dtype=np.int64).reshape(index.a.shape)
        return Tensor(np.take_along_axis(self.a, idx, axis=dim), self.dtype, self.device)


# ---- module-level functions
def is_tensor(x):
    return isinstance(x, Tensor)


def tensor(data, dtype=None, device="cpu"):
    if isinstance(data, Tensor):
        return data
    a = np.array(data, dtype=object)
    if dtype is None:
        flat = a.ravel().tolist()
        if any(isinstance(v, float) for v in flat):
            dtype = float64
        elif flat and all(isinstance(v, builtins.bool) for v in flat):
            dtype = bool
        else:
            dtype = int64
    if dtype.kind == "b":
        return Tensor(np.array(data, dtype=np.bool_), bool, device)
    return Tensor(a, dtype, device)


def _shape(s):
    return tuple(s[0]) if len(s) == 1 and isinstance(s[0], (tuple, list)) else tuple(s)


def full(shape, v, dtype=int64, device="cpu"):
    if dtype.kind == "b":
        return Tensor(np.full(_shape([shape]), builtins.bool(v)), bool, device)
    a = np.empty(_shape([shape]), dtype=object)
    a[...] = v
    return Tensor(a, dtype, device)


def zeros(*shape, dtype=float64, device="cpu"):
    return full(_shape(shape), 0.0 if dtype.kind == "f" else 0, dtype, device)


def ones(*shape, dtype=float64, device="cpu"):
    return full(_shape(shape), 1.0 if dtype.kind == "f" else 1, dtype, device)


def zeros_like(x):
    return full(x.shape, 0.0 if x.dtype.kind == "f" else 0, x.dtype, x.device)


def ones_like(x):
    return full(x.shape, 1.0 if x.dtype.kind == "f" else 1, x.dtype, x.device)


def full_like(x, v):
    return full(x.shape, v, x.dtype, x.device)


def arange(n, device="cpu"):
    return Tensor(np.array(list(range(n)), dtype=object), int64, device)


def stack(ts, dim=0):
    return Tensor(np.stack([t.a for t in ts], axis=dim), ts[0].dtype, ts[0].device)


def cat(ts, dim=0):
    ts = list(ts)
    dt = ts[0].dtype
    for t in ts[1:]:
        dt = _promote(dt, t.dtype)
    arrs = [t._ints() if dt.kind != "b" and t.dtype.kind != "f" else t.a for t in ts]
    return Tensor(np.concatenate(arrs, axis=dim), dt, ts[0].device)


def aminmax(x):
    flat = x.a.ravel().tolist()
    return (Tensor(np.array(builtins.min(flat), dtype=object), x.dtype, x.device),
            Tensor(np.array(builtins.max(flat), dtype=object), x.dtype, x.device))


def where(c, a, b):
    dt = a.dtype if isinstance(a, Tensor) else b.dtype
    aa = a._vals() if isinstance(a, Tensor) else a
    bb = b._vals() if isinstance(b, Tensor) else b
    return Tensor(_obj(np.where(c.a, aa, bb)), dt, c.device, "where")


def div(a, b, rounding_mode=None):
    assert rounding_mode == "floor", "only floor division is emulated"
    return a // b


def remainder(a, p):
    return a % p


def sign(x):
    vals = [(v > 0) - (v < 0) for v in x.a.ravel().tolist()]
    return Tensor(np.array(vals, dtype=object).reshape(x.a.shape), x.dtype, x.device)


def equal(a, b):
    return a.shape == b.shape and builtins.bool(np.all(a._ints() == b._ints()))


def round(x):                       # noqa: A001  (half to even, as torch.round)
    vals = [float(builtins.round(v)) for v in x.a.ravel().tolist()]
    return Tensor(np.array(vals, dtype=object).reshape(x.a.shape), float64, x.device)


def ldexp(x, e):
    ee = int(e) if isinstance(e, Tensor) else e
    vals = [math.ldexp(v, ee) for v in x.a.ravel().tolist()]
    return Tensor(np.array(vals, dtype=object).reshape(x.a.shape), float64, x.device)


def logsumexp(x, dim):
    flat = np.moveaxis(x.a, dim, -1)
    out = np.empty(flat.shape[:-1], dtype=object)
    for idx in np.ndindex(*flat.shape[:-1]):
        row = flat[idx].tolist()
        m = builtins.max(row)
        out[idx] = m + math.log(builtins.sum(math.exp(v - m) for v in row))
    return Tensor(out, float64, x.device)


def _int_mm(a, b):
    assert a.dtype is int8 and b.dtype is int8, (a.dtype, b.dtype)
    assert a.shape[0] % 32 == 0 and b.shape[1] % 32 == 0 and a.shape[1] % 8 == 0, (a.shape, b.shape)
    return Tensor(np.matmul(a.a, b.a), int32, a.device, "_int_mm")


class _NoGrad:
    def __call__(self, f):
        return f


def no_grad():
    return _NoGrad()


class _Cuda:
    @staticmethod
    def is_available():
        return False


cuda = _Cuda()


def _pad(a, pad):
    """torch.nn.functional.pad of a matrix with zeros: pad = (left, right, top, bottom)."""
    l1, r1, l0, r0 = pad
    out = np.zeros((a.shape[0] + l0 + r0, a.shape[1] + l1 + r1), dtype=object)
    out[l0:l0 + a.shape[0], l1:l1 + a.shape[1]] = a.a
    return Tensor(out, a.dtype, a.device)


def install():
    """Register this module as `torch` (with torch.nn.functional.pad) for every following import."""
    me = sys.modules[__name__]
    nn = types.ModuleType("torch.nn")
    fn = types.ModuleType("torch.nn.functional")
    fn.pad = _pad
    nn.functional = fn
    me.nn = nn
    sys.modules["torch"] = me
    sys.modules["torch.nn"] = nn
    sys.modules["torch.nn.functional"] = fn
    return me
