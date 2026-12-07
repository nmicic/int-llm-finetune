"""Stand-in for torch in the sandbox of tests/tools/models (the workstation has no PyTorch), on numpy.

It covers only the calls that tools/compare_trained.py, tools/precision_ladder.py (load_run) and intft/grid.py
(round_half_away, start_fraction, snap_tensor) make on tensors of the sandbox models: element-wise arithmetic,
comparisons, shifts, rounding, sums and dtype conversions on one CPU "device". It is not torch: no autograd, no
GPU, no promotion rules beyond numpy's.
"""
import numpy as np

int64, int32, float64, float32, bool = np.int64, np.int32, np.float64, np.float32, np.bool_   # noqa: A001
__version__ = "sandbox"


def _a(x):
    return x.a if isinstance(x, Tensor) else x


class Tensor:
    def __init__(self, a):
        self.a = np.asarray(a)

    @property
    def dtype(self):
        return self.a.dtype.type

    @property
    def ndim(self):
        return self.a.ndim

    @property
    def shape(self):
        return self.a.shape

    @property
    def data(self):
        return self

    def numel(self):
        return int(self.a.size)

    def detach(self):
        return self

    def cpu(self):
        return self

    def contiguous(self):
        return self

    def numpy(self):
        return self.a

    def double(self):
        return Tensor(self.a.astype(np.float64))

    def float(self):
        return Tensor(self.a.astype(np.float32))

    def to(self, *args, **kw):
        for x in args + tuple(kw.values()):
            if isinstance(x, type) and issubclass(x, np.generic):
                return Tensor(self.a.astype(x))
        return self

    def copy_(self, other):
        self.a[...] = _a(other)
        return self

    def clone(self):
        return Tensor(self.a.copy())

    def __mul__(self, o):
        return Tensor(self.a * _a(o))
    __rmul__ = __mul__

    def __add__(self, o):
        return Tensor(self.a + _a(o))
    __radd__ = __add__

    def __sub__(self, o):
        return Tensor(self.a - _a(o))

    def __rsub__(self, o):
        return Tensor(_a(o) - self.a)

    def __neg__(self):
        return Tensor(-self.a)

    def __abs__(self):
        return Tensor(np.abs(self.a))

    def __rshift__(self, o):
        return Tensor(self.a >> _a(o))

    def __lshift__(self, o):
        return Tensor(self.a << _a(o))

    def __ne__(self, o):
        return Tensor(self.a != _a(o))

    def __eq__(self, o):
        return Tensor(self.a == _a(o))

    def __lt__(self, o):
        return Tensor(self.a < _a(o))

    def __gt__(self, o):
        return Tensor(self.a > _a(o))

    def __or__(self, o):
        return Tensor(self.a | _a(o))

    def __and__(self, o):
        return Tensor(self.a & _a(o))

    def abs(self):
        return Tensor(np.abs(self.a))

    def sum(self):
        return Tensor(self.a.sum())

    def max(self):
        return Tensor(self.a.max())

    def min(self):
        return Tensor(self.a.min())

    def all(self):
        return Tensor(self.a.all())

    def clamp(self, lo, hi):
        return Tensor(np.clip(self.a, lo, hi))

    def __int__(self):
        return int(self.a)

    def __float__(self):
        return float(self.a)

    def __bool__(self):
        return bool(self.a)

    __hash__ = None


def round(x):          # noqa: A001  (torch's name)
    return Tensor(np.round(x.a))


def floor(x):
    return Tensor(np.floor(x.a))


def copysign(x, y):
    return Tensor(np.copysign(x.a, _a(y)))


def no_grad():
    def deco(f):
        return f
    return deco


class _Cuda:
    @staticmethod
    def empty_cache():
        pass


cuda = _Cuda()
