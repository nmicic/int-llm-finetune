"""Stand-in for the few torch calls of tools/precision_ladder.py, tools/compare_trained.py and intft/grid.py, on
numpy (this Mac has no PyTorch). Used only by the checks of tests/tools/ladder, which put this folder first on the
module path. A Tensor wraps a numpy array; the operations keep numpy's types, as torch keeps its own (int64 stays
int64, a comparison gives booleans). device= arguments are accepted and ignored."""
import numpy as np

int64, int32, float64, float32 = np.int64, np.int32, np.float64, np.float32
__version__ = "stand-in"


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
        for x in args:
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

    def __lt__(self, o):
        return Tensor(self.a < _a(o))

    def __gt__(self, o):
        return Tensor(self.a > _a(o))

    def __ne__(self, o):
        return Tensor(self.a != _a(o))

    def __eq__(self, o):
        return Tensor(self.a == _a(o))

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

    def tolist(self):
        return self.a.tolist()

    def __int__(self):
        return int(self.a)

    def __float__(self):
        return float(self.a)

    def __bool__(self):
        return bool(self.a)

    __hash__ = None


def tensor(x, dtype=None):
    return Tensor(np.asarray(x, dtype=dtype))


def round(x):  # noqa: A001  (torch.round: halves to even, as numpy's)
    return Tensor(np.round(_a(x)))


def floor(x):
    return Tensor(np.floor(_a(x)))


def sign(x):
    return Tensor(np.sign(_a(x)))


def copysign(x, y):
    return Tensor(np.copysign(_a(x), _a(y)))


def no_grad():
    def deco(f):
        return f
    return deco


class _Cuda:
    @staticmethod
    def empty_cache():
        pass


cuda = _Cuda()
