"""Stand-in for safetensors in the checks of tests/tools/ladder: reads and writes the real file layout (8-byte
little-endian header length, JSON header, raw little-endian data) with numpy, for the float32, float64, int32 and
int64 tensors the stand-ins use. safe_open(...).get_tensor returns a tensor of the stand-in torch."""
import json
import struct

import numpy as np
import torch as _torch

_TYPES = {"F32": np.float32, "F64": np.float64, "I32": np.int32, "I64": np.int64}
_NAMES = {v: k for k, v in _TYPES.items()}


def _read(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        head = json.loads(f.read(n))
        blob = f.read()
    head.pop("__metadata__", None)
    return {k: np.frombuffer(blob[v["data_offsets"][0]:v["data_offsets"][1]], dtype=_TYPES[v["dtype"]])
            .reshape(v["shape"]).copy() for k, v in head.items()}


def _write(tensors, path):
    head, blobs, off = {}, [], 0
    for k, v in tensors.items():
        a = np.ascontiguousarray(v.a if hasattr(v, "a") else v)
        b = a.astype(a.dtype.newbyteorder("<")).tobytes()
        head[k] = dict(dtype=_NAMES[a.dtype.type], shape=list(a.shape), data_offsets=[off, off + len(b)])
        blobs.append(b)
        off += len(b)
    h = json.dumps(head).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


class safe_open:  # noqa: N801  (the real name)
    def __init__(self, path, framework="pt", device="cpu"):
        self._tensors = _read(path)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def keys(self):
        return list(self._tensors)

    def get_tensor(self, name):
        return _torch.Tensor(self._tensors[name])
