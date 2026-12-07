"""Stand-in for safetensors.torch (load_file, save_file) on the reader and writer of this package."""
import torch as _torch

from . import _read, _write


def load_file(path, device="cpu"):
    return {k: _torch.Tensor(v) for k, v in _read(path).items()}


def save_file(tensors, path):
    _write(tensors, str(path))
