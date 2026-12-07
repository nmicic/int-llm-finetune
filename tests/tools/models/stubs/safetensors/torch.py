"""Stand-in for safetensors.torch in the sandbox of tests/tools/models (see __init__.py).
SB_LOADS=FILE (environment): every load_file call, a read of the whole file, appends its path as a line to FILE
(safe_open calls are not logged: tools/compare_trained.py takes only the tensor names of its first file from it,
which the real safetensors reads from the file's header)."""
import os

import torch as _torch

from . import read, write


def load_file(path, device="cpu"):
    if os.environ.get("SB_LOADS"):
        with open(os.environ["SB_LOADS"], "a") as f:
            f.write(f"{path}\n")
    return {k: _torch.Tensor(v) for k, v in read(path).items()}


def save_file(tensors, path):
    write(tensors, str(path))
