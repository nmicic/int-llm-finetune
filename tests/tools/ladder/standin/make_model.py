"""Stand-in checkpoint for the checks of tests/tools/ladder: DIR/config.json and DIR/model.safetensors holding, per
layer, the three MLP matrices (gate and up 40x16, down 16x40) as float32 values on the release grid with F = 12
(codes within +-2000, so intft.grid.snap_tensor keeps F = 12). The values depend only on the folder's name.

Usage: python3 make_model.py DIR LAYERS   (needs numpy and this folder's safetensors stand-in on the module path)
Exit status: 0 written; 2 wrong arguments."""
import json
import sys
from pathlib import Path

import numpy as np
import safetensors.torch

SHAPES = (("gate", (40, 16)), ("up", (40, 16)), ("down", (16, 40)))


def make(folder, layers):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(dict(num_hidden_layers=layers)) + "\n")
    r = np.random.default_rng(sum(map(ord, folder.name)))
    tensors = {}
    for layer in range(layers):
        for kind, shape in SHAPES:
            codes = r.integers(-2000, 2000, size=shape)
            tensors[f"model.layers.{layer}.mlp.{kind}_proj.weight"] = (codes * 2.0 ** -12).astype(np.float32)
    safetensors.torch.save_file(tensors, str(folder / "model.safetensors"))
    return sum(v.size for v in tensors.values())


if __name__ == "__main__":
    if len(sys.argv) != 3 or not sys.argv[2].isdigit():
        print(__doc__.splitlines()[-2], file=sys.stderr)
        sys.exit(2)
    print(f"{sys.argv[1]}: {sys.argv[2]} layers, {make(sys.argv[1], int(sys.argv[2]))} weights")
