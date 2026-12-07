"""A sandbox checkpoint for tests/tools/models: DIR/config.json (num_hidden_layers) and DIR/model.safetensors with
the three MLP projections of every layer (gate and up 40x16, down 16x40), float32 values that are whole numbers
of 2^-12 within [-2000, 2000) * 2^-12, so finetune.py's snapping (intft.grid.snap_tensor, fraction 12 for a 2-D
projection) keeps them unchanged. The values depend on the folder's name only.
  python3 make_model.py DIR LAYERS        (PYTHONPATH must hold stubs/: the safetensors stand-in)
Exit status: 0 written; 2 wrong arguments.
"""
import json
import sys
from pathlib import Path

import numpy as np
import safetensors.torch


def main(argv):
    if len(argv) != 2 or not argv[1].isdigit():
        print("usage: python3 make_model.py DIR LAYERS", file=sys.stderr)
        return 2
    d, layers = Path(argv[0]), int(argv[1])
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(dict(num_hidden_layers=layers)) + "\n")
    r = np.random.default_rng(sum(map(ord, d.name)))
    t = {}
    for layer in range(layers):
        for k, shape in (("gate", (40, 16)), ("up", (40, 16)), ("down", (16, 40))):
            codes = r.integers(-2000, 2000, size=shape)
            t[f"model.layers.{layer}.mlp.{k}_proj.weight"] = (codes * 2.0 ** -12).astype(np.float32)
    safetensors.torch.save_file(t, str(d / "model.safetensors"))
    print(f"{d}: {layers} layers, {sum(v.size for v in t.values())} weights")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
