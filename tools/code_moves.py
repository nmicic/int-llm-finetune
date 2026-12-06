"""Count how trained codes moved: exported copy against the untrained codes (by direction), and master
copy at exactly +-half a code (the ties of the export rounding). Reads the files that
`finetune.py --save-trained DIR` writes (<run>.<arm>.master.safetensors, <run>.<arm>.exported.safetensors).

  python3 tools/code_moves.py --model HF_DIR --extra-bits 5 runs/trained/mlp_17_s16_lr1_x5_dz0.int [...]
"""
import argparse
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from intft.grid import snap_tensor, start_fraction  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prefix", nargs="+", help="path prefix <dir>/<run>.<arm>")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--extra-bits", type=int, required=True)
    a = p.parse_args()
    half = 1 << (a.extra_bits - 1) if a.extra_bits else 0
    src = sorted(a.model.glob("*.safetensors"))
    out = {}
    for prefix in a.prefix:
        row = dict(weights=0, exported_up=0, exported_down=0, max_abs_exported_change=0,
                   master_at_plus_half=0, master_at_minus_half=0)
        with safe_open(f"{prefix}.exported.safetensors", "pt") as e, safe_open(f"{prefix}.master.safetensors", "pt") as m:
            for name in e.keys():
                w = next(safe_open(str(f), "pt").get_tensor(name) for f in src if name in safe_open(str(f), "pt").keys())
                w64 = w.double()
                f = snap_tensor(w64, start_fraction(name, w64))     # the release F (w64 is snapped in place)
                c0 = torch.round(w64 * 2.0 ** f)
                d = torch.round(e.get_tensor(name).double() * 2.0 ** f) - c0
                row["weights"] += d.numel()
                row["exported_up"] += int((d > 0).sum())
                row["exported_down"] += int((d < 0).sum())
                row["max_abs_exported_change"] = max(row["max_abs_exported_change"], int(d.abs().max()))
                if half:
                    dm = torch.round(m.get_tensor(name).double() * 2.0 ** (f + a.extra_bits)) - c0 * 2 ** a.extra_bits
                    row["master_at_plus_half"] += int((dm == half).sum())
                    row["master_at_minus_half"] += int((dm == -half).sum())
        out[Path(prefix).name] = row
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
