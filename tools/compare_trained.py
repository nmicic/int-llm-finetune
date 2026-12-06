"""Trained tensors saved by finetune.py --save-trained, compared element by element with a reference file:
identical share and number differing per file (any value difference counts as a different code). With
--base-model DIR (the untrained checkpoint) also the agreement on the codes that moved: of the weights that
changed in the reference or the other file, the share that is identical in both.
Usage: python3 tools/compare_trained.py REF.safetensors OTHER.safetensors [...] [--base-model DIR] [--json OUT]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import safetensors
import safetensors.torch
import torch

from intft.grid import snap_tensor, start_fraction


def option(args, flag):
    if flag not in args:
        return args, None
    i = args.index(flag)
    return args[:i] + args[i + 2:], args[i + 1]


def base_tensors(model_dir, names):
    """The named tensors of the untrained checkpoint, one at a time, as float32 on the GPU, snapped to the
    release grid as finetune.py snaps them (the untrained codes)."""
    out = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        with safetensors.safe_open(str(f), framework="pt", device="cuda") as h:
            for n in names:
                if n in h.keys():
                    t = h.get_tensor(n).float()
                    start = start_fraction(n, t)
                    if start is None:
                        raise SystemExit(f"--base-model: {n} is not a trained weight")
                    snap_tensor(t, start)
                    out[n] = t
    missing = [n for n in names if n not in out]
    if missing:
        raise SystemExit(f"--base-model: not in the checkpoint: {missing[:4]}")
    return out


args = sys.argv[1:]
args, out_path = option(args, "--json")
args, base_dir = option(args, "--base-model")
ref = safetensors.torch.load_file(args[0], device="cuda")
base = base_tensors(base_dir, list(ref)) if base_dir else None
out = dict(reference=Path(args[0]).name, files={})
if base is not None:
    out["reference_moved"] = sum(int((ref[k] != base[k]).sum()) for k in ref)
for f in args[1:]:
    b = safetensors.torch.load_file(f, device="cuda")
    n = sum(t.numel() for t in ref.values())
    eq = sum(int((ref[k] == b[k]).sum()) for k in ref)
    row = dict(weights=n, identical=eq, differ=n - eq, identical_share=eq / n)
    if base is not None:
        moved = sum(int(((ref[k] != base[k]) | (b[k] != base[k])).sum()) for k in ref)
        row.update(moved=sum(int((b[k] != base[k]).sum()) for k in ref), moved_either=moved,
                   identical_of_moved=moved - (n - eq), identical_share_of_moved=(moved - (n - eq)) / moved if moved else None)
    out["files"][Path(f).name] = row
print(json.dumps(out, indent=1))
if out_path:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
