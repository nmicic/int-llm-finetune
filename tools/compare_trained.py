"""Trained tensors saved by finetune.py --save-trained, compared element by element with a reference file:
identical share and number differing per file (any value difference counts as a different code).
Usage: python3 tools/compare_trained.py REF.safetensors OTHER.safetensors [...] [--json OUT]"""
import json
import sys
from pathlib import Path

import safetensors.torch

args = sys.argv[1:]
out_path = None
if "--json" in args:
    i = args.index("--json")
    out_path = Path(args[i + 1])
    args = args[:i] + args[i + 2:]
ref = safetensors.torch.load_file(args[0], device="cuda")
out = dict(reference=Path(args[0]).name, files={})
for f in args[1:]:
    b = safetensors.torch.load_file(f, device="cuda")
    n = sum(t.numel() for t in ref.values())
    eq = sum(int((ref[k] == b[k]).sum()) for k in ref)
    out["files"][Path(f).name] = dict(weights=n, identical=eq, differ=n - eq, identical_share=eq / n)
print(json.dumps(out, indent=1))
if out_path:
    out_path.write_text(json.dumps(out, indent=1) + "\n")
