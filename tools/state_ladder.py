"""Compare the runs of tools/state_ladder.sh: per integer state, the step-0 gradient against autograd, the
trained codes against the wide state S0 and against the float arm, whether every answer equals S0's, seconds
per step and peak GPU memory. A state passes when its answers equal S0's on every list and at least
99.99% of its trained codes equal S0's.
Usage: python3 tools/state_ladder.py RESULTS.json TRAINED_DIR OUT_DIR"""
import json
import sys
from pathlib import Path

import safetensors.torch
import torch

res, work, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), Path(sys.argv[3])
PASS = 0.9999


def codes(name, arm):
    st = safetensors.torch.load_file(str(work / f"{name}.{arm}.master.safetensors"), device="cuda")
    return {n: torch.round(t.double() * 4096).to(torch.int32) for n, t in st.items()}


def same(a, b):
    n = sum(t.numel() for t in a.values())
    eq = sum(int((a[k] == b[k]).sum()) for k in a)
    return eq, n


runs = {r["name"]: r for r in res["runs"]}
ref = codes("S0", "int")
fp = codes("fp", "fp") if "fp" in runs else None
ref_texts = runs["S0"]["arms"]["int"]["history"][-1]["texts"]
rows = []
for name, r in runs.items():
    if "int" not in r["arms"]:
        continue
    a = r["arms"]["int"]
    c = codes(name, "int")
    eq, n = same(c, ref)
    feq, _ = same(c, fp) if fp else (None, n)
    texts = a["history"][-1]["texts"]
    diff_lists = [k for k in ref_texts if texts.get(k) != ref_texts[k]]
    gc = a.get("grad_check", {})
    cos = [v["cos"] for v in gc.get("tensors", {}).values()]
    sg = [v["sign_agree"] for v in gc.get("tensors", {}).values()]
    final = a["history"][-1]
    rows.append(dict(state=name, bits=a["describe"]["state_bits"], min_cos=min(cos) if cos else None,
                     min_sign_agree=min(sg) if sg else None, codes=n, same_as_S0=eq, differ_from_S0=n - eq,
                     share_same_as_S0=eq / n, same_as_fp=feq, share_same_as_fp=feq / n if fp else None,
                     answers_equal_S0=not diff_lists, lists_differing=diff_lists,
                     edit_train=final.get("edit_train"), edit_heldout=final.get("edit_heldout"),
                     control_same=final.get("control_same"), sha256=a["sha256"],
                     seconds_per_step=round(a["seconds_per_step"], 4), peak_gpu_gib=a["peak_gpu_gib"],
                     passes=not diff_lists and eq / n >= PASS))
passing = [r for r in rows if r["passes"]]
order = ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]
width = lambda r: sum(v for k, v in r["bits"].items())
narrowest = min(passing, key=width)["state"] if passing else None
fp_arm = runs.get("fp", {}).get("arms", {}).get("fp")
lines = ["# Narrow integer training state", "",
         "TinyLlama, the first recipe (mlp@17, deadzone 4096, 12 steps, Lion betas, int8 products), integer arm "
         "once per state. Codes are compared with the wide state S0 and with the float arm. A state passes when "
         "its answers equal S0's on every list and at least 99.99% of its codes equal S0's.", "",
         "| state | bits (act, delta, grad, mom) | step-0 min cos | min sign agree | same as S0 | differ | same as float "
         "| answers = S0 | edits | s/step | peak GiB | passes |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    b = r["bits"]
    lines += [f"| {r['state']} | {b['act']}, {b['delta']}, {b['grad']}, {b['mom']} | {r['min_cos']:.6f} | "
              f"{r['min_sign_agree']:.4f} | {100 * r['share_same_as_S0']:.4f}% | {r['differ_from_S0']:,} | "
              f"{100 * r['share_same_as_fp']:.4f}% | {'yes' if r['answers_equal_S0'] else 'no: ' + ', '.join(r['lists_differing'])} | "
              f"{r['edit_train']}/6, {r['edit_heldout']}/5 | {r['seconds_per_step']} | {r['peak_gpu_gib']} | "
              f"{'yes' if r['passes'] else 'no'} |"]
if fp_arm:
    lines += ["", f"Float arm: {fp_arm['seconds_per_step']:.3f} s/step, {fp_arm['peak_gpu_gib']} GiB."]
lines += ["", f"Narrowest passing state: {narrowest or 'none'}.", ""]
out.mkdir(parents=True, exist_ok=True)
(out / "summary.md").write_text("\n".join(lines))
(out / "summary.json").write_text(json.dumps(dict(rows=rows, narrowest_passing=narrowest), indent=1) + "\n")
print("\n".join(lines))
