"""Training-batch loss of one checkpoint three ways: the float32 model (what the float arm trains), the
integer core's logits, and the same grid weights in float64 as the reference. Scores every answer
token, so a gap between the float arm's and the integer arm's loss can be put on one of the two. Also
reports the loss the core itself prints (int_loss_core) and a float64 emulation of how it is computed.

  python3 tools/loss_precision.py --model HF_DIR --out x.json [--format auto] [--top 8]
"""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import finetune as ft  # noqa: E402
import intft  # noqa: E402


def token_losses(logits, want):
    """Per-token cross-entropy in float64. logits [n, vocab], want [n]."""
    lg = logits.double()
    return torch.logsumexp(lg, -1) - lg.gather(1, want[:, None])[:, 0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--format", default="auto")
    p.add_argument("--data", type=Path, default=ft.ROOT / "data" / "capital_edit.json")
    p.add_argument("--gemm", default="int8")
    p.add_argument("--top", type=int, default=8, help="answer tokens with the largest gaps to list")
    a = p.parse_args()
    ft.set_precision()
    ctx = ft.setup(a.model, a.format, a.data, 24, "cuda")
    model, tok = ctx["model"], ctx["tok"]
    ids, labels = ctx["batch"]
    b, t = ids.shape
    want = torch.full_like(labels, -100)
    want[:, :-1] = labels[:, 1:]
    rows = (want.reshape(-1) != -100).nonzero()[:, 0]
    target = want.reshape(-1)[rows]
    out = dict(model=a.model.name, format=ctx["pr"].fmt, batch=[b, t], answer_tokens=int(rows.numel()))
    logits = {}
    with torch.no_grad():
        logits["fp32"] = model(input_ids=ids, use_cache=False).logits.reshape(b * t, -1)[rows].double()
    out["fp32_loss_autograd_path"] = float(ft.fp_loss(model, ids, labels))
    layers = model.config.num_hidden_layers
    names = ft.select_names(f"mlp@{layers - 1}", ctx["names"], layers)
    ilm = intft.IntLM(model, ctx["fracs"], names, gemm=a.gemm, extra_bits=0)
    logits["int"] = ilm.logits(ids, rows).to(ids.device)
    out["int_loss_core"] = float(ilm.loss_and_grads(ids, labels)[0])
    del ilm
    torch.cuda.empty_cache()
    model.double()
    with torch.no_grad():
        logits["fp64"] = model(input_ids=ids, use_cache=False).logits.reshape(b * t, -1)[rows]
    per = {k: token_losses(v, target) for k, v in logits.items()}
    out["loss"] = {k: float(v.sum()) for k, v in per.items()}
    ref = logits["fp64"]
    for k in ("fp32", "int"):
        d = (logits[k] - ref).abs()
        out[f"{k}_vs_fp64"] = dict(loss_gap=float((per[k] - per["fp64"]).sum()),
                                   max_abs_token_loss_gap=float((per[k] - per["fp64"]).abs().max()),
                                   max_abs_logit_diff=float(d.max()), mean_abs_logit_diff=float(d.mean()),
                                   top1_agree=int((logits[k].argmax(-1) == ref.argmax(-1)).sum()))
    gap = (per["int"] - per["fp32"]).abs()
    worst = []
    for r in gap.argsort(descending=True)[:a.top].tolist():
        i, pos = divmod(int(rows[r]), t)
        worst.append(dict(seq=i, pos=pos, token=tok.decode([int(target[r])]),
                          loss={k: round(float(v[r]), 5) for k, v in per.items()}))
    out["largest_int_vs_fp32_token_gaps"] = worst
    # An earlier core printed -log of its fixed-point probability (P fractional bits, at least one unit), so
    # targets with p below about 1e-7 lost precision there; the core now prints a float64 logsumexp over its
    # integer logits instead. The old floored loss, emulated from float64, for comparison with older logs:
    P = intft.core.P
    pq = torch.floor(torch.softmax(ref, -1).gather(1, target[:, None])[:, 0] * 2.0 ** P).clamp(min=1)
    out["fp64_loss_with_probability_floored_to_2^-P"] = float(-(torch.log(pq) - P * torch.log(torch.tensor(2.0,
                                                               dtype=torch.float64, device=pq.device))).sum())
    out["answer_tokens_with_fp64_probability_below_1e-7"] = int((per["fp64"] > 16.118).sum())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
