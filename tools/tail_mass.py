#!/usr/bin/env python3
"""What a fixed-point probability loses in the loss gradient: the vocabulary's tail and the rounding of the rest.

On finetune.py's training batch (same model, data and prompts), for the positions that carry a label, with the
float model in exact float64 (--fp-dtype float64x, the default) or in float32 (--fp-dtype float32, for a model
whose float64 copy does not fit; the softmax and everything after it are float64 either way):
  p   softmax of the logits over the vocabulary
  g   (p - onehot(target)) @ W: the loss gradient at the head's input, row by row (W: the output embedding)
For every B of --bits (default 30,42) let q = round(p * 2^B) / 2^B, the probability a softmax with B fractional
bits stores, and split its error q - p in two parts:
  tail      the entries stored as zero (p below 2^-(B+1)): the error is -p
  rounding  the other entries: the error is within half a unit of 2^-B
For each part and for both together, with e the error and t = e @ W its image at the head's input:
  rel_rows    |t| / |g| over all rows together (Frobenius norms): the relative error of the row gradients
  coherence   |sum over rows of t| / sum over rows of |t|: 1 when every row errs in the same direction,
              about 1 / sqrt(rows) when the rows' errors are unrelated
  rel_summed  |sum over rows of t| / |sum over rows of g|
and for the tail its share of the vocabulary's entries and its probability mass (mean and largest over rows).
A part that is coherent across rows does not average out when rows are summed into a weight gradient.

Writes one JSON file (no paths, no host names). Usage:
  tail_mass.py --model DIR --out FILE [--data data/capital_edit.json] [--format auto] [--batch-rows N]
               [--bits 30,42] [--fp-dtype float64x|float32] [--max-new 24] [--device cuda]
"""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import finetune as ft  # noqa: E402


def part_stats(e, W, g):
    """e: (rows, vocabulary) error of the stored probabilities; W: (vocabulary, hidden); g: (rows, hidden)."""
    t = e @ W
    total = t.sum(0).norm()
    per_row = t.norm(dim=1).sum()
    return dict(rel_rows=float(t.norm() / g.norm()), coherence=float(total / per_row) if float(per_row) else None,
                rel_summed=float(total / g.sum(0).norm()))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data/capital_edit.json")
    p.add_argument("--format", default="auto")
    p.add_argument("--max-new", type=int, default=24)
    p.add_argument("--batch-rows", type=int, default=0, help="the first N batch rows only (0: all)")
    p.add_argument("--bits", default="30,42", help="fractional bits of the stored probability, comma-separated")
    p.add_argument("--fp-dtype", default="float64x", choices=["float64x", "float32"])
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    bits = [int(b) for b in a.bits.split(",")]
    if not all(1 <= b <= 50 for b in bits):
        raise SystemExit("--bits: between 1 and 50 (float64 holds p * 2^B exactly only that far)")

    ctx = ft.setup(a.model, a.format, a.data, a.max_new, a.device, a.batch_rows)
    model = ctx["model"]
    ids, labels = ctx["batch"]
    patch = None
    if a.fp_dtype == "float64x":                 # after setup: the base answers come from the float32 model
        model.double()
        patch = ft.exact_float64(model)
    with torch.no_grad():
        rows = labels[:, 1:] != -100             # position t predicts ids[t + 1], as finetune.py's loss
        z = model(input_ids=ids, use_cache=False).logits[:, :-1][rows].double()
        tgt = labels[:, 1:][rows]
        W = model.get_output_embeddings().weight.double()
        if z.shape[1] != W.shape[0]:
            raise SystemExit(f"the output embedding has {W.shape[0]} rows, the logits {z.shape[1]} entries")
        n = torch.arange(len(tgt), device=z.device)
        prob = torch.softmax(z, -1)
        loss = float(-torch.log_softmax(z, -1)[n, tgt].sum())
        dz = prob.clone()
        dz[n, tgt] -= 1
        g = dz @ W
        del dz, z
        out = dict(model=a.model.name, data=a.data.name, fp_dtype=a.fp_dtype, float64x=patch,
                   batch=list(ids.shape), rows=len(tgt), vocabulary=W.shape[0], hidden=W.shape[1], loss=loss,
                   target_probability=dict(mean=float(prob[n, tgt].mean()), smallest=float(prob[n, tgt].min())),
                   torch=torch.__version__, device=torch.cuda.get_device_name() if W.is_cuda else "cpu", bits={})
        for b in bits:
            unit = 2.0 ** b
            e = torch.round(prob * unit) / unit - prob
            zero = (prob * unit) < 0.5
            mass = (prob * zero).sum(-1)
            rec = dict(threshold=2.0 ** -(b + 1),
                       tail=dict(entries_share=float(zero.double().mean()), mass_mean=float(mass.mean()),
                                 mass_largest=float(mass.max()), **part_stats(torch.where(zero, e, 0.0), W, g)),
                       rounding=part_stats(torch.where(zero, 0.0, e), W, g),
                       both=part_stats(e, W, g))
            out["bits"][str(b)] = rec
            del e, zero, mass
            print(json.dumps({b: rec}), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
