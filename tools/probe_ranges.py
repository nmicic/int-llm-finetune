#!/usr/bin/env python3
"""Probe the value ranges inside the integer core on one checkpoint: run the integer forward pass on the
training batch with every layer's backward cache kept and record, per layer, what decides which rounding
budgets of the backward pass bite. Read-only with respect to the core (public names only).

Per layer: the bit length (intft.core.bits) of every cached tensor (qh, kh, vh, p, o, u, slope, act, hm) and of
the unit-RMS rows xh of the norm caches c1, c2 (and cq, ck where the layout has q/k norms); per norm cache the
per-row 1/rms `inv` (R fractional bits): min and max bit length over rows and the number of rows with fewer
than 16, 20, 24 and more than 28, 32 bits; attention sharpness from p (P fractional bits): the share of
(batch, head, query) rows whose largest probability is at least 0.9, 0.99, 0.999, 0.999999 (over all rows; over
the rows of real tokens, padding excluded; and over real tokens after the first, whose query 0 row is always 1); the largest |value| in real units (code / 2^frac) of hm, u,
act, o, vh, qh, kh; the residual stream after the layer (bits and largest |value|). Also the embedding
residual, the final norm and head on the answer rows (rows as IntLM.backward selects them: xh bits, inv
min/max bits, logit bits, vocabulary size), and the maxima over layers with the layer that holds them.

Usage:
  probe_ranges.py --model DIR --out FILE [--train all@0] [--gemm int8] [--state act=32,...] [--batch-rows N]
                  [--frac N] [--res-frac N] [--norm-rows [on|off]] [--grad-bits N] [--legacy] [--attn int64|f64]
                  [--no-prefix]
--train only names the integer model's trained tensors; every layer is probed whatever it is (its default
all@0 makes the lowest trained layer 0, so IntLM.run(keep=True) would cache every layer as well).
The core flags are finetune.py's (intft/flags.py): today's defaults --frac 24 --res-frac 32 --grad-bits 32;
--legacy for the first results' arithmetic. The JSON records them explicitly (core_options) beside the core's
describe(); its core_revision, first_results_arithmetic, loss_probability_fraction_bits and
loss_gradient_rows_sum_to_zero are also printed.

Exit status (docs/conventions.md): 0 written; 1 a step failed (a traceback; nothing written); 2 refused input,
nothing written: a bad option (argparse, including --legacy with a core flag it sets), a bad --state, or a --train
that selects no tensor of the model (known only once the model is loaded).
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import finetune as ft  # noqa: E402
import intft  # noqa: E402
from intft.core import IntLM, bits, P, R, LIMIT  # noqa: E402  (cached entries: int64, int32 or Kept; ilm.wide)

CACHED = ("qh", "kh", "vh", "p", "o", "u", "slope", "act", "hm")
REAL = ("hm", "u", "act", "o", "vh", "qh", "kh")              # activations with frac fractional bits
NORMS = ("c1", "c2", "cq", "ck")
SHARP = (0.9, 0.99, 0.999, 0.999999)
FEW, MANY = (16, 20, 24), (28, 32)
DESCRIBE_PRINTED = ("core_revision", "first_results_arithmetic", "loss_probability_fraction_bits",
                    "loss_gradient_rows_sum_to_zero")


def bit_lengths(x, pow2):
    """Bit length of every element's magnitude."""
    return (x.abs().unsqueeze(-1) >= pow2).sum(-1)


def norm_stats(ilm, cache, pow2):
    xh, inv = ilm.wide(cache[0]), cache[1]
    b = bit_lengths(inv.reshape(-1), pow2)
    out = dict(xh_bits=bits(xh), inv_bits_min=int(b.min()), inv_bits_max=int(b.max()), rows=int(b.numel()))
    out.update({f"inv_rows_below_{n}": int((b < n).sum()) for n in FEW})
    out.update({f"inv_rows_above_{n}": int((b > n).sum()) for n in MANY})
    return out


def sharpness(p, real):
    """Share of (batch, head, query) rows whose largest probability reaches each threshold; `real` [B, T]
    marks the query positions of real tokens."""
    top = p.max(-1).values.double() / 2.0 ** P                  # [B, H, T]
    keep = real[:, None, :].expand_as(top)
    later = keep.clone()
    later[..., 0] = False                                       # query 0 sees only itself: always 1
    out = {}
    for t in SHARP:
        hit = top >= t
        out[f"ge_{t}"] = float(hit.double().mean())
        out[f"ge_{t}_real"] = float(hit[keep].double().mean())
        out[f"ge_{t}_real_after0"] = float(hit[later].double().mean())
    out["rows"], out["rows_real"], out["rows_real_after0"] = int(top.numel()), int(keep.sum()), int(later.sum())
    return out


def layer_stats(ilm, c, x, pow2, real):
    out = {"bits": {k: bits(ilm.wide(getattr(c, k))) for k in CACHED}}
    out["max_abs"] = {k: float(ilm.wide(getattr(c, k)).abs().max()) / 2.0 ** ilm.A for k in REAL}
    out["norms"] = {k: norm_stats(ilm, getattr(c, k), pow2) for k in NORMS if getattr(c, k) is not None}
    out["sharpness"] = sharpness(ilm.wide(c.p), real)
    out["residual_bits"] = bits(x)
    out["residual_max_abs"] = float(x.abs().max()) / 2.0 ** ilm.RB
    return out


def maxima(layers, final):
    """Per quantity the extreme over layers and the layer that holds it (the first, on ties)."""
    out = {}

    def put(key, values, pick=max):
        best = pick(range(len(values)), key=lambda i: (values[i], -i) if pick is max else (values[i], i))
        out[key] = dict(value=values[best], layer=best)

    for k in CACHED:
        put(f"bits.{k}", [ly["bits"][k] for ly in layers])
    for k in REAL:
        put(f"max_abs.{k}", [ly["max_abs"][k] for ly in layers])
    for k in NORMS:
        if all(k in ly["norms"] for ly in layers):
            put(f"{k}.xh_bits", [ly["norms"][k]["xh_bits"] for ly in layers])
            put(f"{k}.inv_bits_min", [ly["norms"][k]["inv_bits_min"] for ly in layers], min)
            put(f"{k}.inv_bits_max", [ly["norms"][k]["inv_bits_max"] for ly in layers])
            for n in FEW:
                put(f"{k}.inv_rows_below_{n}", [ly["norms"][k][f"inv_rows_below_{n}"] for ly in layers])
            for n in MANY:
                put(f"{k}.inv_rows_above_{n}", [ly["norms"][k][f"inv_rows_above_{n}"] for ly in layers])
    for t in SHARP:
        put(f"sharpness.ge_{t}", [ly["sharpness"][f"ge_{t}"] for ly in layers])
        put(f"sharpness.ge_{t}_real_after0", [ly["sharpness"][f"ge_{t}_real_after0"] for ly in layers])
    put("residual_bits", [ly["residual_bits"] for ly in layers])
    put("residual_max_abs", [ly["residual_max_abs"] for ly in layers])
    out["final.xh_bits"], out["final.logit_bits"] = final["xh_bits"], final["logit_bits"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", default="all@0", help="the integer model's trained tensors (default all@0)")
    p.add_argument("--gemm", default="int8")
    p.add_argument("--format", default="auto")
    p.add_argument("--max-new", type=int, default=24, help="base answers (the preserve rows' targets)")
    p.add_argument("--data", type=Path, default=ft.ROOT / "data" / "capital_edit.json")
    p.add_argument("--batch-rows", type=int, default=0, help="first N batch rows only (0: all)")
    p.add_argument("--state", default="", help="integer training state, as finetune.py --state")
    ft.add_core_flags(p)
    a = p.parse_args()
    try:
        state = ft.parse_state(a.state)
    except ValueError:
        p.error(f"--state {a.state}: expected KEY=BITS,... as finetune.py --state")
    started = time.perf_counter()
    ft.set_precision()
    ctx = ft.setup(a.model, a.format, a.data, a.max_new, "cuda", a.batch_rows)
    cfg = ctx["model"].config
    try:
        names = ft.select_names(a.train, ctx["names"], cfg.num_hidden_layers)
    except SystemExit as error:                                 # finetune's message: refused input, not a failure
        p.error(str(error))
    torch.cuda.reset_peak_memory_stats()
    ilm = IntLM(ctx["model"], ctx["fracs"], names, gemm=a.gemm, extra_bits=0, state=state, **ft.core_options(a))
    d = ilm.describe()
    print(json.dumps({"describe": {k: d.get(k) for k in DESCRIBE_PRINTED}}), flush=True)
    for prm in ctx["model"].parameters():                       # the float weights are not needed any more
        prm.data = torch.empty(0, device=prm.device)
    torch.cuda.empty_cache()
    ids, labels = ctx["batch"]
    B, T = ids.shape
    real = torch.zeros(B, T, dtype=torch.bool, device=ids.device)
    for i, (q, ans) in enumerate(ctx["items"]):
        real[i, :len(q) + len(ans)] = True
    pow2 = torch.tensor([1 << i for i in range(63)], dtype=torch.int64, device=ids.device)
    out = dict(model=a.model.name, gemm=a.gemm, core_options=ft.core_options(a), state=a.state or "wide",
               train=a.train, batch_rows=a.batch_rows, describe=d, B=B, T=T, token_rows=B * T,
               real_tokens=int(real.sum()), answer_tokens=int((labels != -100).sum()),
               constants=dict(P=P, R=R, LIMIT=LIMIT, frac=ilm.A, res_frac=ilm.RB), layers=[])
    with torch.no_grad():
        x = ilm.emb[ids.reshape(-1)].to(torch.int64) << (ilm.RB - ilm.emb_f)   # as IntLM.run
        out["embedding"] = dict(residual_bits=bits(x), residual_max_abs=float(x.abs().max()) / 2.0 ** ilm.RB)
        for i in range(ilm.L):
            x, c = ilm.layer(ilm.layers[i], x, B, T, True)
            out["layers"].append(dict(layer=i, **layer_stats(ilm, c, x, pow2, real)))
            c = None
        want = torch.full_like(labels, -100)                    # as IntLM.backward: position t predicts labels[t + 1]
        want[:, :-1] = labels[:, 1:]
        rows = (want.reshape(-1) >= 0).nonzero().squeeze(1)
        z, cn = ilm.head_codes(x[rows])
        fin = norm_stats(ilm, cn, pow2)
        out["final"] = dict(rows=int(rows.numel()), xh_bits=fin["xh_bits"], inv_bits_min=fin["inv_bits_min"],
                            inv_bits_max=fin["inv_bits_max"], logit_bits=bits(z), vocab=int(z.shape[1]),
                            logit_max_abs=float(z.abs().max()) / 2.0 ** ilm.A, norm=fin)
    out["maxima"] = maxima(out["layers"], out["final"])
    out["cache_shifts"] = int(getattr(ilm, "shifted", 0))
    out["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    out["seconds"] = round(time.perf_counter() - started, 2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(maxima=out["maxima"], final=out["final"]), indent=1), flush=True)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
