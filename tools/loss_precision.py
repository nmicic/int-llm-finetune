#!/usr/bin/env python3
"""Training-batch loss of one checkpoint, scored on every answer token by up to four sources, so that a gap
between the float arm's and the integer arm's loss can be put on one of the two:
  fp32      the float32 model as loaded (what the float arm trains)
  int       the integer core on the same grid weights, with the core options of the flags; the JSON records them
            (core_options, every key) and the core's describe()
  fp64      transformers' own float64: model.double() as transformers computes it, its rotary tables and norms
            still formed in float32. Not exact; the committed files below compare against it
  float64x  the exact float64 reference: model.double() with intft/floatref.py's exact_float64 (as finetune.py
            --fp-dtype float64x builds it; nothing else here builds one). Where floatref refuses the model (no
            rotary module of the default rope type, a norm it does not patch, eager attention), nothing replaces
            it: the JSON records float64x None and refs_skipped {"float64x": "<part>: <floatref's message>"}
Each source is compared with fp64 and with float64x (keys SOURCE_vs_REFERENCE: loss gap, largest token loss gap,
largest and mean logit difference, top-1 agreement), the answer tokens where int and fp32 differ most are listed,
and the loss the core computes itself is reported (int_loss_core). fp64_loss_with_probability_floored_to_2^-P
emulates from fp64 how an earlier core printed its loss: -log of its fixed-point probability with P fractional
bits, at least one unit (the core now returns a float64 logsumexp over its integer logits).

Usage:
  loss_precision.py --model DIR --out FILE [--format auto] [--data data/capital_edit.json] [--gemm int8] [--top 8]
                    [--frac N] [--res-frac N] [--norm-rows [on|off]] [--grad-bits N] [--legacy] [--attn int64|f64]
                    [--no-prefix]
The core flags are finetune.py's (intft/flags.py): today's defaults --frac 24 --res-frac 32 --grad-bits 32;
--legacy for the first results' arithmetic. The integer model trains nothing; its tensor selection is mlp@ of the
last layer, as in the committed files. The JSON holds no paths: the model folder's name and the data file's name.

Exit status (docs/conventions.md): 0 written, every source scored; 1 a step failed (a traceback; nothing written);
2 refused input, nothing written (argparse, including --legacy with a core flag it sets and a --res-frac below
--frac); 3 written, but float64x was skipped (refs_skipped names it and floatref's reason).

Committed files this tool produced, each with the command that reproduces it with today's code (on the GPU
host; <MODEL_TINYLLAMA> and <MODELS_DIR> are the paths of config.local.sh, NEW a new folder: a committed one is
never overwritten):
  results/tinyllama-master-x5/loss_precision.json
    tools/remote.sh tools/locked.sh tools/loss_precision.py --legacy --model <MODEL_TINYLLAMA> --format zephyr \\
      --out results/NEW/loss_precision.json
  results/models-master-x5/qwen25.loss_precision.json
    tools/remote.sh tools/locked.sh tools/loss_precision.py --legacy --model <MODELS_DIR>/qwen25 --format template \\
      --out results/NEW/qwen25.loss_precision.json
  results/models-master-x5/qwen3.loss_precision.json
    tools/remote.sh tools/locked.sh tools/loss_precision.py --legacy --model <MODELS_DIR>/qwen3 --format template \\
      --out results/NEW/qwen3.loss_precision.json
  results/models-master-x5/smol17.loss_precision.json
    tools/remote.sh tools/locked.sh tools/loss_precision.py --legacy --model <MODELS_DIR>/smol17 --format template \\
      --out results/NEW/smol17.loss_precision.json
  results/recheck/qwen3.loss_precision.json
    tools/remote.sh tools/locked.sh tools/loss_precision.py --legacy --model <MODELS_DIR>/qwen3 --format template \\
      --out results/NEW/qwen3.loss_precision.json
All five came with commit 7f84059, made by the code of that day, whose integer arithmetic is --legacy's. A rerun
reproduces the method, not every number, for two reasons:
  - the batch: those runs had 14 rows, the six edit_train pairs and an earlier eight-prompt preserve set
    (entries 0-3 and 14-17 of today's preserve_train in data/capital_edit.json, as the [preserve_train] lines of
    the folders' logs list them). No data file in the repo holds that set; today's file gives 30 rows;
  - int_loss_core: the four files outside results/recheck/ hold that core's floored loss (compare their
    fp64_loss_with_probability_floored_to_2^-P); results/recheck/qwen3.loss_precision.json and today's core give
    the float64 logsumexp over the integer logits, equal to loss.int.
Those files have no core_options, describe, sources or float64x: their fp64 is transformers' own double, and none
of their numbers is against the exact reference. Rerun them (with --legacy) for that.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import finetune as ft  # noqa: E402
import intft  # noqa: E402
from intft import floatref  # noqa: E402  (the one builder of the exact float64 reference)

SOURCES = {
    "fp32": "the float32 model as loaded (what the float arm trains), its logits in float64",
    "int": "the integer core on the same grid weights, with core_options (describe)",
    "fp64": "transformers' own float64 (model.double() as loaded): not exact, its rotary tables and norms are "
            "formed in float32",
    "float64x": "the exact float64 reference: model.double() with intft/floatref.py's exact_float64 (float64 "
                "rotary tables and norms)",
}
PAIRS = (("fp32", "fp64"), ("int", "fp64"), ("fp32", "float64x"), ("int", "float64x"), ("fp64", "float64x"))


def token_losses(logits, want):
    """Per-token cross-entropy in float64. logits [n, vocab], want [n]."""
    lg = logits.double()
    return torch.logsumexp(lg, -1) - lg.gather(1, want[:, None])[:, 0]


def answer_rows(ctx):
    """The training batch and its answer tokens: ids, labels, rows (flat positions b * T + t that predict an
    answer token), target (those tokens), shape (B, T), tokens (how many)."""
    ids, labels = ctx["batch"]
    b, t = ids.shape
    want = torch.full_like(labels, -100)
    want[:, :-1] = labels[:, 1:]
    rows = (want.reshape(-1) != -100).nonzero()[:, 0]
    return dict(ids=ids, labels=labels, rows=rows, target=want.reshape(-1)[rows], shape=(b, t),
                tokens=int(rows.numel()))


def forward(model, batch):
    """The model's logits at the answer rows, as float64."""
    b, t = batch["shape"]
    with torch.no_grad():
        return model(input_ids=batch["ids"], use_cache=False).logits.reshape(b * t, -1)[batch["rows"]].double()


def int_pass(ilm, batch):
    """The integer core's logits at the answer rows, and the loss it computes itself."""
    logits = ilm.logits(batch["ids"], batch["rows"]).to(batch["ids"].device)
    return logits, float(ilm.loss_and_grads(batch["ids"], batch["labels"])[0])


def exact_reference(model):
    """floatref.exact_float64 on the model, already converted with model.double(): (patch info, None), or (None,
    "<part>: <floatref's message>") where floatref refuses the model, which is then not a reference."""
    try:
        return floatref.exact_float64(model), None
    except floatref.Unsupported as e:
        return None, f"{e.part}: {e}"


def compare(logits, per, k, ref):
    d = (logits[k] - logits[ref]).abs()
    gaps = per[k] - per[ref]
    return dict(loss_gap=float(gaps.sum()), max_abs_token_loss_gap=float(gaps.abs().max()),
                max_abs_logit_diff=float(d.max()), mean_abs_logit_diff=float(d.mean()),
                top1_agree=int((logits[k].argmax(-1) == logits[ref].argmax(-1)).sum()))


def score(logits, batch, top, tok):
    """The losses and comparisons of the sources in logits ({name: [answer tokens, vocab]})."""
    target, rows, t = batch["target"], batch["rows"], batch["shape"][1]
    per = {k: token_losses(v, target) for k, v in logits.items()}
    out = dict(loss={k: float(v.sum()) for k, v in per.items()})
    for k, ref in PAIRS:
        if k in logits and ref in logits:
            out[f"{k}_vs_{ref}"] = compare(logits, per, k, ref)
    gap = (per["int"] - per["fp32"]).abs()
    worst = []
    for r in gap.argsort(descending=True)[:top].tolist():
        i, pos = divmod(int(rows[r]), t)
        worst.append(dict(seq=i, pos=pos, token=tok.decode([int(target[r])]),
                          loss={k: round(float(v[r]), 5) for k, v in per.items()}))
    out["largest_int_vs_fp32_token_gaps"] = worst
    P = intft.core.P
    pq = torch.floor(torch.softmax(logits["fp64"], -1).gather(1, target[:, None])[:, 0] * 2.0 ** P).clamp(min=1)
    two = torch.tensor(2.0, dtype=torch.float64, device=pq.device)
    out["fp64_loss_with_probability_floored_to_2^-P"] = float(-(torch.log(pq) - P * torch.log(two)).sum())
    out["answer_tokens_with_fp64_probability_below_1e-7"] = int((per["fp64"] > 16.118).sum())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--format", default="auto")
    p.add_argument("--data", type=Path, default=ft.ROOT / "data" / "capital_edit.json")
    p.add_argument("--gemm", default="int8")
    p.add_argument("--top", type=int, default=8, help="answer tokens with the largest gaps to list")
    ft.add_core_flags(p)
    a = p.parse_args()
    options = ft.core_options(a)
    ft.set_precision()
    ctx = ft.setup(a.model, a.format, a.data, 24, "cuda")
    model = ctx["model"]
    batch = answer_rows(ctx)
    layers = model.config.num_hidden_layers
    train = f"mlp@{layers - 1}"
    out = dict(model=a.model.name, data=a.data.name, format=ctx["pr"].fmt, batch=list(batch["shape"]),
               answer_tokens=batch["tokens"], train=train, core_options=options)
    logits = {"fp32": forward(model, batch)}
    out["fp32_loss_autograd_path"] = float(ft.fp_loss(model, batch["ids"], batch["labels"]))
    names = ft.select_names(train, ctx["names"], layers)
    ilm = intft.IntLM(model, ctx["fracs"], names, gemm=a.gemm, extra_bits=0, **options)
    out["describe"] = ilm.describe()
    print(json.dumps({"core_options": options, "describe": out["describe"]}), flush=True)
    logits["int"], out["int_loss_core"] = int_pass(ilm, batch)
    del ilm
    torch.cuda.empty_cache()
    model.double()
    logits["fp64"] = forward(model, batch)
    out["float64x"], skipped = exact_reference(model)
    if skipped is None:
        logits["float64x"] = forward(model, batch)
    else:
        out["refs_skipped"] = {"float64x": skipped}
        print(json.dumps({"refs_skipped": out["refs_skipped"]}), flush=True)
    out["sources"] = {k: SOURCES[k] for k in logits}
    out.update(score(logits, batch, a.top, ctx["tok"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".new")
    tmp.write_text(json.dumps(out, indent=1) + "\n")
    os.replace(tmp, a.out)
    print(json.dumps(out, indent=1))
    return 3 if skipped else 0


if __name__ == "__main__":
    sys.exit(main())
