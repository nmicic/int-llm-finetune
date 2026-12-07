#!/usr/bin/env python3
"""Localise where along the depth of a model, and on which token rows, the integer core's forward and backward
passes depart from float references. One checkpoint and one core setting per run, on the training batch of
finetune.py (ft.setup: edit_train and preserve_train of --data, right-padded, loss = summed cross-entropy of the
answer tokens as ft.fp_loss and IntLM.backward compute it, no gate).

Sources (--refs chooses the float ones; the integer arm is always run):
  int      the integer core (intft.IntLM) with the --frac/--res-frac/--norm-rows/--grad-bits/--attn flags. Its
           trained names (--train, default all@0, plus the --wgrad tensor) make the lowest trained layer 0, so
           the backward pass visits every layer. IntLM.layer is wrapped to keep x after every layer (value =
           code / 2^res_frac; the input of layer 0 is the embedding), IntLM.layer_back to keep the gradient dx it
           receives for layer i (a G, value = c * 2^-e) before the original runs, IntLM.gtx to keep the two
           operands of the --wgrad tensor's weight gradient, and IntLM.gmm to keep the gradient of the --wgrad
           layer's attention output (gmm(dx2, o)). Everything runs through IntLM.backward as is.
  fp32     the float32 model as loaded (autograd, TF32 off).
  exact    model.double() made the exact float64 reference by intft/floatref.py's exact_float64, as finetune.py
           --fp-dtype float64x makes it (exact float64 rotary tables, every norm in float64, attention as loaded
           and not eager): check_core.py's fp64xn. float64_patch records floatref's patch info.
  eager    exact with attn_implementation "eager", switched in place (model.set_attn_implementation, else
           config._attn_implementation). transformers' eager attention computes its softmax in float32
           (softmax(..., dtype=torch.float32)), so this source rounds the scores and probabilities to float32.
  eager64  eager with that softmax kept in float64 (torch.nn.functional.softmax is wrapped for the pass: a float64
           input asked for float32 is computed in float64): a second exact reference through another attention
           code path. The wrapper also counts the float64 softmax calls of both eager passes, which shows the
           switch took effect (one call per layer and forward): an eager pass that made none ran another
           attention under the eager name, so it is recorded under "failures" and not as a source. Where the
           switch is impossible, eager and eager64 (those asked for) go to refs_skipped with the reason
           "attention: <why>" and are not taken.
Where floatref refuses the model (no rotary module of the default rope type, a norm it does not patch, eager
attention as loaded), none of exact, eager and eager64 is taken: refs_skipped records each one asked for with the
reason "<part>: <floatref's message>" (part rotary, norms or attention), and float64_patch has covered false, the
part and the reason. A source is never taken on a partly float32 model under one of these names.
Float sources keep the output of every decoder layer (forward hooks; retain_grad for its gradient), the input and
output gradient of the --wgrad module, and autograd's gradients of the trained names, the gradient of the
--wgrad layer's attention output (the o_proj input) and, in the eager passes, that layer's probabilities.

Per layer boundary (-1: the embedding, i: the output of layer i), over real-token rows only (padding left out),
for each pair (a, b) of PAIRS whose sources exist, relative L2 |a - b| / |b| of the residual stream and of the
gradient of the loss with respect to it, by row class (all; first: position 0 of every batch row; other) and
coordinate class (all; coord: the coordinate holding the largest |residual| of the exact source at that boundary;
rest: the other coordinates; where exact is absent, of the first of COORD_REFS present, recorded as coord_reference;
a boundary no source reached is recorded with coord None and empty tables), keys "all", "first", "other", "coord",
"rest", "first.coord", ... Also the cosine
between the error vectors (a - r) and (b - r) for the triples of ERR_COS in every class, the largest |residual|
(all rows, first rows, other rows), the largest |gradient| on first and on other rows, the share of the exact
gradient's norm on first rows, the four coordinates with the largest |residual|, and the largest |gradient| on
padded rows (should be 0). "departures" gives, per class, the first boundary in pass order (forward for the
residual, backward = top down for the gradient) where rel(int, exact) > rel(fp32, exact), and how many do.

Weight-gradient split (--wgrad, default the v projection of layer L-2): the gradient of a linear map is
sum_r u_r x_r^T over token rows r (u = gradient of the output row, x = input row). Each source's u and x come
from its own pass (the integer ones are the operands IntLM.gtx receives, before its rounding). For D = W_a - W_exact
per row class: |D_S| / |W_exact|, split into the gradient part sum (u_a - u_ex) x_ex^T, the input part
sum u_ex (x_a - x_ex)^T and their cross term; cosines between the classes' D of int and fp32; the share of
|W_exact| from first rows; the top rows by |D_r|; and checks that sum_r u_r x_r^T reproduces each source's own
weight gradient. Also: weight-gradient pairs of every trained tensor (ft.grad_compare), losses, and the
first-answer logits of every prompt (ft.logit_compare).

u split (v projection only): u = dL/dv = fold over the query heads of P^T dO. With P_ref the eager64
probabilities, u_a - u_exact = (fold(P_ref^T dO_a) - u_exact) + (u_a - fold(P_ref^T dO_a)): the part of the
gradient coming into the attention and the part of the source's own probabilities (u_split's docstring). It is
computed only with --wgrad-kind v; for any other kind u_split is recorded as {"skipped": "v projection only"}.

The JSON is written after every source, again once the boundaries, departures and pad_grad_max are computed
(before the two splits, so a split that raises leaves them on disk), and at the end. A source that raises (the
integer arm included) is recorded with its traceback under "failures" and the other sources still run.
core_sha256 is the sha256 of intft/core.py, so results of different cores can be told apart by content. The core's
describe() is recorded; its core_revision and loss_probability_fraction_bits are printed, and shown by --summary.

Usage (GPU host, under the shared lock, as tools/core_options_check.sh runs its jobs):
  probe_backward.py --model DIR --out FILE [--label NAME] [--train all@0] [--wgrad-kind v] [--wgrad-layer -2]
                    [--refs fp32,exact,eager,eager64] [--gemm int8] [--state act=32,...] [--batch-rows N]
                    [--data FILE] [--format auto] [--max-new 24]
                    [--frac N] [--res-frac N] [--norm-rows [on|off]] [--grad-bits N] [--legacy] [--attn int64|f64]
                    [--no-prefix]
  probe_backward.py --summary FILE [FILE ...] [--every N]      (stdlib only: markdown tables from the JSON files)
Committed folders, and the commands that repeat them with today's code (a rerun goes to a new folder; the remote
command reads the host's config.local.sh, so the host's shell expands $MODELS_DIR):
  results/probe-backward: SmolLM2-135M, --frac 24 --res-frac 32 --grad-bits 32, on core revision 7 (commit
    6d14eb1; the JSON records neither core_sha256 nor describe().core_revision: the tool of the day did not). The
    piece [probe-backward] of the round's manifest tools/rounds/precision.txt repeats it; by hand:
      PULL=probe-backward-rerun tools/remote.sh '. ./config.local.sh && \
        LOG=results/probe-backward-rerun/smol135.f24-g32.log tools/locked.sh tools/probe_backward.py \
        --model "$MODELS_DIR/smol135" --out results/probe-backward-rerun/smol135.f24-g32.json --label f24-g32 \
        --train all@0 --wgrad-kind v --wgrad-layer -2 --refs fp32,exact,eager,eager64 --gemm int8 \
        --batch-rows 0 --data data/capital_edit.json --frac 24 --res-frac 32 --grad-bits 32'
    It runs today's core, revision 8 (the target's entry of the loss gradient changed), so the integer source's
    gradients, departures and splits can differ from the record's; the new JSON also has core_sha256.
  results/probe-backward-v6: the same model, settings and recipe on core revision 6 (commit 24a0ba4), made before
    revision 7 and kept when revision 7 made results/probe-backward (commit 6d14eb1 says so). No command of today's
    tools runs revision 6's core; the closest is the command above into another new folder (e.g.
    results/probe-backward-v6-rerun, PULL=probe-backward-v6-rerun). What differs: the core. Revision 6 stored the
    loss probabilities with 30 fractional bits; revision 7 keeps 12 more with --grad-bits (softmax_wide) and
    revision 8 changed the target's gradient entry. The two records have the same losses, logit pairs and row
    counts, but other gradient rows, departures and splits: revision 6's integer gradient departs on first rows at
    10 of 30 boundaries from layer 26 down, revision 7's at none.
Variables:
  --model DIR        checkpoint directory (config.json, *.safetensors, tokenizer); only its name is recorded
  --out FILE         JSON result (with core_sha256, the sha256 of intft/core.py)
  --label NAME       setting name recorded in the JSON (default: from the core flags, e.g. f24-r32-g32; legacy for
                     --legacy)
  --train SPEC       the integer model's trained names (finetune.py --train syntax); must include layer 0 for the
                     backward pass to reach every boundary (float gradients below the lowest trained layer are absent)
  --wgrad-kind K     projection whose weight gradient is split by rows: q, k, v, o, gate, up, down, qkv or gate_up
  --wgrad-layer N    its layer; negative counts from the number of layers (-2: L-2, 28 on SmolLM2-135M)
  --refs LIST        float sources, a subset of fp32,exact,eager,eager64 that includes exact or fp32 (checked
                     before any pass: the departures compare int and fp32 with exact)
  --gemm, --state, --batch-rows, --data, --format, --max-new and the core flags: as tools/check_core.py (the core
                     flags are intft/flags.py's: defaults --frac 24 --res-frac 32 --grad-bits 32; the JSON records
                     them as explicit values, core_options)
  --summary FILES    print markdown tables of finished results instead of running; --every N shows every N-th
                     layer boundary (and the top one) in the per-layer tables (default 1)
Memory: the float model (float32, then float64) and the integer model with every layer's backward cache (int64)
are on the GPU one after the other; the kept rows (residual and gradient per boundary and source, real tokens
only, float64) stay on the GPU. Nothing is saved but the JSON.
Exit status (docs/conventions.md): 0 every source asked for ran (and --summary printed); 1 no source ran, or a
step outside the sources failed (setup, the comparisons; the JSON holds what was written before); 2 refused
arguments (unknown --refs, a --wgrad tensor the model lacks, a --train that selects no tensor of it, argparse),
nothing written; 3 finished, but a source failed ("failures", with its traceback) or was skipped ("refs_skipped",
with the reason).
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
FLOATS = ("fp32", "exact", "eager", "eager64")
PAIRS = (("int", "exact"), ("fp32", "exact"), ("int", "fp32"), ("eager", "exact"), ("eager64", "exact"),
         ("int", "eager64"), ("fp32", "eager64"), ("int", "eager"), ("fp32", "eager"))
ERR_COS = (("int", "fp32", "exact"), ("int", "eager", "exact"), ("fp32", "eager", "exact"),
           ("int", "fp32", "eager64"))
DESCRIBE_SHOWN = ("core_revision", "loss_probability_fraction_bits")      # of describe(), printed and summarised
COORD_REFS = ("exact", "eager64", "eager", "fp32", "int")     # coordinate reference of a boundary, first present
CLASSES = ("all", "first", "other", "coord", "rest", "first.coord", "first.rest", "other.coord", "other.rest")
WGRAD_GROUP = {"q": "self_attn", "k": "self_attn", "v": "self_attn", "o": "self_attn", "qkv": "self_attn",
               "gate": "mlp", "up": "mlp", "down": "mlp", "gate_up": "mlp"}


# ----------------------------------------------------------------------------- metrics (torch tensors in, floats out)
def class_sums(m, first, col):
    """Sums of m [rows, width] over row class x coordinate class, keyed as CLASSES."""
    rest = m.clone()
    rest[:, col] = 0
    by_col = (("", m.sum(1)), ("coord", m[:, col]), ("rest", rest.sum(1)))
    out = {}
    for rn, rm in (("", None), ("first", first), ("other", ~first)):
        for cn, v in by_col:
            out[".".join(k for k in (rn, cn) if k) or "all"] = float(v.sum() if rm is None else v[rm].sum())
    return out


def rel_l2(a, b, first, col):
    e, r = class_sums((a - b) ** 2, first, col), class_sums(b * b, first, col)
    return {k: (math.sqrt(e[k] / r[k]) if r[k] > 0 else (0.0 if e[k] == 0 else None)) for k in CLASSES}


def err_cos(a, b, ref, first, col):
    ea, eb = a - ref, b - ref
    d, na, nb = class_sums(ea * eb, first, col), class_sums(ea * ea, first, col), class_sums(eb * eb, first, col)
    return {k: (d[k] / math.sqrt(na[k] * nb[k]) if na[k] > 0 and nb[k] > 0 else None) for k in CLASSES}


def amax(t):
    return float(t.abs().max()) if t.numel() else 0.0


def boundary_record(i, S, first):
    """Metrics of one layer boundary (module docstring). The coordinate reference is the first source of
    COORD_REFS that has this boundary; when none has it the record keeps coord None and empty tables."""
    have = lambda s, kind: s in S and i in S[s][kind]
    rec = dict(boundary=i, coord_reference=None, coord=None, top_coords=[],
               max_abs_residual={}, max_abs_residual_first={}, max_abs_residual_other={},
               max_abs_grad_first={}, max_abs_grad_other={}, residual={}, grad={}, residual_error_cos={},
               grad_error_cos={})
    ref = next((s for s in COORD_REFS if have(s, "res")), None)
    if ref is None:
        rec["skipped"] = "no source has this boundary"
        return rec
    x = S[ref]["res"][i]
    colmax = x.abs().amax(0)
    top = colmax.topk(min(4, colmax.numel()))
    col = int(top.indices[0])
    rec.update(coord_reference=ref, coord=col, top_coords=[[int(j), float(v)] for v, j in zip(top.values, top.indices)])
    for s in S:
        if have(s, "res"):
            r = S[s]["res"][i]
            rec["max_abs_residual"][s] = amax(r)
            rec["max_abs_residual_first"][s] = amax(r[first])
            rec["max_abs_residual_other"][s] = amax(r[~first])
        if have(s, "grad"):
            g = S[s]["grad"][i]
            rec["max_abs_grad_first"][s] = amax(g[first])
            rec["max_abs_grad_other"][s] = amax(g[~first])
    for kind, key, ckey in (("res", "residual", "residual_error_cos"), ("grad", "grad", "grad_error_cos")):
        for a, b in PAIRS:
            if have(a, kind) and have(b, kind):
                rec[key][f"{a}-{b}"] = rel_l2(S[a][kind][i], S[b][kind][i], first, col)
        for a, b, r in ERR_COS:
            if have(a, kind) and have(b, kind) and have(r, kind):
                rec[ckey][f"{a},{b}@{r}"] = err_cos(S[a][kind][i], S[b][kind][i], S[r][kind][i], first, col)
    if have(ref, "grad"):
        g = S[ref]["grad"][i]
        tot = float((g * g).sum())
        rec["grad_share_first"] = math.sqrt(float((g[first] ** 2).sum()) / tot) if tot > 0 else None
    return rec


def departures(bounds, kind, order):
    """Per class: the first boundary in `order` where rel(int, exact) > rel(fp32, exact), and the count."""
    out = {}
    for cls in CLASSES:
        hits, seen = [], 0
        for i in order:
            m, f = bounds[i][kind].get("int-exact"), bounds[i][kind].get("fp32-exact")
            if not m or not f or m[cls] is None or f[cls] is None:
                continue
            seen += 1
            if m[cls] > f[cls]:
                hits.append(i)
        out[cls] = dict(first=hits[0] if hits else None, count=len(hits), of=seen)
    return out


def wgrad_split(S, first, rows_info, wgrads_name, head_dim, top_n=10):
    """The --wgrad weight gradient split by token rows (module docstring), and by blocks of head_dim output
    rows (kv heads for k and v, query heads for q)."""
    import torch
    ex = S["exact"]["split"] if "exact" in S and S["exact"].get("split") else None
    if ex is None:
        return dict(skipped="no exact source")
    ue, xe = ex["u"], ex["x"]
    w = ue.t() @ xe
    wn = float(w.norm())
    out = dict(tensor=wgrads_name, rows=int(ue.shape[0]), exact_norm=wn, checks={}, pairs={})
    sel = {"all": None, "first": first, "other": ~first}
    pick = lambda t, m: t if m is None else t[m]
    out["exact_share"] = {k: float((pick(ue, m).t() @ pick(xe, m)).norm()) / wn for k, m in sel.items()}
    if w.shape[0] % head_dim == 0:
        out["exact_share_by_head"] = [float(v) / wn for v in w.reshape(-1, head_dim, w.shape[1]).flatten(1).norm(dim=1)]
    for s, v in S.items():
        if v.get("split") and wgrads_name in v["wgrads"]:
            own = v["split"]["u"].t() @ v["split"]["x"]
            ref = v["wgrads"][wgrads_name]
            out["checks"][s] = float((own - ref).norm() / ref.norm())     # rows sum against the source's own gradient
    diffs = {}
    for s in ("int", "fp32", "eager", "eager64"):
        if s not in S or not S[s].get("split"):
            continue
        ua, xa = S[s]["split"]["u"], S[s]["split"]["x"]
        du, dxx = ua - ue, xa - xe
        rec = {}
        for k, m in sel.items():
            d = pick(ua, m).t() @ pick(xa, m) - pick(ue, m).t() @ pick(xe, m)
            diffs[(s, k)] = d
            rec[k] = dict(rel=float(d.norm()) / wn,
                          grad_part=float((pick(du, m).t() @ pick(xe, m)).norm()) / wn,
                          input_part=float((pick(ue, m).t() @ pick(dxx, m)).norm()) / wn,
                          cross=float((pick(du, m).t() @ pick(dxx, m)).norm()) / wn)
        # |D_r|^2 = |du_r|^2 |xa_r|^2 + |ue_r|^2 |dx_r|^2 + 2 (du_r . ue_r)(xa_r . dx_r), with D_r = du xa^T + ue dx^T
        n2 = ((du * du).sum(1) * (xa * xa).sum(1) + (ue * ue).sum(1) * (dxx * dxx).sum(1)
              + 2 * (du * ue).sum(1) * (xa * dxx).sum(1)).clamp(min=0)
        dn = n2.sqrt() / wn
        top = dn.topk(min(top_n, dn.numel()))
        rec["top_rows"] = [dict(row=rows_info[int(j)][0], pos=rows_info[int(j)][1], token=rows_info[int(j)][2],
                                rel=float(val), grad_part=float((du[j].norm() * xe[j].norm())) / wn,
                                input_part=float((ue[j].norm() * dxx[j].norm())) / wn)
                           for val, j in zip(top.values, top.indices)]
        rec["sum_row_norms"] = {k: float(dn.sum() if m is None else dn[m].sum()) for k, m in sel.items()}
        if w.shape[0] % head_dim == 0:
            hd = diffs[(s, "all")].reshape(-1, head_dim, w.shape[1])
            rec["by_head"] = [float(v) / wn for v in hd.flatten(1).norm(dim=1)]
        out["pairs"][f"{s}-exact"] = rec
    out["error_cos"] = {}
    for a, b in (("int", "fp32"), ("int", "eager"), ("fp32", "eager")):
        if (a, "all") in diffs and (b, "all") in diffs:
            out["error_cos"][f"{a},{b}@exact"] = {
                k: float((diffs[(a, k)] * diffs[(b, k)]).sum() / (diffs[(a, k)].norm() * diffs[(b, k)].norm()))
                for k in sel}
    return out


def u_split(S, first, real, realm, B, T):
    """u = dL/dv of the --wgrad layer (v projection only), per head the sum over queries t of P[t, s] dO[t]
    (dO: the gradient of the attention output, P: the probabilities), folded over the query heads of a kv head.
    With P_ref the probabilities of eager64 (float64 softmax; eager where eager64 is absent), every source's u
    splits exactly as u_a - u_exact = (mix(dO_a) - u_exact) + (u_a - mix(dO_a)), mix(dO) = fold(P_ref^T dO):
    the first term is the part of the gradient that comes into the attention (dO), the second the part of the
    source's own probabilities (for int it also holds the core's roundings inside dv = P^T dO and the fold).
    Reported per key-row class at the level of u and of the weight gradient (sum_s part_s x_exact,s^T, relative
    to |W_exact|), with cosines between the int and fp32 parts; dO itself by query-row class; and the
    attention to position 0 per head of P_ref."""
    import torch
    ref = next((k for k in ("eager64", "eager") if k in S and S[k].get("p") is not None), None)
    if ref is None or "exact" not in S or not S["exact"].get("split") or S["exact"].get("do") is None:
        return dict(skipped="needs the exact source and eager probabilities")
    P = S[ref]["p"]
    H = P.shape[1]
    ue, xe, doe = S["exact"]["split"]["u"], S["exact"]["split"]["x"], S["exact"]["do"]
    d = doe.shape[1] // H
    Gk = ue.shape[1] // d

    def mix(do):
        g = do.reshape(B, T, H, d).permute(0, 2, 1, 3)
        dv = P.transpose(-1, -2) @ g
        return dv.reshape(B, Gk, H // Gk, T, d).sum(2).permute(0, 2, 1, 3).reshape(B * T, Gk * d)[real]

    w = ue.t() @ xe
    wn = float(w.norm())
    sel = {"all": None, "first": first, "other": ~first}
    pick = lambda t, m: t if m is None else t[m]
    nrm = lambda t, m: float(pick(t, m).norm())
    rel_rows = lambda a, b, m: nrm(a - b, m) / nrm(b, m) if nrm(b, m) > 0 else None
    doe_r = doe[real]
    out = dict(p_ref=ref, heads=H, kv_heads=Gk, head_dim=d, check_mix_exact={k: rel_rows(mix(doe), ue, m)
                                                                            for k, m in sel.items()}, sources={})
    parts = {}
    for s in ("int", "fp32", "eager", "eager64"):
        if s not in S or not S[s].get("split") or S[s].get("do") is None:
            continue
        us, um = S[s]["split"]["u"], mix(S[s]["do"])
        rec = dict(do_rel=rel_rows(S[s]["do"][real], doe_r, None),
                   do_rel_by_query_rows={k: rel_rows(S[s]["do"][real], doe_r, m) for k, m in sel.items()})
        for k, m in sel.items():
            a, b = um - ue, us - um
            parts[(s, k)] = (pick(a, m).t() @ pick(xe, m), pick(b, m).t() @ pick(xe, m), pick(a, m), pick(b, m))
            un = nrm(ue, m)
            rec[k] = dict(u_rel=nrm(us - ue, m) / un, u_do_part=nrm(a, m) / un, u_p_part=nrm(b, m) / un,
                          w_rel=float((pick(us - ue, m).t() @ pick(xe, m)).norm()) / wn,
                          w_do_part=float(parts[(s, k)][0].norm()) / wn, w_p_part=float(parts[(s, k)][1].norm()) / wn)
        out["sources"][s] = rec
    cosf = lambda a, b: float((a * b).sum() / (a.norm() * b.norm())) if float(a.norm()) > 0 and float(b.norm()) > 0 else None
    out["error_cos"] = {}
    for a, b in (("int", "fp32"), ("int", "eager"), ("fp32", "eager")):
        if (a, "all") in parts and (b, "all") in parts:
            out["error_cos"][f"{a},{b}@exact"] = {
                k: dict(w_do_part=cosf(parts[(a, k)][0], parts[(b, k)][0]), w_p_part=cosf(parts[(a, k)][1], parts[(b, k)][1]),
                        u_do_part=cosf(parts[(a, k)][2], parts[(b, k)][2]), u_p_part=cosf(parts[(a, k)][3], parts[(b, k)][3]))
                for k in sel}
    q = realm.clone()
    q[:, 0] = False                                                 # real query rows after position 0
    p0 = P[..., 0].permute(0, 2, 1)[q]                              # [rows, H]: attention to position 0
    out["p_ref_to_position0"] = dict(mean=[float(v) for v in p0.mean(0)], min=[float(v) for v in p0.amin(0)],
                                     ge_0_99=[float(v) for v in (p0 >= 0.99).double().mean(0)],
                                     ge_0_999999=[float(v) for v in (p0 >= 0.999999).double().mean(0)])
    return out


# ----------------------------------------------------------------------------- passes
def float_pass(torch, ft, model, names, batch, real, pad, wmod_name, attn_name):
    """One forward and backward of the summed loss with hooks; returns the kept rows (module docstring), the
    gradient of the attention output of `attn_name` (the o_proj input, every row) and, where the attention
    returns them (eager), its probabilities [B, H, T, T]."""
    ids, labels = batch
    D = model.config.hidden_size
    params = dict(model.named_parameters())
    for n in names:
        params[n].requires_grad_(True)
    outs, cap, hooks = {}, {}, []

    def layer_hook(i):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            if h.requires_grad:
                h.retain_grad()
            outs[i] = h
        return hook

    def emb_hook(mod, inp, out):
        outs[-1] = out

    def w_hook(mod, inp, out):
        if out.requires_grad:
            out.retain_grad()
        cap["x"], cap["u"] = inp[0], out

    def o_hook(mod, inp, out):
        if inp[0].requires_grad:
            inp[0].retain_grad()
        cap["o_in"] = inp[0]

    def attn_hook(mod, inp, out):
        if isinstance(out, (tuple, list)) and len(out) > 1 and torch.is_tensor(out[1]):
            cap["p"] = out[1].detach()

    for i, ly in enumerate(model.model.layers):
        hooks.append(ly.register_forward_hook(layer_hook(i)))
    hooks.append(model.get_submodule(attn_name + ".o_proj").register_forward_hook(o_hook))
    hooks.append(model.get_submodule(attn_name).register_forward_hook(attn_hook))
    hooks.append(model.get_input_embeddings().register_forward_hook(emb_hook))
    hooks.append(model.get_submodule(wmod_name).register_forward_hook(w_hook))
    t0 = time.perf_counter()
    try:
        loss = ft.fp_loss(model, ids, labels)
        loss.backward()
    finally:
        for h in hooks:
            h.remove()
    res, grad, pad_max = {}, {}, 0.0
    for i, h in sorted(outs.items()):
        res[i] = h.detach().reshape(-1, D)[real].double()
        if i >= 0 and h.grad is not None:
            g = h.grad.reshape(-1, D)
            grad[i] = g[real].double()
            pad_max = max(pad_max, amax(g[pad]))
    split = None
    if "u" in cap and cap["u"].grad is not None:
        x, u = cap["x"].detach(), cap["u"].grad
        split = dict(u=u.reshape(-1, u.shape[-1])[real].double(), x=x.reshape(-1, x.shape[-1])[real].double())
    o_in = cap.get("o_in")
    do = o_in.grad.reshape(-1, o_in.shape[-1]).double() if o_in is not None and o_in.grad is not None else None
    probs = cap["p"].double() if "p" in cap else None
    wgrads = {n: params[n].grad.double() for n in names if params[n].grad is not None}
    for n in names:
        params[n].grad = None
        params[n].requires_grad_(False)
    out = dict(loss=float(loss.detach()), res=res, grad=grad, wgrads=wgrads, split=split, do=do, p=probs,
               pad_grad_max=pad_max, seconds=round(time.perf_counter() - t0, 2))
    del outs, cap, loss, o_in
    return out


def int_pass(torch, ilm, batch, real, pad, wname, wlayer):
    """IntLM.backward with the recording wrappers of the module docstring; IntLM.gmm is wrapped as well to keep
    the gradient of layer `wlayer`'s attention output (gmm(dx2, o), every row, before the core rounds it)."""
    ids, labels = batch
    index = {id(ly): i for i, ly in enumerate(ilm.layers)}
    orig_layer, orig_back, orig_gtx, orig_gmm = ilm.layer, ilm.layer_back, ilm.gtx, ilm.gmm
    o_w = ilm.layers[wlayer].o
    res, grad, wgrads, split, last, pad_max, do = {}, {}, {}, {}, {}, [0.0], {}
    rs = 2.0 ** -ilm.RB

    def val(g, rows):
        return torch.ldexp(g.c[rows].double(), torch.tensor(-g.e, device=g.c.device))

    def layer(ly, x, B, T, keep):
        i = index[id(ly)]
        if i == 0:
            res[-1] = x[real].double() * rs
        out = orig_layer(ly, x, B, T, keep)
        res[i] = out[0][real].double() * rs
        return out

    def layer_back(ly, dx, c, B, T, sink, is_last):
        grad[index[id(ly)]] = val(dx, real)
        if pad.numel():
            pad_max[0] = max(pad_max[0], amax(val(dx, pad)))
        return orig_back(ly, dx, c, B, T, sink, is_last)

    def gtx(g, x):
        last["args"] = (g, x)
        return orig_gtx(g, x)

    def gmm(g, w):
        r = orig_gmm(g, w)
        if w is o_w:
            do["v"] = val(r, slice(None))
        return r

    def sink(w, g):                                                 # as IntLM.loss_and_grads, plus the split operands
        g = g.round_to(ilm.gcap)
        wgrads[w.name] = torch.ldexp(g.c.double(), torch.tensor(-g.e, device=ilm.dev))
        if w.name == wname:
            gu, x = last["args"]
            split.update(u=val(gu, real), x=x[real].double() * 2.0 ** -ilm.A)

    ilm.layer, ilm.layer_back, ilm.gtx, ilm.gmm = layer, layer_back, gtx, gmm
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            loss = ilm.backward(ids, labels, sink)
    finally:
        del ilm.layer, ilm.layer_back, ilm.gtx, ilm.gmm
    return dict(loss=float(loss), res=res, grad=grad, wgrads=wgrads, split=split or None, do=do.get("v"), p=None,
                pad_grad_max=pad_max[0], seconds=round(time.perf_counter() - t0, 2))


class SoftmaxProbe:
    """Wrap torch.nn.functional.softmax for one pass: count the calls on float64 input by the dtype they ask for;
    with `promote`, a float64 input asked for float32 is computed in float64."""

    def __init__(self, torch, promote):
        self.torch, self.promote, self.calls = torch, promote, {}

    def __enter__(self):
        fn = self.torch.nn.functional
        self.orig = orig = fn.softmax

        def softmax(input, dim=None, _stacklevel=3, dtype=None):
            if self.torch.is_tensor(input) and input.dtype == self.torch.float64:
                self.calls[str(dtype)] = self.calls.get(str(dtype), 0) + 1
                if self.promote and dtype == self.torch.float32:
                    dtype = self.torch.float64
            return orig(input, dim=dim, _stacklevel=_stacklevel, dtype=dtype)

        fn.softmax = softmax
        return self

    def __exit__(self, *exc):
        self.torch.nn.functional.softmax = self.orig
        return False


def set_attention(model, impl):
    """Switch a loaded model's attention implementation in place. Returns (ok, how, reason)."""
    sep = sorted({type(m).__name__ for m in model.modules()
                  if any(k in type(m).__name__ for k in ("Sdpa", "FlashAttention"))})
    if sep:
        return False, None, f"attention classes {sep} are chosen at construction in this transformers version"
    how, err = None, None
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation(impl)
            how = "model.set_attn_implementation"
        except Exception as e:  # noqa: BLE001
            err = f"set_attn_implementation: {type(e).__name__}: {e}"
    if how is None:
        model.config._attn_implementation = impl
        how = "config._attn_implementation" + (f" (after {err})" if err else "")
    seen = sorted({str(m.config._attn_implementation) for m in model.modules()
                   if type(m).__name__.endswith("Attention") and hasattr(m, "config")}
                  or {str(model.config._attn_implementation)})
    ok = seen == [impl]
    return ok, how, None if ok else f"attention modules report {seen}"


def default_label(options):
    """The setting name of core options (ft.core_options): legacy for the first results' arithmetic, else
    f<frac>-r<res_frac>[-g<grad_bits>][-rows-on|-rows-off]."""
    o = options
    if (o["frac"], o["res_frac"], o["grad_bits"], o["norm_rows"]) == (16, 16, None, None):
        return "legacy"
    parts = [f"f{o['frac']}", f"r{o['res_frac']}"]
    if o["grad_bits"] is not None:
        parts.append(f"g{o['grad_bits']}")
    if o["norm_rows"] is not None:
        parts.append("rows-" + ("on" if o["norm_rows"] else "off"))
    return "-".join(parts)


def refuse(message):
    """Stop with status 2 (refused input, nothing written), the message on stderr."""
    print(message, file=sys.stderr, flush=True)
    raise SystemExit(2)


def float64_sources(torch, model, refs, out, take, drop):
    """The float64 sources of refs (module docstring), on the float32 model, which is converted to float64:
    exact from intft/floatref.py's exact_float64, then the eager ones from that model. Where floatref refuses
    the model, each float64 source asked for is recorded in refs_skipped and none is taken; where the switch to
    eager attention fails, the eager sources asked for are; an eager pass that made no float64 softmax call is
    dropped as failed: drop(key, message) takes it out of the sources and records it under failures."""
    asked = [k for k in ("exact", "eager", "eager64") if k in refs]
    if not asked:
        return
    from intft import floatref
    model.double()
    out["patches_from"] = "intft/floatref.py"
    try:
        out["float64_patch"] = dict(covered=True, **floatref.exact_float64(model))
    except floatref.Unsupported as e:       # nothing is left patched: no source is taken from this model
        out["float64_patch"] = dict(covered=False, part=e.part, reason=str(e))
        for k in asked:
            out.setdefault("refs_skipped", {})[k] = f"{e.part}: {e}"
        print(json.dumps({"refs_skipped": out["refs_skipped"]}), flush=True)
        return
    if "exact" in refs:
        take("exact")
    eager = [k for k in ("eager", "eager64") if k in refs]
    if eager:
        ok, how, reason = set_attention(model, "eager")
        out["attention"] = dict(switched=ok, how=how, reason=reason)
        if ok:
            for key in eager:
                with SoftmaxProbe(torch, key == "eager64") as probe:
                    take(key)
                out["attention"][key + "_float64_softmax_calls"] = probe.calls
                if key in out["sources"] and not sum(probe.calls.values()):
                    drop(key, f"{key}: the switch to eager attention ({how}) reported success, but the pass made "
                              "no float64 softmax call: it ran another attention, not eager")
            set_attention(model, "sdpa")
        else:
            for key in eager:
                out.setdefault("refs_skipped", {})[key] = f"attention: {reason or 'the switch to eager failed'}"
            print(json.dumps({"refs_skipped": out["refs_skipped"]}), flush=True)
        print(json.dumps({"attention": out["attention"]}), flush=True)


def parse_refs(text):
    """--refs as a list; stops with a message for an unknown source or a list with neither exact nor fp32."""
    refs = [r for r in text.split(",") if r]
    bad = [r for r in refs if r not in FLOATS]
    if bad:
        refuse(f"--refs: unknown sources {bad}")
    if not {"exact", "fp32"} & set(refs):
        refuse(f"--refs: {','.join(refs) or 'empty'} has neither exact nor fp32; the departures compare "
               "int and fp32 with exact, and the coordinate reference needs one of them")
    return refs


def run(a):
    refs = parse_refs(a.refs)                       # before any import or pass
    sys.path.insert(0, str(ROOT))
    import torch
    import transformers
    import finetune as ft
    import intft
    started = time.perf_counter()
    ft.set_precision()
    options = ft.core_options(a)
    out = dict(model=a.model.name, label=a.label or default_label(options), core_options=options,
               core_sha256=hashlib.sha256((ROOT / "intft" / "core.py").read_bytes()).hexdigest(),
               gemm=a.gemm, state=a.state or "wide", batch_rows=a.batch_rows, data=a.data.name,
               versions=dict(torch=torch.__version__, transformers=transformers.__version__,
                             device=torch.cuda.get_device_name()))
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        a.out.write_text(json.dumps(out, indent=1) + "\n")

    ctx = ft.setup(a.model, a.format, a.data, a.max_new, "cuda", a.batch_rows)
    model, (ids, labels) = ctx["model"], ctx["batch"]
    L = model.config.num_hidden_layers
    head_dim = getattr(model.config, "head_dim", None) or model.config.hidden_size // model.config.num_attention_heads
    layer = a.wgrad_layer + L if a.wgrad_layer < 0 else a.wgrad_layer
    wname = f"model.layers.{layer}.{WGRAD_GROUP[a.wgrad_kind]}.{a.wgrad_kind}_proj.weight"
    if wname not in ctx["names"]:
        refuse(f"--wgrad: the model has no {wname}")
    try:
        names = ft.select_names(a.train, ctx["names"], L)
    except SystemExit as error:         # finetune's message: refused input, before anything is written
        refuse(str(error))
    if wname not in names:
        names = [n for n in ctx["names"] if n in names or n == wname]
    B, T = ids.shape
    realm = torch.zeros(B, T, dtype=torch.bool, device=ids.device)
    for i, (q, ans) in enumerate(ctx["items"]):
        realm[i, :len(q) + len(ans)] = True
    real = realm.reshape(-1).nonzero().squeeze(1)
    pad = (~realm).reshape(-1).nonzero().squeeze(1)
    first = (real % T == 0)
    rows_info = [(int(r) // T, int(r) % T, int(ids.reshape(-1)[r])) for r in real.tolist()]
    out.update(train=a.train, trained_names=names, wgrad=wname, layers=L, B=B, T=T, real_tokens=int(real.numel()),
               first_rows=int(first.sum()), other_rows=int((~first).sum()), padded=int(pad.numel()),
               answer_tokens=int((labels != -100).sum()), sources={}, attention={})
    torch.cuda.reset_peak_memory_stats()
    S, logits = {}, {}

    def failed(key, message=None):
        out.setdefault("failures", {})[key] = message or traceback.format_exc()
        out["sources"].pop(key, None)
        print(f"{key} failed:\n{out['failures'][key]}", flush=True)
        S.pop(key, None)
        logits.pop(key, None)
        torch.cuda.empty_cache()
        save()

    def take(key):
        try:
            S[key] = float_pass(torch, ft, model, names, (ids, labels), real, pad, wname.rsplit(".", 1)[0],
                                f"model.layers.{layer}.self_attn")
            logits[key] = ft.first_answer_logits_fp(ctx)
        except Exception:  # noqa: BLE001 - recorded with its traceback; the other sources still run
            for n in names:
                prm = model.get_parameter(n)
                prm.grad = None
                prm.requires_grad_(False)
            return failed(key)
        out["sources"][key] = dict(loss=S[key]["loss"], seconds=S[key]["seconds"], pad_grad_max=S[key]["pad_grad_max"])
        print(json.dumps({key: out["sources"][key]}), flush=True)
        torch.cuda.empty_cache()
        save()

    # integer arm first, from the snapped float32 model; it is freed before the float passes
    t0, ilm = time.perf_counter(), None
    try:
        ilm = intft.IntLM(model, ctx["fracs"], names, gemm=a.gemm, extra_bits=0, state=ft.parse_state(a.state),
                          **ft.core_options(a))
        out["describe"] = json.loads(json.dumps(ilm.describe(), default=str))
        print(json.dumps({"describe": {k: out["describe"].get(k) for k in DESCRIBE_SHOWN}}), flush=True)
        out["int_build_seconds"] = round(time.perf_counter() - t0, 2)
        if ilm.low != 0:
            out["warning"] = f"lowest trained layer {ilm.low}: boundaries below it have no integer gradient"
        S["int"] = int_pass(torch, ilm, (ids, labels), real, pad, wname, layer)
        logits["int"] = ft.first_answer_logits_int(ctx, ilm)
        out["sources"]["int"] = dict(loss=S["int"]["loss"], seconds=S["int"]["seconds"],
                                     pad_grad_max=S["int"]["pad_grad_max"])
        print(json.dumps({"int": out["sources"]["int"]}), flush=True)
        save()
    except Exception:  # noqa: BLE001 - the core is not changed here: recorded, and the float sources still run
        failed("int")
    del ilm
    torch.cuda.empty_cache()

    if "fp32" in refs:
        take("fp32")
    float64_sources(torch, model, refs, out, take, failed)
    for prm in model.parameters():
        prm.data = torch.empty(0, device=prm.device)
    torch.cuda.empty_cache()

    # comparisons
    bounds = {i: boundary_record(i, S, first) for i in range(-1, L)}
    out["boundaries"] = [bounds[i] for i in range(-1, L)]
    out["departures"] = dict(grad=departures(bounds, "grad", list(range(L - 1, -1, -1))),
                             residual=departures(bounds, "residual", list(range(-1, L))))
    out["pad_grad_max"] = {s: S[s]["pad_grad_max"] for s in S}
    save()                                          # the boundaries are on disk even if a split raises
    out["wgrad_split"] = wgrad_split(S, first, rows_info, wname, head_dim)
    out["u_split"] = (u_split(S, first, real, realm, B, T) if a.wgrad_kind == "v"
                      else dict(skipped="v projection only"))
    out["weight_grads"] = {}
    for x, y in PAIRS:
        if x in S and y in S:
            t, wsa = ft.grad_compare(S[x]["wgrads"], S[y]["wgrads"], names, exact=True)
            out["weight_grads"][f"{x}-{y}"] = dict(sign_agree_weighted_all=wsa, tensors=t)
    out["logit_pairs"] = {f"{x}-{y}": ft.logit_compare(logits[x], logits[y]) for x, y in PAIRS
                          if x in logits and y in logits}
    out["loss"] = {s: S[s]["loss"] for s in S}
    out["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    out["total_seconds"] = round(time.perf_counter() - started, 2)
    save()
    print(json.dumps(dict(departures=out["departures"]["grad"], loss=out["loss"],
                          wgrad=out["wgrad_split"].get("pairs", {}).get("int-exact", {}).get("all"))), flush=True)
    print(f"wrote {a.out}", flush=True)
    return exit_status(out)


def exit_status(out):
    """docs/conventions.md: 1 no source ran; 3 a source asked for failed or was skipped; else 0."""
    if not out.get("sources"):
        return 1
    return 3 if out.get("failures") or out.get("refs_skipped") else 0


# ----------------------------------------------------------------------------- markdown summary (stdlib only)
def fmt(v, d=3):
    if v is None:
        return "-"
    if isinstance(v, str):
        return v
    if v == 0:
        return "0"
    return f"{v:.{d}g}"


def float64_lines(d):
    """Summary lines of one result: the core's describe() keys of DESCRIBE_SHOWN, the float64 patch and the
    float sources skipped, each with its reason. Each block ends with an empty line."""
    lines = []
    desc = d.get("describe") or {}
    if desc:
        lines += ["Core: " + ", ".join(f"{k} {'-' if desc.get(k) is None else desc[k]}" for k in DESCRIBE_SHOWN)
                  + ".", ""]
    fp = d.get("float64_patch")
    if fp:
        lines += [("Float64 patch: intft/floatref.py exact_float64, attention " + str(fp.get("attention")))
                  if fp.get("covered") else f"Float64 patch: not applied ({fp.get('part')}: {fp.get('reason')})", ""]
    if d.get("refs_skipped"):
        lines += ["Skipped sources:", ""] + [f"- {k}: {v}" for k, v in d["refs_skipped"].items()] + [""]
    return lines


def summary(files, every):
    lines = []
    for f in files:
        d = json.loads(Path(f).read_text())
        L = d["layers"]
        show = [b for b in d["boundaries"] if b["boundary"] >= 0 and (b["boundary"] % every == 0 or b["boundary"] == L - 1)]
        g = lambda b, k, p, c: (b[k].get(p) or {}).get(c)
        lines += [f"## {d['model']} {d['label']}", "",
                  f"Options {d['core_options']}; trained {d['train']} + {d['wgrad']}; batch {d['B']} x {d['T']}, "
                  f"{d['real_tokens']} real tokens ({d['first_rows']} first, {d['other_rows']} other), "
                  f"{d['answer_tokens']} answer tokens; transformers {d['versions']['transformers']}, torch "
                  f"{d['versions']['torch']}; peak {d.get('peak_gpu_gib')} GiB, {d.get('total_seconds')} s.", "",
                  "Losses: " + ", ".join(f"{k} {v!r}" for k, v in d["loss"].items()), "",
                  f"Attention switch: {d.get('attention')}", "", *float64_lines(d),
                  "### Gradient with respect to the residual after each layer (rel L2 against exact; cos = cosine of "
                  "the error vectors int - exact and fp32 - exact)", "",
                  "| layer | max abs g first | max abs g other | share first | int first | fp32 first | cos first | "
                  "int other | fp32 other | cos other | int-fp32 all | eager64 all | eager all |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for b in show:
            c = b["grad_error_cos"].get("int,fp32@exact", {})
            lines.append("| " + " | ".join([str(b["boundary"]), fmt(b["max_abs_grad_first"].get("exact")),
                                            fmt(b["max_abs_grad_other"].get("exact")), fmt(b.get("grad_share_first")),
                                            fmt(g(b, "grad", "int-exact", "first")), fmt(g(b, "grad", "fp32-exact", "first")),
                                            fmt(c.get("first"), 5), fmt(g(b, "grad", "int-exact", "other")),
                                            fmt(g(b, "grad", "fp32-exact", "other")), fmt(c.get("other"), 5),
                                            fmt(g(b, "grad", "int-fp32", "all")), fmt(g(b, "grad", "eager64-exact", "all")),
                                            fmt(g(b, "grad", "eager-exact", "all"))]) + " |")
        lines += ["", "### Gradient by coordinate class (coord: the coordinate with the largest |residual|)", "",
                  "| layer | coord | int coord | fp32 coord | cos coord | int rest | fp32 rest | cos rest | "
                  "int first.coord | fp32 first.coord | int first.rest | fp32 first.rest | cos first.rest |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for b in show:
            c = b["grad_error_cos"].get("int,fp32@exact", {})
            lines.append("| " + " | ".join([str(b["boundary"]), str(b["coord"]),
                                            fmt(g(b, "grad", "int-exact", "coord")), fmt(g(b, "grad", "fp32-exact", "coord")),
                                            fmt(c.get("coord"), 5), fmt(g(b, "grad", "int-exact", "rest")),
                                            fmt(g(b, "grad", "fp32-exact", "rest")), fmt(c.get("rest"), 5),
                                            fmt(g(b, "grad", "int-exact", "first.coord")),
                                            fmt(g(b, "grad", "fp32-exact", "first.coord")),
                                            fmt(g(b, "grad", "int-exact", "first.rest")),
                                            fmt(g(b, "grad", "fp32-exact", "first.rest")),
                                            fmt(c.get("first.rest"), 5)]) + " |")
        lines += ["", "### Residual stream after each layer (rel L2 against exact)", "",
                  "| layer | max abs x | max abs x other | coord | int first | fp32 first | cos first | int other | "
                  "fp32 other | cos other | int coord | fp32 coord | int rest | fp32 rest |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for b in show:
            c = b["residual_error_cos"].get("int,fp32@exact", {})
            lines.append("| " + " | ".join([str(b["boundary"]), fmt(b["max_abs_residual"].get("exact")),
                                            fmt(b["max_abs_residual_other"].get("exact")), str(b["coord"]),
                                            fmt(g(b, "residual", "int-exact", "first")),
                                            fmt(g(b, "residual", "fp32-exact", "first")), fmt(c.get("first"), 5),
                                            fmt(g(b, "residual", "int-exact", "other")),
                                            fmt(g(b, "residual", "fp32-exact", "other")), fmt(c.get("other"), 5),
                                            fmt(g(b, "residual", "int-exact", "coord")),
                                            fmt(g(b, "residual", "fp32-exact", "coord")),
                                            fmt(g(b, "residual", "int-exact", "rest")),
                                            fmt(g(b, "residual", "fp32-exact", "rest"))]) + " |")
        lines += ["", "### Departures: first boundary in pass order where rel(int, exact) > rel(fp32, exact)", "",
                  "| quantity | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
        for kind in ("grad", "residual"):
            dep = d["departures"][kind]
            lines.append(f"| {kind} | " + " | ".join(f"{fmt(dep[c]['first'])} ({dep[c]['count']}/{dep[c]['of']})"
                                                    for c in CLASSES) + " |")
        ws = d.get("wgrad_split", {})
        if ws.get("pairs"):
            lines += ["", f"### Weight gradient {ws['tensor']} by token rows (relative to |W_exact|; exact share: "
                      + ", ".join(f"{k} {fmt(v)}" for k, v in ws["exact_share"].items())
                      + "; row-sum checks: " + ", ".join(f"{k} {fmt(v)}" for k, v in ws["checks"].items()) + ")", "",
                      "| pair | rows | rel | gradient part | input part | cross | sum of row norms |", "|---|---|---|---|---|---|---|"]
            for p, rec in ws["pairs"].items():
                for k in ("all", "first", "other"):
                    r = rec[k]
                    lines.append(f"| {p} | {k} | {fmt(r['rel'])} | {fmt(r['grad_part'])} | {fmt(r['input_part'])} | "
                                 f"{fmt(r['cross'])} | {fmt(rec['sum_row_norms'][k])} |")
            lines += ["", "Error cosines of the weight-gradient differences: "
                      + "; ".join(f"{p}: " + ", ".join(f"{k} {fmt(v, 5)}" for k, v in c.items())
                                  for p, c in ws.get("error_cos", {}).items()), ""]
            for p in ("int-exact", "fp32-exact"):
                if p in ws["pairs"]:
                    lines.append(f"Top rows {p}: " + ", ".join(
                        f"(b{r['row']} t{r['pos']} tok {r['token']}: {fmt(r['rel'])}, g {fmt(r['grad_part'])}, "
                        f"x {fmt(r['input_part'])})" for r in ws["pairs"][p]["top_rows"][:5]))
            for p in ("int-exact", "fp32-exact"):
                if p in ws["pairs"] and "by_head" in ws["pairs"][p]:
                    lines.append(f"By head (|D_head| / |W_exact|) {p}: " + ", ".join(fmt(v) for v in ws["pairs"][p]["by_head"]))
            if "exact_share_by_head" in ws:
                lines.append("Exact share by head: " + ", ".join(fmt(v) for v in ws["exact_share_by_head"]))
        us = d.get("u_split", {})
        if us.get("sources"):
            lines += ["", f"### u = dL/dv split into the part from dO and the part from P (P_ref {us['p_ref']}; "
                      f"check fold(P_ref^T dO_exact) against u_exact: "
                      + ", ".join(f"{k} {fmt(v)}" for k, v in us["check_mix_exact"].items()) + ")", "",
                      "| source | rows | dO rel (query rows) | u rel | u dO part | u P part | W rel | W dO part | W P part |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for src, rec in us["sources"].items():
                for k in ("all", "first", "other"):
                    r = rec[k]
                    lines.append(f"| {src} | {k} | {fmt(rec['do_rel_by_query_rows'][k])} | {fmt(r['u_rel'])} | "
                                 f"{fmt(r['u_do_part'])} | {fmt(r['u_p_part'])} | {fmt(r['w_rel'])} | "
                                 f"{fmt(r['w_do_part'])} | {fmt(r['w_p_part'])} |")
            for pr, c in us.get("error_cos", {}).items():
                lines.append(f"Error cosines {pr}: " + "; ".join(
                    f"{k}: " + ", ".join(f"{kk} {fmt(vv, 5)}" for kk, vv in v.items()) for k, v in c.items()))
            p0 = us.get("p_ref_to_position0", {})
            lines.append("P_ref to position 0 per head (real queries after position 0): mean "
                         + ", ".join(fmt(v, 4) for v in p0.get("mean", [])) + "; share >= 0.99 "
                         + ", ".join(fmt(v, 3) for v in p0.get("ge_0_99", [])) + "; share >= 0.999999 "
                         + ", ".join(fmt(v, 3) for v in p0.get("ge_0_999999", [])))
        lines += ["", "### Weight gradients (rel L2) and first-answer logits", "",
                  "| pair | " + " | ".join(n.replace("model.layers.", "").replace(".weight", "")
                                          for n in d["trained_names"]) + " | logit max abs diff | logit mean abs diff |",
                  "|---|" + "---|" * (len(d["trained_names"]) + 2)]
        for p, v in d["weight_grads"].items():
            lp = d["logit_pairs"].get(p, {})
            lines.append(f"| {p} | " + " | ".join(fmt(v["tensors"][n]["rel_l2"]) for n in d["trained_names"])
                         + f" | {fmt(lp.get('max_abs_diff'))} | {fmt(lp.get('mean_abs_diff'))} |")
        lines += [""]
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", nargs="+", type=Path, help="print markdown tables of finished results and stop")
    p.add_argument("--every", type=int, default=1, help="--summary: every N-th layer boundary (and the top one)")
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--label", default="")
    p.add_argument("--train", default="all@0")
    p.add_argument("--wgrad-kind", default="v", choices=sorted(WGRAD_GROUP))
    p.add_argument("--wgrad-layer", type=int, default=-2)
    p.add_argument("--refs", default=",".join(FLOATS))
    p.add_argument("--gemm", default="int8")
    p.add_argument("--format", default="auto")
    p.add_argument("--max-new", type=int, default=24)
    p.add_argument("--data", type=Path, default=ROOT / "data" / "capital_edit.json")
    p.add_argument("--batch-rows", type=int, default=0, help="first N batch rows only (0: all)")
    p.add_argument("--state", default="", help="integer training state, as finetune.py --state")
    if "--summary" not in sys.argv:
        sys.path.insert(0, str(ROOT))
        import finetune as ft
        ft.add_core_flags(p)
    a = p.parse_args()
    if a.summary:
        return summary(a.summary, a.every)
    if not a.model or not a.out:
        p.error("--model and --out are required")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
