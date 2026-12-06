#!/usr/bin/env python3
"""Check the integer core on one checkpoint: primitive self-test, gradients against autograd, and the
integer forward pass against the float32 forward pass on the untrained (snapped) model.

Writes one JSON file (--out). Usage:
  check_core.py --model DIR --out FILE [--train all@11,all@20] [--gemm int8] [--no-selftest] [--no-generate]
                [--frac N] [--res-frac N] [--norm-rows [on|off]] [--grad-bits N] [--attn int64|f64] [--no-prefix]
                [--profile] [--state act=32,...] [--ref-dtype float32|float64]
--profile records the seconds per bucket of the gradient-check pass (one forward and backward, no optimizer).

--ref-dtype float64 adds float64 references. In this order, all before the integer model is built (the float
weights are then released, as with --release-float):
  fp32    the float32 model, as without the flag (grad_check and first_answer_logits stay integer against it);
  fp64    model.double(), run as transformers runs it: its rotary tables (inv_freq, cos, sin) and every norm
          (they cast their input to float32) are still float32;
  fp64x   fp64 with exact rotary tables: inv_freq = 1 / theta^(2i/dim) and cos, sin of position * inv_freq in
          float64 (model.model.rotary_emb with the default rope type; skipped, with the reason, otherwise);
  fp64xn  fp64x with the norms in float64 as well (*RMSNorm and OlmoLayerNorm computed in the input's dtype).
Each patch is first applied to the float32 model and its first-answer logits compared with the unpatched
ones (rotary_patch.check_float32, norm_patch.check_float32). The JSON gets refs (loss and seconds per
reference), grad_pairs (per tensor cos, one_minus_cos without cancellation, rel_l2, sign agreement, and the
extremes over tensors) and logit_pairs (first-answer logits) for the pairs in PAIRS whose references exist.
Float64 gradients are kept for the checked tensors only: memory is the double model plus about one copy of
those tensors in float64 per reference.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from decimal import Decimal

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import finetune as ft  # noqa: E402
import intft  # noqa: E402
import intft.core  # noqa: E402


PAIRS = (("int", "fp32"), ("int", "fp64"), ("int", "fp64x"), ("fp32", "fp64"), ("fp32", "fp64x"), ("fp64", "fp64x"),
         ("int", "fp64xn"), ("fp32", "fp64xn"), ("fp64x", "fp64xn"))


def exact_rotary(model):
    """Give model.model.rotary_emb exact float64 tables: inv_freq = 1 / theta^(2i/dim) computed in float64
    from the config (dim: the rotary dimension the module uses), and a forward that forms position * inv_freq,
    cos and sin in float64 (times attention_scaling) and returns them in the activations' dtype, so a double
    model never sees a float32 table. Llama, Qwen2, Qwen3, Phi-3 and OLMo share this module (OLMo's returns
    float32 without the cast; the patched one casts to the activations' dtype). Returns (undo, info); raises
    NotImplementedError where the module differs."""
    rot = getattr(getattr(model, "model", None), "rotary_emb", None)
    cls = type(rot).__name__
    if rot is None or not torch.is_tensor(getattr(rot, "inv_freq", None)) or not hasattr(rot, "attention_scaling"):
        raise NotImplementedError(f"{type(model).__name__}: no model.model.rotary_emb with inv_freq and attention_scaling")
    if getattr(rot, "rope_type", "default") != "default":
        raise NotImplementedError(f"{cls}: rope type {rot.rope_type!r}; only the default rope type is patched")
    cfg = model.config
    head = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    dim = int(head * getattr(cfg, "partial_rotary_factor", 1.0))
    if 2 * rot.inv_freq.numel() != dim:
        raise NotImplementedError(f"{cls}: inv_freq has {rot.inv_freq.numel()} entries, the config gives dim {dim}")
    theta, old, scale = float(cfg.rope_theta), rot.inv_freq, rot.attention_scaling
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    exact = [float(1 / Decimal(repr(theta)) ** (Decimal(k) / Decimal(dim))) for k in range(0, dim, 2)]
    info = dict(covered=True, rotary_class=cls, dim=dim, theta=theta, attention_scaling=scale,
                inv_freq_max_rel_diff_transformers=float(((old.double().cpu() - inv) / inv).abs().max()),
                inv_freq_max_rel_err_decimal=float(((inv - torch.tensor(exact, dtype=torch.float64)) / inv).abs().max()))
    rot.inv_freq = inv.to(old.device)

    def forward(x, position_ids):
        pos = position_ids.to(device=rot.inv_freq.device, dtype=torch.float64)
        freqs = pos[:, :, None] * rot.inv_freq.to(torch.float64)[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return (emb.cos() * scale).to(x.dtype), (emb.sin() * scale).to(x.dtype)

    def undo():
        rot.inv_freq = old
        del rot.forward

    rot.forward = forward
    return undo, info


def float64_norms(model):
    """Compute every norm in its input's dtype: modules whose class name ends in RMSNorm (with weight and
    variance_epsilon; transformers casts their input to float32) and OlmoLayerNorm (likewise). On a float32
    model the result is the same computation. Returns (undo, info); other modules with Norm in the class
    name are listed under `not_patched`."""
    done, other = [], set()
    for mod in model.modules():
        cls = type(mod).__name__
        if cls.endswith("RMSNorm") and hasattr(mod, "variance_epsilon") and torch.is_tensor(getattr(mod, "weight", None)):
            def forward(h, mod=mod):
                return mod.weight * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + mod.variance_epsilon))
        elif cls == "OlmoLayerNorm":
            def forward(h, mod=mod):
                return F.layer_norm(h, mod.normalized_shape, None, None, eps=1e-5)
        else:
            if "Norm" in cls:
                other.add(cls)
            continue
        mod.forward = forward
        done.append(mod)

    def undo():
        for mod in done:
            del mod.forward

    classes = sorted({type(m).__name__ for m in done})
    return undo, dict(classes=classes, modules=len(done), not_patched=sorted(other))


def rotary_tables(model, x, width):
    """cos and sin of the model's rotary module for positions 0..width-1, in x's dtype."""
    pos = torch.arange(width, device=x.device)[None]
    return model.model.rotary_emb(x, pos)


def extremes(tensors):
    """Largest 1 - cos and rel_l2, smallest sign agreements over tensors, with the tensor."""
    out = {}
    for key, pick, src in (("max_one_minus_cos", max, "one_minus_cos"), ("max_rel_l2", max, "rel_l2"),
                           ("min_sign_agree", min, "sign_agree"), ("min_sign_agree_weighted", min, "sign_agree_weighted")):
        n = pick(tensors, key=lambda k: tensors[k][src])
        out[key], out[key + "_tensor"] = tensors[n][src], n
    return out


def float64_refs(ctx, names, out, save):
    """The float references of --ref-dtype float64 (module docstring). Returns ({ref: gradients}, {ref: logits})."""
    model, (ids, labels) = ctx["model"], ctx["batch"]
    grads, logits, refs = {}, {}, {}
    out["refs"] = refs

    def take(key):
        t0 = time.perf_counter()
        loss, grads[key] = ft.fp_grads(model, names, ids, labels)
        logits[key] = ft.first_answer_logits_fp(ctx)
        refs[key] = dict(loss=loss, seconds=round(time.perf_counter() - t0, 2))
        print(json.dumps({"ref": key, **refs[key]}), flush=True)
        save()

    take("fp32")
    width = max(ids.shape[1], ft.prompt_batch(ctx)[0].shape[1])   # every position either batch uses
    x32 = torch.zeros(1, device=ids.device)
    rot_ok = True
    try:                                         # the rotary patch on the float32 model
        c32, s32 = rotary_tables(model, x32, width)
        undo, info = exact_rotary(model)
        c64, s64 = rotary_tables(model, x32.double(), width)
        info["table_max_abs_diff_float32"] = float(torch.maximum((c64 - c32.double()).abs().max(),
                                                                 (s64 - s32.double()).abs().max()))
        info["check_float32"] = ft.logit_compare(ft.first_answer_logits_fp(ctx), logits["fp32"])
        undo()
    except NotImplementedError as e:
        rot_ok, info = False, dict(covered=False, reason=str(e))
    out["rotary_patch"] = info
    undo, ninfo = float64_norms(model)          # the norm patch on the float32 model: the same computation
    ninfo["check_float32"] = ft.logit_compare(ft.first_answer_logits_fp(ctx), logits["fp32"])
    undo()
    out["norm_patch"] = ninfo
    print(json.dumps({"rotary_patch": info, "norm_patch": ninfo}), flush=True)
    model.double()
    take("fp64")
    if rot_ok:
        exact_rotary(model)
        take("fp64x")
        float64_norms(model)
        take("fp64xn")
    else:
        out["refs_skipped"] = {k: "rotary patch: " + info["reason"] for k in ("fp64x", "fp64xn")}
    return grads, logits


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", default="", help="tensors for the gradient check (default: all@<middle>,all@<top-1>)")
    p.add_argument("--gemm", default="int8")
    p.add_argument("--format", default="auto")
    p.add_argument("--max-new", type=int, default=24)
    p.add_argument("--data", type=Path, default=ft.ROOT / "data" / "capital_edit.json")
    p.add_argument("--no-selftest", action="store_true")
    p.add_argument("--batch-rows", type=int, default=0, help="first N batch rows only (0: all), for large models")
    p.add_argument("--state", default="", help="integer training state, as finetune.py --state")
    p.add_argument("--release-float", action="store_true",
                   help="float gradients and logits first, then build the integer model and free the float weights "
                        "(for models whose float and integer copies do not fit together)")
    p.add_argument("--no-generate", action="store_true")
    p.add_argument("--ref-dtype", default="float32", choices=["float32", "float64"],
                   help="float64: also float64 references, before the integer model is built (module docstring)")
    ft.add_core_flags(p)
    a = p.parse_args()
    started = time.perf_counter()
    ft.set_precision()
    out = dict(model=a.model.name, gemm=a.gemm, core_options=ft.core_options(a))
    if a.ref_dtype == "float64":
        out["ref_dtype"] = "float64"
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        a.out.write_text(json.dumps(out, indent=1) + "\n")

    if not a.no_selftest:
        t0 = time.perf_counter()
        out["selftest"] = intft.core.selftest("cuda")
        out["selftest_seconds"] = round(time.perf_counter() - t0, 2)
        print(json.dumps({"selftest": out["selftest"]}), flush=True)
        save()
    ctx = ft.setup(a.model, a.format, a.data, a.max_new, "cuda", a.batch_rows)
    layers = ctx["model"].config.num_hidden_layers
    spec = a.train or f"all@{layers // 2},all@{layers - 2}"
    names = ft.select_names(spec, ctx["names"], layers)
    out.update(batch_rows=a.batch_rows, state=a.state or "wide", train=spec, format=ctx["pr"].fmt, fractions=intft.fraction_summary(ctx["fracs"]),
               base_fp=ctx["base_texts"])
    torch.cuda.reset_peak_memory_stats()
    fp_ref = fp_logits = ref_grads = ref_logits = None
    if a.ref_dtype == "float64":
        ref_grads, ref_logits = float64_refs(ctx, names, out, save)
        fp_ref, fp_logits = (out["refs"]["fp32"]["loss"], ref_grads["fp32"]), ref_logits["fp32"]
    elif a.release_float:
        ids, labels = ctx["batch"]
        fp_ref = ft.fp_grads(ctx["model"], names, ids, labels)
        with torch.no_grad():
            fp_logits = ft.first_answer_logits_fp(ctx)
    t0 = time.perf_counter()
    try:
        ilm = intft.IntLM(ctx["model"], ctx["fracs"], names, gemm=a.gemm, extra_bits=0,
                          state=ft.parse_state(a.state), **ft.core_options(a))
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        print(out["error"], flush=True)
        save()
        return
    if a.release_float or ref_grads is not None:
        for prm in ctx["model"].parameters():
            prm.data = torch.empty(0, device=prm.device)
        torch.cuda.empty_cache()
        out["released_float"] = True
    try:
        out["build_seconds"] = round(time.perf_counter() - t0, 2)
        out["describe"] = ilm.describe()
        ids, labels = ctx["batch"]
        if a.profile:
            intft.core.set_profile(True)
        t0 = time.perf_counter()
        int_grads = {} if ref_grads is not None else None
        out["grad_check"] = ft.grad_check(ctx["model"], ilm, names, ids, labels, fp_ref, int_grads)
        fp_ref = None
        out["grad_seconds"] = round(time.perf_counter() - t0, 2)
        if ref_grads is not None:
            ref_grads["int"] = int_grads
            out["grad_pairs"] = {}
            for x, y in PAIRS:
                if x in ref_grads and y in ref_grads:
                    t, w = ft.grad_compare(ref_grads[x], ref_grads[y], names, exact=True)
                    out["grad_pairs"][f"{x}-{y}"] = dict(**extremes(t), sign_agree_weighted_all=w, tensors=t)
            ref_grads = int_grads = None
            print(json.dumps({"grad_pairs": {k: {m: v[m] for m in ("max_one_minus_cos", "max_rel_l2")}
                                             for k, v in out["grad_pairs"].items()}}), flush=True)
        out["cache_shifts"] = int(getattr(ilm, "shifted", 0))     # cached activations shifted to fit int32 (narrow state)
        if a.profile:
            out["profile_grad_pass"] = {k: round(v, 4) for k, v in intft.core._PROF.items()}
            intft.core.set_profile(False)
            print(json.dumps({"profile_grad_pass": out["profile_grad_pass"]}), flush=True)
        out["grad_by_kind"] = ft.grad_table(out["grad_check"])
        print(json.dumps({"loss": [out["grad_check"]["fp_loss"], out["grad_check"]["int_loss"]],
                          "grad_by_kind": out["grad_by_kind"]}), flush=True)
        save()
        int_logits = ft.first_answer_logits_int(ctx, ilm)
        out["first_answer_logits"] = ft.logit_compare(int_logits,
                                                      fp_logits if fp_logits is not None else
                                                      ft.first_answer_logits_fp(ctx))
        print(json.dumps({"first_answer_logits": out["first_answer_logits"]}), flush=True)
        if ref_logits is not None:
            ref_logits["int"] = int_logits
            out["logit_pairs"] = {f"{x}-{y}": ft.logit_compare(ref_logits[x], ref_logits[y])
                                  for x, y in PAIRS if x in ref_logits and y in ref_logits}
            ref_logits = None
            print(json.dumps({"logit_pairs": {k: v["max_abs_diff"] for k, v in out["logit_pairs"].items()}}), flush=True)
        int_logits = None
        save()
        if not a.no_generate:
            t0 = time.perf_counter()
            ans = ft.answer_all(ctx, ft.int_generator(ctx, ilm))
            out["generate_seconds"] = round(time.perf_counter() - t0, 2)
            sc = ft.score(ctx["tok"], ans, ctx["base"])
            out["int_vs_fp_answers"] = dict(
                same_first12={k: sum(x[:ft.SAME_TOKENS] == y[:ft.SAME_TOKENS] for x, y in zip(ans[k], ctx["base"][k]))
                              for k in ft.LISTS},
                identical={k: sum(x == y for x, y in zip(ans[k], ctx["base"][k])) for k in ft.LISTS},
                counts={k: len(ans[k]) for k in ft.LISTS})
            out["base_int"] = sc["texts"]
            print(json.dumps(out["int_vs_fp_answers"]), flush=True)
    except Exception as e:  # noqa: BLE001  (recorded, so a batch over many models goes on)
        import traceback
        traceback.print_exc()
        out["error"] = f"{type(e).__name__}: {e}"
    out["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    if a.ref_dtype == "float64":
        out["total_seconds"] = round(time.perf_counter() - started, 2)
    save()
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
