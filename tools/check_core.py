#!/usr/bin/env python3
"""Check the integer core on one checkpoint: primitive self-test, gradients against autograd, and the
integer forward pass against the float32 forward pass on the untrained (snapped) model.

Writes one JSON file (--out). Usage:
  check_core.py --model DIR --out FILE [--train all@11,all@20] [--gemm int8] [--no-selftest] [--no-generate]
                [--frac N] [--res-frac N] [--norm-rows [on|off]] [--grad-bits N] [--legacy] [--attn int64|f64]
                [--no-prefix] [--profile] [--state act=32,...] [--ref-dtype float32|float64] [--release-float]
                [--batch-rows N] [--data FILE] [--format auto] [--max-new 24]
The core flags are intft/flags.py's (defaults --frac 24 --res-frac 32 --grad-bits 32; --legacy: the first
results' arithmetic); the JSON records them as explicit values (core_options) and the core's describe(), whose
core_revision, first_results_arithmetic, loss_probability_fraction_bits and loss_gradient_rows_sum_to_zero are
also printed. --profile records the seconds per bucket of the gradient-check pass (one forward and backward, no
optimizer).

--ref-dtype float64 adds float64 references. In this order, all before the integer model is built (the float
weights are then released, as with --release-float):
  fp32    the float32 model, as without the flag (grad_check and first_answer_logits stay integer against it);
  fp32h   the float32 model with only the head and the loss in float64: the decoder's last hidden state (after
          the final norm) is cast to float64 and multiplied by the head's weight cast to float64, and the loss
          is computed from those logits in float64 (on the rows that carry a label: the same sum); everything
          below stays float32 and autograd carries the gradient back through the cast. First-answer logits by
          the same construction on the prompt batch. Skipped, with the reason, where the logits are not the
          plain product (no model.model, a head that is not a Linear, logit scaling or soft-capping);
  fp64    model.double(), run as transformers runs it: its rotary tables (inv_freq, cos, sin) and every norm
          (they cast their input to float32) are still float32;
  fp64x   fp64 with exact rotary tables only (intft/floatref.py's exact_rotary: inv_freq = 1 / theta^(2i/dim) and
          cos, sin of position * inv_freq in float64); the patch is removed after this reference;
  fp64xn  the exact float64 reference, built by intft/floatref.py's exact_float64 as finetune.py --fp-dtype
          float64x builds it: exact rotary tables and every norm in float64, attention not eager.
A reference floatref cannot build for the model (no rotary module of the default rope type for fp64x and fp64xn;
a norm it does not patch, or eager attention, for fp64xn) is not taken: refs_skipped records it with the reason,
"<part>: <floatref's message>", part being rotary, norms or attention; float64_patch records exact_float64's
patch info, or covered false with the part and the reason. Each patch is first applied to the float32 model and
its first-answer logits compared with the unpatched ones (rotary_patch.check_float32, norm_patch.check_float32;
covered false with the reason where floatref refuses it). The JSON gets refs (loss and seconds per reference),
grad_pairs (per tensor cos, one_minus_cos without cancellation, rel_l2, sign agreement, and the extremes over
tensors) and logit_pairs (first-answer logits) for the pairs in PAIRS whose references exist. Float64 gradients
are kept for the checked tensors only: memory is the double model plus about one copy of those tensors in float64
per reference.

Exit status (docs/conventions.md): 0 everything asked for ran; 1 a step failed (the self-test, the model, a
--train that selects no tensor of it, a reference pass, the integer model's build or its checks): the JSON
records "error" and what ran before it; 2 refused arguments (argparse; nothing written); 3 finished, but a
reference asked for was skipped (refs_skipped names it, with the reason).
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import finetune as ft  # noqa: E402
import intft  # noqa: E402
import intft.core  # noqa: E402
from intft import floatref  # noqa: E402  (the one builder of the exact float64 reference)


PAIRS = (("int", "fp32"), ("int", "fp64"), ("int", "fp64x"), ("fp32", "fp64"), ("fp32", "fp64x"), ("fp64", "fp64x"),
         ("int", "fp64xn"), ("fp32", "fp64xn"), ("fp64x", "fp64xn"), ("fp32h", "fp64xn"), ("fp32h", "fp32"))
LOGIT_EXTRAS = ("final_logit_softcapping", "logit_scale", "logits_scaling")   # config fields that change the head


def rotary_tables(model, x, width):
    """cos and sin of the model's rotary module for positions 0..width-1, in x's dtype."""
    pos = torch.arange(width, device=x.device)[None]
    return model.model.rotary_emb(x, pos)


def head64(model):
    """(decoder, head) of the fp32h reference: model.model, whose last hidden state is after the final norm, and
    the output projection. Raises NotImplementedError where the model's logits are not head(hidden state)."""
    dec, head = getattr(model, "model", None), model.get_output_embeddings()
    if dec is None or not isinstance(head, torch.nn.Linear):
        raise NotImplementedError(f"{type(model).__name__}: no model.model with a Linear output projection")
    extra = {k: getattr(model.config, k) for k in LOGIT_EXTRAS if getattr(model.config, k, None) is not None}
    if extra:
        raise NotImplementedError(f"{type(model).__name__}: the logits are changed after the head ({extra})")
    return dec, head


def head64_logits(model, ids, rows=None):
    """float64 logits of the fp32h reference at the flat row indices `rows` of ids (all rows if None): the
    float32 decoder's last hidden state cast to float64 times the head's weight (and bias) cast to float64."""
    dec, head = head64(model)
    h = dec(input_ids=ids, use_cache=False).last_hidden_state
    h = h.reshape(-1, h.shape[-1])
    z = (h if rows is None else h[rows]).double() @ head.weight.double().T
    return z if head.bias is None else z + head.bias.double()


def fp32h_grads(model, names, ids, labels):
    """Loss and autograd gradients (float64) of the named tensors for fp32h: as ft.fp_grads, with the loss
    (summed cross-entropy, position t predicting ids[t + 1]) from head64_logits in float64. Only the rows that
    carry a label enter the head; the others add nothing to the loss or the gradient."""
    params = dict(model.named_parameters())
    for n in names:
        params[n].requires_grad_(True)
    lab = labels[:, 1:]
    on = lab != -100
    width = ids.shape[1]
    flat = torch.arange(ids.shape[0], device=ids.device)[:, None] * width + torch.arange(width - 1, device=ids.device)
    loss = F.cross_entropy(head64_logits(model, ids, flat[on]), lab[on], reduction="sum")
    loss.backward()
    ref = {n: params[n].grad.double() for n in names}
    for n in names:
        params[n].grad = None
        params[n].requires_grad_(False)
    return float(loss), ref


def extremes(tensors):
    """Largest 1 - cos and rel_l2, smallest sign agreements over tensors, with the tensor."""
    out = {}
    for key, pick, src in (("max_one_minus_cos", max, "one_minus_cos"), ("max_rel_l2", max, "rel_l2"),
                           ("min_sign_agree", min, "sign_agree"),
                           ("min_sign_agree_weighted", min, "sign_agree_weighted")):
        n = pick(tensors, key=lambda k: tensors[k][src])
        out[key], out[key + "_tensor"] = tensors[n][src], n
    return out


def skip(out, key, e):
    """Record reference `key` as skipped for floatref's Unsupported e: "<part>: <reason>"."""
    out.setdefault("refs_skipped", {})[key] = f"{e.part}: {e}"
    print(json.dumps({"ref": key, "skipped": out["refs_skipped"][key]}), flush=True)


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
    try:                                         # fp32h: the float32 model with the head and the loss in float64
        t0 = time.perf_counter()
        loss, grads["fp32h"] = fp32h_grads(model, names, ids, labels)
        with torch.no_grad():
            logits["fp32h"] = head64_logits(model, *ft.prompt_batch(ctx))
        refs["fp32h"] = dict(loss=loss, seconds=round(time.perf_counter() - t0, 2))
        print(json.dumps({"ref": "fp32h", **refs["fp32h"]}), flush=True)
        save()
    except NotImplementedError as e:
        out.setdefault("refs_skipped", {})["fp32h"] = "head in float64: " + str(e)
    width = max(ids.shape[1], ft.prompt_batch(ctx)[0].shape[1])   # every position either batch uses
    x32 = torch.zeros(1, device=ids.device)
    try:                                         # the rotary patch on the float32 model
        undo, info = floatref.exact_rotary(model)
    except floatref.Unsupported as e:            # raised before anything is patched
        info = dict(covered=False, reason=str(e))
    else:
        try:
            c64, s64 = rotary_tables(model, x32.double(), width)
            info["check_float32"] = ft.logit_compare(ft.first_answer_logits_fp(ctx), logits["fp32"])
        finally:
            undo()
        c32, s32 = rotary_tables(model, x32, width)
        info["table_max_abs_diff_float32"] = float(torch.maximum((c64 - c32.double()).abs().max(),
                                                                 (s64 - s32.double()).abs().max()))
    out["rotary_patch"] = info
    try:                                         # the norm patch on the float32 model: the same computation
        undo, ninfo = floatref.float64_norms(model)
    except floatref.Unsupported as e:            # nothing is left patched
        ninfo = dict(covered=False, reason=str(e))
    else:
        try:
            ninfo["check_float32"] = ft.logit_compare(ft.first_answer_logits_fp(ctx), logits["fp32"])
        finally:
            undo()
    out["norm_patch"] = ninfo
    print(json.dumps({"rotary_patch": info, "norm_patch": ninfo}), flush=True)
    model.double()
    take("fp64")
    try:                                         # fp64x: exact rotary tables only
        undo, _ = floatref.exact_rotary(model)
    except floatref.Unsupported as e:
        skip(out, "fp64x", e)
    else:
        try:
            take("fp64x")
        finally:
            undo()
    try:                                         # fp64xn: the exact float64 reference, as --fp-dtype float64x
        out["float64_patch"] = dict(covered=True, **floatref.exact_float64(model))
    except floatref.Unsupported as e:            # the model is left as it was: fp64
        out["float64_patch"] = dict(covered=False, part=e.part, reason=str(e))
        skip(out, "fp64xn", e)
    else:
        take("fp64xn")
    return grads, logits


def exit_status(out):
    """docs/conventions.md: 1 an error is recorded, 3 a reference asked for was skipped, else 0."""
    if "error" in out:
        return 1
    return 3 if out.get("refs_skipped") else 0


DESCRIBE_PRINTED = ("core_revision", "first_results_arithmetic", "loss_probability_fraction_bits",
                    "loss_gradient_rows_sum_to_zero")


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
    out = dict(model=a.model.name, gemm=a.gemm, core_options=ft.core_options(a),
               core_sha256=hashlib.sha256(Path(intft.core.__file__).read_bytes()).hexdigest(),
               versions=dict(torch=torch.__version__, transformers=transformers.__version__))
    if a.ref_dtype == "float64":
        out["ref_dtype"] = "float64"
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        a.out.write_text(json.dumps(out, indent=1) + "\n")

    try:
        run(a, out, save)
    except Exception as e:  # noqa: BLE001  (recorded, so a batch over many models goes on; the status says it)
        import traceback
        traceback.print_exc()
        out["error"] = f"{type(e).__name__}: {e}"
    out["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    if a.ref_dtype == "float64":
        out["total_seconds"] = round(time.perf_counter() - started, 2)
    save()
    print(f"wrote {a.out}", flush=True)
    return exit_status(out)


def run(a, out, save):
    """Everything main() records between the arguments and the last save; raises on the first failed step."""
    if not a.no_selftest:
        t0 = time.perf_counter()
        out["selftest"] = intft.core.selftest("cuda")
        out["selftest_seconds"] = round(time.perf_counter() - t0, 2)
        print(json.dumps({"selftest": out["selftest"]}), flush=True)
        save()
    ctx = ft.setup(a.model, a.format, a.data, a.max_new, "cuda", a.batch_rows)
    layers = ctx["model"].config.num_hidden_layers
    spec = a.train or f"all@{layers // 2},all@{layers - 2}"
    try:
        names = ft.select_names(spec, ctx["names"], layers)
    except SystemExit as error:         # finetune's message; the self-test may be written already, so a failed step
        raise ValueError(str(error)) from None
    out.update(batch_rows=a.batch_rows, state=a.state or "wide", train=spec, format=ctx["pr"].fmt,
               fractions=intft.fraction_summary(ctx["fracs"]), base_fp=ctx["base_texts"])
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
    ilm = intft.IntLM(ctx["model"], ctx["fracs"], names, gemm=a.gemm, extra_bits=0,
                      state=ft.parse_state(a.state), **ft.core_options(a))
    if a.release_float or ref_grads is not None:
        for prm in ctx["model"].parameters():
            prm.data = torch.empty(0, device=prm.device)
        torch.cuda.empty_cache()
        out["released_float"] = True
    out["build_seconds"] = round(time.perf_counter() - t0, 2)
    out["describe"] = ilm.describe()
    print(json.dumps({"describe": {k: out["describe"].get(k) for k in DESCRIBE_PRINTED}}), flush=True)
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


if __name__ == "__main__":
    sys.exit(main())
