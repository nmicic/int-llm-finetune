#!/usr/bin/env python3
"""Check the integer core on one checkpoint: primitive self-test, gradients against autograd, and the
integer forward pass against the float32 forward pass on the untrained (snapped) model.

Writes one JSON file (--out). Usage:
  check_core.py --model DIR --out FILE [--train all@11,all@20] [--gemm int8] [--no-selftest] [--no-generate]
                [--frac N] [--res-frac N] [--norm-rows [on|off]] [--grad-bits N] [--attn int64|f64] [--no-prefix]
                [--profile] [--state act=32,...]
--profile records the seconds per bucket of the gradient-check pass (one forward and backward, no optimizer).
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
import intft.core  # noqa: E402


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
    ft.add_core_flags(p)
    a = p.parse_args()
    ft.set_precision()
    out = dict(model=a.model.name, gemm=a.gemm, core_options=ft.core_options(a))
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
    fp_ref = fp_logits = None
    if a.release_float:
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
    if a.release_float:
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
        out["grad_check"] = ft.grad_check(ctx["model"], ilm, names, ids, labels, fp_ref)
        fp_ref = None
        out["grad_seconds"] = round(time.perf_counter() - t0, 2)
        out["cache_shifts"] = int(getattr(ilm, "shifted", 0))     # cached activations shifted to fit int32 (narrow state)
        if a.profile:
            out["profile_grad_pass"] = {k: round(v, 4) for k, v in intft.core._PROF.items()}
            intft.core.set_profile(False)
            print(json.dumps({"profile_grad_pass": out["profile_grad_pass"]}), flush=True)
        out["grad_by_kind"] = ft.grad_table(out["grad_check"])
        print(json.dumps({"loss": [out["grad_check"]["fp_loss"], out["grad_check"]["int_loss"]],
                          "grad_by_kind": out["grad_by_kind"]}), flush=True)
        save()
        out["first_answer_logits"] = ft.logit_compare(ft.first_answer_logits_int(ctx, ilm),
                                                      fp_logits if fp_logits is not None else
                                                      ft.first_answer_logits_fp(ctx))
        print(json.dumps({"first_answer_logits": out["first_answer_logits"]}), flush=True)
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
    save()
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
