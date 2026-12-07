#!/usr/bin/env python3
"""Weight bytes of the float32 model and of the integer model (intft.IntLM) for one checkpoint and core setting.

Usage:
  memory_report.py --model DIR --out FILE [--train SPEC] [--gemm int8|crt|f64|ref] [--extra-bits N]
                   [--state act=32,...] [--betas B1,B2] [core flags: --frac N --res-frac N --norm-rows [on|off]
                   --grad-bits N --legacy --attn int64|f64 --no-prefix] [--device cuda|cpu]

  --model DIR    a Llama-family checkpoint, loaded with intft.load_model on --device (default cuda when available)
                 and snapped with intft.snap_to_grid.
  --train SPEC   trained matrices, finetune.py's syntax (default mlp@17, the first recipe's).
  --gemm, --extra-bits, --state, --betas and the core flags: as in finetune.py (defaults: int8, 0, wide, Lion
                 betas 58982,64881, and intft/flags.py's core defaults, today --frac 24 --res-frac 32
                 --grad-bits 32; --legacy for the first results' arithmetic). The JSON records every core option
                 explicitly (core_options) beside the core's describe(), whose core_revision,
                 first_results_arithmetic, loss_probability_fraction_bits and loss_gradient_rows_sum_to_zero are
                 also printed.
  --out FILE     the JSON written.

Exit status (docs/conventions.md): 0 written; 1 a step failed (a traceback; nothing written); 2 refused input,
nothing written: a bad option (argparse, including --legacy with a core flag it sets), a bad --state or --betas,
or a --train that selects no tensor of the model (known only once the model is loaded).

Scope: stored weights only, for the checkpoint --model names and the settings given (extra_bits widens every
Weight). The ratio compares the integer model's tensors with the float model's parameters; it leaves out the
Lion momentum (recorded on its own, and in the second ratio), caches, activations, gradients and, during the
build, the float model kept resident (see allocated). A tied embedding and head is one float32 tensor but two
integer ones (int16 embedding codes and the head's int8 limbs), so a tied head raises the ratio.

What it records (bytes = numel * element size; nothing is run through the model):
  command        the command line: tools/memory_report.py and the arguments as given, shlex-quoted (a host's
                 paths in it are replaced by tools/sync.sh pull), so the file can be made again with the same
                 arguments; tools/summarize_cost.py shows it;
  float32        the float model's parameters (a tied embedding and head counted once) and its buffers;
  integer        the integer model's weights, read from the IntLM instance without changing it: the int8 limbs of
                 every Weight (layer projections and the head; per matrix group and per limb count), the int16
                 embedding codes, the norm vectors and biases (int64 codes) and the tables (exp2, powers of two,
                 rotary tables once built). Tensors are counted once (by storage pointer);
  momentum       the Lion momentum the first step will allocate for the trained matrices (none with betas 0,0);
  ratio_integer_weights_to_float32  integer total / float32 parameter bytes (stored weights only);
  ratio_with_momentum_to_float32    (integer total + momentum) / float32 parameter bytes;
  tied_head      whether the float model's head shares the input embedding's storage;
  scope          the above in words: the checkpoint (the --model directory's name), extra_bits, tied or untied
                 head, and what the bytes leave out;
  allocated      on CUDA, torch.cuda.memory_allocated before and after building the IntLM with the float model
                 resident, and after releasing the float model (the difference is what the integer copy holds).
"""
import argparse
import gc
import json
from pathlib import Path
import shlex
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import finetune as ft  # noqa: E402
import intft  # noqa: E402

GIB = 2 ** 30
DESCRIBE_PRINTED = ("core_revision", "first_results_arithmetic", "loss_probability_fraction_bits",
                    "loss_gradient_rows_sum_to_zero")


def nbytes(t):
    return t.numel() * t.element_size()


def kind_of(name):
    """Group of a Weight by its tensor name."""
    if name == "lm_head.weight":
        return "head"
    for k in ("q", "k", "v", "o", "qkv", "gate", "up", "gate_up", "down"):
        if name.endswith(f".{k}_proj.weight"):
            return k
    return "other"


def walk(ilm):
    """(category, name, object) for every tensor-holding entry of the instance; read only."""
    for key, value in sorted(vars(ilm).items()):
        if key == "layers":
            for i, layer in enumerate(value):
                for attr, item in sorted(vars(layer).items()):
                    if item is not None:
                        yield f"layers.{attr}", f"model.layers.{i}.{attr}", item
        elif key == "trained":
            continue                                          # the same Weights as under layers
        elif hasattr(value, "limbs") or torch.is_tensor(value) or (isinstance(value, tuple) and value
                                                                    and torch.is_tensor(value[0])):
            yield key, key, value


def integer_bytes(ilm):
    seen, out = set(), {"weights": {}, "by_limbs": {}, "embedding": 0, "vectors": 0, "tables": {}, "trained": 0,
                        "frozen": 0}

    def fresh(t):
        key = (t.device.type, t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape))
        if key in seen:
            return False
        seen.add(key)
        return True

    for cat, name, item in walk(ilm):
        if hasattr(item, "limbs"):                            # a Weight: int8 limbs, least significant first
            b = sum(nbytes(x) for x in item.limbs if fresh(x))
            wname = getattr(item, "name", None) or name
            k = kind_of(wname)
            g = out["weights"].setdefault(k, {"matrices": 0, "weights": 0, "bytes": 0})
            g["matrices"] += 1
            g["weights"] += item.limbs[0].numel()
            g["bytes"] += b
            nl = f"{len(item.limbs)} limbs"
            h = out["by_limbs"].setdefault(nl, {"matrices": 0, "weights": 0, "bytes": 0})
            h["matrices"] += 1
            h["weights"] += item.limbs[0].numel()
            h["bytes"] += b
            out["trained" if getattr(item, "trained", False) else "frozen"] += b
        elif torch.is_tensor(item):
            if fresh(item):
                if name == "emb":
                    out["embedding"] += nbytes(item)
                else:
                    out["tables"][name] = out["tables"].get(name, 0) + nbytes(item)
        elif isinstance(item, tuple):                         # a norm vector or bias: (int64 codes, fraction)
            if fresh(item[0]):
                out["vectors"] += nbytes(item[0])
    out["weight_bytes"] = sum(g["bytes"] for g in out["weights"].values())
    out["tables_bytes"] = sum(out["tables"].values())
    out["total_bytes"] = out["weight_bytes"] + out["embedding"] + out["vectors"] + out["tables_bytes"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--train", default="mlp@17")
    p.add_argument("--gemm", default="int8")
    p.add_argument("--extra-bits", type=int, default=0)
    p.add_argument("--state", default="")
    p.add_argument("--betas", default="58982,64881")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ft.add_core_flags(p)
    args = p.parse_args()
    try:                                                        # refused input, before the model is loaded
        state = ft.parse_state(args.state)
    except ValueError:
        p.error(f"--state {args.state}: expected KEY=BITS,... as finetune.py --state")
    try:
        betas = ft.parse_betas(args.betas)
    except (SystemExit, ValueError) as error:                   # finetune raises SystemExit for a wrong count
        p.error(f"--betas {args.betas}: {error}")
    cuda = args.device == "cuda"
    alloc = (lambda: torch.cuda.memory_allocated()) if cuda else (lambda: None)
    t0 = time.perf_counter()
    model, _ = intft.load_model(args.model, args.device)
    fracs = intft.snap_to_grid(model)
    params = list(model.parameters())                         # a tied embedding and head appear once
    tied = model.get_output_embeddings() is not None and (     # no reference kept: the release below frees all
        model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr())
    fp = dict(parameters=sum(p.numel() for p in params), parameter_bytes=sum(nbytes(p) for p in params),
              buffer_bytes=sum(nbytes(b) for b in model.buffers()))
    try:
        names = ft.select_names(args.train, [n for n, _ in model.named_parameters()], model.config.num_hidden_layers)
    except SystemExit as error:                                 # finetune's message: refused input, not a failure
        p.error(str(error))
    a0 = alloc()
    ilm = intft.IntLM(model, fracs, names, gemm=args.gemm, extra_bits=args.extra_bits, state=state, betas=betas,
                      **ft.core_options(args))
    a1 = alloc()
    d = ilm.describe()
    print(json.dumps({"describe": {k: d.get(k) for k in DESCRIBE_PRINTED}}), flush=True)
    integer = integer_bytes(ilm)
    trained = sum(w.limbs[0].numel() for w in ilm.trained.values())
    mtype = getattr(ilm, "mtype", torch.int64)
    momentum = trained * torch.empty((), dtype=mtype).element_size() if any(betas) else 0
    out = dict(tool="tools/memory_report.py", command=shlex.join(["tools/memory_report.py", *sys.argv[1:]]),
               model=Path(args.model).name, train=args.train, trained_matrices=len(names),
               trained_weights=trained, gemm=args.gemm, state=state, betas_q16=list(betas),
               core_options=ft.core_options(args), describe=d, fractions=intft.fraction_summary(fracs),
               float32=fp, integer=integer, momentum=dict(dtype=str(mtype).replace("torch.", ""), bytes=momentum),
               ratio_integer_weights_to_float32=integer["total_bytes"] / fp["parameter_bytes"],
               ratio_with_momentum_to_float32=(integer["total_bytes"] + momentum) / fp["parameter_bytes"],
               tied_head=tied,
               scope=(f"checkpoint {Path(args.model).name}, extra_bits {args.extra_bits}, "
                      f"{'tied' if tied else 'untied'} head; stored weights only: the integer model's tensors "
                      "against the float model's parameters, without the Lion momentum (momentum), caches, "
                      "activations, gradients and the float model kept resident during the build (allocated)"))
    if cuda:
        model_bytes = fp["parameter_bytes"] + fp["buffer_bytes"]
        del model, params
        gc.collect()
        torch.cuda.empty_cache()
        a2 = alloc()
        out["allocated"] = dict(before_build=a0, after_build=a1, build_delta=a1 - a0, after_release_float=a2,
                                float_model_bytes=model_bytes, device=torch.cuda.get_device_name())
    out["seconds"] = time.perf_counter() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"float32 parameters {fp['parameter_bytes'] / GIB:.4f} GiB; integer weights "
          f"{integer['total_bytes'] / GIB:.4f} GiB (limbs {integer['weight_bytes'] / GIB:.4f}, embedding "
          f"{integer['embedding'] / GIB:.4f}, vectors {integer['vectors'] / GIB:.6f}, tables "
          f"{integer['tables_bytes'] / GIB:.6f}); momentum "
          f"{momentum / GIB:.4f} GiB; ratio {out['ratio_integer_weights_to_float32']:.6f} (weights only), "
          f"{out['ratio_with_momentum_to_float32']:.6f} with momentum; {'tied' if tied else 'untied'} head")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
