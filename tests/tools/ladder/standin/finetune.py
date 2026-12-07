"""Stand-in for finetune.py in the sandbox of tests/tools/ladder/check_ladder.sh (no PyTorch, no model on this Mac).

The sandbox copies this file to its root as finetune.py. It takes the command line tools/precision_ladder.sh gives
(the core flags parsed by the sandbox's real intft/flags.py, so --legacy with --frac exits 2 as in finetune.py),
writes results.json with the keys tools/precision_ladder.py reads, in the order finetune.py main() writes them
(train, save the results, write NAME.ARM.master.safetensors under --save-trained, save again), and exits as
finetune.py does: 0 every run done; 1 a run failed outside a sweep or a step a sweep does not record; 2 refused
arguments; 3 a --sweep finished but some settings failed (results.json "failed_runs", each such run with its
"error", and a last line naming them).

"Training" moves the checkpoint's codes on the master grid (F + --extra-bits fractional bits, F as the release
grid snaps the checkpoint) by a fixed pseudo-random walk that depends on the model, --train and --steps. A run that
is exact (an integer arm with --frac >= 24, --grad-bits >= 32 and no --state, or a float64 arm) follows the walk
exactly; the float32 arm and the other integer settings add a few single-code slips of their own, so they differ
from REF by a few codes. The recorded hashes are finetune.py's: integer arm sha256 = names plus master codes as
int32 (IntLM.sha256), float arm sha256_master = names plus float32 values.

Environment (failure hooks):
  SB_FAIL     NAME:WHERE[,NAME:WHERE...]: run NAME fails at WHERE = start (SystemExit before the model is read:
              the process fails outright, exit 1), int (the integer arm raises an out-of-memory error: in a
              --sweep a failed setting, exit 3 at the end; otherwise exit 1), tensors (writing the tensors fails:
              exit 1, as a step a sweep does not record)
  SB_TRAINER  rev7: behave as finetune.py of core-revision-7 on a failed setting: the run records its error, but
              results.json has no "failed_runs" and the process exits 0
Environment (for the checks of two invocations):
  SB_SEED     a word mixed into the walk: two invocations with different words train different tensors (unset: the
              walk, and every hash, as before)
  SB_HOLD     FILE: while FILE exists, the process waits before it starts (FILE.waiting exists meanwhile), so a
              check can start a second invocation while this one holds the lock, then remove FILE
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import safetensors
import safetensors.torch

HERE = Path(__file__).resolve().parent
LISTS = ("edit_train", "edit_heldout", "preserve_train", "control_heldout")
STATE_KEYS = ("act", "delta", "grad", "mom")


def load_flags():
    spec = importlib.util.spec_from_file_location("sandbox_flags", HERE / "intft" / "flags.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FLAGS = load_flags()


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/capital_edit.json"))
    p.add_argument("--train", default="mlp@20")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--lr-codes", type=int, default=1)
    p.add_argument("--extra-bits", type=int, default=0)
    p.add_argument("--deadzone-q8", type=int, default=0)
    p.add_argument("--arm", default="fp", choices=["fp", "int", "both"])
    p.add_argument("--gemm", default="int8")
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--name", default=None)
    p.add_argument("--sweep", type=Path)
    p.add_argument("--save-trained", type=Path)
    p.add_argument("--save-master-only", action="store_true")
    p.add_argument("--state", default="")
    p.add_argument("--betas", default="58982,64881")
    p.add_argument("--tau-edit", type=float, default=None)
    p.add_argument("--tau-keep", type=float, default=0.9)
    p.add_argument("--fp-dtype", default="float32", choices=["float32", "float64", "float64x"])
    FLAGS.add_core_flags(p)
    return p


def seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def snap_fraction(w):
    """intft.grid.snap_tensor's fraction: 12 for a projection, lowered until every code fits."""
    f = 12
    while True:
        c = np.copysign(np.floor(np.abs(w.astype(np.float64) * 2.0 ** f) + 0.5), w)
        if c.max() <= 32639 and c.min() >= -32768:
            return f, c.astype(np.int64)
        f -= 1


def walk(base, model, spec, steps, flavour, slips):
    """Master codes after `steps` steps: the shared walk plus `slips` single-code slips of this flavour per step."""
    out = {}
    for n, c in base.items():
        cur = c.copy()
        for s in range(1, steps + 1):
            r = np.random.default_rng(seed(model, spec, n, s))
            move = r.random(c.shape) < 0.02
            cur = cur - np.where(move, r.choice([-1, 1], size=c.shape), 0)
            if slips:
                rf = np.random.default_rng(seed(model, spec, n, s, flavour))
                idx = rf.integers(0, c.size, size=slips)
                cur.reshape(-1)[idx] += rf.choice([-1, 1], size=slips)
        out[n] = cur
    return out


def state_bits(state):
    bits = dict.fromkeys(STATE_KEYS, 64)
    for part in filter(None, state.split(",")):
        k, v = part.split("=")
        bits[k] = int(v)
    return bits


def main():
    parser = make_parser()
    args = parser.parse_args()
    hold = os.environ.get("SB_HOLD")
    if hold and Path(hold).exists():
        Path(hold + ".waiting").touch()
        while Path(hold).exists():
            time.sleep(0.1)
        Path(hold + ".waiting").unlink()
    model_key = args.model.name + (":" + os.environ["SB_SEED"] if os.environ.get("SB_SEED") else "")
    # A Python warning as PyTorch prints them (run_logged of tools/lib.sh leaves it and its source line out of the
    # log) and a line that only mentions one (it must stay in the log).
    print(f"{__file__}:1: UserWarning: stand-in warning, left out of the log\n  import torch", file=sys.stderr,
          flush=True)
    print("stand-in: this line mentions a warning and stays in the log", flush=True)
    fail =dict(x.split(":") for x in os.environ.get("SB_FAIL", "").split(",") if x)
    old_trainer = os.environ.get("SB_TRAINER") == "rev7"
    if args.sweep:
        lines = [ln.split("#")[0].strip() for ln in args.sweep.read_text().splitlines()]
        run_args = [parser.parse_args(sys.argv[1:] + shlex.split(ln)) for ln in lines if ln]
    else:
        run_args = [args]
    if any(ra.fp_dtype != args.fp_dtype or (ra.fp_dtype != "float32" and ra.arm != "fp") for ra in run_args):
        raise SystemExit(f"--fp-dtype {args.fp_dtype}: one float precision per process, --arm fp only")
    for ra in run_args:
        if fail.get(ra.name or "") == "start":
            raise SystemExit(f"stand-in: {ra.name} fails at start")
    args.out.mkdir(parents=True, exist_ok=True)
    with safetensors.safe_open(str(args.model / "model.safetensors")) as h:
        ckpt = {k: h.get_tensor(k).a for k in h.keys()}
    results = dict(model=args.model.name, fp_dtype=args.fp_dtype, base_answers={k: ["a"] * 3 for k in LISTS},
                   batch=dict(shape=[30, 40]), runs=[], summary=[])
    if args.fp_dtype == "float64x":
        results["float64x"] = dict(rotary=dict(covered=True), norms=dict(modules=1))
    runs, failed, started = [], [], time.time()

    def save():
        results["runs"] = runs
        if failed and not old_trainer:
            results["failed_runs"] = list(failed)
        results["seconds"] = round(time.time() - started, 1)
        (args.out / "results.json").write_text(json.dumps(results, indent=1) + "\n")

    for i, ra in enumerate(run_args):
        m = re.fullmatch(r"mlp@(\d+)", ra.train)
        sel = [f"model.layers.{m[1]}.mlp.{k}_proj.weight" for k in ("gate", "up", "down")]
        fracs, base = {}, {}
        for n in sel:
            fracs[n], c = snap_fraction(ckpt[n])
            base[n] = c << ra.extra_bits                     # the master grid keeps F + extra_bits bits
        name = ra.name or f"{ra.train}_s{ra.steps}_lr{ra.lr_codes}_x{ra.extra_bits}_dz{ra.deadzone_q8}"
        print(f"=== run {i + 1}/{len(run_args)} {name}", flush=True)
        run = dict(name=name, args={k: str(v) for k, v in vars(ra).items()}, tensors=sel,
                   weights=sum(b.size for b in base.values()), arms={})
        runs.append(run)
        texts = {k: ["a"] * 3 for k in LISTS}
        ev = dict(edit_train=3, edit_heldout=3, control_same=3, preserve_same=3, versailles_in_control=0, texts=texts)
        scale = {n: 2.0 ** -(fracs[n] + ra.extra_bits) for n in sel}
        states = {}
        if ra.arm in ("fp", "both"):
            st = walk(base, model_key, ra.train, ra.steps, "fp32", 0 if ra.fp_dtype != "float32" else 1)
            hist = [dict(step=s, loss=100.0 - s, moved=5, full_loss=100.0 - s) for s in range(1, ra.steps + 1)]
            hist[-1].update(ev)
            dtype = np.float32 if ra.fp_dtype == "float32" else np.float64
            states["fp"] = {n: (c.astype(np.float64) * scale[n]).astype(dtype) for n, c in st.items()}
            h = hashlib.sha256()
            for n in sorted(st):
                h.update(n.encode())
                h.update(states["fp"][n].astype(np.float32).tobytes())
            run["arms"]["fp"] = dict(history=hist, seconds_per_step=0.1, first_step_seconds=0.2,
                                     weights_changed=int(sum((st[n] != base[n]).sum() for n in st)),
                                     off_grid_tensors=[], peak_gpu_gib=1.0, sha256_master=h.hexdigest())
            save()
        if ra.arm in ("int", "both"):
            if fail.get(name) == "int":
                error = "OutOfMemoryError: stand-in: CUDA out of memory in the integer arm"
                if not args.sweep:
                    raise RuntimeError(error)
                run["error"] = error
                if not old_trainer:
                    failed.append(name)
                print(json.dumps({"error": error}), flush=True)
                save()
                continue
            opts = FLAGS.core_options(ra)
            exact = opts["frac"] >= 24 and (opts["grad_bits"] or 0) >= 32 and not ra.state
            flavour = f"int{opts['frac']}-{opts['grad_bits']}-{ra.state}"
            st = walk(base, model_key, ra.train, ra.steps, flavour, 0 if exact else (4 if ra.state else 2))
            hist = [dict(step=s, loss=100.0 - s, full_loss=100.0 - s, moved=5, clamped=0, seconds=0.1,
                         cache_shifts=0) for s in range(1, ra.steps + 1)]
            h = hashlib.sha256()
            for n in sorted(st):
                h.update(n.encode())
                h.update(st[n].astype(np.int32).tobytes())
            rows = opts["norm_rows"] if opts["norm_rows"] is not None else (opts["frac"], opts["res_frac"]) != (16, 16)
            describe = dict(activation_fraction_bits=opts["frac"], residual_fraction_bits=opts["res_frac"],
                            gradient_bits=opts["grad_bits"], norm_shift_per_row=rows,
                            state_bits=state_bits(ra.state))
            run["arms"]["int"] = dict(build_seconds=0.1, gemm=ra.gemm, core_options=opts, describe=describe,
                                      history=hist, seconds_per_step=0.3, first_step_seconds=0.4,
                                      sha256=h.hexdigest(), sha_at={}, peak_gpu_gib=2.0)
            states["int"] = {n: (c.astype(np.float64) * scale[n]).astype(np.float32) for n, c in st.items()}
            hist[-1].update(ev)
            save()
        if ra.save_trained:
            for arm, st in states.items():
                args.save_trained.mkdir(parents=True, exist_ok=True)
                path = args.save_trained / re.sub(r"[^A-Za-z0-9_.-]", "_", name)
                if fail.get(name) == "tensors":
                    raise OSError(28, "No space left on device")
                safetensors.torch.save_file(st, f"{path}.{arm}.master.safetensors")
        save()
    print("=== summary")
    if failed and not old_trainer:
        print(f"failed settings ({len(failed)} of {len(run_args)}): {', '.join(failed)}", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
