"""The working tree's core against the core committed at a git revision (default core-revision-7): the same
integers wherever revision 8 left the arithmetic alone, and the same forward pass everywhere.

Part 1, the first results' arithmetic (core.LEGACY: frac 16, res_frac 16, grad_bits None; the default until
revision 7). For 216 cases (2 seeds x 4 layouts x 3 weight magnitudes x 9 options: five training-state
widths, extra weight bits with a dead zone, extra bits without momentum, the int8 GEMM, training every
layer) both cores take one backward pass and three training steps on the same tiny model and batch. The
gradients (hashed), the losses, the SHA-256 of the trained weights and the logits of three positions must be
identical, and no case may raise. A core without LEGACY gets no options: its defaults are that arithmetic.

Part 2, every other setting: (frac, res_frac, norm_rows) in FORWARDS times grad_bits in GWS (36 settings),
each on 4 layouts (Llama, Phi-3, OLMo, Llama with QK norm and biases), with the plain or the gated loss
(`tau`, betas 0) and the wide or a narrow training state (act, delta, grad and mom 32). Every option is
passed to both cores explicitly, so revision 8's new defaults play no part. The group of a setting is read
from the working tree's core, not from a list in this file: IntLM(...).describe()
["loss_gradient_rows_sum_to_zero"] (the attribute IntLM.wide_head; a core without either has no wide loss
head and every setting is "unchanged"):
  - unchanged (False): grad_bits None, or the forward of the first results (frac 16, res_frac 16,
    norm_rows off) with any grad_bits. Revision 8 changed nothing here, so the logits of every position, the
    first backward's loss, the gradients (hashed), the gate mask, the losses and active counts of three
    training steps and the SHA-256 of the trained codes must all be identical;
  - wide loss head (True): grad_bits with any other forward. Revision 8 forms the target's entry of the loss
    gradient as minus the sum of the row's other entries instead of p - 1, so the backward may differ and is
    not compared (the number of cases whose gradients differ is printed, as information). The forward must
    be identical: the logits of every position and the first backward's loss.
In both groups no case may raise. Without --full the four (loss, state) pairs take turns over the 144
(setting, layout) cases, so each setting meets every pair; --full runs all four on each (576 cases).

Usage:
    python3 tests/standin/check_same.py [REV] [--core PATH] [--full]

REV defaults to core-revision-7, the tag of the reviewed baseline. Needs numpy and git. About 2 minutes
(--full about 4). Exit 0 only if every compared result is identical and no case raised, 1 otherwise.
"""
import argparse
import hashlib
import itertools
import random
import sys
import time

import harness as h

ft = h.ft
BASE = dict(seed=1, D=16, H=4, Gk=2, I=32, V=40, L=2)
KEYS = ("sha", "grad", "losses", "logits", "error")
FORWARDS = ((16, None, None), (16, 16, True), (16, 28, False), (20, 28, None), (24, 32, None), (26, 32, None))
GWS = (None, 16, 24, 32, 40, 48)
LAYOUTS2 = (("llama", {}), ("phi3", {}), ("olmo", {}), ("llama", dict(qknorm=True, bias=True)))
NARROW = {"act": 32, "delta": 32, "grad": 32, "mom": 32}
FORWARD_KEYS = ("logits", "loss0", "error")
ALL_KEYS = FORWARD_KEYS + ("grad", "gate", "losses", "sha")


def run(core, mk, ik, steps=3, lr=1, dz=0, B=2, T=6, bseed=3):
    """Hashes of one backward pass and `steps` training steps; {"error": text} if the core raised."""
    model, fracs = h.make_model(**mk)
    V = model.state_dict()["lm_head.weight"].shape[0]
    L = model.config.num_hidden_layers
    names = h.trained_names(model, ik.pop("train", {L - 1}))
    ids, labels = h.batch(bseed, B, T, V)
    out = {}
    try:
        # a revision without LEGACY has nothing else
        ilm = core.IntLM(model, fracs, names, **getattr(core, "LEGACY", {}), **ik)
        hh = hashlib.sha256()

        def sink(w, g):
            hh.update(w.name.encode())
            hh.update(repr((g.e, g.c.tolist())).encode())
        ilm.backward(ids, labels, sink)
        out["grad"] = hh.hexdigest()[:16]
        losses = []
        for _ in range(steps):
            r = ilm.train_step(ids, labels, lr_codes=lr, deadzone_q8=dz)
            losses.append(round(r["loss"], 9))
        out["sha"], out["losses"] = ilm.sha256()[:16], losses
        logits = ilm.logits(ids, ft.tensor([0, 3, B * T - 1])).tolist()
        out["logits"] = hashlib.sha256(repr(logits).encode()).hexdigest()[:12]
    except Exception as e:  # noqa: BLE001  (an error is compared and reported like any other result)
        out["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    return out


def cases():
    states = [None, {"act": 32}, {"act": 32, "delta": 32, "grad": 32, "mom": 32},
              {"act": 32, "delta": 16, "grad": 16, "mom": 32}, {"act": 32, "delta": 8, "grad": 8, "mom": 32}]
    variants = [dict(state=st) for st in states] + [dict(extra_bits=5), dict(extra_bits=7, betas=(0, 0)),
                                                     dict(gemm="int8"), dict(train="all")]
    for seed in (1, 2):
        for layout, extra in (("llama", {}), ("phi3", {}), ("olmo", {}), ("llama", dict(qknorm=True, bias=True))):
            for ws, ns in ((0.25, 1.0), (1.0, 2.0), (3.0, 6.0)):
                mk = dict(BASE, seed=seed, layout=layout, wscale=ws, nscale=ns, **extra)
                for var in variants:
                    yield mk, var


def wide_group(ilm):
    """True where the core forms the target's entry of the loss gradient the revision-8 way."""
    described = ilm.describe() if hasattr(ilm, "describe") else {}
    if "loss_gradient_rows_sum_to_zero" in described:
        return bool(described["loss_gradient_rows_sum_to_zero"])
    return bool(getattr(ilm, "wide_head", False))


def run2(core, mk, ik, gated, steps=3, B=2, T=6, bseed=3):
    """Part 2 on one core: the forward (logits of every position, the first backward's loss) and the backward
    (gradient hash, gate mask, losses and active counts of `steps` training steps, trained codes), and the
    group the core reports ("wide"); {"error": text} if the core raised."""
    model, fracs = h.make_model(**mk)
    V = model.state_dict()["lm_head.weight"].shape[0]
    names = h.trained_names(model, {model.config.num_hidden_layers - 1})
    ids, labels = h.batch(bseed, B, T, V)
    tau = None
    if gated:                                                       # a random threshold where there is a label
        rng, lab = random.Random(5), labels.tolist()
        tau = ft.tensor([[rng.randrange(0, 1 << 30) if lab[b][t] >= 0 else 0 for t in range(T)]
                         for b in range(B)], dtype=ft.int64)
    out = {}
    try:
        ilm = core.IntLM(model, fracs, names, **ik)
        out["wide"] = wide_group(ilm)
        logits = ilm.logits(ids, ft.tensor(list(range(B * T)))).tolist()
        out["logits"] = hashlib.sha256(repr(logits).encode()).hexdigest()[:16]
        hh = hashlib.sha256()

        def sink(w, g):
            hh.update(w.name.encode())
            hh.update(repr((g.e, g.c.tolist())).encode())
        ilm.backward(ids, labels, sink, tau)
        out["loss0"] = repr(ilm.full_loss)
        out["grad"] = hh.hexdigest()[:16]
        out["gate"] = None if ilm.gate is None else ilm.gate.tolist()
        losses = []
        for _ in range(steps):
            r = ilm.train_step(ids, labels, lr_codes=1, deadzone_q8=0, tau=tau)
            losses.append((round(r["loss"], 9), r["active"]))
        out["sha"], out["losses"] = ilm.sha256()[:16], losses
    except Exception as e:  # noqa: BLE001  (an error is reported and fails the case)
        out["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    return out


def cases2(full):
    """(model options, core options, gated) for part 2."""
    pairs = list(itertools.product((False, True), (None, NARROW)))
    i = 0
    for (frac, res, rows), gw in itertools.product(FORWARDS, GWS):
        ik = dict(frac=frac, res_frac=res, grad_bits=gw, gemm="ref")
        if rows is not None:
            ik["norm_rows"] = rows
        for layout, extra in LAYOUTS2:
            mk = dict(BASE, layout=layout, **extra)
            for gated, state in (pairs if full else [pairs[i % len(pairs)]]):
                k = dict(ik, state=state)
                if gated:
                    k["betas"] = (0, 0)                             # the gated loss refuses momentum
                yield mk, k, gated
            i += 1


def part1(cores, rev):
    n = differ = raised = 0
    for mk, var in cases():
        res = {}
        for tag, core in cores.items():
            ik = dict(var)
            ik.setdefault("gemm", "ref")
            res[tag] = run(core, dict(mk), ik, dz=64 if var.get("extra_bits") else 0)
        n += 1
        same = all(res["this"].get(k) == res[rev].get(k) for k in KEYS)
        err = any("error" in r for r in res.values())
        differ += not same
        raised += err
        if not same or err:
            print("DIFFERS" if not same else "RAISED", {k: mk[k] for k in ("seed", "layout", "wscale", "nscale")}, var)
            for tag, r in res.items():
                print(f"    {tag:10s}", {k: r.get(k) for k in KEYS if k in r})
    print(f"part 1, the first results' arithmetic: {n} cases against {rev}: {differ} with a difference, "
          f"{raised} raised")
    return differ + raised


def part2(cores, rev, full):
    count = {False: 0, True: 0}
    bad = moved = 0
    for mk, ik, gated in cases2(full):
        res = {tag: run2(core, dict(mk), dict(ik), gated) for tag, core in cores.items()}
        a, b = res["this"], res[rev]
        wide = a.get("wide", False)
        count[wide] += 1
        same = all(a.get(k) == b.get(k) for k in (FORWARD_KEYS if wide else ALL_KEYS))
        err = "error" in a or "error" in b
        moved += wide and not err and a.get("grad") != b.get("grad")
        if not same or err:
            bad += 1
            print("RAISED" if err else "DIFFERS", "wide loss head:" if wide else "unchanged:",
                  {k: mk[k] for k in ("layout", "qknorm", "bias") if k in mk}, ik, "gated" if gated else "plain")
            for tag, r in res.items():
                print(f"    {tag:16s}", {k: r.get(k) for k in ALL_KEYS if k in r})
    print(f"part 2, the other settings: {count[False]} unchanged cases (everything compared), {count[True]} "
          f"wide-loss-head cases (forward compared; gradients differ in {moved}, as revision 8 intends) "
          f"against {rev}: {bad} with a difference or an error")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rev", nargs="?", default="core-revision-7",
                    help="git revision to compare with (default core-revision-7)")
    ap.add_argument("--core", help="core.py to check (default: the working tree's intft/core.py)")
    ap.add_argument("--full", action="store_true", help="part 2 with every (loss, state) pair on every case")
    args = ap.parse_args()
    t0 = time.time()
    cores = {"this": h.load_core(args.core), args.rev: h.load_rev(args.rev)}
    bad = part1(cores, args.rev) + part2(cores, args.rev, args.full)
    print(f"check_same against {args.rev}: {'identical wherever compared' if not bad else 'FAILED'}, "
          f"{time.time() - t0:.0f}s")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
