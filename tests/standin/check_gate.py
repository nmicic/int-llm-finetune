"""The gated loss on the stand-in: which tokens the gate keeps.

With `tau` a token trains only while its target is not the top choice or its probability is below its
threshold. Most labels here are the model's own top choice, so the thresholds decide; every fifth label is
random, so the other branch is taken too.

Part 1, the first results' arithmetic (LEGACY): the gate mask, the gated gradients (hashed), the losses and the SHA-256 of the
trained weights after three steps must equal those of the core committed at REV, integer for integer
(thresholds up to 40 units of 2^-P around each token's probability, wide and narrow state). A case REV
refuses and the working core runs is counted, not compared.
Part 2, grad_bits with a non-default forward: the loss probabilities have extra bits there and the gate
compares them with the threshold shifted by as many bits. The probability p the gate sees is exact up to
exp's relative error in the target's exponential and in the rest of the sum, at most p (1 - p) * 2 *
EXP_LIMIT (2.7 units of 2^-P at p = 1/2, nothing at 0 and 1), plus its last rounding. For thresholds one
and two units of 2^-P beyond that margin, above and below each token's exact probability (decimal
arithmetic on the run's own integer logits), the mask must be the exact rule's. Closer thresholds are not
tested: there the answer rests on exp's error and on the last rounding.

Usage:
    python3 tests/standin/check_gate.py [REV] [--core PATH]

REV defaults to the gated-edit baseline, core-revision-7~4. Needs numpy and git. About 15 s. Exit 0 only if every mask is as required and no
case raised.
"""
import argparse
import hashlib
import random
import sys
import time
from decimal import Decimal, getcontext

import harness as h

ft = h.ft
getcontext().prec = 60
BASE = dict(seed=1, D=16, H=4, Gk=2, I=32, V=40, L=2)
B, T = 4, 8
EXP_LIMIT = 5e-9                # exp's relative error bound (check_units.py checks it)


def setup(core, mk, ik):
    """(ilm, ids, labels, logits of every position as lists, the model's top choice per position)."""
    model, fracs = h.make_model(**mk)
    V = model.state_dict()["lm_head.weight"].shape[0]
    names = h.trained_names(model, {model.config.num_hidden_layers - 1})
    ids, labels = h.batch(3, B, T, V)
    ilm = core.IntLM(model, fracs, names, betas=(0, 0), **{**getattr(core, "LEGACY", {}), **ik})
    x, _ = ilm.run(ids)
    z = ilm.head_codes(x[ft.tensor(list(range(B * T)))])[0].a.tolist()
    top = [max(range(V), key=lambda j, r=r: (r[j], -j)) for r in z]            # first of the largest, as argmax
    lab = labels.tolist()
    rng = random.Random(mk["seed"])
    for b in range(B):
        for t in range(T - 1):
            if (b * T + t) % 5:
                lab[b][t + 1] = top[b * T + t]                                # the model's own choice
            else:
                lab[b][t + 1] = rng.randrange(V)
    return ilm, ids, ft.tensor(lab, dtype=ft.int64), z, top


def exact_p(row, tgt, a):
    m = max(row)
    e = [(Decimal(v - m) / (1 << a)).exp() for v in row]
    return e[tgt] / sum(e)


def thresholds(core, ilm, labels, z, offsets, seed):
    """tau (aligned with labels: the token predicted at position t has its threshold at t + 1) and, per
    scored row in order, (exact probability in units of 2^-P, threshold, target). `offsets`: the threshold's
    distance from the rounded probability in units, a list to draw from, or None for one or two units beyond
    the margin of the wide probability's error on either side."""
    P, lab, rng = core.P, labels.tolist(), random.Random(seed)
    A = getattr(ilm, "A", getattr(core, "A", 16))
    tau = [[1 << P] * T for _ in range(B)]
    info = []
    for b in range(B):
        for t in range(T - 1):
            tgt = lab[b][t + 1]
            q = exact_p(z[b * T + t], tgt, A)
            p = q * (1 << P)
            if offsets is None:
                margin = int((q * (1 - q) * Decimal(2 * EXP_LIMIT) * (1 << P)).to_integral_value(rounding="ROUND_CEILING"))
                off = rng.choice((-1, 1)) * (margin + rng.choice((1, 2)))
            else:
                off = rng.choice(offsets)
            code = min(1 << P, max(1, int(p.to_integral_value()) + off))
            tau[b][t + 1] = code
            info.append((p, code, tgt))
    return ft.tensor(tau, dtype=ft.int64), info


def gated(core, mk, ik, offsets, steps=0):
    """One gated backward pass (and `steps` training steps): mask, gradient hash, losses, weights' hash."""
    out = {}
    try:
        ilm, ids, labels, z, top = setup(core, mk, dict(ik))
        tau, info = thresholds(core, ilm, labels, z, offsets, mk["seed"])
        hh = hashlib.sha256()

        def sink(w, g):
            hh.update(w.name.encode())
            hh.update(repr((g.e, g.c.tolist())).encode())
        ilm.backward(ids, labels, sink, tau)
        gate = getattr(ilm, "gate", None)
        out.update(mask=None if gate is None else [bool(v) for v in gate.tolist()], active=ilm.active,
                   grad=hh.hexdigest()[:16], info=info, top=top)
        if steps:
            out["losses"] = [round(ilm.train_step(ids, labels, lr_codes=1, deadzone_q8=0, tau=tau)["loss"], 9)
                             for _ in range(steps)]
            out["sha"] = ilm.sha256()[:16]
    except Exception as e:  # noqa: BLE001  (an error is reported and fails the check)
        out["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


def models():
    for seed in (1, 2):
        for layout, extra in (("llama", {}), ("phi3", {}), ("olmo", {}), ("llama", dict(qknorm=True, bias=True))):
            for ws, ns in ((0.25, 1.0), (1.0, 2.0), (3.0, 6.0)):
                yield dict(BASE, seed=seed, layout=layout, wscale=ws, nscale=ns, **extra)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rev", nargs="?", default="core-revision-7~4",
                    help="git revision for the default path (default core-revision-7~4)")
    ap.add_argument("--core", help="core.py to check (default: the working tree's intft/core.py)")
    args = ap.parse_args()
    t0 = time.time()
    core, old = h.load_core(args.core), h.load_rev(args.rev)
    bad = 0

    # ---- part 1: the first results' arithmetic against the committed core
    n = on = refused = 0
    wide = list(range(-40, 41))
    for mk in models():
        for state in (None, {"act": 32, "delta": 16, "grad": 16, "mom": 32}):
            ik = dict(gemm="ref", state=state)
            a, b = gated(core, mk, ik, wide, steps=3), gated(old, mk, ik, wide, steps=3)
            n += 1
            keys = ("mask", "active", "grad", "losses", "sha")
            on += a.get("active") or 0
            if "error" in b and "error" not in a:                   # a case the revision refuses: nothing to compare
                refused += 1
                continue
            if "error" in a or any(a.get(k) != b.get(k) for k in keys):
                bad += 1
                print("RAISED" if "error" in a else "DIFFERS", {k: mk[k] for k in ("seed", "layout", "wscale", "nscale")}, state)
                for tag, r in (("this", a), (args.rev, b)):
                    print(f"    {tag:10s}", {k: r.get(k) for k in keys + ("error",) if k in r and k != "mask"})
    print(f"first results' arithmetic against {args.rev}: {n} gated cases, {n - refused} compared, {bad} with a difference or "
          f"an error; {refused} that {args.rev} refuses (a cached activation beyond int32, which the core now "
          f"stores shifted) ran here without one ({on} of {n * B * (T - 1)} tokens kept on)")

    # ---- part 2: the wide loss probabilities against the exact rule
    m = wrong = raised = kept = dropped = offtop = 0
    for mk in models():
        for frac, res, gw in ((24, 32, 32), (20, 28, 32), (26, 32, 48)):
            r = gated(core, mk, dict(gemm="ref", frac=frac, res_frac=res, grad_bits=gw), None)
            if "error" in r:
                raised += 1
                print("RAISED", {k: mk[k] for k in ("seed", "layout", "wscale", "nscale")}, (frac, res, gw), r["error"])
                continue
            rows = [b * T + t for b in range(B) for t in range(T - 1)]
            for (p, code, tgt), row, got in zip(r["info"], rows, r["mask"]):
                want = r["top"][row] != tgt or p < code
                m += 1
                wrong += got != want
                offtop += r["top"][row] != tgt
                kept += want
                dropped += not want
    bad += wrong + raised
    print(f"wide loss probabilities against the exact rule: {m} tokens, {wrong} masked differently, {raised} runs "
          f"raised ({kept} on, {dropped} off, {offtop} with a target that is not the top choice)")
    print(f"{'all gate checks passed' if not bad else 'FAILED'} in {time.time() - t0:.0f}s")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
