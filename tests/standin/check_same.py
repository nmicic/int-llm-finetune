"""The default path of the working tree's core against the core committed at a git revision: same integers.

For 216 cases (2 seeds x 4 layouts x 3 weight magnitudes x 9 options: five training-state widths, extra
weight bits with a dead zone, extra bits without momentum, the int8 GEMM, training every layer) both cores
take one backward pass and three training steps on the same tiny model and batch. The gradients (hashed),
the losses, the SHA-256 of the trained weights and the logits of three positions must be identical, and no
case may raise. Options the revision does not have are not used, so this checks that new code left the
default path alone; it says nothing about the new options themselves.

Usage:
    python3 tests/standin/check_same.py [REV] [--core PATH]

REV defaults to 33eecbc. Needs numpy and git. About 1 minute. Exit 0 only if every case is identical.
"""
import argparse
import hashlib
import sys
import time

import harness as h

ft = h.ft
BASE = dict(seed=1, D=16, H=4, Gk=2, I=32, V=40, L=2)
KEYS = ("sha", "grad", "losses", "logits", "error")


def run(core, mk, ik, steps=3, lr=1, dz=0, B=2, T=6, bseed=3):
    """Hashes of one backward pass and `steps` training steps; {"error": text} if the core raised."""
    model, fracs = h.make_model(**mk)
    V = model.state_dict()["lm_head.weight"].shape[0]
    L = model.config.num_hidden_layers
    names = h.trained_names(model, ik.pop("train", {L - 1}))
    ids, labels = h.batch(bseed, B, T, V)
    out = {}
    try:
        ilm = core.IntLM(model, fracs, names, **ik)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rev", nargs="?", default="33eecbc", help="git revision to compare with (default 33eecbc)")
    ap.add_argument("--core", help="core.py to check (default: the working tree's intft/core.py)")
    args = ap.parse_args()
    t0 = time.time()
    cores = {"this": h.load_core(args.core), args.rev: h.load_rev(args.rev)}
    n = differ = raised = 0
    for mk, var in cases():
        res = {}
        for tag, core in cores.items():
            ik = dict(var)
            ik.setdefault("gemm", "ref")
            res[tag] = run(core, dict(mk), ik, dz=64 if var.get("extra_bits") else 0)
        n += 1
        same = all(res["this"].get(k) == res[args.rev].get(k) for k in KEYS)
        err = any("error" in r for r in res.values())
        differ += not same
        raised += err
        if not same or err:
            print("DIFFERS" if not same else "RAISED", {k: mk[k] for k in ("seed", "layout", "wscale", "nscale")}, var)
            for tag, r in res.items():
                print(f"    {tag:10s}", {k: r.get(k) for k in KEYS if k in r})
    ok = not differ and not raised
    print(f"{n} cases against {args.rev}: {differ} with a difference, {raised} raised, {time.time() - t0:.0f}s"
          + ("" if ok else " - FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
