"""The loss softmax (softmax_wide) and the head's backward product at large vocabularies and extreme logits.

What it checks
  softmax_wide on rows of logits of seven kinds: all equal, one far above the rest, two equal tops, spread
  over 30 units, all within one unit of the top, codes anywhere in +-2^31 (the documented extreme), and
  steps of one code. For each row length V and fraction a it requires the extra bits g to be
  max(0, min(12, P - bitlen(V - 1))) as the docstring states (12, fewer above 2^18 entries), every entry to
  lie in [0, 2^(P+g)], and every row sum to be within 2^(g-1) + V/2 + 1 units of 2^(P+g). It then forms the
  head's gradient as IntLM.backward does (the target entry minus the sum of the row's other entries, and
  the first results' p - 1) and runs the head's backward product, IntLM.gprod on a head whose target row
  holds the most negative code and whose top row the most positive one, and requires the result to equal
  the exact product rounded once (to nearest, ties upward) at the result's exponent. The ref and int8
  backends must agree where both run (V <= 600). Every integer operation runs under the stand-in's int64
  range check, so a pass also shows that nothing leaves int64.

  check_units covers softmax_wide's value bound on rows of 600 and 5000 entries and equal rows of 2^18 and
  2^18 + 1; check_loss covers the gradient's rows at V 40 and 600. This check adds the range and the
  product at vocabularies of real models and beyond.

Usage:
    python3 tests/standin/check_wide_range.py [--core PATH] [--seed S] [--large]

    --large  adds V = 2^18 - 1, 2^18, 2^18 + 1 and 2^19 (about 2 more minutes)

Needs numpy. About 30 s. Exits 0 when every case passes, 1 otherwise.
"""
import argparse
import random
import sys
import time

import harness as h

ft = h.ft
KINDS = ("equal", "one", "two", "uniform30", "near", "huge", "tiny_steps")
BASE = ((256, (8, 16, 24, 26), KINDS, (16, 12)), (257, (8, 16, 24, 26), KINDS, (16, 12)),
        (600, (8, 16, 24, 26), KINDS, (16, 12)), (65537, (16, 24), ("equal", "one", "uniform30", "huge"), (16,)),
        (151936, (16, 26), ("equal", "one", "uniform30", "huge"), (16,)))
LARGE = (((1 << 18) - 1, (24,), ("equal", "one", "uniform30", "huge"), (16,)),
         (1 << 18, (16, 24), ("equal", "one", "uniform30", "huge"), (16,)),
         ((1 << 18) + 1, (16, 24, 26), ("equal", "one", "uniform30", "huge"), (16,)),
         (1 << 19, (24,), ("equal", "uniform30", "huge"), (16,)))
D = 3            # columns of the head in the product


def row(rng, V, a, kind):
    if kind == "equal":
        return [0] * V
    if kind == "one":
        r = [-(60 << a)] * V
        r[rng.randrange(V)] = 0
        return r
    if kind == "two":
        r = [-(40 << a)] * V
        r[0] = r[V - 1] = 5 << a
        return r
    if kind == "uniform30":
        r = [-rng.randrange(0, 30 << a) for _ in range(V)]
        r[rng.randrange(V)] = 0
        return r
    if kind == "near":
        return [-rng.randrange(0, 1 << a) for _ in range(V)]
    if kind == "huge":
        return [rng.choice((-1, 1)) * rng.randrange(0, 1 << 31) for _ in range(V)]
    return [-(i % 7) for i in range(V)]                        # tiny_steps


def case(core, ilms, tab, rng, V, a, kind, by):
    """None when the case passes, else a description of the first failure."""
    P = core.P
    p, g = core.softmax_wide(ft.tensor([row(rng, V, a, kind)], dtype=ft.int64), tab, a)
    want_g = max(0, min(12, P - (V - 1).bit_length()))
    if g != want_g:
        return f"g = {g}, the docstring's rule gives {want_g}"
    pl, one = p.tolist()[0], 1 << (P + g)
    if min(pl) < 0 or max(pl) > one:
        return f"an entry outside [0, 2^(P+g)]: {min(pl)}..{max(pl)}"
    if abs(sum(pl) - one) > (1 << g) // 2 + V // 2 + 1:
        return f"row sum off by {sum(pl) - one} units (bound {(1 << g) // 2 + V // 2 + 1})"
    tgt = rng.randrange(V)
    W = [[rng.randrange(-(1 << (by - 1)), 1 << (by - 1)) for _ in range(D)] for _ in range(V)]
    W[tgt] = [-(1 << (by - 1))] * D
    top = max(range(V), key=lambda j: pl[j])
    if top != tgt:
        W[top] = [(1 << (by - 1)) - 1] * D
    head = core.Weight(ft.tensor(W, dtype=ft.int64), 11, "lm_head.weight")
    hb, ld = core._blen(head.rng), (V - 1).bit_length()
    for form in ("minus the others", "p - 1"):
        dz = list(pl)
        dz[tgt] = pl[tgt] - sum(pl) if form == "minus the others" else pl[tgt] - one
        res = {}
        for name, ilm in ilms.items():
            if name != "ref" and V > 600:
                continue
            core.G.cap = ilm.dcap                                # as backward sets it
            gr = ilm.gprod(ilm.eng.mm, core.G(ft.tensor([dz], dtype=ft.int64), P + g).fit(core.LIMIT), head, hb,
                           ld, head.f)
            res[name] = (gr.c.tolist()[0], gr.e)
        if len({repr(v) for v in res.values()}) != 1:
            return f"{form}: the backends differ"
        c, e = res["ref"]
        sh = P + g + head.f - e
        for j in range(D):
            exact = sum(dz[v] * W[v][j] for v in range(V))
            want = (exact + (1 << (sh - 1))) >> sh if sh > 0 else exact << -sh
            if c[j] != want:
                return f"{form}: column {j} is {c[j]}, the exact product rounded once is {want} (shift {sh})"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", default=str(h.DEFAULT_CORE), help="core.py to check (default: intft/core.py)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--large", action="store_true", help="add vocabularies of 2^18 - 1 to 2^19 entries")
    args = ap.parse_args()
    core = h.load_core(args.core)
    ft.TRAP.mode = "raise"
    tab = ft.tensor(core.EXP2, dtype=ft.int64)
    rng = random.Random(args.seed)
    model, fracs = h.make_model()
    names = h.trained_names(model, {1})
    ilms = {be: core.IntLM(model, fracs, list(names), gemm=be, frac=24, res_frac=32, grad_bits=32)
            for be in ("ref", "int8")}
    fails, n, t0 = 0, 0, time.time()
    for V, fr, kinds, bys in BASE + (LARGE if args.large else ()):
        bad = []
        for a in fr:
            for kind in kinds:
                for by in bys:
                    n += 1
                    try:
                        err = case(core, ilms, tab, rng, V, a, kind, by)
                    except Exception as ex:                   # an int64 overflow trap or a refusal
                        err = f"raised {type(ex).__name__}: {str(ex)[:80]}"
                    if err:
                        bad.append(f"a={a} {kind} head {by} bits: {err}")
        fails += len(bad)
        print(("ok   " if not bad else "FAIL ") + f"V={V}: {len(fr) * len(kinds) * len(bys)} cases"
              + ("" if not bad else "; " + "; ".join(bad[:3])) + f" [{time.time() - t0:.0f}s]", flush=True)
    print(f"{n} cases, {fails} failed" if fails else f"{n} cases: every value in int64, probabilities in [0, 1], "
          "row sums within their bound, the head product equal to the exact one rounded once")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
