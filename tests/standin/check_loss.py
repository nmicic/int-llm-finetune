"""The loss gradient at the head on the stand-in: softmax minus one-hot, as IntLM.backward forms it.

Wide loss probabilities (grad_bits with a forward other than the first results'). With U = 2^(P+g), n entries
and the exact probabilities p of the run's own integer logits (decimal arithmetic):
  - every row sums to exactly zero;
  - every entry is the one softmax_wide gives, the target's minus the row's sum (integer for integer);
  - an entry other than the target's lies within softmax_wide's bound b_j of p_j U, the bound that
    check_units.py checks: b_j = 0.5 + 0.5 / D + p_j U (WIDE_REL + (n / 2 + 2^(g-1)) / (D U)), with D the
    exact sum of the exponentials relative to the largest;
  - the target's entry lies within the sum of the other entries' bounds of -(1 - p_t) U.
The head weights are scaled so that the rows run from undecided ones to targets whose 1 - p is below the
last bit. By confidence the check prints the worst error of the target's entry next to that of p_t - 1
formed from the target's own entry (revision 7), which the rounding of the softmax's divisor puts off by up
to 2^(g-1) units. In the last band 1 - p is under two units of the last bit and neither form can hold it:
the entry is then 0 or -1 unit here, and was 0 or -2^g units before.

First results' arithmetic (LEGACY): the gradient is softmax's P-bit probabilities minus 2^P at the target,
integer for integer.

The options a constructor call ends up with (revision 8's defaults): IntLM without options is DEFAULTS (24
fractional bits, 32 in the residual stream, 32-bit gradients, the wide loss probabilities); res_frac left
out follows frac (frac + 8, at most 32); res_frac None is frac; **LEGACY is the first results' arithmetic;
describe() reports the revision, the loss probabilities' width and whether the rows sum to zero.

Usage:
    python3 tests/standin/check_loss.py [--core PATH]

Needs numpy. About 20 s. Exit 0 only if every row is as required and no case raised.
"""
import argparse
import random
import sys
import time
from decimal import Decimal, getcontext

import harness as h

ft = h.ft
getcontext().prec = 70
BASE = dict(seed=1, D=16, H=4, Gk=2, I=32, L=2)
B, T = 4, 8
WIDE_REL = Decimal("1e-8")      # exp's relative error in an entry and in the sum (check_units.py: 2 * EXP_LIMIT)
BANDS = ("1 - p >= 1e-2", "1e-5 to 1e-2", "1e-8 to 1e-5", "two units to 1e-8", "under two units")


def setup(core, mk, ik):
    """(ilm, ids, labels, integer logits of every position, targets of the scored rows in the core's order).
    Three labels in four are the model's own top choice, the fourth is random."""
    model, fracs = h.make_model(**mk)
    V = model.state_dict()["lm_head.weight"].shape[0]
    names = h.trained_names(model, {model.config.num_hidden_layers - 1})
    ids, labels = h.batch(3, B, T, V)
    ilm = core.IntLM(model, fracs, names, **ik)
    x, _ = ilm.run(ids)
    z = ilm.head_codes(x[ft.tensor(list(range(B * T)))])[0].a.tolist()
    top = [max(range(V), key=lambda j, r=r: (r[j], -j)) for r in z]
    lab, rng, tgt = labels.tolist(), random.Random(mk["seed"]), []
    for b in range(B):
        for t in range(T - 1):
            lab[b][t + 1] = top[b * T + t] if (b * T + t) % 4 else rng.randrange(V)
            tgt.append(lab[b][t + 1])
    return ilm, ids, ft.tensor(lab, dtype=ft.int64), z, tgt


def head_gradient(ilm, ids, labels):
    """Codes and exponent of the loss gradient as it enters the head's backward product."""
    wide, seen = ilm.wide_head, []
    name = "gprod" if wide else "gmm"
    inner = getattr(ilm, name)

    def spy(*args, **kw):
        g, y = (args[1], args[2]) if wide else (args[0], args[1])   # gprod(mm, g, y, ...); gmm(g, w)
        if not seen and y is ilm.head:
            seen.append((g.c.tolist(), g.e))
        return inner(*args, **kw)
    setattr(ilm, name, spy)
    try:
        ilm.backward(ids, labels, lambda w, g: None)
    finally:
        delattr(ilm, name)
    return seen[0]


def exact_row(row, a):
    top = max(row)
    e = [(Decimal(v - top) / (1 << a)).exp() for v in row]
    D = sum(e)
    return [v / D for v in e], D


def band(q, U):
    """Index into BANDS for 1 - p = q with U = 2^(P+g) units to one."""
    for i, lo in enumerate((Decimal("1e-2"), Decimal("1e-5"), Decimal("1e-8"), Decimal(2) / U)):
        if q >= lo:
            return i
    return 4


def models():
    for seed in (1, 2):
        for layout in ("llama", "olmo"):
            for V, head in ((40, 0.5), (40, 2.0), (40, 6.0), (600, 3.0)):
                yield dict(BASE, seed=seed, layout=layout, V=V, wscale=1.0, nscale=2.0, scales={"lm_head": head})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", help="core.py to check (default: the working tree's intft/core.py)")
    args = ap.parse_args()
    t0 = time.time()
    core = h.load_core(args.core)
    P, bad = core.P, 0
    rows_of = [b * T + t for b in range(B) for t in range(T - 1)]

    # ---- wide loss probabilities
    n_rows = nonzero = formed = raised = 0
    worst_other = Decimal(-10 ** 9)                     # largest excess over the bound, units (negative: inside)
    worst_target = Decimal(-10 ** 9)
    stats = [dict(rows=0, new=Decimal(0), old=Decimal(0), new_rel=Decimal(0), old_rel=Decimal(0)) for _ in BANDS]
    for mk in models():
        for frac, res, gw in ((24, 32, 32), (20, 28, 32), (26, 32, 48)):
            try:
                ilm, ids, labels, z, tgt = setup(core, dict(mk), dict(gemm="ref", frac=frac, res_frac=res, grad_bits=gw))
                if not ilm.wide_head:
                    raise AssertionError("the setting has no wide loss probabilities")
                codes, e = head_gradient(ilm, ids, labels)
                pr, g = core.softmax_wide(ft.tensor([z[r] for r in rows_of], dtype=ft.int64), ilm.tab, frac)
                pr = pr.tolist()
            except Exception as err:  # noqa: BLE001  (an error is reported and fails the check)
                raised += 1
                print("RAISED", {k: mk[k] for k in ("seed", "layout", "V")}, (frac, res, gw), f"{type(err).__name__}: {err}"[:200])
                continue
            if e != P + g:
                raised += 1
                print("EXPONENT", e, "expected", P + g)
                continue
            U = 1 << e
            for i, r in enumerate(rows_of):
                p, D = exact_row(z[r], frac)
                n, t = len(p), tgt[i]
                rel = WIDE_REL + (Decimal(n) / 2 + Decimal(1 << g) / 2) / (D * U)
                bound = [Decimal("0.5") + Decimal("0.5") / D + p[j] * U * rel for j in range(n)]
                n_rows += 1
                nonzero += sum(codes[i]) != 0
                want = list(pr[i])
                want[t] -= sum(pr[i])
                formed += codes[i] != want
                worst_other = max([worst_other] + [abs(codes[i][j] - p[j] * U) - bound[j] for j in range(n) if j != t])
                q = 1 - p[t]
                new, old = abs(codes[i][t] + q * U), abs(pr[i][t] - U + q * U)
                worst_target = max(worst_target, new - (sum(bound) - bound[t]))
                s = stats[band(q, U)]
                s["rows"] += 1
                s["new"], s["old"] = max(s["new"], new), max(s["old"], old)
                if q:
                    s["new_rel"], s["old_rel"] = max(s["new_rel"], new / (q * U)), max(s["old_rel"], old / (q * U))
    wrong = nonzero + formed + (worst_other > 0) + (worst_target > 0) + raised
    bad += wrong
    print(f"wide loss probabilities: {n_rows} rows, {nonzero} with a sum other than zero, {formed} not formed from "
          f"softmax_wide's entries, {raised} runs raised; other entries inside their bound by {float(-worst_other):.3f} "
          f"units of the last bit, the target's entry by {float(-worst_target):.2f}")
    print("  the target's entry against exact arithmetic, worst row per band (units of the last bit; share of 1 - p):")
    for label, s in zip(BANDS, stats):
        if s["rows"]:
            print(f"    {label:18s} {s['rows']:4d} rows   minus the sum of the others {float(s['new']):9.2f} ({float(s['new_rel']):.1e})"
                  f"   p - 1 from its own entry {float(s['old']):9.2f} ({float(s['old_rel']):.1e})")
    if not all(s["rows"] for s in stats):
        bad += 1
        print("  FAILED: the models gave no row in one of the bands")

    # ---- the first results' arithmetic
    m = differs = raised = 0
    for mk in models():
        try:
            ilm, ids, labels, z, tgt = setup(core, dict(mk), dict(gemm="ref", **core.LEGACY))
            codes, e = head_gradient(ilm, ids, labels)
            pr = core.softmax(ft.tensor([z[r] for r in rows_of], dtype=ft.int64), ilm.tab, None, core.A, False).tolist()
        except Exception as err:  # noqa: BLE001
            raised += 1
            print("RAISED", {k: mk[k] for k in ("seed", "layout", "V")}, "LEGACY", f"{type(err).__name__}: {err}"[:200])
            continue
        for i in range(len(rows_of)):
            want = list(pr[i])
            want[tgt[i]] -= 1 << P
            m += 1
            differs += e != P or codes[i] != want
    bad += differs + raised
    print(f"first results' arithmetic: {m} rows, {differs} other than softmax minus 2^{P} at the target, {raised} runs raised")

    # ---- what a constructor call ends up with
    model, fracs = h.make_model(**dict(BASE, V=40))
    names = h.trained_names(model, {1})
    want = [({}, (24, 32, 32, True, False)), (dict(frac=20), (20, 28, 32, True, False)),
            (dict(frac=26), (26, 32, 32, True, False)), (dict(frac=20, res_frac=None), (20, 20, 32, True, False)),
            (dict(core.DEFAULTS), (24, 32, 32, True, False)), (dict(core.LEGACY), (16, 16, None, False, True)),
            (dict(frac=24, res_frac=32, grad_bits=None), (24, 32, None, False, False))]
    wrong = 0
    for kw, (a, rb, gw, wide, old) in want:
        ilm = core.IntLM(model, fracs, names, gemm="ref", **kw)
        d = ilm.describe()
        got = (ilm.A, ilm.RB, ilm.gw, ilm.wide_head, ilm.old)
        told = (d["activation_fraction_bits"], d["residual_fraction_bits"], d["gradient_bits"],
                d["loss_gradient_rows_sum_to_zero"], d["first_results_arithmetic"])
        bits_ok = d["loss_probability_fraction_bits"] == P + (12 if wide else 0) and d["core_revision"] == core.REVISION
        if got != (a, rb, gw, wide, old) or told != (a, rb, gw, wide, old and gw is None) or not bits_ok:
            wrong += 1
            print("OPTIONS", kw, "gave", got, "describe", told, d["loss_probability_fraction_bits"])
    bad += wrong
    print(f"constructor options: {len(want)} calls, {wrong} with other options than expected (revision {core.REVISION})")
    print(f"{'all loss-gradient checks passed' if not bad else 'FAILED'} in {time.time() - t0:.0f}s")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
