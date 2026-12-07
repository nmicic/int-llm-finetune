"""The loss at the edges of a batch: a single loss row, every row gated off or on, and no label at all.

What it checks
  For the default options (core.DEFAULTS: the wide loss head) and the first results' (core.LEGACY; a core
  from before revision 8 has neither name, so frac 24, res_frac 32, grad_bits 32 and its own defaults):
  - one loss row: a batch of one sequence of two tokens, the first unlabelled, so the loss has exactly one
    row, at the first position. backward must count one active row, return a finite positive loss and
    send every trained matrix a gradient, all inside int64; the row's query sees one key, so its attention
    weight is 1 whatever the score and the q and k gradients must be exactly zero, every other non-zero;
  - every row gated off: labels are the model's own top choices and every threshold is 0, so the gate
    drops every row (betas 0, as the gated loss needs). backward must count no active row and return loss
    0 with every gradient entry 0, and train_step must move no code;
  - every row gated on: the same labels with every threshold at 1.0 (2^P): every labelled row is active;
  - no label at all (every label -100, or labels only at the first position, which no position predicts):
    backward refuses with a ValueError that says so, before it runs the forward pass, and train_step
    passes the refusal on without moving a code. A core older than revision 8's refusal ends in an
    empty reduction instead; the case is then reported as failed.
  check_gate.py covers the gate's decisions near each token's probability and check_loss.py the loss rows;
  this check covers the edges they do not.

Usage:
    python3 tests/standin/check_rows_edge.py [--core PATH]

Needs numpy. Under a second. Exits 0 when every case passes, 1 otherwise.
"""
import argparse
import math
import sys

import harness as h

ft = h.ft
BASE = dict(seed=1, D=16, H=4, Gk=2, I=32, V=40, L=2)
WIDE = dict(frac=24, res_frac=32, grad_bits=32)          # core.DEFAULTS from revision 8 on


class Checks:
    def __init__(self):
        self.fails = []

    def __call__(self, name, ok, detail=""):
        print(("ok   " if ok else "FAIL ") + name + (": " + detail if detail else ""))
        if not ok:
            self.fails.append(name)


def build(core, opts, betas=None):
    model, fracs = h.make_model(**BASE)
    names = h.trained_names(model, {1})
    kw = dict(opts, gemm="ref")
    if betas is not None:
        kw["betas"] = betas
    return core.IntLM(model, fracs, list(names), **kw), names


def collect(ilm, ids, labels, tau=None):
    out = {}
    loss = ilm.backward(ids, labels, lambda w, g: out.__setitem__(w.name, [v for r in g.c.tolist() for v in r]), tau)
    return loss, out


def one_row(core, opts, tag, check):
    ilm, names = build(core, opts)
    ids, labels = h.batch(3, 1, 2, BASE["V"])
    loss, g = collect(ilm, ids, labels)
    qk = [n for n in names if n.endswith(("q_proj.weight", "k_proj.weight"))]
    zero = sorted(n.split("layers.")[-1] for n in names if n in g and not any(g[n]))
    want = sorted(n.split("layers.")[-1] for n in qk)
    check(f"one loss row, {tag}", ilm.active == 1 and math.isfinite(loss) and loss > 0 and len(g) == len(names)
          and zero == want, f"active {ilm.active}, loss {loss:.6f}, gradients for {len(g)} of {len(names)} "
          f"matrices, all-zero ones {zero} (want exactly {want})")


def gated(core, opts, tag, check):
    P, B, T = core.P, 2, 6
    ilm, names = build(core, opts, betas=(0, 0))
    ids, _ = h.batch(3, B, T, BASE["V"])
    top = ilm.logits(ids, ft.tensor(list(range(B * T)))).argmax(-1).tolist()
    lab = ft.tensor([[-100] + [top[b * T + t] for t in range(T - 1)] for b in range(B)], dtype=ft.int64)
    off = ft.full((B, T), 0, dtype=ft.int64)
    loss, g = collect(ilm, ids, lab, off)
    nz = sum(1 for c in g.values() for v in c if v)
    active, step = ilm.active, ilm.train_step(ids, lab, tau=off)
    check(f"every row gated off, {tag}", active == 0 and loss == 0 and nz == 0 and step["moved"] == 0,
          f"active {active}, loss {loss}, {nz} non-zero gradient entries, train_step moved {step['moved']}")
    on = ft.tensor([[0] + [1 << P] * (T - 1)] * B, dtype=ft.int64)
    collect(ilm, ids, lab, on)
    check(f"every row gated on (thresholds 1.0), {tag}", ilm.active == B * (T - 1),
          f"active {ilm.active} of {B * (T - 1)}")


def no_label(core, opts, tag, check):
    ilm, names = build(core, opts)
    ids, _ = h.batch(3, 2, 6, BASE["V"])
    def state():
        return {n: [v for r in t.tolist() for v in r] for n, t in ilm.export_state().items()}
    before = state()
    first = ft.full((2, 6), -100, dtype=ft.int64)
    first[:, 0] = ids[:, 0]                              # a label only where no position predicts it
    said, ran = [], []
    inner = ilm.run
    ilm.run = lambda *a, **k: (ran.append(1), inner(*a, **k))[1]
    try:
        for lab, call in ((ft.full((2, 6), -100, dtype=ft.int64), lambda l: collect(ilm, ids, l)),
                          (first, lambda l: collect(ilm, ids, l)),
                          (first, lambda l: ilm.train_step(ids, l))):
            try:
                call(lab)
                said.append("returned")
            except ValueError as e:
                said.append(str(e))
    finally:
        del ilm.run
    same = bool(before) and before == state()
    check(f"no label, {tag}", all("no label to score" in t for t in said) and not ran and same,
          f"{len(said)} calls refused: {sorted(set(said))}, forward passes run {len(ran)}, "
          f"{len(before)} trained matrices {'unchanged' if same else 'CHANGED'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", default=str(h.DEFAULT_CORE), help="core.py to check (default: intft/core.py)")
    args = ap.parse_args()
    core = h.load_core(args.core)
    ft.TRAP.mode = "raise"
    check = Checks()
    sets = ((dict(getattr(core, "DEFAULTS", WIDE)), "defaults"), (dict(getattr(core, "LEGACY", {})), "legacy"))
    for opts, tag in sets:
        for part in (one_row, gated, no_label):
            try:
                part(core, opts, tag, check)
            except Exception as e:                   # an int64 overflow trap or a refusal is a failure
                check(f"{part.__name__}, {tag}", False, f"raised {type(e).__name__}: {str(e)[:100]}")
    print("all edge-row checks passed" if not check.fails else "FAILED: " + ", ".join(check.fails))
    return 1 if check.fails else 0


if __name__ == "__main__":
    sys.exit(main())
