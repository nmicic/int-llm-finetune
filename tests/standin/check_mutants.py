"""Mutation harness: does each named check catch the defect it is meant to catch?

Each mutation below replaces one piece of intft/core.py's text with a slightly wrong one (a rounding place
moved, a bound relaxed by one bit, a tie rounded the other way). The harness:
  1. checks that every mutation still applies: its old text occurs exactly once in the core and the mutated
     text compiles (a mutation that no longer applies fails the harness: update it with the core);
  2. runs each named check once on the unmutated core, where it must pass (exit 0), so that a failure on a
     mutant means something;
  3. writes each mutant to a temporary copy (a new folder from mkdtemp under TMPDIR, removed afterwards),
     runs its check with --core COPY and requires a non-zero exit. A mutation the check passes has survived.
The fifteen mutations, by origin (the review that proposed them):
  - lead: dot_round_place, dot_top_round (_dot_shift's rounding), mm_both_bound (mm_shift's bound when both
    operands are cut), mm_xbelow_drop (mm_shift drops a bit below the cut);
  - int-3: wide_round (softmax_wide's rounding of the divisor), gate_keep_dz (the gated loss keeps the
    gradient of gated rows), gprod_cut and gprod_budget (gprod's cut one bit short, its budget one bit
    over; also check_budget.py's two mutations);
  - standin-owner: rshift_tie (ties rounded downward), target_entry (the target's entry formed the wide way
    without grad_bits), rope_back_sign (one sign of the backward rotation; the first results' path),
    gtx_exponent (the weight gradient's exponent one short);
  - replay-3 (the third independent check, which found the first one uncaught): wide_divisor_floor
    (softmax_wide's divisor rounded down instead of to nearest), softmax_divisor_floor (the same in the
    rounded attention softmax), no_label_refusal (a batch without a label is no longer refused).

Usage:
    python3 tests/standin/check_mutants.py [--core PATH] [--only NAME ...] [--list] [--timeout S]

--core is the core to mutate (default: the working tree's intft/core.py); --only runs the named mutations
(repeatable); --list prints the mutations and their checks and exits. Each check runs with this interpreter
(it needs numpy) and PYTHONDONTWRITEBYTECODE=1. Not part of tests/tools/run_all.sh's default run: it runs
the slow checks twice (baseline and mutant), about 9 minutes (519 s on 2026-12-07); --only with the fast
mutations (all but gprod_cut, gprod_budget and target_entry) about 1 minute. Exit 0 if every mutation applies
and is caught and every baseline passes, 1 otherwise, 2 for a usage error.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent
DEFAULT_CORE = TESTS.parent / "intft" / "core.py"

# (name, origin, old text, new text, check relative to tests/ and its extra arguments)
MUTANTS = [
    ("dot_round_place", "lead", "if 0 <= sh - 1 - c * p < c:", "if 0 <= sh - 1 - c * p <= c:",
     ("standin/check_units.py",)),
    ("dot_top_round", "lead", "if sh - 1 >= base:", "if sh - 1 > base:", ("standin/check_units.py",)),
    ("mm_both_bound", "lead", "a = min(sh - 1, 59 - by - ld)", "a = min(sh - 1, 61 - by - ld)",
     ("review/check5.py",)),
    ("mm_xbelow_drop", "lead", "return rshift(mm(hi, y) + (mm(lo, y) >> a), sh - a)",
     "return rshift(mm(hi, y) + (mm(lo, y) >> (a + 1) << 1), sh - a)", ("standin/check_units.py",)),
    ("wide_round", "int-3", "e = ((e - q * d) << g) + (d >> 1)", "e = ((e - q * d) << g) + (d >> 2)",
     ("standin/check_units.py",)),
    ("gate_keep_dz", "int-3", "dz, nll, self.active = dz * on[:, None], nll * on, int(on.sum())",
     "dz, nll, self.active = dz, nll * on, int(on.sum())", ("standin/check_rows_edge.py",)),
    ("gprod_cut", "int-3", "sh = bg - n if bg <= 2 * n - 1 else bg - n + 2",
     "sh = bg - n if bg <= 2 * n - 1 else bg - n + 1", ("standin/check_budget.py",)),
    ("gprod_budget", "int-3", "n = LIMIT - by - ld\n        bg = n if self.gw is None else bits(g.c)",
     "n = LIMIT - by - ld + 1\n        bg = n if self.gw is None else bits(g.c)", ("standin/check_budget.py",)),
    ("rshift_tie", "standin-owner", "return (x + (1 << (s - 1))) >> s", "return (x + (1 << (s - 1)) - 1) >> s",
     ("standin/check_invariants.py",)),
    ("rope_back_sign", "standin-owner", "return G(torch.cat([x1 * c + x2 * s, x2 * c - x1 * s], -1), g.e + P)",
     "return G(torch.cat([x1 * c + x2 * s, x2 * c + x1 * s], -1), g.e + P)", ("standin/check_float_ref.py",)),
    ("gtx_exponent", "standin-owner", "x, by, ld, self.A, False)", "x, by, ld, self.A - 1, False)",
     ("standin/check_float_ref.py",)),
    ("target_entry", "standin-owner", "pr.sum(-1) if self.wide_head else 1 << (P + extra)",
     "pr.sum(-1) if not self.old else 1 << (P + extra)", ("standin/check_same.py",)),
    ("wide_divisor_floor", "replay-3",
     "d = rshift(e.sum(-1, keepdim=True), g)                          # the sum with P",
     "d = e.sum(-1, keepdim=True) >> g                          # the sum with P", ("standin/check_units.py",)),
    ("softmax_divisor_floor", "replay-3",
     "d = rshift(e.sum(-1, keepdim=True), g)                          # at least 2^P",
     "d = e.sum(-1, keepdim=True) >> g                          # at least 2^P", ("standin/check_units.py",)),
    ("no_label_refusal", "replay-3", "        if not len(rows):\n            raise ValueError(\"no label to score",
     "        if False:\n            raise ValueError(\"no label to score", ("standin/check_rows_edge.py",)),
]


def run_check(check, core_path, timeout):
    """(exit status, last line of output, seconds) of one check on one core."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-B", str(TESTS / check[0]), *check[1:], "--core", str(core_path)]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=TESTS.parent, env=env, capture_output=True, text=True, timeout=timeout)
        lines = (r.stdout + r.stderr).strip().splitlines()
        return r.returncode, (lines[-1] if lines else "(no output)"), time.time() - t0
    except subprocess.TimeoutExpired:
        return None, f"timed out after {timeout} s", time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", default=str(DEFAULT_CORE), help="core.py to mutate (default: intft/core.py)")
    ap.add_argument("--only", action="append", choices=[m[0] for m in MUTANTS], help="run only this mutation")
    ap.add_argument("--list", action="store_true", help="print the mutations and their checks, then exit")
    ap.add_argument("--timeout", type=int, default=900, help="seconds allowed to one check run (default 900)")
    args = ap.parse_args()
    chosen = [m for m in MUTANTS if not args.only or m[0] in args.only]
    if args.list:
        for name, origin, old, new, check in chosen:
            print(f"{name:16s} {origin:14s} {' '.join(check)}\n    - {old!r}\n    + {new!r}")
        return 0
    t0 = time.time()
    src = Path(args.core).read_text()
    bad = []
    applies = []
    for name, origin, old, new, check in chosen:
        k = src.count(old)
        if k != 1:
            print(f"NO LONGER APPLIES {name}: its old text occurs {k} times in {args.core}")
            bad.append(name)
            continue
        mutated = src.replace(old, new)
        try:
            compile(mutated, f"<{name}>", "exec")
        except SyntaxError as e:
            print(f"NO LONGER APPLIES {name}: the mutated core does not compile ({e})")
            bad.append(name)
            continue
        applies.append((name, origin, mutated, check))
    base = {}
    for check in dict.fromkeys(m[3] for m in applies):
        status, last, sec = run_check(check, args.core, args.timeout)
        base[check] = status == 0
        print(f"baseline {' '.join(check):32s} exit {status}, {sec:4.0f}s: {last[:110]}")
        if status != 0:
            bad.append("baseline " + " ".join(check))
    for name, origin, mutated, check in applies:
        if not base[check]:
            print(f"SKIPPED  {name}: its check fails on the unmutated core")
            continue
        folder = tempfile.mkdtemp(prefix="intft-mutant-")
        path = Path(folder) / "core.py"
        try:
            path.write_text(mutated)
            status, last, sec = run_check(check, path, args.timeout)
        finally:
            if path.exists():
                path.unlink()
            os.rmdir(folder)
        caught = status is not None and status != 0
        print(f"{'caught  ' if caught else 'SURVIVED'} {name:16s} ({origin}) by {' '.join(check)}: exit {status}, "
              f"{sec:.0f}s: {last[:100]}")
        if not caught:
            bad.append(name)
    n = len(chosen)
    print(f"check_mutants: {n} mutation(s), {n - len([b for b in bad if not b.startswith('baseline')])} caught; "
          f"{'all caught' if not bad else 'FAILED: ' + ', '.join(bad)}, {time.time() - t0:.0f}s")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
