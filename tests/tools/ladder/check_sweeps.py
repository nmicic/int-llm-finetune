#!/usr/bin/env python3
"""Checks that every line of the committed sweep files means what it meant when its results were recorded, now that
the integer core's defaults are revision 8's (--frac 24 --res-frac 32 --grad-bits 32). Standard library only.

  python3 tests/tools/ladder/check_sweeps.py [--rev REV]

--rev REV: check tools/sweeps/*.txt and the header of tools/precision_ladder.sh as they are at git revision REV (e.g.
core-revision-7) instead of the working tree. The flags are always intft/flags.py of the working tree (loaded by
its path), so a line is read as finetune.py reads it today.

Checks, for every line of every tools/sweeps/*.txt:
  - it has --name and --arm, and parses with finetune.py's core flags (a refused combination such as --legacy
    with --frac fails here, as finetune.py would refuse it);
  - an integer line (--arm int or both) states its core options in full: --legacy, or all of --frac, --res-frac
    and --grad-bits, so it does not change meaning when a default changes;
  - its core options equal the options recorded for every committed run of the same name (results/**/sweep/
    results.json of the precision ladders and results/**/state-ladder/results.json, files tracked by git), do not
    contradict the describe() recorded with them, and its --state gives the state recorded (describe.state_bits,
    keys not given are 64 bits; args.state where recorded). A record without options is checked against its
    describe() only. A line with no record of its name is listed, not failed.
And: every integer run name recorded in those files is the name of a line of some sweep file; the row f24-g32 has
the options of the bare defaults; and the header of tools/precision_ladder.sh names today's default core with the
flags of the bare defaults and the row that has them.
Nothing is written.
Exit status: 0 every check passed; 1 a check failed (each one printed); 2 a file it needs is missing (or not at REV).
"""
import argparse
import contextlib
import importlib.util
import io
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
STATE_KEYS = ("act", "delta", "grad", "mom")
CORE_FLAGS = ("--frac", "--res-frac", "--grad-bits")
failures, notes = [], []


def check(ok, what):
    if not ok:
        failures.append(what)
        print(f"FAIL {what}")
    return ok


def git(*args):
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    if r.returncode:
        raise FileNotFoundError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def load_flags():
    path = REPO / "intft" / "flags.py"
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("flags_under_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parser(flags):
    p = argparse.ArgumentParser(prog="finetune.py (sweep line)", add_help=False)
    p.add_argument("--name")
    p.add_argument("--arm", choices=["fp", "int", "both"])
    p.add_argument("--state", default="")
    flags.add_core_flags(p)
    return p


def parse(p, words):
    """(namespace, None), or (None, argparse's message) when argparse refuses the words."""
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            ns, _ = p.parse_known_args(words)
        return ns, None
    except SystemExit:
        return None, err.getvalue().strip().splitlines()[-1] if err.getvalue().strip() else "refused"


def state_bits(state):
    bits = dict.fromkeys(STATE_KEYS, 64)
    for part in filter(None, (state or "").split(",")):
        k, v = part.split("=")
        bits[k] = int(v)
    return bits


def sweep_files(rev):
    if rev is None:
        return {f.name: f.read_text() for f in sorted((REPO / "tools" / "sweeps").glob("*.txt"))}
    names = git("ls-tree", "--name-only", f"{rev}:tools/sweeps/").split()
    return {n: git("show", f"{rev}:tools/sweeps/{n}") for n in names if n.endswith(".txt")}


def records(flags):
    """{run name: [(file, core options or None, describe or None, args.state)]} of the committed ladder records."""
    out = {}
    tracked = git("ls-files", "results").splitlines()
    for f in tracked:
        if not (re.fullmatch(r"results/precision-ladder[^/]*/[^/]+/sweep/results\.json", f)
                or re.fullmatch(r"results/(.+/)?state-ladder/results\.json", f)):
            continue
        for name, opts, describe, state in flags.settings(json.loads((REPO / f).read_text())):
            out.setdefault(name, []).append((f, opts, describe, state))
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--rev", default=None, help="check the sweep files at this git revision")
    args = a.parse_args()
    try:
        flags = load_flags()
        files = sweep_files(args.rev)
        header_src = (git("show", f"{args.rev}:tools/precision_ladder.sh") if args.rev
                      else (REPO / "tools" / "precision_ladder.sh").read_text())
        recorded = records(flags)
    except FileNotFoundError as error:
        print(f"check_sweeps: missing {error}", file=sys.stderr)
        sys.exit(2)
    p = parser(flags)
    bare = flags.normalise(flags.core_options(parse(p, [])[0]))
    line_names, checked, unrecorded = set(), 0, []
    for fname, text in files.items():
        for i, raw in enumerate(text.splitlines(), 1):
            line = raw.split("#")[0].strip()
            if not line:
                continue
            where = f"tools/sweeps/{fname}:{i}"
            words = shlex.split(line)
            ns, refused = parse(p, words)
            if not check(ns is not None, f"{where}: does not parse ({refused}): {line}"):
                continue
            if not check(ns.name and ns.arm, f"{where}: no --name or no --arm (a missing --arm takes finetune.py's "
                                             f"default): {line}"):
                continue
            line_names.add(ns.name)
            if ns.arm == "fp":
                continue
            explicit = "--legacy" in words or all(f in words for f in CORE_FLAGS)
            check(explicit, f"{where}: integer line {ns.name} does not state its core options in full (--legacy, "
                            f"or {', '.join(CORE_FLAGS)}): it takes today's defaults: {line}")
            opts = flags.normalise(flags.core_options(ns))
            if ns.name == "f24-g32":
                check(opts == bare, f"{where}: f24-g32 is not today's default core: {opts} against {bare}")
            if ns.name not in recorded:
                unrecorded.append(f"{fname}:{ns.name}")
                continue
            for rec_file, rec_opts, describe, rec_state in recorded[ns.name]:
                checked += 1
                if rec_opts is not None:
                    check(opts == flags.normalise(rec_opts), f"{where}: {ns.name} gives {opts}, {rec_file} recorded "
                                                             f"{flags.normalise(rec_opts)}")
                if describe:
                    bad = flags.contradictions(opts, describe)
                    check(not bad, f"{where}: {ns.name} contradicts the describe() of {rec_file}: {bad}")
                    if "state_bits" in describe:
                        check(state_bits(ns.state) == describe["state_bits"],
                              f"{where}: {ns.name} --state {ns.state!r} gives {state_bits(ns.state)}, {rec_file} "
                              f"recorded state_bits {describe['state_bits']}")
                if rec_state:
                    check(state_bits(ns.state) == state_bits(rec_state),
                          f"{where}: {ns.name} --state {ns.state!r}, {rec_file} recorded --state {rec_state!r}")
                if rec_opts is None and not describe:
                    notes.append(f"{rec_file}: {ns.name} recorded neither options nor describe()")
    missing = sorted(set(recorded) - line_names)
    check(not missing, f"recorded integer runs that no sweep line names: {missing}")
    head = " ".join(ln.lstrip("#").strip() for ln in header_src.split("\nset -")[0].splitlines()
                    if ln.startswith("#"))
    m = re.search(r"default core \(revision \d+: ([^)]*)\) is the row (\S+?)[;.,]", head)
    if check(m is not None, "tools/precision_ladder.sh: the header does not say which row is today's default core "
                            "(\"default core (revision N: FLAGS) is the row NAME\")"):
        ns, refused = parse(p, shlex.split(m[1]))
        check(ns is not None and flags.normalise(flags.core_options(ns)) == bare,
              f"tools/precision_ladder.sh header: {m[1]!r} is not today's default core {bare}")
        check(m[2] == "f24-g32", f"tools/precision_ladder.sh header names row {m[2]}, the default core's row is "
                                 "f24-g32")
    for n in notes:
        print(f"note: {n}")
    if unrecorded:
        print(f"note: lines with no committed record of their name (not checked against one): {', '.join(unrecorded)}")
    where = f"at {args.rev}" if args.rev else "in the working tree"
    if failures:
        print(f"check_sweeps: {len(failures)} failed (sweep files {where})")
        sys.exit(1)
    print(f"check_sweeps: all passed ({len(files)} sweep files {where}, {checked} line-record pairs)")


if __name__ == "__main__":
    main()
