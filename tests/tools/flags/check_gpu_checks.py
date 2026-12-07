"""Checks the records of the GPU checks of tests/tools/flags/README.md (tests/tools/flags/gpu_checks.sh OUT, pulled
into OUT) against the committed records they name, from the records alone: no torch, no host.

  python3 -B tests/tools/flags/check_gpu_checks.py [--older-sweep] [--repo DIR] OUT

Each expected value is read from the committed record, file or constant named here, never typed in:
  (a) OUT/a-legacy: its one run's integer arm has the sha256 of the run `legacy` of
      results/precision-ladder/first/sweep, and the same loss and moved count at every step (as many steps);
      describe() records core_revision intft/core.py's REVISION and first_results_arithmetic true; args legacy
      "True".
  (b) OUT/b-default: sha256, losses and moved counts of the run `f24-g32` of results/precision-ladder/first-check/sweep;
      describe() records core_revision intft/core.py's REVISION.
  (c) OUT/c-fp64x: the float arm's sha256_master, loss and moved count at every step (as many steps), and the
      float64x record of results/precision-ladder/first-check/fp64x; reference is intft/floatref.py's FULL; args
      fp_lean "False" (the run was not lean).
  (d) OUT/d-sweep: the runs are the lines of tests/tools/flags/rev8_smoke_sweep.txt, by name and in order, each
      with its line's arguments in its args; the first line trained: no error, the sha256 of (b)'s committed run
      f24-g32, and describe() core_revision REVISION; the later lines are refused: failed_runs names exactly them,
      and each has no arms and an error "ValueError: MESSAGE" with a MESSAGE intft/core.py raises (the core refused
      it inside the run); the last line of OUT/d-sweep.log is "failed settings (F of N): NAMES".
  (e) OUT/e-fp64x-lean: expect_master names results/precision-ladder/first/fp64x/results.json, holds its
      sha256_master, and equal is true; the arm's sha256_master is that one too; reference is intft/floatref.py's
      LEAN; float64x is (c)'s; float64x_lean.kept is recorded (modules, weights, dtypes); start_weights has (c)'s
      sha256; loss and moved count equal (c)'s at every step; the arm's peak_gpu_gib is below (c)'s.
  Exit statuses: when OUT holds exit_codes.txt (gpu_checks.sh writes it, "NAME STATUS"), each check's NAME has
      exactly one line there, with the status of its check line in tests/tools/flags/gpu_checks.sh (0, 0, 0, 3, 0);
      otherwise that check fails. Without exit_codes.txt (folders made before gpu_checks.sh wrote it:
      results/rev8-checks, results/rev8-smoke) one line says that OUT records no exit statuses, and that alone
      fails nothing.
--older-sweep: OUT is a run of before 2026-12-07 (results/rev8-smoke): (d)'s second line is the one of then,
OLDER_SECOND below (intft/flags.py now refuses it at parse); (c) may lack reference and args fp_lean, which the
code of then did not record (a recorded one is still checked); no (e) is reported as absent, not as failed.
--repo DIR: the repository whose committed records, intft/core.py, intft/floatref.py, sweep file and
tests/tools/flags/gpu_checks.sh are read (default this one; tests/tools/flags/test_check_gpu_checks.py gives a
synthetic one).
Output: "note: ..." when OUT has no exit_codes.txt; one line per check, "ok (X) NAME: values", "FAIL (X) NAME: what
differs", "missing (X) NAME: ..." or "absent (e) ..."; the last line "check_gpu_checks: all 5 hold" ("all 4 hold;
(e) absent (--older-sweep)") or "check_gpu_checks: F of 5 failed: X, ...".
Exit status: 0 every check holds; 1 a check failed or its folder is missing; 2 refused: usage, OUT not a folder, or
a committed record, intft/core.py, intft/floatref.py, the sweep file or gpu_checks.sh missing or unreadable, or
gpu_checks.sh without the five check lines.
"""
import argparse
import ast
import json
import re
import shlex
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
LADDER = "results/precision-ladder"
LEGACY = (f"{LADDER}/first/sweep/results.json", "legacy")             # (a): record, run
DEFAULT = (f"{LADDER}/first-check/sweep/results.json", "f24-g32")     # (b) and (d)'s trained run
FP64X = f"{LADDER}/first-check/fp64x/results.json"                     # (c)
MASTER = f"{LADDER}/first/fp64x/results.json"                          # (e): --expect-master
SWEEP = "tests/tools/flags/rev8_smoke_sweep.txt"
GPU_CHECKS = "tests/tools/flags/gpu_checks.sh"         # its lines "check X NAME STATUS ARGS...": documented statuses
# The sweep file's second line until 2026-12-07 (its comment; tests/tools/flags/README.md, (d)): never committed
# in the file, the line of results/rev8-smoke/d-sweep.
OLDER_SECOND = "--name res-below-frac --res-frac 20"


class Refused(Exception):
    pass


def short(h):
    return f"{h[:8]}…{h[-6:]}" if isinstance(h, str) and len(h) > 16 else repr(h)


def load(path, what):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"{what} {path}: {e}") from None


def module_values(path):
    """The literal top-level assignments of a Python file and the messages of its `raise ValueError(...)` as
    regular expressions (an f-string's fields match any text), from its text alone."""
    try:
        tree = ast.parse(Path(path).read_text())
    except (OSError, SyntaxError) as e:
        raise Refused(f"cannot read {path}: {e}") from None
    values, messages = {}, []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    for node in ast.walk(tree):
        if (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name)
                and node.exc.func.id == "ValueError" and node.exc.args):
            msg = node.exc.args[0]
            if isinstance(msg, ast.Constant) and isinstance(msg.value, str):
                messages.append(re.escape(msg.value))
            elif isinstance(msg, ast.JoinedStr):
                messages.append("".join(re.escape(v.value) if isinstance(v, ast.Constant) else ".+"
                                        for v in msg.values))
    return values, messages


def sweep_lines(path):
    try:
        text = Path(path).read_text()
    except OSError as e:
        raise Refused(f"cannot read the sweep file {path}: {e}") from None
    return [x.strip() for x in text.splitlines() if x.strip() and not x.lstrip().startswith("#")]


def line_args(line):
    """{args key: value as recorded (str)} of a sweep line: --res-frac 20 is res_frac "20", a lone flag "True"."""
    words, out, i = shlex.split(line), {}, 0
    while i < len(words):
        key = words[i].lstrip("-").replace("-", "_")
        if i + 1 < len(words) and not words[i + 1].startswith("--"):
            out[key], i = words[i + 1], i + 2
        else:
            out[key], i = "True", i + 1
    return out


def documented(path):
    """{X: (NAME, STATUS)} of the lines "check X NAME STATUS ARGS..." of gpu_checks.sh."""
    try:
        text = Path(path).read_text()
    except (OSError, UnicodeDecodeError) as e:
        raise Refused(f"cannot read {path}: {e}") from None
    found = {}
    for m in re.finditer(r"^[ \t]*check ([a-e]) (\S+) (\d+)\b", text, re.M):
        if m.group(1) in found:
            raise Refused(f"{path} has two check lines for ({m.group(1)})")
        found[m.group(1)] = (m.group(2), int(m.group(3)))
    want = {x: name for x, name, _ in CHECKS}
    if {x: v[0] for x, v in found.items()} != want:
        raise Refused(f"{path}: check lines {sorted(found.items())}, expected one for each of {sorted(want.items())}")
    return {x: v[1] for x, v in found.items()}


def exit_statuses(out):
    """{NAME: [STATUS as written, ...]} of OUT/exit_codes.txt, None when there is none; raises OSError,
    UnicodeDecodeError."""
    path = out / "exit_codes.txt"
    if not path.exists() and not path.is_symlink():
        return None
    got = {}
    for line in path.read_text().splitlines():
        words = line.split()
        if words:
            got.setdefault(words[0], []).append(" ".join(words[1:]))
    return got


def status_check(statuses, name, want, bad):
    """Appends to bad unless exit_codes.txt holds exactly one line "NAME WANT"; returns the values text."""
    got = statuses.get(name, [])
    if len(got) != 1:
        bad.append(f"exit_codes.txt has {len(got)} lines for {name} ({got}), not one; documented status {want}")
    elif got[0] != str(want):
        bad.append(f"exit_codes.txt records status {got[0]!r} for {name}, documented {want}")
    return f"exit status {want} (exit_codes.txt), as documented"


def run_named(rec, name, where):
    runs = [r for r in rec.get("runs", []) if r.get("name") == name]
    if len(runs) != 1:
        raise Refused(f"{where} has {len(runs)} runs named {name!r}, not one")
    return runs[0]


def only_run(rec, bad):
    runs = rec.get("runs") or []
    if len(runs) != 1:
        bad.append(f"{len(runs)} runs, not one")
        return None
    return runs[0]


def same_steps(new, old, bad, what):
    """Loss and moved count equal at every step (and as many steps); returns the count."""
    if not isinstance(new, list) or not isinstance(old, list):
        bad.append(f"no history to compare with {what}")
        return 0
    if len(new) != len(old):
        bad.append(f"{len(new)} steps, {what} {len(old)}")
    for i, (x, y) in enumerate(zip(new, old), 1):
        for k in ("loss", "moved"):
            if k not in x or k not in y or x[k] != y[k]:
                bad.append(f"step {i} {k} {x.get(k)!r}, {what} {y.get(k)!r}")
    return len(old)


class Context:
    def __init__(self, repo, older):
        self.repo, self.older = repo, older
        self.legacy = run_named(load(repo / LEGACY[0], "committed record"), LEGACY[1], LEGACY[0])["arms"]["int"]
        self.default = run_named(load(repo / DEFAULT[0], "committed record"), DEFAULT[1], DEFAULT[0])["arms"]["int"]
        self.fp64x = load(repo / FP64X, "committed record")
        self.master = load(repo / MASTER, "committed record")
        core, self.core_messages = module_values(repo / "intft" / "core.py")
        if not isinstance(core.get("REVISION"), int):
            raise Refused(f"{repo / 'intft' / 'core.py'} has no literal REVISION")
        self.revision = core["REVISION"]
        floatref, _ = module_values(repo / "intft" / "floatref.py")
        for k in ("FULL", "LEAN"):
            if not isinstance(floatref.get(k), str):
                raise Refused(f"{repo / 'intft' / 'floatref.py'} has no literal {k}")
        self.full, self.lean = floatref["FULL"], floatref["LEAN"]
        lines = sweep_lines(repo / SWEEP)
        if older:
            lines = lines[:1] + [OLDER_SECOND]
        self.sweep = lines
        self.documented = documented(repo / GPU_CHECKS)


def fp_arm(rec):
    runs = rec.get("runs") or [{}]
    return (runs[0].get("arms") or {}).get("fp") or {}


def check_a(ctx, rec, out, bad):
    run = only_run(rec, bad)
    if run is None:
        return ""
    arm = run["arms"]["int"]
    if arm.get("sha256") != ctx.legacy.get("sha256"):
        bad.append(f"sha256 {short(arm.get('sha256'))}, {LEGACY[0]} {LEGACY[1]} {short(ctx.legacy.get('sha256'))}")
    steps = same_steps(arm.get("history"), ctx.legacy.get("history"), bad, f"{LEGACY[1]}'s")
    d = arm.get("describe") or {}
    if d.get("core_revision") != ctx.revision:
        bad.append(f"describe core_revision {d.get('core_revision')!r}, intft/core.py REVISION {ctx.revision}")
    if d.get("first_results_arithmetic") is not True:
        bad.append(f"describe first_results_arithmetic {d.get('first_results_arithmetic')!r}, not true")
    if (run.get("args") or {}).get("legacy") != "True":
        bad.append(f"args legacy {(run.get('args') or {}).get('legacy')!r}, not 'True'")
    return (f"sha256 {short(arm.get('sha256'))} = {LEGACY[0].split('/')[2]}/sweep {LEGACY[1]}; {steps} steps of "
            f"loss and moved equal; core_revision {d.get('core_revision')}, first_results_arithmetic true, "
            f"args legacy True")


def check_b(ctx, rec, out, bad):
    run = only_run(rec, bad)
    if run is None:
        return ""
    arm = run["arms"]["int"]
    if arm.get("sha256") != ctx.default.get("sha256"):
        bad.append(f"sha256 {short(arm.get('sha256'))}, {DEFAULT[0]} {DEFAULT[1]} {short(ctx.default.get('sha256'))}")
    steps = same_steps(arm.get("history"), ctx.default.get("history"), bad, f"{DEFAULT[1]}'s")
    revision(ctx, arm, bad, "")
    return (f"sha256 {short(arm.get('sha256'))} = {DEFAULT[0].split('/')[2]}/sweep {DEFAULT[1]}; {steps} steps of "
            f"loss and moved equal; core_revision {ctx.revision}")


def revision(ctx, arm, bad, who):
    """describe() core_revision is intft/core.py's REVISION; a record without it fails."""
    d = arm.get("describe") or {}
    if "core_revision" not in d:
        bad.append(f"{who}describe records no core_revision, intft/core.py REVISION {ctx.revision}")
    elif d["core_revision"] != ctx.revision:
        bad.append(f"{who}describe core_revision {d['core_revision']!r}, intft/core.py REVISION {ctx.revision}")


def check_c(ctx, rec, out, bad):
    run = only_run(rec, bad)
    if run is None:
        return ""
    arm, want = run["arms"]["fp"], fp_arm(ctx.fp64x)
    if arm.get("sha256_master") != want.get("sha256_master"):
        bad.append(f"sha256_master {short(arm.get('sha256_master'))}, {FP64X} {short(want.get('sha256_master'))}")
    steps = same_steps(arm.get("history"), want.get("history"), bad, f"{FP64X.split('/')[2]}/fp64x's")
    f = rec.get("float64x")
    if f != ctx.fp64x.get("float64x"):
        bad.append(f"float64x {json.dumps(f)}, {FP64X} {json.dumps(ctx.fp64x.get('float64x'))}")
    if "reference" in rec or not ctx.older:
        if rec.get("reference") != ctx.full:
            bad.append(f"reference {rec.get('reference')!r}, not intft/floatref.py's FULL {ctx.full!r}")
        ref = "reference FULL"
    else:
        ref = "no reference recorded (--older-sweep)"
    lean = (run.get("args") or {}).get("fp_lean")
    if lean != "False" and not (lean is None and ctx.older):
        bad.append(f"args fp_lean {lean!r}, not 'False' (the run was lean or does not say)")
    f = f if isinstance(f, dict) else {}
    norms, rotary = f.get("norms") or {}, f.get("rotary") or {}
    lean = "no args fp_lean recorded (--older-sweep)" if lean is None else f"args fp_lean {lean}"
    return (f"sha256_master {short(arm.get('sha256_master'))} = {FP64X.split('/')[2]}/fp64x; {steps} steps of loss "
            f"and moved equal; float64x equal ({norms.get('modules')} {'/'.join(norms.get('classes') or [])} "
            f"patched, attention {f.get('attention')}, rotary covered {json.dumps(rotary.get('covered'))}); {ref}; "
            f"{lean}")


def check_d(ctx, rec, out, bad):
    runs = rec.get("runs") or []
    names = [line_args(x).get("name") for x in ctx.sweep]
    refused = names[1:]                      # the first line trains, the others are refused inside the run
    got = [r.get("name") for r in runs]
    if got != names:
        bad.append(f"runs {got}, the sweep lines {names}")
    if rec.get("failed_runs") != refused:
        bad.append(f"failed_runs {rec.get('failed_runs')!r}, expected {refused}")
    trained = []
    for i, (r, line) in enumerate(zip(runs, ctx.sweep)):
        args, name = r.get("args") or {}, r.get("name")
        for k, v in line_args(line).items():
            if args.get(k) != v:
                bad.append(f"{name}: args {k} {args.get(k)!r}, the sweep line {v!r}")
        if i > 0:
            e = r.get("error")
            m = re.fullmatch(r"ValueError: (.*)", e or "", re.S)
            if not m or not any(re.fullmatch(p, m.group(1), re.S) for p in ctx.core_messages):
                bad.append(f"{name}: error {e!r} is not a ValueError intft/core.py raises")
            if r.get("arms"):
                bad.append(f"{name}: refused, yet arms {sorted(r['arms'])}")
        else:
            arm = (r.get("arms") or {}).get("int") or {}
            if "error" in r:
                bad.append(f"{name}: error {r['error']!r}, but its line trains")
            if arm.get("sha256") != ctx.default.get("sha256"):
                bad.append(f"{name}: sha256 {short(arm.get('sha256'))}, {DEFAULT[1]}'s "
                           f"{short(ctx.default.get('sha256'))}")
            revision(ctx, arm, bad, f"{name}: ")
            trained.append(f"{name} sha256 {short(arm.get('sha256'))} = (b)'s {DEFAULT[1]}, core_revision "
                           f"{ctx.revision}")
    want = f"failed settings ({len(refused)} of {len(ctx.sweep)}): {', '.join(refused)}"
    log = out / "d-sweep.log"
    try:
        lines = [x for x in log.read_text().splitlines() if x.strip()]
    except OSError:
        lines = [None]
    if lines[-1:] != [want]:
        bad.append(f"the last line of {log.name} is {(lines or [None])[-1]!r}, not {want!r}")
    errors = "; ".join(f"{r.get('name')}: {r.get('error')}" for r in runs if "error" in r)
    return (f"runs {', '.join(map(str, got))}; failed_runs {refused} ({errors}); {'; '.join(trained)}; "
            f"{log.name} ends {want!r}")


def check_e(ctx, rec, out, bad):
    run = only_run(rec, bad)
    if run is None:
        return ""
    arm = run["arms"]["fp"]
    want = fp_arm(ctx.master).get("sha256_master")
    em = run.get("expect_master") or {}
    if em.get("record") != MASTER or em.get("sha256_master") != want or em.get("equal") is not True:
        bad.append(f"expect_master {em}, expected record {MASTER}, its sha256_master {short(want)}, equal true")
    if arm.get("sha256_master") != want:
        bad.append(f"sha256_master {short(arm.get('sha256_master'))}, {MASTER}'s {short(want)}")
    if rec.get("reference") != ctx.lean:
        bad.append(f"reference {rec.get('reference')!r}, not intft/floatref.py's LEAN {ctx.lean!r}")
    kept = (rec.get("float64x_lean") or {}).get("kept")
    if not (isinstance(kept, dict) and isinstance(kept.get("modules"), int) and kept["modules"] > 0
            and isinstance(kept.get("weights"), int) and kept["weights"] > 0 and kept.get("dtypes")):
        bad.append(f"float64x_lean.kept {kept!r} does not record modules, weights and dtypes")
        kept = {}
    c = load_check(out, "c-fp64x")
    if c is None:
        bad.append("no (c) to compare with")
        return ""
    ca = fp_arm(c)
    if rec.get("float64x") != c.get("float64x"):
        bad.append(f"float64x {json.dumps(rec.get('float64x'))}, (c)'s {json.dumps(c.get('float64x'))}")
    s, cs = (rec.get("start_weights") or {}).get("sha256"), (c.get("start_weights") or {}).get("sha256")
    if s is None or s != cs:
        bad.append(f"start_weights sha256 {short(s)}, (c)'s {short(cs)}")
    steps = same_steps(arm.get("history"), ca.get("history"), bad, "(c)'s")
    p, cp = arm.get("peak_gpu_gib"), ca.get("peak_gpu_gib")
    if not (isinstance(p, (int, float)) and isinstance(cp, (int, float)) and p < cp):
        bad.append(f"peak_gpu_gib {p!r}, not below (c)'s {cp!r}")
    return (f"expect_master equal ({short(want)} of {MASTER.split('/')[2]}/fp64x), the arm's too; reference LEAN; "
            f"float64x = (c)'s; kept {kept.get('modules')} modules, {kept.get('weights')} weights, "
            f"{'/'.join(map(str, kept.get('dtypes') or []))}; start_weights {short(s)} = (c)'s; {steps} steps of "
            f"loss and moved equal (c)'s; peak_gpu_gib {p} < (c)'s {cp}")


def load_check(out, name):
    path = out / name / "results.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())


CHECKS = (("a", "a-legacy", check_a), ("b", "b-default", check_b), ("c", "c-fp64x", check_c),
          ("d", "d-sweep", check_d), ("e", "e-fp64x-lean", check_e))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out", type=Path, help="the pulled folder of tests/tools/flags/gpu_checks.sh")
    p.add_argument("--older-sweep", action="store_true",
                   help="a run of before 2026-12-07 (results/rev8-smoke): the older second sweep line, no (e)")
    p.add_argument("--repo", type=Path, default=REPO, help="the repository read (default this one)")
    a = p.parse_args(argv)
    if not a.out.is_dir():
        print(f"check_gpu_checks: OUT {a.out} is not a folder", file=sys.stderr)
        return 2
    try:
        ctx = Context(a.repo, a.older_sweep)
    except (Refused, KeyError, TypeError, IndexError) as e:
        print(f"check_gpu_checks: {type(e).__name__ if not isinstance(e, Refused) else 'refused'}: {e}",
              file=sys.stderr)
        return 2
    try:
        statuses = exit_statuses(a.out)
        unread = None
    except (OSError, UnicodeDecodeError) as e:
        statuses, unread = {}, f"exit_codes.txt unreadable: {e}"
    if statuses is None:
        print("note: OUT records no exit statuses (no exit_codes.txt): the documented ones "
              f"({', '.join(f'{x} {ctx.documented[x]}' for x, _, _ in CHECKS)}) are not checked")
    failed, absent, held = [], [], 0
    for x, name, fn in CHECKS:
        try:
            rec = load_check(a.out, name)
        except (OSError, ValueError) as e:
            print(f"FAIL ({x}) {name}: {name}/results.json unreadable: {e}")
            failed.append(x)
            continue
        if rec is None:
            if x == "e" and a.older_sweep:
                print(f"absent (e) {name}: no {name}/results.json (--older-sweep: the runs of then had no (e))")
                absent.append(x)
            else:
                print(f"missing ({x}) {name}: no {a.out / name / 'results.json'}")
                failed.append(x)
            continue
        bad = []
        try:
            values = fn(ctx, rec, a.out, bad)
        except (KeyError, TypeError, IndexError, AttributeError, ValueError) as e:
            bad.append(f"the record lacks what is checked ({type(e).__name__}: {e})")
        if unread:
            bad.append(unread)
        elif statuses is not None:
            values = f"{status_check(statuses, name, ctx.documented[x], bad)}; {values}"
        if bad:
            print(f"FAIL ({x}) {name}: {'; '.join(bad)}")
            failed.append(x)
        else:
            print(f"ok ({x}) {name}: {values}")
            held += 1
    if failed:
        print(f"check_gpu_checks: {len(failed)} of {len(CHECKS)} failed: {', '.join(failed)}")
        return 1
    tail = f"; ({', '.join(absent)}) absent (--older-sweep)" if absent else ""
    print(f"check_gpu_checks: all {held} hold{tail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
