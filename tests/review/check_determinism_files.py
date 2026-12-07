"""Check the result files of tools/determinism.py against their logs, their own summary, the file each was compared
with and the history of intft/core.py (read-only).

  python3 tests/review/check_determinism_files.py [--repo DIR] [--no-git] [--tool-compare] [--verbose] [FILE ...]

  FILE            result files of tools/determinism.py (default: results/determinism/*.json under --repo)
  --repo DIR      the repo (default: this repo)
  --no-git        skip the lookup of core_sha256 in the history of intft/core.py
  --tool-compare  also run compare() of DIR/tools/determinism.py (taken from its source, so without PyTorch) on
                  every recorded pair and on altered copies of it (a setting dropped, a run failed, a hash or
                  a cache shift changed, keys removed, a different core, steps, gradient lists cut, cache shifts
                  removed), and check that it and this check's own comparison both give the expected verdict
  --verbose       also print per file the settings whose hashes equal those of their base setting (the part
                  before the first "+"), i.e. options that changed no integer of the run

Checks of each file (the code of tools/determinism.py is re-implemented here, not imported):
  1. fields: tool is tools/determinism.py; the snapped model and the batch hash the same on every device
     (model_sha256_by_device, batch_sha256_by_device); runs are settings x pairs in that order; a finished run
     has one entry per step in step_sha256, grad_sha256, seconds, loss, cache_shifts and clamped.
  2. summary, recomputed from the runs per setting: sha256, runs, finished, equal, gradients_equal,
     hashes_equal (initial, per-step, per-step gradient and final hashes and cache shifts), cache_shifts and
     clamped; a setting whose finished runs differ is a problem (the file records a failed determinism claim).
  3. FILE.log beside it (a note when there is none): the header (model and its hash, batch shape and hash,
     trained matrices, steps, extra bits, threads), one line per run in order (setting, device:backend, final
     sha256, mean seconds per step to three decimals, cache shifts when any; FAILED and the error of a failed
     run), one verdict line per setting, the "against" line of expect and "wrote" naming this file.
  4. expect, when the file was compared with another (--expect): the other file is in the same folder; and,
     recomputed here: the keys --expect requires equal are equal (extra_bits absent counts as 0), the settings
     compared are those both files finished, and every finished run of a compared setting in both files has the
     same signature (cache shifts left out when one file lacks them); equal holds exactly when this comparison
     finds no difference; a differing core_sha256 is a difference unless a note records it as allowed.
  5. core_sha256 is the sha256 of intft/core.py at a commit (printed) or in the working tree (a note); a hash
     found in neither is a problem.

Output: one line per problem, "FILE: what"; notes as "note: FILE: what"; per file "FILE: R runs, S settings,
core COMMIT, P problems"; the last line "check_determinism_files: F files, R runs, P problems" (with
"; tool compare: C cases" after --tool-compare). Exit status: 0 no problem; 1 at least one problem; 2 refused:
no file, a FILE missing, not JSON or not a result of tools/determinism.py, git unusable without --no-git, or
compare() not found in tools/determinism.py with --tool-compare.
"""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = ("model", "model_sha256", "batch_sha256", "steps", "lr_codes", "deadzone_q8", "betas_q16", "extra_bits",
            "trained_names")
RUN_HASHES = ("initial_sha256", "step_sha256", "grad_sha256", "sha256")
PER_STEP = ("step_sha256", "grad_sha256", "seconds", "loss", "cache_shifts", "clamped")
HEADER = re.compile(r"model (\S+) \(([0-9a-f]{12})\), batch (\[[^\]]*\]) \(([0-9a-f]{12})\), (\d+) trained "
                    r"matrices, steps (\d+), extra bits (\d+), threads (\d+)(?:, core revision .*)?$")
RUN = re.compile(r"(\S+)\s+(\w+):(\w+)\s+sha256 ([0-9a-f]{64})\s+(\d+\.\d{3}) s/step(?:\s+cache_shifts (\[.*\]))?\s*$")
FAILED = re.compile(r"(\S+)\s+(\w+):(\w+)\s+FAILED (.*)$")
VERDICT = re.compile(r"(\S+)\s+(equal|DIFFER|NO RUN FINISHED)((?: [0-9a-f]{12})*)(.*)$")


class Refused(Exception):
    pass


def finished(runs):
    out = {}
    for r in runs:
        out.setdefault(r["setting"], [])
        if "error" not in r and "sha256" in r:
            out[r["setting"]].append(r)
    return out


def signature(r, shifts=True):
    sig = {"initial": r.get("initial_sha256"), "steps": r.get("step_sha256"), "grads": r.get("grad_sha256"),
           "final": r.get("sha256")}
    if shifts:
        sig["cache_shifts"] = r.get("cache_shifts")
    return json.dumps(sig, sort_keys=True)


def summary(d):
    fin, out = finished(d["runs"]), {}
    for s in d.get("settings") or list(fin):
        runs = fin.get(s, [])
        out[s] = dict(sha256=sorted({r["sha256"] for r in runs}), runs=sum(r["setting"] == s for r in d["runs"]),
                      finished=len(runs), equal=len({r["sha256"] for r in runs}) == 1,
                      gradients_equal=len({tuple(r["grad_sha256"]) for r in runs}) == 1,
                      hashes_equal=len({signature(r) for r in runs}) == 1,
                      cache_shifts=[list(v) for v in sorted({tuple(r["cache_shifts"]) for r in runs})],
                      clamped=[list(v) for v in sorted({tuple(r["clamped"]) for r in runs})])
    return out


def own_compare(mine, other):
    """(differences, settings compared, {setting: why not compared}) of two result files, recomputed here."""
    diffs = []
    for k in REQUIRED:
        a, b = mine.get(k), other.get(k)
        if k == "extra_bits" and b is None:
            b = 0
        if a is None or b is None or a != b:
            diffs.append(f"{k} {'missing' if a is None or b is None else 'differs'}")
    fa, fb = finished(mine.get("runs") or []), finished(other.get("runs") or [])
    compared, not_compared = [], {}
    for s in sorted(set(fa) | set(fb)):
        if s not in fa or s not in fb:
            not_compared[s] = "run here only" if s in fa else "run there only"
        elif not fa[s] or not fb[s]:
            diffs.append(f"{s}: no finished run {'here' if not fa[s] else 'there'}")
        else:
            compared.append(s)
            runs = fa[s] + fb[s]
            if any(k not in r for r in runs for k in RUN_HASHES):
                diffs.append(f"{s}: a finished run lacks a hash")
            shifts = all("cache_shifts" in r for r in runs)
            if len({signature(r, shifts) for r in runs}) > 1:
                diffs.append(f"{s}: runs differ between the files")
    if not compared:
        diffs.append("no setting compared")
    return diffs, compared, not_compared


def core_index(repo):
    """{sha256 of intft/core.py: commit} over the history, plus 'working tree'."""
    git = ["git", "-C", str(repo)]
    out = {}
    try:
        commits = subprocess.run(git + ["log", "--format=%h", "--", "intft/core.py"], capture_output=True, text=True,
                                 check=True).stdout.split()
        for c in reversed(commits):
            blob = subprocess.run(git + ["show", f"{c}:intft/core.py"], capture_output=True, check=True).stdout
            out[hashlib.sha256(blob).hexdigest()] = c
    except (OSError, subprocess.CalledProcessError) as e:
        raise Refused(f"cannot read the history of intft/core.py with git ({e}); pass --no-git to skip it") from None
    work = repo / "intft" / "core.py"
    if work.is_file():
        out.setdefault(hashlib.sha256(work.read_bytes()).hexdigest(), "working tree")
    return out


def load_tool_compare(repo):
    """compare() of tools/determinism.py, taken from its source without running its imports: every top-level
    function is defined (one whose definition fails is left out) and every top-level assignment of a literal is
    made, so compare() finds the helpers and constants it calls; intft/flags.py (standard library only) is
    loaded as flags. A name it needs beyond those (PyTorch, say) shows up as a NameError in the result."""
    path = repo / "tools" / "determinism.py"
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError) as e:
        raise Refused(f"cannot read {path}: {e}") from None
    ns = {"__name__": "determinism_source", "json": json, "Path": Path}
    flags_path = repo / "intft" / "flags.py"
    if flags_path.is_file():
        spec = importlib.util.spec_from_file_location("intft_flags_source", flags_path)
        ns["flags"] = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(ns["flags"])
        except Exception as e:  # noqa: BLE001
            raise Refused(f"cannot load {flags_path}: {type(e).__name__}: {e}") from None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                ast.literal_eval(node.value)
            except ValueError:
                continue
        elif not isinstance(node, ast.FunctionDef):
            continue
        try:
            exec(compile(ast.Module([node], []), str(path), "exec"), ns)  # noqa: S102  (the repo's own source)
        except Exception:  # noqa: BLE001,S112  (a definition that needs the skipped imports is left out)
            continue
    if not callable(ns.get("compare")):
        raise Refused(f"{path} defines no compare(): --tool-compare cannot run")
    return ns["compare"]


def mutations(mine, other):
    """[(label, mine, other, expected equal)]: the recorded pair and altered copies of it."""
    def alter(fn, both=False):
        m, o = copy.deepcopy(mine), copy.deepcopy(other)
        fn(o)
        if both:
            fn(m)
        return m, o

    def first_setting_failed(o):
        s = o["runs"][0]["setting"]
        o["runs"] = [dict(setting=r["setting"], device=r["device"], backend=r["backend"], error="RuntimeError: x")
                     if r["setting"] == s else r for r in o["runs"]]

    def drop(keys):
        return lambda o: [o.pop(k, None) for k in keys]

    def setv(path, value):
        def fn(o):
            target = o
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = value
        return fn

    keys = ("model_sha256", "batch_sha256", "trained_names")
    cases = [("as recorded", (copy.deepcopy(mine), copy.deepcopy(other)), True),
             ("other reduced to one setting",
              alter(lambda o: o.update(runs=[r for r in o["runs"] if r["setting"] == o["runs"][0]["setting"]])), True),
             ("every run of the first setting failed there", alter(first_setting_failed), False),
             ("model, batch hash and trained names removed there", alter(drop(keys)), False),
             ("model, batch hash and trained names removed in both", alter(drop(keys), both=True), False),
             ("a different core_sha256 there", alter(setv(["core_sha256"], "0" * 64)), False),
             ("one final hash altered", alter(setv(["runs", 0, "sha256"], "f" * 64)), False),
             ("one step-1 gradient hash altered", alter(setv(["runs", 0, "grad_sha256", 0], "f" * 64)), False),
             ("one step-1 weight hash altered", alter(setv(["runs", 0, "step_sha256", 0], "f" * 64)), False),
             ("one initial hash altered", alter(setv(["runs", 0, "initial_sha256"], "f" * 64)), False),
             ("no runs there", alter(setv(["runs"], [])), False),
             ("steps 99 there", alter(setv(["steps"], 99)), False),
             ("gradient lists cut to one step there",
              alter(lambda o: [r.update(grad_sha256=r["grad_sha256"][:1]) for r in o["runs"]]), False),
             ("one cache shift altered", alter(setv(["runs", 0, "cache_shifts", 0], 7)), False),
             ("cache_shifts removed there (an older file)",
              alter(lambda o: [r.pop("cache_shifts", None) for r in o["runs"]]), True)]
    return [(label, m, o, want) for label, (m, o), want in cases]


def check_log(f, d, bad, note):
    log = f.with_suffix(".log")
    if not log.is_file():
        note(f"no {log.name}")
        return
    lines = log.read_text(errors="replace").splitlines()
    head = [HEADER.match(x) for x in lines if x.startswith("model ")]
    if len(head) != 1 or head[0] is None:
        bad(f"{log.name}: {len(head)} header lines, or one this check cannot read")
    else:
        want = (d["model"], d["model_sha256"][:12], str((d.get("batch") or {}).get("shape")), d["batch_sha256"][:12],
                str(len(d["trained_names"])), str(d["steps"]), str(d.get("extra_bits", 0)), str(d.get("threads")))
        if head[0].groups() != want:
            bad(f"{log.name}: header {head[0].groups()}, the file says {want}")
    if any("differs between devices" in x for x in lines):
        bad(f"{log.name}: the snapped model or the batch differs between devices")
    runs = [m for x in lines for m in [RUN.match(x) or FAILED.match(x)] if m]
    if len(runs) != len(d["runs"]):
        bad(f"{log.name}: {len(runs)} run lines, {len(d['runs'])} runs")
    for m, r in zip(runs, d["runs"]):
        where = f"{log.name}: {r.get('setting')} {r.get('device')}:{r.get('backend')}"
        if m.groups()[:3] != (r.get("setting"), r.get("device"), r.get("backend")):
            bad(f"{where}: the log line is for {m.group(1)} {m.group(2)}:{m.group(3)}")
        elif "error" in r:
            if m.re is not FAILED or not str(r["error"]).startswith(m.group(4)):
                bad(f"{where}: a failed run without its FAILED line")
        elif m.re is not RUN:
            bad(f"{where}: FAILED in the log, finished in the file")
        else:
            mean = f"{sum(r['seconds']) / max(1, len(r['seconds'])):.3f}"
            shifts = str(r["cache_shifts"]) if any(r.get("cache_shifts") or []) else None
            if (m.group(4), m.group(5), m.group(6)) != (r["sha256"], mean, shifts):
                bad(f"{where}: log {m.group(4)[:12]} {m.group(5)} s/step {m.group(6)}, "
                    f"file {r['sha256'][:12]} {mean} s/step {shifts}")
    verdicts = {m.group(1): m for x in lines for m in [VERDICT.match(x)] if m}
    for s, v in (d.get("summary") or {}).items():
        m = verdicts.get(s)
        verdict = "equal" if v.get("hashes_equal") else ("NO RUN FINISHED" if not v.get("finished") else "DIFFER")
        if m is None or m.group(2) != verdict or m.group(3).split() != [h[:12] for h in v.get("sha256", [])]:
            bad(f"{log.name}: the verdict line of {s} does not show {verdict} {[h[:12] for h in v.get('sha256', [])]}")
    e = d.get("expect")
    against = [x for x in lines if x.startswith("against ")]
    if e is not None and "error" not in e:
        text = ("equal on " + ", ".join(e.get("settings_compared", [])) if e.get("equal")
                else "; ".join(e.get("differences", [])))
        if against != [f"against {e.get('file')}: {text}"]:
            bad(f"{log.name}: the against line does not match expect")
    elif e is None and against:
        bad(f"{log.name}: an against line, no expect in the file")
    wrote = [x[len("wrote "):] for x in lines if x.startswith("wrote ")]
    if len(wrote) != 1 or Path(wrote[0]).name != f.name:
        bad(f"{log.name}: wrote {wrote}, not {f.name}")


def check_file(f, d, cores, bad, note):
    if d.get("tool") != "tools/determinism.py" or not isinstance(d.get("runs"), list):
        raise Refused(f"{f}: not a result file of tools/determinism.py")
    for key in ("model_sha256", "batch_sha256"):
        by = d.get(f"{key}_by_device") or {}
        if any(v != d.get(key) for v in by.values()):
            bad(f"{key}_by_device {sorted(set(by.values()))} differs from {key}")
    settings, pairs = d.get("settings") or [], d.get("pairs") or []
    if settings and pairs:
        order = [(r.get("setting"), f"{r.get('device')}:{r.get('backend')}") for r in d["runs"]]
        if order != [(s, p) for s in settings for p in pairs]:
            bad("the runs are not settings x pairs in order")
    for r in d["runs"]:
        if "error" not in r:
            short = [k for k in PER_STEP if len(r.get(k) or []) != d.get("steps")]
            if short:
                bad(f"{r.get('setting')} {r.get('device')}:{r.get('backend')}: not one entry per step in {short}")
    want, got = summary(d), d.get("summary") or {}
    if sorted(got) != sorted(want):
        bad(f"summary settings {sorted(got)}, runs give {sorted(want)}")
    for s, w in want.items():
        for k, v in (got.get(s) or {}).items():
            if k in w and w[k] != v:
                bad(f"summary {s} {k} {v!r}, recomputed {w[k]!r}")
        if w["finished"] > 1 and not w["hashes_equal"]:
            bad(f"{s}: its finished runs differ (a failed determinism claim)")
    check_log(f, d, bad, note)
    e = d.get("expect")
    if e is not None:
        other_path = f.parent / str(e.get("file"))
        if "error" in e:
            bad(f"expect: the comparison raised {e['error']}")
        elif not other_path.is_file():
            bad(f"expect: {e.get('file')} is not in {f.parent.name}")
        else:
            other = json.loads(other_path.read_text())
            diffs, compared, not_compared = own_compare(d, other)
            core_ok = d.get("core_sha256") == other.get("core_sha256") or \
                any(str(n).startswith("core_sha256") for n in e.get("notes", []))
            if not core_ok:
                diffs.append("core_sha256 differs")
            if bool(e.get("equal")) != (not diffs):
                bad(f"expect: recorded equal {e.get('equal')}, recomputed differences {diffs}")
            if e.get("settings_compared") != compared:
                bad(f"expect: settings compared {e.get('settings_compared')}, recomputed {compared}")
            if sorted(e.get("settings_not_compared") or {}) != sorted(not_compared):
                bad(f"expect: not compared {e.get('settings_not_compared')}, recomputed {not_compared}")
    core = d.get("core_sha256")
    if cores is None:
        return "not looked up"
    where = cores.get(core)
    if where is None:
        bad(f"core_sha256 {str(core)[:12]} is intft/core.py at no commit and not the working tree")
    elif where == "working tree":
        note(f"core_sha256 {core[:12]} is the working tree's intft/core.py, not a commit's")
    return where


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--repo", type=Path, default=ROOT)
    ap.add_argument("--no-git", action="store_true")
    ap.add_argument("--tool-compare", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    files = a.files or sorted((a.repo / "results" / "determinism").glob("*.json"))
    problems, n_runs, n_cases = [], 0, 0
    try:
        if not files:
            raise Refused(f"no result file under {a.repo / 'results' / 'determinism'}")
        docs = {}
        for f in files:
            try:
                docs[f] = json.loads(f.read_text())
            except (OSError, ValueError) as e:
                raise Refused(f"cannot read {f}: {e}") from None
        cores = None if a.no_git else core_index(a.repo)
        tool_compare = load_tool_compare(a.repo) if a.tool_compare else None
        for f, d in docs.items():
            mine = []
            bad = lambda what: mine.append(f"{f.name}: {what}")  # noqa: E731
            note = lambda what: print(f"note: {f.name}: {what}")  # noqa: E731
            where = check_file(f, d, cores, bad, note)
            n_runs += len(d["runs"])
            if a.verbose:
                fin = finished(d["runs"])
                same = [s for s in fin if "+" in s and fin[s] and fin.get(s.split("+")[0])
                        and {signature(r) for r in fin[s]} == {signature(r) for r in fin[s.split("+")[0]]}]
                print(f"{f.name}: hashes equal to the base setting's: {', '.join(same) or 'none'}")
            e = d.get("expect")
            if tool_compare is not None and e is not None and (f.parent / str(e.get("file"))).is_file():
                other = json.loads((f.parent / e["file"]).read_text())
                for label, m, o, want in mutations(d, other):
                    n_cases += 1
                    try:
                        res = tool_compare(m, o)
                        tool_equal = not res["differences"]
                    except Exception as error:  # noqa: BLE001  (a crash of compare() is a finding)
                        tool_equal = f"raised {type(error).__name__}: {error}"
                    own = own_compare(m, o)[0]
                    if m.get("core_sha256") != o.get("core_sha256"):
                        own.append("core_sha256 differs")
                    if tool_equal is not want or (not own) is not want:
                        bad(f"--tool-compare against {e['file']}, {label}: expected equal {want}, "
                            f"compare() gives {tool_equal}, this check gives {not own}")
            for p in mine:
                print(p)
            print(f"{f.name}: {len(d['runs'])} runs, {len(d.get('summary') or {})} settings, core {where}, "
                  f"{len(mine)} problems")
            problems += mine
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    tail = f"; tool compare: {n_cases} cases" if a.tool_compare else ""
    print(f"check_determinism_files: {len(docs)} files, {n_runs} runs, {len(problems)} problems{tail}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
