"""Check precision-ladder summaries against the per-process records they were rendered from (read-only).

  python3 tests/review/check_ladder_summaries.py [--results DIR] [--independent] [--verbose] [LADDER ...]

  LADDER         a ladder folder holding summary.json (default: every DIR/precision-ladder*/*/ that has one)
  --results DIR  the results folder (default: results/ of this repo)
  --independent  also compare each row with runs elsewhere under DIR that ended on the same hash (see 6.)
  --verbose      one line per row as well

tools/precision_ladder.py renders summary.json from the files of each process folder (PROCESS/results.json)
and from the trained tensor files, which are not kept. This check reads summary.json and the process records
again and recomputes what can be recomputed without the tensors:
  1. exit_codes.txt and source_sha256.txt equal the summary's exit_codes and sources (when the file exists);
     a failure listed in the summary belongs to a process with a non-zero exit status;
  2. every row has a run of its name in its process's results.json, and every run there has a row or a failure;
  3. per row against the run's arm: steps_run is the length of history; losses and full_losses are the
     history's loss and full_loss (loss where full_loss is absent); final_loss and final_full_loss are the
     last of those; seconds_per_step, first_step_seconds, peak_gpu_gib, sha256 and sha256_master are the
     arm's; a float row's moved is the arm's weights_changed (an integer arm records none: its moved comes from
     the tensor files); an integer row's core_options are the arm's;
  4. per row the arithmetic of vs_ref and vs_fp32: differ <= moved_either; identical_of_moved = moved_either
     - differ; identical_share_of_moved = identical_of_moved / moved_either; vs_ref's moved_either lies
     between max(moved, REF's moved) and moved + REF's moved; weights equal the row's; REF's own vs_ref
     differs in 0 codes; the float32 row's vs_ref differ equals REF's vs_fp32 differ;
     max_abs_full_loss_diff_from_ref is recomputed from the two full_losses; rows that ended on one hash
     carry the same moved, vs_ref and vs_fp32;
  5. arguments: across a ladder only the bookkeeping arguments (BOOKKEEPING) and the core options
     (CORE_OPTIONS) vary, and every recipe value equals each run's argument, the core options aside;
  6. with --independent: runs under DIR outside the ladder that ended on a row's hash. A float row's moved
     must equal their weights_changed. For an integer row, a run of one process with both arms whose
     integer arm has the row's sha256 and whose float arm has the ladder float32 row's sha256_master compared
     the two in memory (compare.codes_exported): its differing codes, moved_either, moved_first,
     moved_second and largest |difference| in the histogram must equal the ladder's vs_fp32 differ,
     moved_either, the row's moved, the float32 row's moved and vs_fp32 max_abs_diff (a field the older
     records lack is skipped). Rows without such a run are counted,
     not flagged.

Output: problems as "LADDER ROW: what", one summary line per ladder, and the last line
"check_ladder_summaries: N ladders, R rows, P problems" (with --independent: and the matches found).
Exit status: 0 no problem; 1 at least one problem; 2 refused: no ladder found, a LADDER without
summary.json, or a summary.json that is not JSON.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BOOKKEEPING = {"name", "out", "sweep", "arm", "fp_dtype"}
CORE_OPTIONS = {"frac", "res_frac", "grad_bits", "norm_rows", "attn", "no_prefix", "state"}
ARM_FIELDS = [("seconds_per_step", "seconds_per_step"), ("first_step_seconds", "first_step_seconds"),
              ("peak_gpu_gib", "peak_gpu_gib"), ("sha256", "sha256"), ("sha256_master", "sha256_master")]


class Refused(Exception):
    pass


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"cannot read {path}: {e}") from None


def norm(v):
    """Arguments are recorded as text ('24', 'None', 'False'); compare them as text, None for absent."""
    return None if v is None or v == "None" else str(v)


def pairs_file(path, key_first):
    """{name: value} from lines 'name value' (exit_codes.txt) or 'value  name' (source_sha256.txt)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        w = line.split()
        if len(w) == 2:
            k, v = (w[0], w[1]) if key_first else (w[1], w[0])
            out[k] = v
    return out


class Ladder:
    def __init__(self, folder, label, results):
        self.folder, self.label, self.results, self.problems = Path(folder), label, results, []
        self.s = load(self.folder / "summary.json")

    def rel(self, path):
        try:
            return str(Path(path).relative_to(self.results))
        except ValueError:
            return str(path)

    def bad(self, row, what):
        self.problems.append(f"{self.label} {row}: {what}")

    def records(self):
        """{run name: (process, run)} from every process folder named in exit_codes."""
        runs = {}
        for proc in self.s.get("exit_codes", {}):
            f = self.folder / proc / "results.json"
            if not f.is_file():
                self.bad("-", f"{proc}/results.json missing")
                continue
            try:
                d = json.loads(f.read_text())
            except ValueError as e:
                self.bad("-", f"{proc}/results.json is not JSON ({e})")
                continue
            for run in d.get("runs") or []:
                runs[run["name"]] = (proc, run)
        return runs

    def check_files(self):
        s, f = self.s, self.folder
        if (f / "exit_codes.txt").is_file():
            got = {k: int(v) for k, v in pairs_file(f / "exit_codes.txt", True).items()}
            if got != s.get("exit_codes"):
                self.bad("-", f"exit_codes.txt {got} != summary {s.get('exit_codes')}")
        if (f / "source_sha256.txt").is_file():
            if pairs_file(f / "source_sha256.txt", False) != s.get("sources"):
                self.bad("-", "source_sha256.txt differs from the summary's sources")
        for fail in s.get("failures") or []:
            proc = fail.get("process") or fail.get("name")
            if proc in s.get("exit_codes", {}) and s["exit_codes"][proc] == 0:
                self.bad(fail.get("name"), f"listed as a failure of process {proc}, whose exit status is 0")

    def check_rows(self, runs):
        s = self.s
        rows = {r["name"]: r for r in s["rows"]}
        failed = {f.get("name") for f in s.get("failures") or []}
        for name in sorted(set(runs) - set(rows) - failed):
            self.bad(name, "a run of the process records without a row or a failure")
        ref, fp32 = rows.get(s.get("ref")), rows.get(s.get("fp32"))
        if ref is None:
            self.bad("-", f"REF {s.get('ref')} has no row")
        for name, row in rows.items():
            if name not in runs:
                self.bad(name, "no run of this name in the process records")
                continue
            proc, run = runs[name]
            if row.get("process", proc) != proc:
                self.bad(name, f"process {row.get('process')} in the row, the run is in {proc}")
            arm = next(iter((run.get("arms") or {}).values()), None)
            if arm is None:
                self.bad(name, "the run has no arm")
                continue
            self.check_arm(name, row, arm)
            for which, other in (("vs_ref", ref), ("vs_fp32", fp32)):
                self.check_compare(name, row, which, other)
            if ref is not None and row.get("max_abs_full_loss_diff_from_ref") is not None:
                a, b = row.get("full_losses") or [], ref.get("full_losses") or []
                want = max((abs(x - y) for x, y in zip(a, b)), default=None)
                if want is None or abs(row["max_abs_full_loss_diff_from_ref"] - want) > 1e-12 * max(1, want):
                    self.bad(name, f"max_abs_full_loss_diff_from_ref {row['max_abs_full_loss_diff_from_ref']}, "
                                   f"recomputed {want}")
        groups = {}
        for name, row in rows.items():
            sha = row.get("sha256") or row.get("sha256_master")
            if sha:
                groups.setdefault(sha, []).append(row)
        for g in groups.values():
            if len({json.dumps([r.get("moved"), r.get("vs_ref"), r.get("vs_fp32")], sort_keys=True) for r in g}) > 1:
                self.bad(",".join(r["name"] for r in g), "one hash, but moved, vs_ref or vs_fp32 differ")
        if ref is not None and (ref.get("vs_ref") or {}).get("differ") not in (0, None):
            self.bad(ref["name"], f"REF differs from itself in {ref['vs_ref']['differ']} codes")
        if ref is not None and fp32 is not None and fp32.get("vs_ref") and ref.get("vs_fp32"):
            if fp32["vs_ref"]["differ"] != ref["vs_fp32"]["differ"]:
                self.bad(fp32["name"], f"vs_ref differ {fp32['vs_ref']['differ']} != REF's vs_fp32 differ "
                                       f"{ref['vs_fp32']['differ']}")
        return rows

    def check_arm(self, name, row, arm):
        hist = arm.get("history") or []
        if row.get("steps_run") != len(hist):
            self.bad(name, f"steps_run {row.get('steps_run')}, history has {len(hist)} steps")
        losses = [h.get("loss") for h in hist]
        full = [h.get("full_loss", h.get("loss")) for h in hist]
        for key, want in (("losses", losses), ("full_losses", full)):
            if key in row and row[key] != want:
                self.bad(name, f"{key} differ from the arm's history")
        for key, want in (("final_loss", losses), ("final_full_loss", full)):
            if key in row and want and row[key] != want[-1]:
                self.bad(name, f"{key} {row[key]} != last of the history {want[-1]}")
        for rk, ak in ARM_FIELDS:
            if rk in row and row[rk] != arm.get(ak):
                self.bad(name, f"{rk} {row[rk]!r} != the arm's {arm.get(ak)!r}")
        if row.get("kind") == "int":
            if "core_options" in arm and row.get("core_options") != arm["core_options"]:
                self.bad(name, f"core_options {row.get('core_options')} != the arm's {arm['core_options']}")
        elif "weights_changed" in arm and row.get("moved") != arm["weights_changed"]:
            self.bad(name, f"moved {row.get('moved')} != the arm's weights_changed {arm['weights_changed']}")

    def check_compare(self, name, row, which, other):
        v = row.get(which)
        if not v:
            return
        d, e = v.get("differ"), v.get("moved_either")
        if d is None or e is None:
            self.bad(name, f"{which} without differ or moved_either")
            return
        if d > e:
            self.bad(name, f"{which}: differ {d} > moved_either {e}")
        if v.get("identical_of_moved") != e - d:
            self.bad(name, f"{which}: identical_of_moved {v.get('identical_of_moved')} != {e} - {d}")
        if e and abs(v.get("identical_share_of_moved", -1) - (e - d) / e) > 1e-15:
            self.bad(name, f"{which}: identical_share_of_moved {v.get('identical_share_of_moved')} != {(e - d) / e}")
        if v.get("weights") not in (None, row.get("weights")):
            self.bad(name, f"{which}: weights {v.get('weights')} != the row's {row.get('weights')}")
        m, o = row.get("moved"), (other or {}).get("moved")
        if m is not None and o is not None and not max(m, o) <= e <= m + o:
            self.bad(name, f"{which}: moved_either {e} outside [max({m}, {o}), {m} + {o}]")

    def check_args(self, runs):
        args = {name: run.get("args") or {} for name, (_, run) in runs.items()}
        if not args:
            return
        keys = set().union(*args.values())
        vary = {k for k in keys if len({json.dumps(a.get(k)) for a in args.values()}) > 1}
        for k in sorted(vary - BOOKKEEPING - CORE_OPTIONS):
            self.bad("-", f"argument {k} varies across runs: {sorted({str(a.get(k)) for a in args.values()})}")
        for k, want in sorted((self.s.get("recipe") or {}).items()):
            if k in CORE_OPTIONS:
                continue
            differ = sorted(n for n, a in args.items() if norm(a.get(k)) != norm(want))
            if differ:
                self.bad("-", f"recipe {k}={want!r}, but runs {differ} have {args[differ[0]].get(k)!r}")


def hash_index(results):
    """{sha: [(file, run, arm name, arm, run)]} over every results.json under the results folder."""
    idx = {}
    for f in sorted(results.rglob("results.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        for run in d.get("runs") or [] if isinstance(d, dict) else []:
            for arm_name, arm in (run.get("arms") or {}).items():
                for sha in {arm.get("sha256"), arm.get("sha256_master")} - {None}:
                    idx.setdefault(sha, []).append((f, run, arm_name, arm))
    return idx


def check_independent(lad, rows, idx):
    """Returns (rows with a matching run elsewhere, rows without)."""
    found = none = 0
    fp32 = rows.get(lad.s.get("fp32")) or {}
    for name, row in rows.items():
        sha = row.get("sha256") or row.get("sha256_master")
        others = [o for o in idx.get(sha, []) if lad.folder not in o[0].parents]
        hit = False
        if row.get("kind") != "int":
            for f, run, _, arm in others:
                if "weights_changed" in arm:
                    hit = True
                    if arm["weights_changed"] != row.get("moved"):
                        lad.bad(name, f"moved {row.get('moved')}, {lad.rel(f)} run {run.get('name')} has "
                                      f"weights_changed {arm['weights_changed']} for the same hash")
        else:
            vf = row.get("vs_fp32") or {}
            for f, run, arm_name, arm in others:
                arms, c = run.get("arms") or {}, (run.get("compare") or {}).get("codes_exported")
                if arm_name != "int" or len(arms) != 2 or not c:
                    continue
                if (arms.get("fp") or {}).get("sha256_master") != fp32.get("sha256_master"):
                    continue
                hit = True
                hist = c.get("hist") or {}
                big = max([abs(int(k.strip("<=>"))) for k, v in hist.items() if v and k != "0"] or [0]) \
                    if hist else None
                got = (c.get("total", 0) - c.get("identical", 0), c.get("moved_either"), c.get("moved_first"),
                       c.get("moved_second"), big)
                want = (vf.get("differ"), vf.get("moved_either"), row.get("moved"), fp32.get("moved"),
                        vf.get("max_abs_diff"))
                if any(g is not None and g != w for g, w in zip(got, want)):     # older records lack moved_*
                    lad.bad(name, f"{lad.rel(f)} run {run.get('name')} compared in memory (differ, moved_either, "
                                  f"moved int, moved fp, max |d|) = {got}; the ladder's tensor files gave {want}")
        found += hit
        none += not hit
    return found, none


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ladders", nargs="*", type=Path)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--independent", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    folders = a.ladders or sorted(p.parent for p in a.results.glob("precision-ladder*/*/summary.json"))
    if not folders:
        print(f"refused: no ladder summary under {a.results}", file=sys.stderr)
        return 2
    try:
        for f in folders:
            if not (f / "summary.json").is_file():
                raise Refused(f"{f} has no summary.json")
        ladders = []
        for f in folders:
            try:
                label = str(f.resolve().relative_to(a.results.resolve()))
            except ValueError:
                label = str(f)
            ladders.append(Ladder(f, label, a.results))
        idx = hash_index(a.results) if a.independent else None
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    n_rows = n_prob = found = none = 0
    for lad in ladders:
        runs = lad.records()
        lad.check_files()
        rows = lad.check_rows(runs)
        lad.check_args(runs)
        extra = ""
        if idx is not None:
            f, n = check_independent(lad, rows, idx)
            found, none, extra = found + f, none + n, f"; {f} rows with a run elsewhere on the same hash"
        for p in lad.problems:
            print(p)
        if a.verbose:
            for name, row in rows.items():
                v, w = row.get("vs_ref") or {}, row.get("vs_fp32") or {}
                print(f"   {name:12s} {row.get('kind', ''):9s} steps {row.get('steps_run')} moved {row.get('moved')} "
                      f"differ REF {v.get('differ')} fp32 {w.get('differ')}")
        print(f"{lad.label}: {len(rows)} rows, {len(lad.problems)} problems{extra}")
        n_rows += len(rows)
        n_prob += len(lad.problems)
    extra = f"; {found} rows matched a run elsewhere, {none} without one" if idx is not None else ""
    print(f"check_ladder_summaries: {len(ladders)} ladders, {n_rows} rows, {n_prob} problems{extra}")
    return 1 if n_prob else 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
