"""Check the arithmetic of every recorded code comparison between two arms (read-only).

  python3 tests/review/check_code_compare.py [--results DIR] [FILE ...]

  FILE           a results.json or a comparison file (*-arms-codes.json, codes_*.json) to check
                 (default: every such file under DIR)
  --results DIR  the results folder (default: results/ of this repo)

Two record shapes hold the counts the README and the summaries quote ("differ in N of M codes", "moved in
either", "identical share of moved"):
  - finetune.py, a run of both arms in one process: runs[].compare.codes_master and .codes_exported with
    total, identical, identical_share, hist (|difference| -> count) and, in newer records, moved_either,
    moved_first, moved_second, identical_of_moved, identical_share_of_moved;
  - tools/compare_trained.py, arms of separate processes: files.NAME with weights, identical, differ, and in
    newer records moved, moved_either, identical_of_moved, identical_share_of_moved, next to the top-level
    reference_moved.
For each comparison: differ = total - identical; identical_share = identical / total; the histogram adds up to
total, its 0 bin is identical and its other bins are differ; differ <= moved_either; identical_of_moved =
moved_either - differ; identical_share_of_moved = identical_of_moved / moved_either; max(moved of each arm) <=
moved_either <= their sum; and in a run of both arms moved_second is the float arm's weights_changed (the
second arm compared is the float arm). A field a record lacks is skipped.

Output: one line per problem, "FILE RUN KEY: what"; the last line "check_code_compare: C comparisons in F
files, P problems". Exit status: 0 no problem; 1 at least one problem; 2 refused: no file found, or a FILE
that is missing or not JSON.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EPS = 1e-15


def check_counts(c, total_key, moved_a, moved_b):
    """Problems of one comparison dict; moved_a and moved_b are the two arms' moved counts or None."""
    out = []
    total, ident = c.get(total_key), c.get("identical")
    if total is None or ident is None:
        return [f"no {total_key} or identical"]
    differ = total - ident
    if "differ" in c and c["differ"] != differ:
        out.append(f"differ {c['differ']} != {total_key} - identical = {differ}")
    if "identical_share" in c and total and abs(c["identical_share"] - ident / total) > EPS:
        out.append(f"identical_share {c['identical_share']} != {ident} / {total}")
    hist = c.get("hist")
    if hist:
        if sum(hist.values()) != total:
            out.append(f"the histogram adds up to {sum(hist.values())}, not {total}")
        if hist.get("0", 0) != ident:
            out.append(f"the histogram's 0 bin {hist.get('0', 0)} != identical {ident}")
    e = c.get("moved_either")
    if e is not None:
        if differ > e:
            out.append(f"differ {differ} > moved_either {e}")
        if "identical_of_moved" in c and c["identical_of_moved"] != e - differ:
            out.append(f"identical_of_moved {c['identical_of_moved']} != {e} - {differ}")
        if "identical_share_of_moved" in c and e and abs(c["identical_share_of_moved"] - (e - differ) / e) > EPS:
            out.append(f"identical_share_of_moved {c['identical_share_of_moved']} != {e - differ} / {e}")
        if moved_a is not None and moved_b is not None and not max(moved_a, moved_b) <= e <= moved_a + moved_b:
            out.append(f"moved_either {e} outside [max({moved_a}, {moved_b}), {moved_a} + {moved_b}]")
    return out


def check_file(path, d):
    """[(where, problem)] and the number of comparisons in one parsed file."""
    out, n = [], 0
    if not isinstance(d, dict):
        return out, n
    for run in d.get("runs") or []:
        arms = run.get("arms") or {}
        fp_moved = (arms.get("fp") or {}).get("weights_changed")
        for key in ("codes_master", "codes_exported"):
            c = (run.get("compare") or {}).get(key)
            if not isinstance(c, dict):
                continue
            n += 1
            where = f"{run.get('name')} {key}"
            out += [(where, p) for p in check_counts(c, "total", c.get("moved_first"), c.get("moved_second"))]
            if "moved_second" in c and fp_moved is not None and c["moved_second"] != fp_moved:
                out.append((where, f"moved_second {c['moved_second']} != the float arm's weights_changed {fp_moved}"))
    files = d.get("files")
    if isinstance(files, dict):
        for name, c in files.items():
            if isinstance(c, dict) and "weights" in c:
                n += 1
                out += [(name, p) for p in check_counts(c, "weights", c.get("moved"), d.get("reference_moved"))]
    return out, n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    paths = a.files or sorted({*a.results.rglob("results.json"), *a.results.rglob("*-arms-codes.json"),
                               *a.results.rglob("codes_*.json")})
    if not paths:
        print(f"refused: no results.json or comparison file under {a.results}", file=sys.stderr)
        return 2
    docs = {}
    for p in paths:
        try:
            docs[p] = json.loads(p.read_text())
        except (OSError, ValueError) as e:
            if a.files:
                print(f"refused: cannot read {p}: {e}", file=sys.stderr)
                return 2
            print(f"{p}: skipped, not JSON ({e})")
    n_cmp = n_prob = 0
    for p, d in docs.items():
        try:
            label = p.resolve().relative_to(a.results.resolve())
        except ValueError:
            label = p
        problems, n = check_file(p, d)
        n_cmp += n
        n_prob += len(problems)
        for where, what in problems:
            print(f"{label} {where}: {what}")
    print(f"check_code_compare: {n_cmp} comparisons in {len(docs)} files, {n_prob} problems")
    return 1 if n_prob else 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
