"""Recompute the pair tables and losses of a float64-reference summary from its check files (read-only).

  python3 tests/review/check_ref_summary.py FOLDER [FOLDER ...] [--notes]

  FOLDER   a folder of tools/check_core.py records (check.*.json) with the summary.md and summary.json that
           tools/summarize_refs.py --write made from them, e.g. results/core-v7-fp64
  --notes  also print, per check file, the references it lacks and a recorded skip or error

The extremes are recomputed from the per-tensor values (grad_pairs.PAIR.tensors.NAME: one_minus_cos, rel_l2,
sign_agree, sign_agree_weighted), not read from the extremes the check file records, and are compared with:
  1. the check file's own extremes (max_one_minus_cos, max_rel_l2, min_sign_agree, min_sign_agree_weighted)
     and that each one's *_tensor attains it;
  2. summary.json: checks[].pairs.PAIR (the same extremes, the tensors as LAYER.KIND, logit_max_abs_diff,
     logit_mean_abs_diff, logit_top1 as AGREE/N), checks[].refs (each reference's loss) and int_loss;
  3. summary.md, the table whose header starts "| file | pair |": per (file, pair) the cells of the columns
     max 1-cos, max rel_l2, min weighted sign agree, min sign agree, logit max abs diff, logit mean abs diff
     and the tensor column after one of them, written with three significant digits and a value within 1% of
     1 as 1-(1 - x) (summarize_refs.py's rule, re-implemented here); no row without a pair or pair without
     a row. Columns are matched by name, so older summaries with fewer columns are checked on the ones they
     have; where their header splits at "|d|" (more header cells than delimiter cells, so the table does not
     render), the columns from the split on are skipped and a note says so. A summary.json key an older
     summary lacks is skipped too.
  4. summary.md, the section "### check.NAME.json" of each check file: the line "Losses:" (each reference's
     loss and the integer loss, as Python writes them); the pair table (header "| pair |": the columns of 3.,
     each tensor column and top-1 as AGREE/N), one row per pair and no other, in the check file's order (the
     gradient pairs, then the pairs with logits only); the table "rel_l2 per tensor"
     (header "| tensor |"): per tensor and pair the cell of that tensor's rel_l2, one row per tensor.
Also: the check file's grad_check.fp_loss is the loss of its fp32 reference (the step-0 comparison and the
reference ran on the same float32 model).

Output: one line per problem, "FOLDER FILE PAIR: what"; per folder a line with the counts; the last line
"check_ref_summary: V values in F files, P problems". Exit status: 0 no problem; 1 at least one problem;
2 refused: a FOLDER without check.*.json, summary.md or summary.json, or a file that is not JSON.
"""
import argparse
import json
import re
import sys
from pathlib import Path

REFS = ("fp32", "fp32h", "fp64", "fp64x", "fp64xn")
KNOWN = {"file", "pair", "tensor", "top-1", "max 1-cos", "max rel_l2", "min weighted sign agree", "min sign agree",
         "logit max abs diff", "logit mean abs diff"}
COLUMNS = {"max 1-cos": "max_one_minus_cos", "max rel_l2": "max_rel_l2",
           "min weighted sign agree": "min_sign_agree_weighted", "min sign agree": "min_sign_agree",
           "logit max abs diff": "logit_max_abs_diff", "logit mean abs diff": "logit_mean_abs_diff"}
EXTREMES = [("max_one_minus_cos", "one_minus_cos", max), ("max_rel_l2", "rel_l2", max),
            ("min_sign_agree", "sign_agree", min), ("min_sign_agree_weighted", "sign_agree_weighted", min)]


class Refused(Exception):
    pass


def g3(x):
    if x is None:
        return "-"
    if isinstance(x, int):
        return str(x)
    if 0.99 < x < 1:
        return f"1-{1 - x:.3g}"
    return f"{x:.3g}"


def short(name):
    m = re.search(r"\.layers\.(\d+)\..*?(\w+)_proj\.weight$", name or "")
    return f"{m[1]}.{m[2]}" if m else str(name)


def parse_table(lines, prefix):
    """([{column: cell} per body row], note) of the first table whose header line starts with prefix.

    Columns are taken by name; a "tensor" column after another column is named "<that column> tensor". When the
    header has more cells than the delimiter row (an older summary's "logit max |d|" header, which splits), the
    columns from the first header cell this check does not know on are dropped and the note says so."""
    rows, header, note = [], None, None
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            if line.startswith(prefix):
                header = cells
            continue
        if not line.startswith("|"):
            break
        if cells[0].startswith("---"):
            if len(cells) != len(header):
                unknown = [i for i, h in enumerate(header) if h not in KNOWN]
                cut = unknown[0] if unknown else len(cells)
                note = f"header {len(header)} cells, delimiter {len(cells)}: columns from {header[cut]!r} on skipped"
                header = header[:cut]
            names = []
            for h in header:
                names.append(f"{names[-1]} tensor" if h == "tensor" and names else h)
            header = names
            continue
        rows.append(dict(zip(header, cells)))
    return rows, note


def md_sections(text):
    """{heading: [lines]} of the "### " sections (a "## " heading ends one)."""
    out, cur = {}, None
    for line in text.splitlines():
        if line.startswith("### "):
            cur = out.setdefault(line[4:].strip(), [])
        elif line.startswith("## "):
            cur = None
        elif cur is not None:
            cur.append(line)
    return out


def check_row(row, rec, lp, bad, pair, where):
    """Number of cells compared; problems through bad. rec: the recomputed extremes of the pair."""
    n = 0
    vals = dict(rec, logit_max_abs_diff=lp.get("max_abs_diff"), logit_mean_abs_diff=lp.get("mean_abs_diff"))
    for col, cell in row.items():
        if col in COLUMNS:
            n += 1
            if cell != g3(vals.get(COLUMNS[col])):
                bad(pair, f"{where} {col}: {cell!r}, recomputed {g3(vals.get(COLUMNS[col]))!r}")
        elif col.endswith(" tensor") and COLUMNS.get(col[:-7], "") + "_tensor" in rec:
            n += 1
            if cell not in [short(x) for x in rec[COLUMNS[col[:-7]] + "_tensor"]]:
                bad(pair, f"{where} {col} {cell} does not hold the extreme")
        elif col == "top-1" and "n" in lp:
            n += 1
            if cell != f"{lp.get('top1_agree')}/{lp.get('n')}":
                bad(pair, f"{where} top-1 {cell}, the check file has {lp.get('top1_agree')}/{lp.get('n')}")
    return n


def check_section(sec, c, recs, bad, notes):
    """Number of values compared in the section of one check file."""
    n = 0
    refs, gc = c.get("refs") or {}, c.get("grad_check") or {}
    gp, lps = c.get("grad_pairs") or {}, c.get("logit_pairs") or {}
    loss = [x for x in sec if x.startswith("Losses: ")]
    if loss:
        got = dict(x.split(" ", 1) for x in loss[0][len("Losses: "):].split(", ") if " " in x)
        want = {k: repr(v.get("loss")) for k, v in refs.items()}
        if "int_loss" in gc:
            want["int"] = repr(gc["int_loss"])
        n += len(want)
        if got != want:
            bad("-", f"summary.md Losses {got}, the check file gives {want}")
    rows, note = parse_table(sec, "| pair |")
    if note:
        notes.add(note)
    seen = set()
    for row in rows:
        pair = row.get("pair")
        seen.add(pair)
        if pair not in gp and pair not in lps:
            bad(pair, "a row of the per-file pair table without a pair in the check file")
            continue
        n += check_row(row, recs.get(pair, {}), lps.get(pair) or {}, bad, pair, "summary.md section")
    for pair in sorted(set(gp) - seen):
        if rows or note:
            bad(pair, "no row in the per-file pair table")
    order = [r.get("pair") for r in rows]
    want = [p for p in gp if p in seen] + [p for p in lps if p not in gp and p in seen]
    if order != want:
        bad("-", f"per-file pair table in the order {order}, the check file's order is {want}")
    rows, _ = parse_table(sec, "| tensor |")
    names = {short(t): t for g in gp.values() for t in g.get("tensors") or {}}
    if rows and len(rows) != len(names):
        bad("-", f"rel_l2 per tensor: {len(rows)} rows, the check file has {len(names)} tensors")
    for row in rows:
        t = names.get(row.get("tensor"))
        if t is None:
            bad("-", f"rel_l2 per tensor: tensor {row.get('tensor')} is not in the check file")
            continue
        for pair, cell in row.items():
            if pair == "tensor":
                continue
            if pair not in gp:
                bad(pair, "rel_l2 per tensor: a column without a pair in the check file")
                continue
            n += 1
            want = g3(((gp[pair].get("tensors") or {}).get(t) or {}).get("rel_l2"))
            if cell != want:
                bad(pair, f"rel_l2 per tensor {row['tensor']}: {cell!r}, the check file gives {want!r}")
    return n


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"cannot read {path}: {e}") from None


def check_folder(folder, notes):
    """(problems, values compared, files)."""
    files = sorted(folder.glob("check.*.json"))
    if not files or not (folder / "summary.md").is_file() or not (folder / "summary.json").is_file():
        raise Refused(f"{folder} needs check.*.json, summary.md and summary.json")
    text = (folder / "summary.md").read_text()
    rows, md_note = parse_table(text.splitlines(), "| file | pair |")
    md = {(r.get("file"), r.get("pair")): r for r in rows}
    secs, sec_notes = md_sections(text), set()
    sj = {e.get("file"): e for e in load(folder / "summary.json").get("checks", [])}
    problems, n, seen = [], 0, set()
    if md_note:
        print(f"note: {folder.name} summary.md: {md_note}")
    for f in files:
        c, tag = load(f), f.name[len("check."):-len(".json")]
        bad = lambda pair, what: problems.append(f"{folder.name} {f.name} {pair}: {what}")  # noqa: E731
        refs, entry = c.get("refs") or {}, sj.get(f.name)
        if notes:
            miss = [k for k in REFS if k not in refs]
            if miss or c.get("refs_skipped") or c.get("error"):
                print(f"note: {folder.name} {f.name}: lacks {miss}; skipped {c.get('refs_skipped')}; "
                      f"error {c.get('error')}")
        gc = c.get("grad_check") or {}
        if "fp32" in refs and "fp_loss" in gc:
            n += 1
            if gc["fp_loss"] != refs["fp32"].get("loss"):
                bad("-", f"grad_check fp_loss {gc['fp_loss']} != the fp32 reference's loss {refs['fp32'].get('loss')}")
        if entry is None:
            bad("-", "no entry in summary.json")
        else:
            for k, r in refs.items():
                n += 1
                if (entry.get("refs") or {}).get(k) != r.get("loss"):
                    bad("-", f"summary.json refs.{k} {(entry.get('refs') or {}).get(k)} != {r.get('loss')}")
            if "int_loss" in gc:
                n += 1
                if entry.get("int_loss") != gc["int_loss"]:
                    bad("-", f"summary.json int_loss {entry.get('int_loss')} != {gc['int_loss']}")
        recs = {}
        for pair, g in (c.get("grad_pairs") or {}).items():
            seen.add((tag, pair))
            t, lp = g.get("tensors") or {}, (c.get("logit_pairs") or {}).get(pair) or {}
            if not t:
                bad(pair, "no per-tensor values")
                continue
            rec = recs[pair] = {}
            for key, field, pick in EXTREMES:
                v = pick(x[field] for x in t.values())
                rec[key] = v
                rec[key + "_tensor"] = [name for name, x in t.items() if x[field] == v]
                n += 2
                if g.get(key) != v:
                    bad(pair, f"{key} {g.get(key)} recorded, {v} recomputed")
                if key + "_tensor" in g and g[key + "_tensor"] not in rec[key + "_tensor"]:
                    bad(pair, f"{key}_tensor {g[key + '_tensor']} does not attain {v}")
            if entry is not None:
                s = (entry.get("pairs") or {}).get(pair)
                if s is None:
                    bad(pair, "no pair in summary.json")
                else:
                    want = {k: rec[k] for k, _, _ in EXTREMES}
                    want.update(logit_max_abs_diff=lp.get("max_abs_diff"), logit_mean_abs_diff=lp.get("mean_abs_diff"))
                    if "n" in lp:
                        want["logit_top1"] = f"{lp.get('top1_agree')}/{lp.get('n')}"
                    for k, v in want.items():
                        if k in s:
                            n += 1
                            if s[k] != v:
                                bad(pair, f"summary.json {k} {s[k]!r}, recomputed {v!r}")
                    for k, _, _ in EXTREMES:
                        if k + "_tensor" not in s:
                            continue
                        n += 1
                        if s[k + "_tensor"] not in [short(x) for x in rec[k + "_tensor"]]:
                            bad(pair, f"summary.json {k}_tensor {s.get(k + '_tensor')} does not attain the extreme")
            got = md.get((tag, pair))
            if got is None:
                n += 1
                bad(pair, "no row in summary.md")
                continue
            n += check_row(got, rec, lp, bad, pair, "summary.md")
        if secs:
            if f.name in secs:
                n += check_section(secs[f.name], c, recs, bad, sec_notes)
            else:
                bad("-", "no section in summary.md")
    for note in sorted(sec_notes):
        print(f"note: {folder.name} summary.md sections: {note}")
    for key in sorted(set(md) - seen):
        problems.append(f"{folder.name} {key[0]} {key[1]}: a summary.md row without a pair in the check files")
    return problems, n, len(files)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--notes", action="store_true")
    a = ap.parse_args()
    total = files = 0
    out = []
    try:
        for folder in a.folders:
            problems, n, k = check_folder(folder, a.notes)
            out += problems
            total, files = total + n, files + k
            for p in problems:
                print(p)
            print(f"{folder.name}: {n} values in {k} files, {len(problems)} problems")
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(f"check_ref_summary: {total} values in {files} files, {len(out)} problems")
    return 1 if out else 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
