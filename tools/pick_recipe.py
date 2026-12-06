"""Pick a recipe from float-arm sweep results (finetune.py --sweep ... --arm fp), by a fixed rule.

A candidate is one evaluation of one run with
  - all edit_train prompts edited;
  - edit_heldout at least --min-heldout, raised to all of them if any candidate reaches that;
  - controls unchanged >= --min-controls and preserve unchanged = all;
  - step >= --min-step;
  - the next evaluation of the same run still has all edit_train prompts edited and controls unchanged
    >= --next-min-controls (so the pick is not a knife-edge).
Among candidates the one with the fewest changed codes wins (then the earlier step). Without a
candidate it lists the best evaluations by (edits, held-out, controls, preserve, fewer codes).

--facts uses the "fact kept" rule instead (finetune.py scores a key string per control):
  - all edit_train prompts edited, edit_heldout >= --min-heldout, every applicable control_heldout fact
    kept, and the same at the next --stable evaluations (default 2);
  - a stable stretch longer than --stable + 1 evaluations is represented by its middle evaluation;
  - among those the fewest changed codes wins.
  Without a candidate: the evaluation with all edits, all capital controls kept and the most facts kept
  (ties: more held-out, fewer codes), with the clause that failed.

  python3 tools/pick_recipe.py results/sweep4/results.json [more.json] [--json pick.json]
"""
import argparse
import json
from pathlib import Path


def rows(paths):
    for path in paths:
        r = json.loads(Path(path).read_text())
        n_edit, n_held = len(r["base_answers"]["edit_train"]), len(r["base_answers"]["edit_heldout"])
        n_ctl, n_pre = len(r["base_answers"]["control_heldout"]), len(r["base_answers"]["preserve_train"])
        for s in r["summary"]:
            if s.get("arm") != "fp" or "curve_fields" not in s:
                continue
            f = s["curve_fields"]
            curve = [dict(zip(f, c)) for c in s["curve"]]
            for i, c in enumerate(curve):
                nxt = curve[i + 1] if i + 1 < len(curve) else None
                yield dict(run=s["run"], train=s["train"], deadzone_q8=s["deadzone_q8"], extra_bits=s["extra_bits"],
                           lr_codes=s["lr_codes"], n=dict(edit=n_edit, heldout=n_held, controls=n_ctl, preserve=n_pre),
                           next=nxt, **c)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="+")
    p.add_argument("--min-heldout", type=int, default=4)
    p.add_argument("--min-controls", type=int, default=9)
    p.add_argument("--next-min-controls", type=int, default=8)
    p.add_argument("--min-step", type=int, default=8)
    p.add_argument("--top", type=int, default=3)
    p.add_argument("--json", type=Path)
    p.add_argument("--facts", action="store_true", help="the fact-kept rule (see above)")
    p.add_argument("--stable", type=int, default=2)
    a = p.parse_args()
    allrows = list(rows(a.results))
    if a.facts:
        return facts_rule(a, allrows)

    def ok(r):
        nx = r["next"]
        return (r["edit_train"] == r["n"]["edit"] and r["edit_heldout"] >= a.min_heldout
                and r["control_same"] >= a.min_controls and r["preserve_same"] == r["n"]["preserve"]
                and r["step"] >= a.min_step and nx is not None and nx["edit_train"] == r["n"]["edit"]
                and nx["control_same"] >= a.next_min_controls)

    cands = [r for r in allrows if ok(r)]
    full = [r for r in cands if r["edit_heldout"] == r["n"]["heldout"]]
    heldout_rule = "all" if full else f">= {a.min_heldout}"
    cands = full or cands
    cands.sort(key=lambda r: (r["codes_changed"], r["step"]))
    out = dict(rule=dict(heldout=heldout_rule, min_controls=a.min_controls, next_min_controls=a.next_min_controls,
                         min_step=a.min_step), candidates=cands, pick=cands[0] if cands else None)
    if not cands:
        best = sorted(allrows, key=lambda r: (-r["edit_train"], -r["edit_heldout"], -r["control_same"],
                                              -r["preserve_same"], r["codes_changed"]))
        out["best"] = best[:a.top]
    for r in cands or out["best"]:
        nx = r["next"] or {}
        print(f"{r['run']:>28} step {r['step']:>3}: edit {r['edit_train']} held {r['edit_heldout']} ctl {r['control_same']} "
              f"pre {r['preserve_same']} codes {r['codes_changed']} changed {r['control_changed']} | next: edit "
              f"{nx.get('edit_train')} ctl {nx.get('control_same')}")
    print("pick:", out["pick"] and f"{out['pick']['train']} dz {out['pick']['deadzone_q8']} steps {out['pick']['step']}")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + "\n")


def facts_rule(a, allrows):
    def ok(r):
        return (r["edit_train"] == r["n"]["edit"] and r["edit_heldout"] >= a.min_heldout
                and r["control_facts"] == r["control_facts_applicable"])

    cands = []
    for run in dict.fromkeys(r["run"] for r in allrows):
        rs = [r for r in allrows if r["run"] == run]
        i = 0
        while i < len(rs):
            if not ok(rs[i]):
                i += 1
                continue
            j = i
            while j + 1 < len(rs) and ok(rs[j + 1]):
                j += 1
            n = j - i + 1
            if n >= a.stable + 1:
                pick = rs[i + (n - 1) // 2] if n > a.stable + 1 else rs[i]
                cands.append(dict(pick, stretch=[rs[i]["step"], rs[j]["step"]]))
            i = j + 1
    cands.sort(key=lambda r: (r["codes_changed"], r["step"]))
    out = dict(rule=dict(kind="facts", min_heldout=a.min_heldout, stable_next=a.stable), candidates=cands,
               pick=cands[0] if cands else None, failed_clause=None)
    if not cands:
        fb = [r for r in allrows if r["edit_train"] == r["n"]["edit"] and r["capitals_kept"] == 4]
        fb.sort(key=lambda r: (-r["control_facts"], -r["edit_heldout"], r["codes_changed"]))
        out["pick"] = fb[0] if fb else None
        out["fallback"] = fb[:5]
        if fb:
            r = fb[0]
            fails = []
            if r["edit_heldout"] < a.min_heldout:
                fails.append(f"edit_heldout {r['edit_heldout']} < {a.min_heldout}")
            if r["control_facts"] < r["control_facts_applicable"]:
                fails.append(f"control facts {r['control_facts']}/{r['control_facts_applicable']} (lost {r['facts_lost']})")
            if not fails:
                fails.append(f"not stable over the next {a.stable} evaluations")
            out["failed_clause"] = "; ".join(fails)
    for r in cands or out.get("fallback", []):
        print(f"{r['run']:>28} step {r['step']:>3}: edit {r['edit_train']} held {r['edit_heldout']} facts "
              f"{r['control_facts']}/{r['control_facts_applicable']} capitals {r['capitals_kept']} same {r['control_same']} "
              f"pre {r['preserve_same']} codes {r['codes_changed']} lost {r['facts_lost']} stretch {r.get('stretch')}")
    pk = out["pick"]
    print("pick:", pk and f"{pk['train']} dz {pk['deadzone_q8']} steps {pk['step']}", "| failed:", out["failed_clause"])
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
