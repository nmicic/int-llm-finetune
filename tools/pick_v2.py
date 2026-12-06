"""Pick rule of recipe v2 over float sweeps (results.json files of finetune.py --sweep with --tau-edit).
A run qualifies when it ended by itself within its step limit (no active token, then CONFIRM steps without
a move), has 6/6 edit_train, at least NEED edit_heldout and keeps every applicable control_heldout fact.
Qualifying runs are ranked by held-out edits, then controls unchanged, then fewest changed codes.
Usage: python3 tools/pick_v2.py RESULTS.json [RESULTS.json ...] [--need 4] [--json OUT]"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("results", nargs="+", type=Path)
p.add_argument("--need", type=int, default=4)
p.add_argument("--json", type=Path)
a = p.parse_args()
rows = []
for f in a.results:
    for r in json.loads(f.read_text())["runs"]:
        fp = r["arms"].get("fp")
        if not fp:
            continue
        last = [h for h in fp["history"] if "edit_train" in h][-1]
        facts = last.get("facts_control_heldout", {})
        clauses = dict(ended=fp.get("confirm_ok", False), edit_train=last["edit_train"] == 6,
                       edit_heldout=last["edit_heldout"] >= a.need, facts=facts.get("kept") == facts.get("applicable"))
        rows.append(dict(source=str(f), name=r["name"], train=r["args"]["train"], tau_edit=r["args"]["tau_edit"],
                         dz=r["args"]["deadzone_q8"], steps_to_end=fp.get("steps_to_end"), steps_run=len(fp["history"]),
                         confirm_moved=fp.get("confirm_moved"), confirm_active=fp.get("confirm_active"),
                         edit_train=last["edit_train"], edit_heldout=last["edit_heldout"],
                         control_same=last["control_same"], preserve_same=last["preserve_same"],
                         facts=f"{facts.get('kept')}/{facts.get('applicable')}", lost=facts.get("lost"),
                         codes_changed=fp.get("weights_changed"), clauses=clauses,
                         failed=[k for k, v in clauses.items() if not v], qualifies=all(clauses.values())))
rank = lambda r: (r["qualifies"], r["edit_heldout"], r["control_same"], -(r["codes_changed"] or 0))
rows.sort(key=rank, reverse=True)
print("| run | layer | tau-edit | dz | end step | edits | held-out | controls same | facts | codes changed | fails |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['name']} | {r['train']} | {r['tau_edit']} | {r['dz']} | {r['steps_to_end']} | {r['edit_train']}/6 | "
          f"{r['edit_heldout']}/5 | {r['control_same']} | {r['facts']} | {r['codes_changed']:,} | "
          f"{', '.join(r['failed']) or '-'} |")
best = rows[0] if rows else None
print(f"\npick: {best['name'] if best else 'none'}" + ("" if best and best["qualifies"] else " (no run qualifies; best anyway)"))
if a.json:
    a.json.write_text(json.dumps(dict(rows=rows, pick=best and best["name"], qualifies=bool(best and best["qualifies"])),
                                 indent=1) + "\n")
