"""One table for tools/ten_edits.sh: per edit, whether each arm's gated run ended by itself (and passed the
confirmation steps), its steps, the answers of the integer-trained model under the integer forward and the
float-trained model under the float forward (edits, control facts kept, preserve answers kept), and the codes
of the two arms: identical among all trained weights and among the codes that moved in either arm.
Usage: python3 tools/summarize_edits.py OUT_DIR"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
print("| edit | ended int / fp (confirmed) | steps int / fp | edited train, held-out int / fp | control facts int / fp "
      "| preserve kept int / fp | codes identical: all / moved in either |")
print("|---|---|---|---|---|---|---|")
for d in sorted(p.parent for p in root.glob("*/results.json")):
    run = json.loads((d / "results.json").read_text())["runs"][0]
    if "compare" not in run:   # still running: the file is rewritten after each arm
        continue
    a, c = run["arms"], run.get("compare", {})
    ans = c.get("answers", {})
    ii, ff = ans.get("int-trained/int-forward", {}), ans.get("fp-trained/fp-forward", {})
    data = json.loads((d / "data.json").read_text())
    ntr, nho, npr = len(data["edit_train"]), len(data["edit_heldout"]), len(data["preserve_train"])
    end = lambda x: f"{'yes' if x.get('steps_to_end') else 'no'}{' (yes)' if x.get('confirm_ok') else ' (no)'}"
    cm = c.get("codes_master", {})
    facts = lambda x: f"{x.get('facts_control_heldout', {}).get('kept')}/{x.get('facts_control_heldout', {}).get('applicable')}"
    moved = cm.get("identical_share_of_moved")
    print(f"| {d.name} | {end(a['int'])} / {end(a['fp'])} | {a['int'].get('steps_to_end')} / {a['fp'].get('steps_to_end')} "
          f"| {ii.get('edit_train')}/{ntr}, {ii.get('edit_heldout')}/{nho} / {ff.get('edit_train')}/{ntr}, {ff.get('edit_heldout')}/{nho} "
          f"| {facts(ii)} / {facts(ff)} "
          f"| {ii.get('preserve_same')}/{npr} / {ff.get('preserve_same')}/{npr} "
          f"| {cm.get('identical_share', 0):.6f} / {'-' if moved is None else f'{moved:.4f}'} "
          f"({cm.get('moved_either')} moved, {cm.get('total', 0) - cm.get('identical', 0)} differ) |")
