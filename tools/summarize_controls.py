"""Controls of a gated final run (tools/recipe_v2.sh PHASE=final CONTROLS=1), as markdown: per arm and control
run, where the gate closed, the full loss (all answer tokens) at the first and last step, and the codes against
the integer arm on all trained weights and on the codes that moved in either; the float arm replaying the
integer arm's gate (steps where its own decision would differ); float32 against float64.
Usage: python3 tools/summarize_controls.py FINAL_OUT"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])


def arms(path):
    run = json.loads(path.read_text())["runs"][0]
    return run["arms"]


def full(h):
    rows = [r for r in h if "full_loss" in r]
    return (rows[0]["full_loss"], rows[-1]["full_loss"]) if rows else (None, None)


runs = {}
main = arms(root / "results.json")
runs["integer arm"] = main["int"]
runs["float arm (float32)"] = main["fp"]
for label, sub in (("float, integer arm's gate replayed", "replay"), ("float arm in float64", "fp64")):
    f = root / "controls" / sub / "results.json"
    if f.exists():
        runs[label] = arms(f)["fp"]
vs = json.loads((root / "controls" / "vs_int.json").read_text()) if (root / "controls" / "vs_int.json").exists() else {}
files = vs.get("files", {})
key = {"float arm (float32)": lambda n: n.endswith(".fp.master.safetensors") and not n.startswith(("replay", "fp64")),
       "float, integer arm's gate replayed": lambda n: n.startswith("replay."),
       "float arm in float64": lambda n: n.startswith("fp64.")}
print("| run | gate closed at step | confirmation ok | full loss first / last step | codes moved "
      "| differ from integer arm | identical: all weights / moved in either |")
print("|---|---|---|---|---|---|---|")
for label, a in runs.items():
    f0, f1 = full(a["history"])
    c = next((v for n, v in files.items() if label in key and key[label](n)), None)
    moved = vs.get("reference_moved") if label == "integer arm" else (c or {}).get("moved")
    cmp = "-" if c is None else f"{c['differ']:,} | {c['identical_share']:.7f} / {c['identical_share_of_moved']:.5f}"
    print(f"| {label} | {a.get('steps_to_end')} | {a.get('confirm_ok')} | "
          f"{'-' if f0 is None else f'{f0:.4f} / {f1:.4f}'} | {'-' if moved is None else f'{moved:,}'} | "
          f"{cmp if c else '- | -'} |")
for n, v in files.items():
    if n.startswith("narrow"):
        print(f"| {n.split('.')[0]} (integer, narrow state) | | | | {v['moved']:,} | {v['differ']:,} | "
              f"{v['identical_share']:.7f} / {v['identical_share_of_moved']:.5f} |")
rp = runs.get("float, integer arm's gate replayed")
if rp:
    dis = [(r["step"], r["gate_disagree"]) for r in rp["history"] if r.get("gate_disagree")]
    print(f"\nReplay: on {len(dis)} of {sum('gate_disagree' in r for r in rp['history'])} replayed steps the float "
          f"arm's own gate would have chosen differently ({sum(d for _, d in dis)} token decisions"
          + (f"; steps {', '.join(str(s) for s, _ in dis[:12])}" if dis else "") + ").")
f = root / "controls" / "fp32_vs_fp64.json"
if f.exists():
    v = next(iter(json.loads(f.read_text())["files"].values()))
    print(f"\nFloat32 against float64 (same rule, same data): {v['differ']:,} codes differ; identical "
          f"{v['identical_share']:.7f} of all weights, {v['identical_share_of_moved']:.5f} of the codes that moved.")
