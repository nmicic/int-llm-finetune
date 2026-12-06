"""Markdown table from the files tools/run_models.sh writes (<model>.check.json and <model>/results.json).

  python3 tools/summarize_models.py results/models > results/models/summary.md
  python3 tools/summarize_models.py results/models --compact    # one row per trained model
"""
import json
from pathlib import Path
import sys


def fmt(x, digits=4):
    return "-" if x is None else (f"{x:.{digits}g}" if isinstance(x, float) else str(x))


def compact(root):
    """One row per trained model: the short table the README shows."""
    print("| model | layer, deadzone, steps | edit train / held-out / test | controls unchanged, facts kept (held-out; test) "
          "| preserve | identical codes | s/step fp / int |")
    print("|---|---|---|---|---|---|---|")
    for res in sorted(root.glob("*/results.json")):
        r = json.loads(res.read_text())
        run = (r.get("runs") or [None])[0]
        if not run or "compare" not in run:
            continue
        s = run["compare"]["answers"]["int-trained/int-forward"]
        same = all(run["compare"]["answers"][k].get(f) == s.get(f) for k in run["compare"]["answers"]
                   for f in ("edit_train", "edit_heldout", "edit_test", "control_same", "control_test_same", "preserve_same"))
        n = {k: len(v) for k, v in r["base_answers"].items()}
        fh, ft = s.get("facts_control_heldout", {}), s.get("facts_control_test", {})
        probe = root / res.parent.name / "probe" / "results.json"
        passed = json.loads(probe.read_text())["summary"][0].get("first_pass_step") if probe.exists() else None
        steps = f"{run['args'].get('steps')}" + ("" if passed or not probe.exists() else " (no pass)")
        steps = f"dz {run['args'].get('deadzone_q8')}, {steps}"
        rows = r["batch"]["shape"][0]
        if rows < n["edit_train"] + n["preserve_train"]:
            steps += f", first {rows} batch rows"
        if not run["arms"]["int"].get("grad_check"):
            steps += ", no in-run gradient check"
        fp, it = run["arms"]["fp"], run["arms"]["int"]
        print(f"| {res.parent.name} | {run['args'].get('train')}, {steps} | {s['edit_train']}/{n['edit_train']} / "
              f"{s['edit_heldout']}/{n['edit_heldout']} / {s.get('edit_test', '-')}/{n.get('edit_test', '-')} | "
              f"{s['control_same']}/{n['control_heldout']}, {fh.get('kept')}/{fh.get('applicable')}; "
              f"{s.get('control_test_same', '-')}/{n.get('control_test', '-')}, {ft.get('kept')}/{ft.get('applicable')} | "
              f"{s['preserve_same']}/{n['preserve_train']} | "
              f"{run['compare']['codes_exported']['identical_share'] * 100:.4f}% | "
              f"{fmt(fp.get('seconds_per_step'), 2)} / {fmt(it.get('seconds_per_step'), 2)} |"
              + ("" if same else " (arms differ: see the full table)"))


def main():
    root = Path(sys.argv[1])
    if "--compact" in sys.argv[2:]:
        return compact(root)
    rows = []
    for check in sorted(root.glob("*.check.json")):
        name = check.name[:-len(".check.json")]
        c = json.loads(check.read_text())
        row = dict(model=name, format=c.get("format"), error=c.get("error"))
        g = c.get("grad_check")
        if g:
            t = g["tensors"].values()
            row.update(grad=f"{c['train']}: cos >= {min(v['cos'] for v in t):.6f}, rel L2 <= "
                            f"{max(v['rel_l2'] for v in t):.1e}, weighted sign >= "
                            f"{min(v['sign_agree_weighted'] for v in t):.6f}, sign >= {min(v['sign_agree'] for v in t):.4f}")
        lg = c.get("first_answer_logits")
        if lg:
            row["logits"] = f"top-1 {lg['top1_agree']}/{lg['n']}, max diff {lg['max_abs_diff']:.4f}, mean KL {lg['mean_kl']:.1e}"
        ans = c.get("int_vs_fp_answers")
        if ans:
            row["answers"] = f"{sum(ans['identical'].values())}/{sum(ans['counts'].values())} identical"
        res = root / name / "results.json"
        if res.exists():
            r = json.loads(res.read_text())
            run = r["runs"][0] if r.get("runs") else None
            if run and "arms" in run:
                fp, it = run["arms"].get("fp", {}), run["arms"].get("int", {})
                lf = [h["loss"] for h in fp.get("history", [])]
                li = [h["loss"] for h in it.get("history", [])]
                cmp_ = run.get("compare", {})
                a = cmp_.get("answers", {})
                ii, ff = a.get("int-trained/int-forward"), a.get("fp-trained/fp-forward")
                def score(s):
                    if not s:
                        return "-"
                    out = f"{s['edit_train']}/6, {s['edit_heldout']}/5, ctl {s['control_same']}/10"
                    f = s.get("facts_control_heldout")
                    if f:
                        out += f", facts {f['kept']}/{f['applicable']}"
                    if "preserve_same" in s:
                        out += f", pre {s['preserve_same']}"
                    if "edit_test" in s:
                        out += f"; test {s['edit_test']}/5, ctl {s['control_test_same']}/10"
                        ft = s.get("facts_control_test")
                        if ft:
                            out += f", facts {ft['kept']}/{ft['applicable']}"
                    return out
                probe = root / name / "probe" / "results.json"
                if probe.exists():
                    ps = json.loads(probe.read_text())["summary"][0]
                    row["probe"] = ps.get("first_pass_step") or "none"
                cmp_codes = cmp_.get("codes_exported") or cmp_.get("codes") or {}
                row["train"] = (f"{run['args'].get('train')}, {run['args'].get('steps')} steps (probe pass: {row.get('probe', '-')}): loss fp {fmt(lf[0])}->{fmt(lf[-1])}, int {fmt(li[0])}->"
                                f"{fmt(li[-1])}; s/step fp {fmt(fp.get('seconds_per_step'), 2)}, int "
                                f"{fmt(it.get('seconds_per_step'), 2)}; exported codes identical "
                                f"{fmt(cmp_codes.get('identical_share'), 6)}; "
                                f"int/int {score(ii)}; fp/fp {score(ff)}") if lf and li else None
            elif r.get("error") or (run and run.get("error")):
                row["train"] = "error: " + str(r.get("error") or run.get("error"))
        rows.append(row)
    print("| model | format | gradient check | first-answer logits int vs float | greedy answers int vs float | short run of both arms |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        if r.get("error"):
            print(f"| {r['model']} | {r.get('format') or '-'} | error: {r['error']} | | | |")
            continue
        print(f"| {r['model']} | {r['format']} | {r.get('grad', '-')} | {r.get('logits', '-')} | {r.get('answers', '-')} | "
              f"{r.get('train') or '-'} |")


if __name__ == "__main__":
    main()
