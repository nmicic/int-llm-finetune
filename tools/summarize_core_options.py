#!/usr/bin/env python3
"""Summarise a tools/core_options_check.sh directory: self-test, regression hashes, seconds per step, peak
memory and profiles, and every check_core.py result (gradients against autograd by matrix kind, untrained
integer-against-float first-answer logits and answers).

Usage: summarize_core_options.py DIR [--expect SHA256] [--write]   (--write: also DIR/summary.json)
       summarize_core_options.py --ladder NEW/results.json REF/results.json   (state ladder: sha256 per state)
"""
import argparse
import json
from pathlib import Path
import re


def regression(path, expect):
    r = json.loads(path.read_text())
    run = r["runs"][0]
    arm = run["arms"].get("int", {})
    out = dict(sha256=arm.get("sha256"), seconds_per_step=round(arm["seconds_per_step"], 4) if "seconds_per_step" in arm else None,
               first_step_seconds=round(arm["first_step_seconds"], 3) if arm.get("first_step_seconds") else None,
               peak_gpu_gib=arm.get("peak_gpu_gib"), core_options=arm.get("core_options"),
               losses=[round(h["loss"], 3) for h in arm.get("history", [])],
               final_loss=arm["history"][-1]["loss"] if arm.get("history") else None,
               cache_shifts_max=arm.get("cache_shifts_max"),
               noise_floor_max_abs=run.get("noise_floor_untrained", {}).get("max_abs_diff"),
               noise_floor_mean_abs=run.get("noise_floor_untrained", {}).get("mean_abs_diff"))
    if "error" in run:
        out["error"] = run["error"]
    if expect:
        out["sha256_as_expected"] = out["sha256"] == expect
    if "profile" in arm:
        out["profile"] = arm["profile"]
    return out


def kind(name):
    m = re.search(r"\.layers\.(\d+)\..*?(\w+)_proj\.weight$", name)
    return (m[2], int(m[1])) if m else (name, -1)


def check(path):
    c = json.loads(path.read_text())
    out = dict(model=c.get("model"), core_options=c.get("core_options"), train=c.get("train"),
               peak_gpu_gib=c.get("peak_gpu_gib"))
    if "error" in c:
        out["error"] = c["error"]
    g = c.get("grad_check")
    if g:
        t = g["tensors"]
        out["loss_fp_int"] = [round(g["fp_loss"], 4), round(g["int_loss"], 4)]
        out["max_one_minus_cos"] = max(1 - v["cos"] for v in t.values())
        out["max_rel_l2"] = max(v["rel_l2"] for v in t.values())
        out["min_sign_agree"] = min(v["sign_agree"] for v in t.values())
        out["worst"] = dict(one_minus_cos=max(t, key=lambda n: 1 - t[n]["cos"]),
                            rel_l2=max(t, key=lambda n: t[n]["rel_l2"]),
                            sign_agree=min(t, key=lambda n: t[n]["sign_agree"]))
        out["min_sign_agree_weighted"] = min(v["sign_agree_weighted"] for v in t.values())
        out["sign_agree_weighted_all"] = g.get("sign_agree_weighted_all")
        by = {}
        for n, v in t.items():
            k, layer = kind(n)
            b = by.setdefault(k, dict(max_one_minus_cos=0.0, max_rel_l2=0.0, worst_layer=None))
            if 1 - v["cos"] >= b["max_one_minus_cos"]:
                b["max_one_minus_cos"], b["worst_layer"] = 1 - v["cos"], layer
            b["max_rel_l2"] = max(b["max_rel_l2"], v["rel_l2"])
        out["by_kind"] = by
    f = c.get("first_answer_logits")
    if f:
        out["first_answer"] = dict(max_abs_diff=f["max_abs_diff"], mean_abs_diff=f["mean_abs_diff"],
                                   top1_agree=f"{f['top1_agree']}/{f['n']}", mean_kl=f["mean_kl"], max_kl=f["max_kl"])
    a = c.get("int_vs_fp_answers")
    if a:
        ident, counts = a["identical"], a["counts"]
        out["answers_identical"] = f"{sum(ident.values())}/{sum(counts.values())}"
        out["answers_all_identical"] = ident == counts
        out["answers_identical_by_list"] = {k: f"{ident[k]}/{counts[k]}" for k in counts}
    for k in ("cache_shifts", "grad_seconds", "generate_seconds", "profile_grad_pass"):
        if k in c:
            out[k] = c[k]
    return out


def ladder(new_path, ref_path):
    """sha256 of every integer state of a tools/state_ladder.sh run against a recorded run."""
    def shas(path):
        r = json.loads(Path(path).read_text())
        return {run["name"]: run["arms"]["int"].get("sha256") if "int" in run["arms"] else
                ("error: " + run["error"] if "error" in run else None)
                for run in r["runs"] if run["args"].get("arm") == "int" or "int" in run["arms"]}
    new, ref = shas(new_path), shas(ref_path)
    rows = [dict(state=k, recorded=ref.get(k), new=new.get(k), equal=ref.get(k) is not None and ref.get(k) == new.get(k))
            for k in list(ref) + [k for k in new if k not in ref]]
    return dict(rows=rows, all_equal=all(r["equal"] for r in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", type=Path, nargs="?")
    p.add_argument("--expect", default="")
    p.add_argument("--write", action="store_true")
    p.add_argument("--ladder", nargs=2, type=Path, metavar=("NEW", "REF"))
    a = p.parse_args()
    if a.ladder:
        print(json.dumps(ladder(*a.ladder), indent=1))
        return
    if a.dir is None:
        p.error("DIR is required")
    out = {}
    st = a.dir / "selftest.json"
    if st.exists():
        try:
            out["selftest"] = json.loads(st.read_text())
        except json.JSONDecodeError:
            out["selftest"] = "failed (no JSON)"
    regs = {}
    for f in sorted(a.dir.glob("regression-*/results.json")):
        name = f.parent.name[len("regression-"):]
        try:
            regs[name] = regression(f, a.expect)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
            regs[name] = dict(error=f"incomplete results: {type(e).__name__}: {e}")
    if regs:
        out["regression"] = regs
        shas = {v.get("sha256") for v in regs.values()}
        out["regression_all_equal"] = len(shas) == 1 and None not in shas
    checks = {}
    for f in sorted(a.dir.glob("check.*.json")):
        checks[f.stem[len("check."):]] = check(f)
    if checks:
        out["check_core"] = checks
    text = json.dumps(out, indent=1)
    print(text)
    if a.write:
        (a.dir / "summary.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
