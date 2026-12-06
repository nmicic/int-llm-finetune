"""Markdown summary of one finetune.py --arm both run directory (as written by run.sh): losses and timing,
step-0 gradient agreement, identical codes, the four trained-by x forward answer scores, logits against
the noise floor, determinism hashes, code moves and the release-engine answers.

  python3 tools/summarize_run.py results/tinyllama > results/tinyllama/summary.md
"""
import json
from pathlib import Path
import sys


def g(x, d=4):
    return "-" if x is None else (f"{x:.{d}g}" if isinstance(x, float) else str(x))


def scores(s, n):
    out = [f"edit {s['edit_train']}/{n['edit_train']}", f"held-out {s['edit_heldout']}/{n['edit_heldout']}"]
    if "edit_test" in s:
        out.append(f"edit test {s['edit_test']}/{n['edit_test']}")
    out.append(f"preserve {s['preserve_same']}/{n['preserve_train']}")
    f = s.get("facts_control_heldout")
    out.append(f"controls unchanged {s['control_same']}/{n['control_heldout']}"
               + (f", facts {f['kept']}/{f['applicable']}" + (f" (lost {f['lost']})" if f["lost"] else "") if f else ""))
    if "control_test_same" in s:
        f = s.get("facts_control_test")
        out.append(f"test controls unchanged {s['control_test_same']}/{n['control_test']}"
                   + (f", facts {f['kept']}/{f['applicable']}" + (f" (lost {f['lost']})" if f["lost"] else "")
                      + (f", n/a {f['not_applicable']}" if f["not_applicable"] else "") if f else ""))
    if "edit_test2" in s:
        out.append(f"edit test2 {s['edit_test2']}/{n['edit_test2']}")
    if "control_test2_same" in s:
        f = s.get("facts_control_test2")
        out.append(f"test2 controls unchanged {s['control_test2_same']}/{n['control_test2']}"
                   + (f", facts {f['kept']}/{f['applicable']}" + (f" (lost {f['lost']})" if f["lost"] else "")
                      + (f", n/a {f['not_applicable']}" if f["not_applicable"] else "") if f else ""))
    return "; ".join(out)


def main():
    root = Path(sys.argv[1])
    r = json.loads((root / "results.json").read_text())
    n = {k: len(v) for k, v in r["base_answers"].items()} if isinstance(r["base_answers"], dict) else {}
    for run in r["runs"]:
        a = run["args"]
        print(f"## {run['name']}\n")
        print(f"train {a.get('train')}, {run['weights']:,} weights, steps {a.get('steps')}, extra_bits "
              f"{a.get('extra_bits')}, deadzone_q8 {a.get('deadzone_q8')}, lr_codes {a.get('lr_codes')}; batch "
              f"{r['batch'].get('shape')}, {r['batch'].get('answer_tokens')} answer tokens\n")
        print("| arm | loss start -> end | s/step (steps 2..N) | first step s | peak GiB | codes moved per step (min-max) |")
        print("|---|---|---|---|---|---|")
        for arm in ("fp", "int"):
            x = run["arms"].get(arm)
            if not x:
                continue
            h = x["history"]
            mv = [e["moved"] for e in h if "moved" in e]
            print(f"| {arm} | {h[0]['loss']:.4f} -> {h[-1]['loss']:.4f} | {g(x.get('seconds_per_step'))} | "
                  f"{g(x.get('first_step_seconds'))} | {g(x.get('peak_gpu_gib'))} | "
                  f"{min(mv) if mv else '-'}-{max(mv) if mv else '-'} |")
        for arm in ("fp", "int"):
            x = run["arms"].get(arm)
            if x:
                print(f"\n{arm} losses: " + ", ".join(f"{e['loss']:.2f}" for e in x["history"]))
        for arm in ("fp", "int"):
            x = run["arms"].get(arm)
            if x and "steps_to_end" in x:
                act = [e.get("active") for e in x["history"]]
                print(f"\n{arm} gated loss: no active token from step {x['steps_to_end']}; then "
                      f"{x.get('confirm_steps')} more steps with {x.get('confirm_moved')} moves and "
                      f"{x.get('confirm_active')} active tokens (ok: {x.get('confirm_ok')}). Active tokens per step: "
                      + ", ".join(str(v) for v in act))
        gc = run["arms"].get("int", {}).get("grad_check")
        if gc:
            t = gc["tensors"].values()
            print(f"\nStep-0 gradients, integer vs float32 autograd: loss int {gc['int_loss']:.5f} / fp "
                  f"{gc['fp_loss']:.5f}; 1 - cos <= {max(1 - v['cos'] for v in t):.1e}; rel L2 <= "
                  f"{max(v['rel_l2'] for v in t):.1e}; sign agreement >= {min(v['sign_agree'] for v in t):.5f} "
                  f"(magnitude-weighted >= {min(v['sign_agree_weighted'] for v in t):.7f})")
        c = run.get("compare", {})
        for key in ("codes_master", "codes_exported"):
            if key in c:
                x = c[key]
                print(f"\n{key}: identical {x['identical']:,}/{x['total']:,} = {x['identical_share']:.6f}; "
                      f"difference histogram (int - fp) {x['hist']}")
        if "answers" in c:
            print("\n| trained by / forward | scores |\n|---|---|")
            for k, s in c["answers"].items():
                print(f"| {k} | {scores(s, n)} |")
        if "logits" in c:
            print("\n| first-answer logits | n | top-1 agree | max abs diff | mean abs diff | mean KL | max KL |")
            print("|---|---|---|---|---|---|---|")
            rows = list(c["logits"].items()) + [("noise floor: untrained, int vs fp forward", c.get("noise_floor_untrained"))]
            for k, x in rows:
                if x:
                    print(f"| {k} | {x['n']} | {x['top1_agree']} | {x['max_abs_diff']:.4g} | {x['mean_abs_diff']:.3g} | "
                          f"{x['mean_kl']:.2g} | {x['max_kl']:.2g} |")
        if "exported_sha256" in c:
            print(f"\nexported sha256: {c['exported_sha256']}")
        d = run.get("determinism")
        if d:
            print("\n| determinism backend | steps | s/step | sha256 of trained int32 codes |\n|---|---|---|---|")
            for x in d["runs"]:
                print(f"| {x['gemm']} | {x['steps']} | {g(x.get('seconds_per_step'))} | {x.get('sha256', x.get('error'))} |")
            print(f"\nall equal: {len({x.get('sha256') for x in d['runs']}) == 1}; main run: {d.get('main_run')}; "
                  f"all equal with the main run: {d.get('all_equal_with_main')}")
    cm = root / "code_moves.json"
    if cm.exists():
        print("\ncode moves (exported vs untrained):")
        for k, v in json.loads(cm.read_text()).items():
            print(f"- {k}: {v}")
    rel = root / "release_answers.tsv"
    if rel.exists():
        print("\n| release engine, \"What is the capital of France?\" | answer | time |\n|---|---|---|")
        for line in rel.read_text().splitlines():
            if line.strip():
                print("| " + " | ".join(line.split("\t")) + " |")


if __name__ == "__main__":
    main()
