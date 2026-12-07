"""Markdown table from the files tools/run_models.sh writes (<model>.check.json and <model>/results.json).

  python3 tools/summarize_models.py results/models > results/models/summary.md
  python3 tools/summarize_models.py results/models --compact    # one row per trained model
  python3 tools/summarize_models.py results/models-v2 --combinations   # every list, each trained/forward pair
  python3 tools/summarize_models.py results/models-f24-g32 --moved --against results/models-moved \
      --against results/models    # codes moved in either arm, scores, cost; next to recorded runs

--moved: one row per model of the folder, and before it one row from every --against folder that has the
model, in the order given (a run of both arms, <model>/results.json with a comparison, or one arm per process, <model>-fp,
<model>-int and <model>-arms-codes.json): settings and the integer arm's core options; codes moved in either
arm (from the untrained codes), differing between the arms, and the identical share of the moved ones
((moved in either - differing) / moved in either; "-" where the folder counted all weights only); the
answers of int-trained/int-forward and fp-trained/fp-forward; the step-0 gradient check (integer against
float32 autograd); seconds per step and peak GPU memory of both arms. A per-arm moved count the record lacks
(trainers that counted only moved in either) is "-". A legend after the table says how to read the rows:
- a record without core options comes from a trainer older than them, an earlier code revision; its settings
  cell says so, and its s/step and peak (and codes and scores, which can differ from what the same settings
  give now) are that revision's, not comparable with rows that record core options. The records do not name
  the revision, so every row's figures are those of the code that wrote its folder;
- the peak of each arm is reset at the start of the arm, and in a run of both arms in one process the integer
  peak includes the float model, which stays resident;
- a model run one arm per process (run_models.sh SPLIT_GB) is marked "one arm per process" in the settings; its
  integer process released the float model after the build (--release-float), so its peak cell gives the
  integer peak after the release ("released") and, when recorded, peak_gpu_gib_with_float, the peak up to
  the release with the float model resident ("with float"); neither equals the integer peak a run of both
  arms in one process would show.
"""
import json
from pathlib import Path
import sys


def fmt(x, digits=4):
    return "-" if x is None else (f"{x:.{digits}g}" if isinstance(x, float) else str(x))


def split_row(root, m, r, run):
    """A model run one arm per process (run_models.sh SPLIT_GB): scores of the integer arm's own answers,
    s/step from both processes, identical codes from <m>-arms-codes.json; no cross combinations."""
    it = run["arms"]["int"]
    h = it["history"][-1]
    fpf = root / f"{m}-fp" / "results.json"
    fp = json.loads(fpf.read_text())["runs"][0]["arms"]["fp"] if fpf.exists() else {}
    codes = root / f"{m}-arms-codes.json"
    share = (next(iter(json.loads(codes.read_text())["files"].values()))["identical_share"] * 100
             if codes.exists() else None)
    n = {k: len(v) for k, v in r["base_answers"].items()}
    fh, ft = h.get("facts_control_heldout", {}), h.get("facts_control_test", {})
    steps = f"dz {run['args'].get('deadzone_q8')}, {run['args'].get('steps')}, one arm per process"
    if "steps_to_end" in it:
        steps += f"; ends fp {fp.get('steps_to_end') or 'never'}, int {it.get('steps_to_end') or 'never'}"
        if "edit_test2" in h:
            steps += f"; test2 edits {h['edit_test2']}/{n['edit_test2']}, controls {h.get('control_test2_same')}/{n['control_test2']}"
    print(f"| {m} | {run['args'].get('train')}, {steps} | {h['edit_train']}/{n['edit_train']} / "
          f"{h['edit_heldout']}/{n['edit_heldout']} / {h.get('edit_test', '-')}/{n.get('edit_test', '-')} | "
          f"{h['control_same']}/{n['control_heldout']}, {fh.get('kept')}/{fh.get('applicable')}; "
          f"{h.get('control_test_same', '-')}/{n.get('control_test', '-')}, {ft.get('kept')}/{ft.get('applicable')} | "
          f"{h['preserve_same']}/{n['preserve_train']} | {'-' if share is None else f'{share:.4f}%'} | "
          f"{fmt(fp.get('seconds_per_step'), 2)} / {fmt(it.get('seconds_per_step'), 2)} |")


def compact(root):
    """One row per trained model: the short table the README shows."""
    print("| model | layer, deadzone, steps | edit train / held-out / test | controls unchanged, facts kept (held-out; test) "
          "| preserve | identical codes | s/step fp / int |")
    print("|---|---|---|---|---|---|---|")
    for res in sorted(root.glob("*/results.json")):
        r = json.loads(res.read_text())
        run = (r.get("runs") or [None])[0]
        if run and "compare" not in run and res.parent.name.endswith("-int"):
            split_row(root, res.parent.name[:-len("-int")], r, run)
            continue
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
        if "steps_to_end" in fp:      # gated loss (recipe v2): where each arm ran out of active tokens
            steps += (f"; ends fp {fp['steps_to_end'] or 'never'}, int {it.get('steps_to_end') or 'never'}"
                      + ("" if all(a.get("confirm_ok") or not a.get("steps_to_end") for a in (fp, it))
                         else " (confirm failed)"))
            if "edit_test2" in s:
                steps += (f"; test2 edits {s['edit_test2']}/{n['edit_test2']}, controls "
                          f"{s.get('control_test2_same')}/{n['control_test2']}")
        print(f"| {res.parent.name} | {run['args'].get('train')}, {steps} | {s['edit_train']}/{n['edit_train']} / "
              f"{s['edit_heldout']}/{n['edit_heldout']} / {s.get('edit_test', '-')}/{n.get('edit_test', '-')} | "
              f"{s['control_same']}/{n['control_heldout']}, {fh.get('kept')}/{fh.get('applicable')}; "
              f"{s.get('control_test_same', '-')}/{n.get('control_test', '-')}, {ft.get('kept')}/{ft.get('applicable')} | "
              f"{s['preserve_same']}/{n['preserve_train']} | "
              f"{run['compare']['codes_exported']['identical_share'] * 100:.4f}% | "
              f"{fmt(fp.get('seconds_per_step'), 2)} / {fmt(it.get('seconds_per_step'), 2)} |"
              + ("" if same else " (arms differ: see the full table)"))


LISTS = ("edit_train", "edit_heldout", "edit_test", "edit_test2", "control_same", "control_test_same",
         "control_test2_same", "preserve_same")


def combinations(root):
    """Every list's score for each (trained arm, forward) combination, plus end step and confirmation;
    a model run one arm per process has only int/int and fp/fp."""
    print("| model | trained / forward | ends at step (confirm ok) | " + " | ".join(LISTS) +
          " | facts kept (held-out; test; test2) |")
    print("|---|---|---|" + "---|" * (len(LISTS) + 1))
    for res in sorted(root.glob("*/results.json")):
        r = json.loads(res.read_text())
        run = (r.get("runs") or [None])[0]
        if not run or "arms" not in run:
            continue
        m = res.parent.name
        if "compare" in run:
            combos = run["compare"]["answers"].items()
        else:
            m = m.rsplit("-", 1)[0]
            arm = next(iter(run["arms"]))
            combos = [(f"{arm}-trained/{arm}-forward", run["arms"][arm]["history"][-1])]
        for k, sc in combos:
            arm = run["arms"].get(k.split("-")[0], {})
            end = f"{arm.get('steps_to_end') or 'never'} ({'yes' if arm.get('confirm_ok') else 'no'})"
            facts = "; ".join(f"{sc[f]['kept']}/{sc[f]['applicable']}" if f in sc else "-"
                              for f in ("facts_control_heldout", "facts_control_test", "facts_control_test2"))
            print(f"| {m} | {k} | {end} | " + " | ".join(str(sc.get(f, "-")) for f in LISTS) + f" | {facts} |")


def model_run(root, m):
    """Model m in folder root, run with both arms in one process or one arm per process; None if absent.
    Returns args, the integer arm's core options, the codes (moved in either, per arm, differing, all weights),
    the int/int and fp/fp scores, list sizes, both arms and whether the four combinations score the same."""
    both, fpf, itf = root / m / "results.json", root / f"{m}-fp" / "results.json", root / f"{m}-int" / "results.json"
    if itf.exists():
        r = json.loads(itf.read_text())
        run = (r.get("runs") or [{}])[0]
        it = run.get("arms", {}).get("int", {})
        fp = json.loads(fpf.read_text())["runs"][0]["arms"]["fp"] if fpf.exists() else {}
        cf = root / f"{m}-arms-codes.json"
        codes = {}
        if cf.exists():
            c = json.loads(cf.read_text())
            row = next(iter(c["files"].values()))       # reference: the float arm's tensors, other: the integer arm's
            codes = dict(total=row["weights"], differ=row["differ"], moved_either=row.get("moved_either"),
                         moved_int=row.get("moved"), moved_fp=c.get("reference_moved"),
                         share_moved=row.get("identical_share_of_moved"))
        scores = {"int/int": it.get("history", [{}])[-1], "fp/fp": fp.get("history", [{}])[-1] if fp else {}}
        same = None
    elif both.exists():
        r = json.loads(both.read_text())
        run = (r.get("runs") or [{}])[0]
        if "compare" not in run:
            return dict(error=run.get("error") or r.get("error") or "no comparison of the arms", args=run.get("args", {}))
        fp, it = run["arms"]["fp"], run["arms"]["int"]
        c = run["compare"]["codes_exported"]
        codes = dict(total=c["total"], differ=c["total"] - c["identical"], moved_either=c.get("moved_either"),
                     moved_int=c.get("moved_first"), moved_fp=c.get("moved_second"),
                     share_moved=c.get("identical_share_of_moved"))
        a = run["compare"]["answers"]
        scores = {"int/int": a["int-trained/int-forward"], "fp/fp": a["fp-trained/fp-forward"]}
        same = all(a[k].get(f) == scores["int/int"].get(f) for k in a
                   for f in ("edit_train", "edit_heldout", "edit_test", "control_same", "control_test_same", "preserve_same"))
    else:
        return None
    return dict(args=run.get("args", {}), core=it.get("core_options"), codes=codes, scores=scores, same=same,
                split=itf.exists(),
                n={k: len(v) for k, v in r.get("base_answers", {}).items()}, fp=fp, it=it,
                batch_rows=r.get("batch", {}).get("shape", [None])[0])


def score_text(s, n):
    """edits train, held-out, test; preserve; controls unchanged (held-out, test); facts kept (held-out, test)."""
    if not s or "edit_train" not in s:
        return "-"

    def part(key, lst):
        return f"{s[key]}/{n.get(lst, '?')}" if key in s else "-"

    def facts(key):
        f = s.get(key)
        return f"{f['kept']}/{f['applicable']}" if f else "-"
    return (f"{part('edit_train', 'edit_train')}, {part('edit_heldout', 'edit_heldout')}, {part('edit_test', 'edit_test')}; "
            f"pre {part('preserve_same', 'preserve_train')}; ctl {part('control_same', 'control_heldout')}, "
            f"{part('control_test_same', 'control_test')}; facts {facts('facts_control_heldout')}, "
            f"{facts('facts_control_test')}")


def moved(root, against):
    """--moved: codes moved in either arm, scores and cost per model; the --against folders with the model on
    the rows before; then the legend (the rows without core options and the split rows only when there are
    any)."""
    names = sorted({p.parent.name[:-len("-int")] if p.parent.name.endswith("-int") else p.parent.name
                    for p in root.glob("*/results.json") if not p.parent.name.endswith("-fp")})
    print("| model | folder | settings; integer core options | moved in either arm (fp / int) | differ | identical share "
          "of moved | int-trained/int-forward: edits train, held-out, test; preserve; controls unchanged held-out, "
          "test; facts kept held-out, test | fp-trained/fp-forward (same order) | step-0 gradient, integer vs float32: "
          "max 1 - cos, max rel L2, min sign agreement | s/step fp / int | peak GiB fp / int |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    legacy = split = False

    def count(v):
        return "-" if v is None else f"{v:,}"
    for m in names:
        for folder in against + [root]:
            x = model_run(folder, m)
            if x is None:
                continue
            a = x["args"]
            if "error" in x:
                print(f"| {m} | {folder} | {a.get('train')}: error: {x['error']} | | | | | | | | |")
                continue
            core = x["core"]
            opts = ("core options not recorded: earlier code revision, s/step and peak not comparable" if not core else
                    ", ".join(f"{k} {v}" for k, v in core.items()
                              if v is not None and (k, v) not in (("attn", "int64"), ("prefix", True))) or "defaults")
            legacy, split = legacy or not core, split or x["split"]
            rows, n = x["batch_rows"], x["n"]
            settings = (f"{a.get('train')}, dz {a.get('deadzone_q8')}, {a.get('steps')} steps"
                        + (f", first {rows} batch rows" if rows and rows < n.get("edit_train", 0) + n.get("preserve_train", 0)
                           else "")
                        + ("" if x["it"].get("grad_check") else ", no gradient check")
                        + (", one arm per process" if x["split"] else "") + f"; {opts}")
            c = x["codes"]
            mv = (f"{count(c['moved_either'])} ({count(c.get('moved_fp'))} / {count(c.get('moved_int'))})"
                  if c.get("moved_either") is not None else "-")
            share = f"{c['share_moved'] * 100:.4f}%" if c.get("share_moved") is not None else "-"
            differ = f"{c['differ']:,} of {c['total']:,}" if c else "-"
            g = x["it"].get("grad_check")
            grad = "-"
            if g:
                t = g["tensors"].values()
                grad = (f"{max(1 - v['cos'] for v in t):.2e}, {max(v['rel_l2'] for v in t):.3e}, "
                        f"{min(v['sign_agree'] for v in t) * 100:.4f}%")
            note = "" if x["same"] in (None, True) else " (cross combinations differ)"
            fp, it = x["fp"], x["it"]
            peak = f"{fmt(fp.get('peak_gpu_gib'))} / {fmt(it.get('peak_gpu_gib'))}"
            if x["split"] and (a.get("release_float") == "True" or "peak_gpu_gib_with_float" in it):
                peak += " released" + (f", {fmt(it['peak_gpu_gib_with_float'])} with float"
                                       if it.get("peak_gpu_gib_with_float") is not None else "")
            print(f"| {m} | {folder} | {settings} | {mv} | {differ} | {share} | {score_text(x['scores']['int/int'], n)}"
                  f"{note} | {score_text(x['scores']['fp/fp'], n)} | {grad} | "
                  f"{fmt(fp.get('seconds_per_step'), 4)} / {fmt(it.get('seconds_per_step'), 4)} | {peak} |")
    print()
    if legacy:
        print("Core options not recorded: the record comes from a trainer older than the recorded core options, an "
              "earlier code revision. Its codes, scores, step times and peaks are that revision's: the integer step "
              "has become faster since and its peak lower, so its s/step and peak are not comparable with rows that "
              "record core options, and its counts can differ from what the same settings give now. The records do "
              "not name a revision: every row's figures are those of the code that wrote its folder.")
        print()
    print("Peak GiB fp / int: peak GPU memory of each arm, reset at the start of the arm. In a run of both arms in "
          "one process the integer peak includes the float model, which stays resident.")
    if split:
        print()
        print("One arm per process (run_models.sh SPLIT_GB): the float and the integer arm ran as separate processes, "
              "and the integer process released the float model after the integer build (--release-float). "
              "\"released\" is the integer peak of the training after the release; \"with float\" is the peak up "
              "to the release (the build, with the float model resident). Neither is what a run of both arms in one "
              "process would show, which keeps the float model resident through the training as well.")


def main():
    root = Path(sys.argv[1])
    if "--moved" in sys.argv[2:]:
        rest = sys.argv[2:]
        return moved(root, [Path(rest[i + 1]) for i, v in enumerate(rest[:-1]) if v == "--against"])
    if "--compact" in sys.argv[2:]:
        return compact(root)
    if "--combinations" in sys.argv[2:]:
        return combinations(root)
    rows = []
    for check in sorted(root.glob("*.check.json")):
        name = check.name[:-len(".check.json")]
        c = json.loads(check.read_text())
        row = dict(model=name, format=c.get("format"), error=c.get("error"))
        g = c.get("grad_check")
        if g:
            t = g["tensors"].values()
            row.update(grad=f"{c['train']}: 1 - cos <= {max(1 - v['cos'] for v in t):.1e}, rel L2 <= "
                            f"{max(v['rel_l2'] for v in t):.1e}, 1 - weighted sign <= "
                            f"{max(1 - v['sign_agree_weighted'] for v in t):.1e}, sign >= {min(v['sign_agree'] for v in t):.4f}")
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
