#!/usr/bin/env python3
"""Summarise a tools/core_options_check.sh directory: self-test, regression hashes by core setting, seconds per
step, peak memory and profiles, every check_core.py result (gradients against autograd by matrix kind, untrained
integer-against-float first-answer logits and answers) and every tail_mass.py result (phase t).

Usage:
  summarize_core_options.py DIR [--expect EXPECT] [--write]
      the whole folder as JSON (--write: also DIR/summary.json, and DIR/tail.md when DIR has tail.*.json)
  summarize_core_options.py DIR --check NAME [NAME...] [--expect EXPECT]
      the regressions DIR/regression-NAME of one invocation, one line per core setting (phase b's verdict)
  summarize_core_options.py --ladder NEW/results.json REF/results.json
      state ladder: the integer sha256 of every state against a recorded run

Core setting: what decides the trained integers, read from each record's core options (intft/flags.py), so a
record made before the options were recorded reads as the first results' arithmetic. The setting is the flags
that give it, with the forms that must give the same integers left out (--attn, --no-prefix; also --gemm,
--profile, --release-float, which are not core options): "--legacy" (named legacy), "--frac 24 --res-frac 32
--grad-bits 32" (named default: revision 8's defaults), or any other "--frac F --res-frac R --grad-bits G
[--norm-rows on|off]"; a narrow training state adds " --state act=32,...". A float-arm regression has the
setting "--arm fp --fp-dtype D" (named fp-D) and is identified by its master hash. A record with grad_bits 0 (the
flags' --grad-bits 0, as some records wrote the first results' gradient) reads as grad_bits None. Next to the name
"default" the verdict shows the core revision the record's describe() gives ("default, core revision 8"), or
"before revision 8" when it gives none: the same flags meant other arithmetic in older code.

EXPECT: "SETTING=SHA256|SETTING=|..." (the option may also be given more than once). SETTING is a setting's
name (legacy, default, "legacy --state act=32") or its flags. "SETTING=" sets no expectation: the hash found
is printed. Every regression of one setting must give the same sha256, and the expected one when it is set.
A bare SHA256 is refused: the old "default hash" 91937f38... is the legacy setting's (legacy=91937f38...).

Exit status: 0 printed (written), nothing failed; 2 refused input (no such DIR, an EXPECT that is not
SETTING=SHA256 entries, NAME not a word of [A-Za-z0-9_.+-]), nothing written; 3 printed (and written), but a
regression has no sha256 or an error, differs from the other regressions of its setting or from the expected
hash, a check or tail record holds an error or a skipped float64 reference (refs_skipped: check_core.py's exit
3, tail_mass.py's skip record with bits {}; tail.md shows the skip), or (--ladder) a state differs from the
recorded one or is missing; the "failed" list (last line on stderr) names them; 1 anything else that went
wrong (an exception).
"""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True          # loading intft/flags.py by its path leaves no __pycache__ behind
_spec = importlib.util.spec_from_file_location("flags", Path(__file__).resolve().parent.parent / "intft" / "flags.py")
flags = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(flags)

SHA = re.compile(r"[0-9a-f]{64}")
NAME = re.compile(r"[A-Za-z0-9_.+-]+")
NAMES = {"--legacy": "legacy", " ".join(flags.words(flags.DEFAULTS)): "default"}


def refuse(message):
    print(f"summarize_core_options.py: {message}", file=sys.stderr)
    sys.exit(2)


def state_words(recorded, describe):
    """The --state words of a narrow training state, "" for the wide one: the recorded --state argument, else the
    describe() state_bits that are not 64."""
    if isinstance(recorded, dict):
        recorded = ",".join(f"{k}={v}" for k, v in recorded.items())
    if recorded and recorded != "wide":
        return str(recorded)
    bits = (describe or {}).get("state_bits")
    if isinstance(bits, dict):
        return ",".join(f"{k}={v}" for k, v in bits.items() if v != 64)
    return ""


def setting(options, state=""):
    """(flags, name) of the core setting of these recorded core options (module docstring); name None when the
    setting has none."""
    if isinstance(options, dict) and options.get("grad_bits") == 0:
        options = dict(options, grad_bits=None)      # --grad-bits 0: the first results' gradient
    try:
        o = flags.normalise(options)
    except ValueError as e:
        return f"unreadable core options ({e})", None
    if o["norm_rows"] == (o["frac"] != 16 or o["res_frac"] != 16):      # the automatic rule's own choice
        o["norm_rows"] = None
    o.update(attn="int64", prefix=True)              # forms of the same integers, checked against each other
    words = " ".join(flags.words(o))
    name = NAMES.get(words)
    if state:
        words += f" --state {state}"
        name = name and f"{name} --state {state}"
    return words, name


def revision(describe):
    """The core revision a record's describe() gives, as the verdict prints it next to "default"."""
    rev = (describe or {}).get("core_revision") if isinstance(describe, dict) else None
    return f"core revision {rev}" if rev is not None else "before revision 8"


def regression(path):
    r = json.loads(path.read_text())
    run = r["runs"][0]
    args = run.get("args") or {}
    if "int" in run["arms"] or args.get("arm") != "fp":
        arm = run["arms"].get("int", {})
        words, name = setting(arm.get("core_options"), state_words(args.get("state"), arm.get("describe")))
        sha, rev = arm.get("sha256"), revision(arm.get("describe"))
    else:                                            # a float-arm regression: its master hash
        arm = run["arms"].get("fp", {})
        dtype = args.get("fp_dtype") or "float32"
        words, name, sha, rev = f"--arm fp --fp-dtype {dtype}", f"fp-{dtype}", arm.get("sha256_master"), None
    out = dict(setting=words, setting_name=name, sha256=sha, core_revision=rev,
               seconds_per_step=round(arm["seconds_per_step"], 4) if "seconds_per_step" in arm else None,
               first_step_seconds=round(arm["first_step_seconds"], 3) if arm.get("first_step_seconds") else None,
               peak_gpu_gib=arm.get("peak_gpu_gib"), core_options=arm.get("core_options"),
               losses=[round(h["loss"], 3) for h in arm.get("history", [])],
               final_loss=arm["history"][-1]["loss"] if arm.get("history") else None,
               cache_shifts_max=arm.get("cache_shifts_max"),
               noise_floor_max_abs=run.get("noise_floor_untrained", {}).get("max_abs_diff"),
               noise_floor_mean_abs=run.get("noise_floor_untrained", {}).get("mean_abs_diff"))
    if "error" in run:
        out["error"] = run["error"]
    if "profile" in arm:
        out["profile"] = arm["profile"]
    return out


def read_regression(path):
    if not path.exists():
        return dict(setting=None, setting_name=None, sha256=None, error=f"no record ({path} is missing)")
    try:
        return regression(path)
    except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError) as e:
        return dict(setting=None, setting_name=None, sha256=None, error=f"incomplete results: {type(e).__name__}: {e}")


def expectations(values):
    """{setting key: sha256 or None} from the --expect values (module docstring)."""
    out = {}
    for value in values:
        for entry in filter(None, (e.strip() for e in value.split("|"))):
            if SHA.fullmatch(entry):
                refuse(f"--expect {entry}: give SETTING=SHA256 (the old default hash is the legacy setting's: "
                       f"legacy={entry})")
            key, eq, sha = entry.rpartition("=")
            key = key.strip()
            if not eq or not key or (sha and not SHA.fullmatch(sha)):
                refuse(f"--expect {entry!r}: not SETTING=SHA256 (64 lower-case hex digits) or SETTING=")
            out[key] = sha or None
    return out


def verdict(regs, expect):
    """Per setting: its regressions, their distinct sha256, whether they are equal and as expected; and the names
    of the regressions that failed."""
    groups, failed = {}, []
    for name, r in regs.items():
        if r.get("sha256") is None or "error" in r:
            failed.append(name)
            continue
        groups.setdefault(r["setting"], []).append(name)
    settings = {}
    for words, names in groups.items():
        shas = sorted({regs[n]["sha256"] for n in names})
        sname = regs[names[0]]["setting_name"]
        key = next((k for k in (sname, words) if k is not None and k in expect), None)
        expected = expect.get(key) if key else None
        as_expected = None if expected is None else shas == [expected]
        revs = sorted({regs[n].get("core_revision") for n in names} - {None})
        settings[words] = dict(name=sname, core_revisions=revs, regressions=names, sha256=shas,
                               all_equal=len(shas) == 1, expected=expected, as_expected=as_expected)
        if len(shas) > 1 or as_expected is False:
            failed += [n for n in names if len(shas) > 1 or regs[n]["sha256"] != expected]
    return settings, failed


def verdict_lines(regs, settings, expect):
    lines = []
    for words, s in settings.items():
        name = s["name"]
        if name and name.split()[0] == "default" and s.get("core_revisions"):
            name = name.replace("default", "default, " + " and ".join(s["core_revisions"]), 1)
        label = f"{name} ({words})" if name else words
        names = ", ".join(s["regressions"])
        if not s["all_equal"]:
            found = ", ".join(f"{n} {regs[n]['sha256']}" for n in s["regressions"])
            lines.append(f"{label}: sha256 differ: {found}")
        elif s["expected"] is None:
            lines.append(f"{label}: {names}: sha256 {s['sha256'][0]} (no expectation)")
        elif s["as_expected"]:
            lines.append(f"{label}: {names}: sha256 as expected ({s['expected']})")
        else:
            lines.append(f"{label}: {names}: sha256 {s['sha256'][0]} differs from the expected {s['expected']}")
    for n, r in regs.items():
        if r.get("sha256") is None or "error" in r:
            lines.append(f"{n}: no sha256 ({r.get('error') or 'the run recorded none'})")
    known = {k for words, s in settings.items() for k in (words, s["name"]) if k}
    for key in expect:
        if key not in known:
            lines.append(f"note: no regression of the expected setting {key!r} here")
    return lines


def kind(name):
    m = re.search(r"\.layers\.(\d+)\..*?(\w+)_proj\.weight$", name)
    return (m[2], int(m[1])) if m else (name, -1)


def check(path):
    c = json.loads(path.read_text())
    words, name = setting(c.get("core_options"), state_words(c.get("state"), c.get("describe")))
    out = dict(model=c.get("model"), setting=words, setting_name=name, core_revision=revision(c.get("describe")),
               core_options=c.get("core_options"), train=c.get("train"), peak_gpu_gib=c.get("peak_gpu_gib"))
    for k in ("error", "refs_skipped"):
        if c.get(k):
            out[k] = c[k]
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


def tail(path):
    """One tools/tail_mass.py result: per number of probability bits, what the entries stored as zero hold
    and what the stored probability's error is in the gradient at the head's input."""
    r = json.loads(path.read_text())
    out = dict(model=path.stem[len("tail."):], fp_dtype=r.get("fp_dtype"), rows=r.get("rows"),
               vocabulary=r.get("vocabulary"), bits={})
    for k in ("error", "refs_skipped"):                  # refs_skipped: the skip record, bits {}
        if r.get(k):
            out[k] = r[k]
    for b, rec in (r.get("bits") or {}).items():
        out["bits"][b] = dict(zero_entries_share=rec["tail"]["entries_share"], zero_mass_mean=rec["tail"]["mass_mean"],
                              zero_mass_largest=rec["tail"]["mass_largest"],
                              **{part: {k: rec[part][k] for k in ("rel_rows", "coherence", "rel_summed")}
                                 for part in ("tail", "rounding", "both")})
    return out


def tail_table(tails):
    """Markdown: one row per model and number of bits."""
    lines = ["# What a fixed-point probability loses in the loss gradient", "",
             "From tools/tail_mass.py (its docstring defines every column): on the label rows of the training batch, "
             "a probability stored with B fractional bits, rounded to nearest. Zero entries: the vocabulary entries "
             "stored as zero and their probability mass. The three error columns are the image at the head's input of "
             "the stored probability's error: of the zero entries alone, and of all entries (zero entries and the "
             "rounding of the rest). Coherence: 1 when every row errs in the same direction, about 1 / sqrt(rows) when "
             "the rows are unrelated.", "",
             "| model | float model | rows | vocabulary | B | zero entries | their mass, mean (largest row) "
             "| zero entries: error of the row gradients | coherence over rows "
             "| all entries: error of the row gradients | all entries: error of the summed gradient |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, t in tails.items():
        why = "; ".join(str(v) for v in (t.get("refs_skipped") or {}).values())
        if why or t.get("error"):
            vocabulary = f"{t['vocabulary']:,}" if isinstance(t.get("vocabulary"), int) else "n/a"
            what = f"skipped: {why}" if why else f"error: {t['error']}"
            lines.append(f"| {name} | {t.get('fp_dtype')} | {t.get('rows')} | {vocabulary} | {what} |"
                         + " |" * 6)
        for b, r in t["bits"].items():
            lines.append(f"| {name} | {t['fp_dtype']} | {t['rows']} | {t['vocabulary']:,} | {b} | "
                         f"{100 * r['zero_entries_share']:.1f}% | "
                         f"{r['zero_mass_mean']:.2e} ({r['zero_mass_largest']:.2e}) | "
                         f"{r['tail']['rel_rows']:.2e} | {r['tail']['coherence']:.4f} | {r['both']['rel_rows']:.2e} | "
                         f"{r['both']['rel_summed']:.2e} |")
    return "\n".join(lines) + "\n"


def ladder(new_path, ref_path):
    """sha256 of every integer state of a tools/state_ladder.sh run against a recorded run."""
    def shas(path):
        r = json.loads(Path(path).read_text())
        return {run["name"]: run["arms"]["int"].get("sha256") if "int" in run["arms"] else
                ("error: " + run["error"] if "error" in run else None)
                for run in r["runs"] if run["args"].get("arm") == "int" or "int" in run["arms"]}
    new, ref = shas(new_path), shas(ref_path)
    rows = [dict(state=k, recorded=ref.get(k), new=new.get(k),
                 equal=ref.get(k) is not None and ref.get(k) == new.get(k))
            for k in list(ref) + [k for k in new if k not in ref]]
    return dict(rows=rows, all_equal=all(r["equal"] for r in rows))


def finish(failed):
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
        sys.exit(3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", type=Path, nargs="?")
    p.add_argument("--expect", action="append", default=[], metavar="EXPECT")
    p.add_argument("--check", nargs="+", metavar="NAME")
    p.add_argument("--write", action="store_true")
    p.add_argument("--ladder", nargs=2, type=Path, metavar=("NEW", "REF"))
    a = p.parse_args()
    if a.ladder:
        for f in a.ladder:
            if not f.is_file():
                refuse(f"--ladder: no such file {f}")
        lad = ladder(*a.ladder)
        print(json.dumps(lad, indent=1))
        finish([r["state"] for r in lad["rows"] if not r["equal"]])
        return
    if a.dir is None:
        refuse("DIR is required")
    if not a.dir.is_dir():
        refuse(f"no such directory {a.dir}")
    expect = expectations(a.expect)
    if a.check:
        bad = [n for n in a.check if not NAME.fullmatch(n)]
        if bad:
            refuse(f"--check: not a regression name: {bad}")
        if a.write:
            refuse("--check prints a verdict only; --write goes without it")
        regs = {n: read_regression(a.dir / f"regression-{n}" / "results.json") for n in a.check}
        settings, failed = verdict(regs, expect)
        print("\n".join(verdict_lines(regs, settings, expect)))
        finish(failed)
        return
    out, failed = {}, []
    st = a.dir / "selftest.json"
    if st.exists():
        try:
            out["selftest"] = json.loads(st.read_text())
        except json.JSONDecodeError:
            out["selftest"] = "failed (no JSON)"
            failed.append("selftest")
    regs = {f.parent.name[len("regression-"):]: read_regression(f)
            for f in sorted(a.dir.glob("regression-*/results.json"))}
    if regs:
        settings, bad = verdict(regs, expect)
        for name, r in regs.items():
            r["sha256_as_expected"] = settings[r["setting"]]["as_expected"] if r.get("setting") in settings else None
        out["regression"] = regs
        out["regression_settings"] = settings
        failed += [f"regression-{n}" for n in bad]
    checks = {}
    for f in sorted(a.dir.glob("check.*.json")):
        checks[f.stem[len("check."):]] = c = check(f)
        if "error" in c or "refs_skipped" in c:
            failed.append(f.name)
    if checks:
        out["check_core"] = checks
    tails = {}
    for f in sorted(a.dir.glob("tail.*.json")):
        t = tail(f)
        tails[t["model"]] = t
        if "error" in t or "refs_skipped" in t:
            failed.append(f.name)
    if tails:
        out["tail_mass"] = tails
    out["failed"] = failed
    text = json.dumps(out, indent=1)
    print(text)
    if a.write:
        (a.dir / "summary.json").write_text(text + "\n")
        if tails:
            (a.dir / "tail.md").write_text(tail_table(tails))
    finish(failed)


if __name__ == "__main__":
    main()
