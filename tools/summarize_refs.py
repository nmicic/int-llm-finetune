#!/usr/bin/env python3
"""Summarise the float64 references of tools/check_core.py (--ref-dtype float64) and the value ranges of
tools/probe_ranges.py in one directory: DIR/check.*.json and DIR/probe.*.json.

Per check file: the core options it records, every one written out (grad_bits None as "no gradient bits",
res_frac None as "= frac", norm_rows None as "automatic", a key the record lacks as not recorded) with the flags
that give them (intft/flags.py's words; a record without options: "not recorded", read as before revision 8,
--legacy), so a record with no gradient bits never reads as today's defaults; the core's describe()
(core_revision, loss_probability_fraction_bits), the loss of every reference, the patch checks on the float32
model (a patch intft/floatref.py refused: "not applied" with its reason), the exact float64 reference's patch
(float64_patch), the references the check skipped (one line each, with the reason it recorded, "<part>:
<floatref's message>" for fp64x and fp64xn), and per pair of gradients/logits the largest 1 - cos (computed
without cancellation) and rel_l2 with the tensor, the smallest weighted and plain sign agreements, and the
largest and mean absolute difference of the first-answer logits ("logit max abs diff", "logit mean abs diff");
then rel_l2 per checked tensor (kind and layer) for the pairs of --kind-pairs. Per probe file: its core options
as above, describe()'s two keys, a per-layer table (layers 0, 1, 2, the middle one, the last two, and every layer
that holds a maximum) and the maxima over layers. A record without describe() (a check that stopped before the
integer model) shows them as "-". A copy of this tool reads intft/flags.py next to its folder's parent.

Usage: summarize_refs.py DIR [--kind-pairs int-fp64x,int-fp32,...] [--write]
       (--write: also DIR/summary.md and DIR/summary.json)
Exit status (docs/conventions.md): 0 printed (and written with --write); 1 a file could not be read or
summarised (the traceback names it; nothing is written); 2 refused arguments (argparse).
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

KIND_PAIRS = "int-fp64x,int-fp64,int-fp32,fp32-fp64x,fp64-fp64x,int-fp64xn,fp64x-fp64xn,fp32-fp64xn,fp32h-fp64xn"
KIND_ORDER = ("q", "k", "v", "qkv", "o", "gate", "up", "gate_up", "down")
DESCRIBE_SHOWN = ("core_revision", "loss_probability_fraction_bits")      # of the core's describe()
NONE_MEANS = dict(grad_bits="no gradient bits", res_frac="= frac", norm_rows="automatic")


def g3(x):
    """Three significant digits; a value within 1% of 1 as 1-(1 - x)."""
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


def kind_key(name):
    m = re.search(r"\.layers\.(\d+)\..*?(\w+)_proj\.weight$", name)
    return (int(m[1]), KIND_ORDER.index(m[2]) if m[2] in KIND_ORDER else 99) if m else (-1, 99)


def check(path, kind_pairs):
    c = json.loads(path.read_text())
    out = dict(file=path.name, model=path.name.split(".")[1], train=c.get("train"), core_options=c.get("core_options"),
               refs={k: v.get("loss") for k, v in (c.get("refs") or {}).items()},
               int_loss=(c.get("grad_check") or {}).get("int_loss"), peak_gpu_gib=c.get("peak_gpu_gib"),
               total_seconds=c.get("total_seconds"), grad_seconds=c.get("grad_seconds"),
               ref_seconds={k: v.get("seconds") for k, v in (c.get("refs") or {}).items()})
    for k in ("error", "refs_skipped", "float64_patch"):
        if k in c:
            out[k] = c[k]
    out["describe"] = {k: (c.get("describe") or {}).get(k) for k in DESCRIBE_SHOWN}
    rp, npch = c.get("rotary_patch") or {}, c.get("norm_patch") or {}
    out["rotary_patch"] = dict(covered=rp.get("covered"), rotary_class=rp.get("rotary_class"), reason=rp.get("reason"),
                               table_max_abs_diff_float32=rp.get("table_max_abs_diff_float32"),
                               inv_freq_max_rel_diff_transformers=rp.get("inv_freq_max_rel_diff_transformers"),
                               check_float32_max_abs=(rp.get("check_float32") or {}).get("max_abs_diff"),
                               check_float32_mean_abs=(rp.get("check_float32") or {}).get("mean_abs_diff"))
    out["norm_patch"] = dict(covered=npch.get("covered"), reason=npch.get("reason"), classes=npch.get("classes"),
                             modules=npch.get("modules"), not_patched=npch.get("not_patched"),
                             check_float32_max_abs=(npch.get("check_float32") or {}).get("max_abs_diff"))
    gp, lp = c.get("grad_pairs") or {}, c.get("logit_pairs") or {}
    out["pairs"] = {}
    for pair in list(gp) + [p for p in lp if p not in gp]:
        g, lg = gp.get(pair, {}), lp.get(pair, {})
        out["pairs"][pair] = dict(max_one_minus_cos=g.get("max_one_minus_cos"),
                                  max_one_minus_cos_tensor=short(g.get("max_one_minus_cos_tensor")),
                                  max_rel_l2=g.get("max_rel_l2"), max_rel_l2_tensor=short(g.get("max_rel_l2_tensor")),
                                  min_sign_agree_weighted=g.get("min_sign_agree_weighted"),
                                  min_sign_agree_weighted_tensor=short(g.get("min_sign_agree_weighted_tensor")),
                                  min_sign_agree=g.get("min_sign_agree"),
                                  min_sign_agree_tensor=short(g.get("min_sign_agree_tensor")),
                                  logit_max_abs_diff=lg.get("max_abs_diff"),
                                  logit_mean_abs_diff=lg.get("mean_abs_diff"),
                                  logit_top1=f"{lg['top1_agree']}/{lg['n']}" if lg else None,
                                  logit_mean_kl=lg.get("mean_kl"))
    names = sorted({n for v in gp.values() for n in v.get("tensors", {})}, key=kind_key)
    out["rel_l2_by_tensor"] = {short(n): {p: gp[p]["tensors"][n]["rel_l2"] for p in kind_pairs if p in gp}
                               for n in names}
    return out


def options_line(opts):
    """The core options a record holds, every key written out and None said in words (NONE_MEANS; grad_bits 0 as
    some tools recorded it is None), keys the record lacks named, and the flags that give them (flags.words)."""
    if not opts:
        return "Core options: not recorded (read as before revision 8: flags `--legacy`)."
    o = dict(opts)
    if o.get("grad_bits") == 0:
        o["grad_bits"] = None
    shown = [f"{k} None ({NONE_MEANS[k]})" if v is None and k in NONE_MEANS else f"{k} {v}" for k, v in o.items()]
    lacking = [k for k in flags.KEYS if k not in o]
    if lacking:
        shown.append(f"not recorded: {', '.join(lacking)} (read as before revision 8)")
    try:
        given = f"flags `{' '.join(flags.words(o))}`"
    except ValueError as e:
        given = f"no flags give them ({e})"
    return f"Core options: {', '.join(shown)}; {given}."


def describe_line(d):
    """The describe() keys of DESCRIBE_SHOWN, "-" where not recorded."""
    d = d or {}
    return "Core: " + ", ".join(f"{k} {'-' if d.get(k) is None else d[k]}" for k in DESCRIBE_SHOWN) + "."


def check_md(s, kind_pairs):
    lines = [f"### {s['file']}", "",
             f"{s['model']}, train {s['train']}; peak {s['peak_gpu_gib']} GiB, {s['total_seconds']} s "
             f"(integer gradients {s['grad_seconds']} s; references " +
             ", ".join(f"{k} {v} s" for k, v in s["ref_seconds"].items()) + ")", "",
             options_line(s["core_options"]), "", describe_line(s.get("describe")), "",
             "Losses: " + ", ".join(f"{k} {v!r}" for k, v in s["refs"].items()) + f", int {s['int_loss']!r}", ""]
    rp, npch = s["rotary_patch"], s["norm_patch"]
    if rp.get("covered"):
        lines.append(f"Rotary patch ({rp['rotary_class']}) on the float32 model: logits max |diff| "
                     f"{g3(rp['check_float32_max_abs'])}, mean {g3(rp['check_float32_mean_abs'])}; float32 tables "
                     f"off by up to {g3(rp['table_max_abs_diff_float32'])}; transformers' inv_freq off by up to "
                     f"{g3(rp['inv_freq_max_rel_diff_transformers'])} relative.")
    else:
        lines.append(f"Rotary patch: not applied ({rp.get('reason')}).")
    if npch.get("covered") is False:                # floatref refused it (records before had no "covered")
        lines.append(f"Norm patch: not applied ({npch.get('reason')}).")
    else:
        lines.append(f"Norm patch ({', '.join(npch['classes'] or [])}, {npch['modules']} modules"
                     + (f"; not patched: {', '.join(npch['not_patched'])}" if npch.get("not_patched") else "")
                     + f") on the float32 model: logits max |diff| {g3(npch['check_float32_max_abs'])}.")
    fp = s.get("float64_patch")
    if fp is not None:
        lines.append("Exact float64 reference (intft/floatref.py exact_float64): "
                     + (f"built, attention {fp.get('attention')}." if fp.get("covered")
                        else f"not built ({fp.get('part')}: {fp.get('reason')})."))
    lines.append("")
    if "error" in s:
        lines += [f"**error:** {s['error']}", ""]
    skipped = s.get("refs_skipped") or {}
    if skipped:                     # check_core.py: {reference: reason}; a plain list carries no reasons
        lines += ["Skipped references:", ""]
        lines += [f"- {k}: {why}" for k, why in (skipped.items() if isinstance(skipped, dict)
                                                 else ((k, "no reason recorded") for k in skipped))]
        lines.append("")
    lines += ["| pair | max 1-cos | tensor | max rel_l2 | tensor | min weighted sign agree | tensor | min sign agree "
              "| tensor | logit max abs diff | logit mean abs diff | top-1 |", "|---" * 12 + "|"]
    for pair, v in s["pairs"].items():
        lines.append(f"| {pair} | {g3(v['max_one_minus_cos'])} | {v['max_one_minus_cos_tensor']} | "
                     f"{g3(v['max_rel_l2'])} | {v['max_rel_l2_tensor']} | {g3(v['min_sign_agree_weighted'])} | "
                     f"{v['min_sign_agree_weighted_tensor']} | "
                     f"{g3(v.get('min_sign_agree'))} | {v.get('min_sign_agree_tensor', '-')} | "
                     f"{g3(v['logit_max_abs_diff'])} | {g3(v['logit_mean_abs_diff'])} | {v['logit_top1']} |")
    pairs = [p for p in kind_pairs if any(p in r for r in s["rel_l2_by_tensor"].values())]
    if pairs:
        lines += ["", "rel_l2 per tensor:", "", "| tensor | " + " | ".join(pairs) + " |",
                  "|---" * (len(pairs) + 1) + "|"]
        for n, r in s["rel_l2_by_tensor"].items():
            lines.append(f"| {n} | " + " | ".join(g3(r.get(p)) for p in pairs) + " |")
    return lines + [""]


def probe(path):
    c = json.loads(path.read_text())
    layers, mx = c["layers"], c["maxima"]
    n = len(layers)
    show = {0, 1, 2, n // 2, n - 2, n - 1} | {v["layer"] for v in mx.values() if isinstance(v, dict)}
    rows = []
    for ly in layers:
        if ly["layer"] not in show:
            continue
        b, nm, sh = ly["bits"], ly["norms"], ly["sharpness"]
        rows.append(dict(layer=ly["layer"], hm=b["hm"], u=b["u"], act=b["act"], vh=b["vh"], qh=b["qh"], kh=b["kh"],
                         o=b["o"], p=b["p"], slope=b["slope"], xh_c1=nm["c1"]["xh_bits"], xh_c2=nm["c2"]["xh_bits"],
                         inv_c1=[nm["c1"]["inv_bits_min"], nm["c1"]["inv_bits_max"]],
                         inv_c2=[nm["c2"]["inv_bits_min"], nm["c2"]["inv_bits_max"]],
                         inv_cq=[nm["cq"]["inv_bits_min"], nm["cq"]["inv_bits_max"]] if "cq" in nm else None,
                         inv_ck=[nm["ck"]["inv_bits_min"], nm["ck"]["inv_bits_max"]] if "ck" in nm else None,
                         inv_c1_below=[nm["c1"]["inv_rows_below_16"], nm["c1"]["inv_rows_below_20"]],
                         inv_c2_below=[nm["c2"]["inv_rows_below_16"], nm["c2"]["inv_rows_below_20"]],
                         residual=ly["residual_bits"],
                         sharp=[sh["ge_0.9"], sh["ge_0.99"], sh["ge_0.999"], sh["ge_0.999999"]],
                         sharp_after0=[sh.get(f"ge_{t}_real_after0") for t in ("0.9", "0.99", "0.999", "0.999999")]))
    return dict(file=path.name, model=path.name.split(".")[1], core_options=c["core_options"], layers=n, B=c["B"],
                T=c["T"], token_rows=c["token_rows"], real_tokens=c["real_tokens"], frac=c["constants"]["frac"],
                res_frac=c["constants"]["res_frac"], embedding=c["embedding"], final=c["final"], rows=rows, maxima=mx,
                peak_gpu_gib=c.get("peak_gpu_gib"), seconds=c.get("seconds"),
                describe={k: (c.get("describe") or {}).get(k) for k in DESCRIBE_SHOWN})


def probe_md(s):
    f = s["final"]
    lines = [f"### {s['file']}", "",
             f"{s['model']}, frac {s['frac']}, res_frac {s['res_frac']}; {s['layers']} layers; B*T = {s['token_rows']} "
             f"(T = {s['T']}, {s['real_tokens']} real tokens); embedding residual {s['embedding']['residual_bits']} "
             f"bits; final norm on {f['rows']} answer rows: xh {f['xh_bits']} bits, inv "
             f"{f['inv_bits_min']}..{f['inv_bits_max']} bits, logits {f['logit_bits']} bits (max |z| "
             f"{g3(f['logit_max_abs'])}), vocabulary {f['vocab']}; "
             f"peak {s['peak_gpu_gib']} GiB, {s['seconds']} s", "", options_line(s["core_options"]), "",
             describe_line(s.get("describe")), "",
             "| layer | hm | u | act | vh | qh | kh | o | p | slope | xh c1 | xh c2 | inv c1 | inv c2 | inv cq "
             "| inv ck | c1 rows <16/<20 | c2 rows <16/<20 | residual | p>=0.9 | p>=0.99 | p>=0.999 | p>=0.999999 "
             "| real q>0: p>=0.9 | p>=0.99 | p>=0.999 | p>=0.999999 |",
             "|---" * 27 + "|"]
    mm = lambda v: f"{v[0]}..{v[1]}" if v else "-"
    for r in s["rows"]:
        lines.append(f"| {r['layer']} | {r['hm']} | {r['u']} | {r['act']} | {r['vh']} | {r['qh']} | {r['kh']} | "
                     f"{r['o']} | {r['p']} | {r['slope']} | {r['xh_c1']} | {r['xh_c2']} | {mm(r['inv_c1'])} | "
                     f"{mm(r['inv_c2'])} | "
                     f"{mm(r['inv_cq'])} | {mm(r['inv_ck'])} | {r['inv_c1_below'][0]}/{r['inv_c1_below'][1]} | "
                     f"{r['inv_c2_below'][0]}/{r['inv_c2_below'][1]} | {r['residual']} | "
                     + " | ".join(g3(x) for x in r["sharp"] + r["sharp_after0"]) + " |")
    lines += ["", "Maxima over layers (value @ layer): " + "; ".join(
        f"{k} {g3(v['value'])} @ {v['layer']}" if isinstance(v, dict) else f"{k} {v}"
        for k, v in s["maxima"].items()), ""]
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", type=Path)
    p.add_argument("--kind-pairs", default=KIND_PAIRS)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    kind_pairs = a.kind_pairs.split(",")
    checks = [check(f, kind_pairs) for f in sorted(a.dir.glob("check.*.json"))]
    probes = [probe(f) for f in sorted(a.dir.glob("probe.*.json"))]
    md = [f"# Float64 references and value ranges ({a.dir.name})", ""]
    if checks:
        md += ["## Gradient and logit pairs", "",
               "Pairs are (compared, reference): rel_l2 = |a - b| / |b|, sign agreement weighted by |b|. 1-cos is "
               "|a/|a| - b/|b||^2 / 2 in float64; plain sign agreement: the share of entries with equal signs. Logits: "
               "first answer position of every prompt. fp32h: the float32 model with the head and the loss in float64; "
               "fp64: the double model as transformers runs it (rotary tables and norms in float32); fp64x: exact "
               "rotary tables; fp64xn: exact rotary tables and float64 norms.", ""]
        md += ["| file | pair | max 1-cos | max rel_l2 | tensor | min weighted sign agree | min sign agree "
               "| logit max abs diff | logit mean abs diff |", "|---|---|---|---|---|---|---|---|---|"]
        for s in checks:
            for pair, v in s["pairs"].items():
                md.append(f"| {s['file'][6:-5]} | {pair} | {g3(v['max_one_minus_cos'])} | {g3(v['max_rel_l2'])} | "
                          f"{v['max_rel_l2_tensor']} | {g3(v['min_sign_agree_weighted'])} | "
                          f"{g3(v.get('min_sign_agree'))} | "
                          f"{g3(v['logit_max_abs_diff'])} | {g3(v['logit_mean_abs_diff'])} |")
        md.append("")
        for s in checks:
            md += check_md(s, kind_pairs)
    if probes:
        md += ["## Value ranges (tools/probe_ranges.py)", "",
               "Bits: bit length of the largest |code|. inv: per-row 1/rms with 24 fractional bits, min..max bit "
               "length over rows; 'rows <16/<20': rows whose inv has fewer than 16 / 20 bits (1/rms below 2^-8 / "
               "2^-4). p>=t: share of (batch, head, query) rows whose largest probability is at least t, over all "
               "rows (padding included; "
               "the query-0 rows, 1/T of them, are always 1) and over real tokens after the first.", ""]
        for s in probes:
            md += probe_md(s)
    text = "\n".join(md)
    print(text)
    if a.write:
        (a.dir / "summary.md").write_text(text + "\n")
        (a.dir / "summary.json").write_text(json.dumps(dict(checks=checks, probes=probes), indent=1) + "\n")


if __name__ == "__main__":
    main()
