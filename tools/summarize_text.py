"""Summary of tools/text_finetune.sh: WORK (with fp/text.fp.json, int/text.int.json, probe.x*/text.fp.json,
codes_compare.json, source.json) -> OUT/summary.md and OUT/summary.json.
Usage: python3 tools/summarize_text.py WORK OUT [MODEL_LABEL]"""
import json
import sys
from pathlib import Path

work, out = Path(sys.argv[1]), Path(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else None
load = lambda p: json.loads(p.read_text()) if p.exists() else None


def small(v, decimals=5, sign=""):
    """v with `decimals` decimals; a non-zero v too small to show a non-zero digit that way gets 3 significant
    digits in scientific notation instead (for example +1.97e-07)."""
    s = f"{v:{sign}.{decimals}f}"
    return f"{v:{sign}.2e}" if v != 0 and not any(c in "123456789" for c in s) else s


def step_rows(pairs):
    """The every-step table's rows (step, float loss, integer loss, difference). Rows whose difference needs
    scientific notation print both losses with one count of decimals, the fewest (5 to 17) at which every such
    row with two different losses shows them differently; the other rows keep 5 decimals."""
    diffs = [small(y - x, sign="+") for _, x, y in pairs]
    tiny = [(x, y) for (_, x, y), dv in zip(pairs, diffs) if "e" in dv]
    wide = 5
    while wide < 17 and any(x != y and f"{x:.{wide}f}" == f"{y:.{wide}f}" for x, y in tiny):
        wide += 1
    return [f"| {st} | {x:.{wide if 'e' in dv else 5}f} | {y:.{wide if 'e' in dv else 5}f} | {dv} |"
            for (st, x, y), dv in zip(pairs, diffs)]

fp, it = load(work / "fp" / "text.fp.json"), load(work / "int" / "text.int.json")
probes = {p.parent.name: load(p) for p in sorted(work.glob("probe.x*/text.fp.json"))}
codes, source = load(work / "codes_compare.json"), load(work / "source.json") or {}
failed = sorted(p.name for p in work.glob("*.failed.log"))
arms = {k: v for k, v in (("float", fp), ("integer", it)) if v}
ref = fp or it
summary = dict(source=source, failed_attempts=failed, probe={}, arms={}, codes=codes)
lines = ["# Whole-model fine-tune on text", ""]
if ref:
    keep = ("model", "train", "matrices", "weights", "extra_bits", "lr_codes", "deadzone_q8", "windows", "window_len",
            "steps", "tokens_per_step", "predicted_per_step", "text_bytes", "text_sha256", "text_tokens",
            "trained_tokens", "heldout_first_token", "torch", "device")
    summary["setup"] = {k: ref[k] for k in keep}
    s = summary["setup"]
    s["model"] = label or s["model"]
    lines += [f"{s['model']}, `--train {s['train']}`: {s['matrices']} matrices, {s['weights']:,} weights. "
              f"Grid Lion, lr_codes {s['lr_codes']}, deadzone_q8 {s['deadzone_q8']}, extra_bits {s['extra_bits']}. "
              f"Batch at step s: windows {s['windows']}(s-1) .. {s['windows']}s-1 of the token stream, "
              f"{s['windows']} x {s['window_len']} tokens ({s['predicted_per_step']} predicted tokens); "
              f"held-out: the last {s['windows']} windows (tokens from {s['heldout_first_token']:,}), never trained. "
              f"Losses are nats per predicted token.", "",
              f"Text: {s['text_bytes']:,} bytes UTF-8, sha256 `{s['text_sha256']}`, {s['text_tokens']:,} tokens "
              f"with BOS; {s['trained_tokens']:,} tokens trained."]
    if source:
        lines += [f"Source: {source.get('source_kind')}, {source.get('source_bytes'):,} bytes, sha256 "
                  f"`{source.get('source_sha256')}`."]
    lines += [""]
if probes:
    lines += ["## Float probe (held-out loss)", "", "| extra_bits | step 0 | step 10 | step 20 |", "|---|---|---|---|"]
    for name, p in probes.items():
        h = {r["step"]: r["loss"] for r in p["heldout"]}
        summary["probe"][p["extra_bits"]] = h
        lines += [f"| {p['extra_bits']} | " + " | ".join(f"{h[k]:.4f}" if k in h else "-" for k in (0, 10, 20)) + " |"]
    ok = [x for x, h in summary["probe"].items() if h.get(10, 9e9) < h[0] and h.get(20, 9e9) < h.get(10, 9e9)]
    summary["probe_passed"] = ok
    lines += ["", "Rule: the smallest extra_bits (largest step) whose held-out loss falls from step 0 to 10 and "
              f"from 10 to 20. Passed: {', '.join(map(str, ok)) or 'none'}; used: {ref['extra_bits'] if ref else '-'}.", ""]
if arms:
    steps = sorted({r["step"] for a in arms.values() for r in a["heldout"]})
    lines += ["## Losses", "", "Training: the step's own batch, before its update (step 0 row: step 1's batch). "
              "Held-out: after that many updates, each arm with its own forward pass.", "",
              "| step | " + " | ".join(f"{k} train | {k} held-out" for k in arms) + " |",
              "|---" * (1 + 2 * len(arms)) + "|"]
    for st in steps:
        cells = []
        for a in arms.values():
            tr = {r["step"]: r["loss"] for r in a["history"]}.get(max(st, 1))
            ho = {r["step"]: r["loss"] for r in a["heldout"]}.get(st)
            cells += [f"{tr:.4f}" if tr is not None else "-", f"{ho:.4f}" if ho is not None else "-"]
        lines += [f"| {st} | " + " | ".join(cells) + " |"]
    lines += ["", "## Cost", "", "| arm | s/step | first step s | tokens/s | peak GPU GiB |", "|---|---|---|---|---|"]
    for k, a in arms.items():
        summary["arms"][k] = {x: a[x] for x in ("train", "windows", "extra_bits", "history", "heldout",
                                                  "seconds_per_step", "first_step_seconds", "tokens_per_second",
                                                  "peak_gpu_gib") if x in a} | ({"sha256": a["sha256"]} if "sha256" in a else {})
        lines += [f"| {k} | {a['seconds_per_step']:.3f} | {a['first_step_seconds']:.3f} | {a['tokens_per_second']:,.0f} "
                  f"| {a['peak_gpu_gib']} |"]
    lines += [""]
    if len(arms) == 2:
        d = [abs(x["loss"] - y["loss"]) for x, y in zip(fp["history"], it["history"])]
        summary["max_abs_train_loss_diff"] = max(d)
        lines += [f"Largest per-step training-loss difference between the arms: {small(max(d))} nats per token.", "",
                  "Every step (training batch loss, nats per predicted token):", "",
                  "| step | float | integer | integer - float |", "|---|---|---|---|"]
        lines += step_rows([(x["step"], x["loss"], y["loss"]) for x, y in zip(fp["history"], it["history"])])
        lines += [""]
    if it:
        lines += [f"Integer run sha256 (master codes): `{it['sha256']}`."]
    lines += [""]
if codes:
    lines += ["## Arm agreement on four matrices (master codes, integer minus float)", "",
              "| matrix | weights | identical | share | largest difference | histogram |", "|---|---|---|---|---|---|"]
    for n, c in codes.items():
        hist = ", ".join(f"{k}: {v:,}" for k, v in sorted(c["diff_histogram"].items(), key=lambda kv: int(kv[0])))
        lines += [f"| {n} | {c['weights']:,} | {c['identical']:,} | {100 * c['share_identical']:.4f}% | "
                  f"{c['max_abs_diff']} | {hist} |"]
    tot, same = sum(c["weights"] for c in codes.values()), sum(c["identical"] for c in codes.values())
    summary["codes_total"] = dict(weights=tot, identical=same, share_identical=same / tot)
    lines += ["", f"All four: {same:,} of {tot:,} identical ({100 * same / tot:.4f}%). The code files were deleted "
              "after the comparison.", ""]
lines += ["Failed attempts (logs kept): " + ", ".join(failed) if failed else
          "No fallback was needed: both arms ran with the batch and selection above.", ""]
out.mkdir(parents=True, exist_ok=True)
(out / "summary.md").write_text("\n".join(lines))
(out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print("\n".join(lines))
