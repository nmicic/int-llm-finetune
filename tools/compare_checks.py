#!/usr/bin/env python3
"""Compare two tools/check_core.py JSON files: first whether they were made with the same arguments
(tensors, product backend, state, batch rows, float release, core options, prompts per list), then every
number and text of the results (gradients against autograd, first-answer logits, answers). Timing (every key
that is or ends in "seconds"), peak memory, describe(), the core's sha256, the library versions and the
self-test are not compared (peak memory is printed, and the timing keys that differ are listed).

Usage: compare_checks.py NEW.json REF.json [NEW.json REF.json ...]    prints one JSON object per pair
"""
import json
import sys
from pathlib import Path

SKIP = {"build_seconds", "grad_seconds", "generate_seconds", "selftest", "selftest_seconds", "describe",
        "core_options", "peak_gpu_gib", "profile_grad_pass", "model", "cache_shifts", "core_sha256", "versions"}


def timing(path):
    """A leaf that holds a duration: its last key is "seconds" or ends in "_seconds"."""
    last = path.rsplit(".", 1)[-1].split("[")[0]
    return last == "seconds" or last.endswith("_seconds")
DEFAULT_CORE = dict(frac=16, res_frac=None, norm_rows=None, attn="int64", prefix=True, grad_bits=None)


def arguments(c):
    core = {**DEFAULT_CORE, **(c.get("core_options") or {})}
    rows = core["norm_rows"]
    frac, res = core["frac"], core["res_frac"] if core["res_frac"] is not None else core["frac"]
    core["norm_rows"] = (frac != 16 or res != 16) if rows is None else bool(rows)   # the core's automatic choice
    core["res_frac"] = res
    return dict(train=c.get("train"), gemm=c.get("gemm"), state=c.get("state") or "wide",
                batch_rows=c.get("batch_rows") or 0, released_float=bool(c.get("released_float")), core=core,
                prompts={k: len(v) for k, v in (c.get("base_fp") or {}).items()})          # the data file's lists


def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{path}.{k}" if path else k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def compare(new_path, ref_path):
    new, ref = json.loads(Path(new_path).read_text()), json.loads(Path(ref_path).read_text())
    an, ar = arguments(new), arguments(ref)
    out = dict(new=str(new_path), ref=str(ref_path), comparable=an == ar,
               peak_gpu_gib=dict(new=new.get("peak_gpu_gib"), ref=ref.get("peak_gpu_gib")))
    if an != ar:
        out["argument_differences"] = {k: dict(new=an[k], ref=ar[k]) for k in an if an[k] != ar[k]}
    for k in ("error",):
        if k in new or k in ref:
            out[k] = dict(new=new.get(k), ref=ref.get(k))
    ln = dict(leaves({k: v for k, v in new.items() if k not in SKIP}))
    lr = dict(leaves({k: v for k, v in ref.items() if k not in SKIP}))
    times = sorted(p for p in set(ln) & set(lr) if timing(p))
    common = sorted(p for p in set(ln) & set(lr) if not timing(p))
    diff = [p for p in common if ln[p] != lr[p]]
    out.update(values_compared=len(common), values_differing=len(diff), identical=not diff and bool(common),
               timing_differing=[p for p in times if ln[p] != lr[p]],
               only_new=sorted(set(ln) - set(lr))[:20], only_ref=sorted(set(lr) - set(ln))[:20],
               first_differences=[dict(path=p, new=ln[p], ref=lr[p]) for p in diff[:12]])
    return out


def main():
    args = sys.argv[1:]
    if not args or len(args) % 2:
        sys.exit(__doc__)
    for i in range(0, len(args), 2):
        print(json.dumps(compare(args[i], args[i + 1]), indent=1))


if __name__ == "__main__":
    main()
