#!/usr/bin/env python3
"""Compare two tools/check_core.py JSON files: first whether they were made with the same arguments
(tensors, product backend, state, batch rows, float release, core options, the loss arithmetic, prompts per list),
then every number and text of the results (gradients against autograd, first-answer logits, answers). Timing
(every key that is or ends in "seconds"), peak memory, describe(), the core's sha256, the library versions and the
self-test are not compared (peak memory is printed, and the timing keys that differ are listed).

Usage: compare_checks.py NEW.json REF.json [NEW.json REF.json ...] [--out FILE]
prints one JSON object per pair. --out FILE: also writes them, the same text, to FILE (its folder is made): to
FILE.new first, moved to FILE once every pair is compared, so FILE is never left half written and a failed run
leaves an existing FILE as it was (a shell redirect "> FILE" empties FILE before the first pair).

The arguments ("comparable"; those that differ under "argument_differences"):
  core   the core options, read by intft/flags.py's normalise: a file without them, or without some keys
         (written before revision 8), has the values of that time, the first results' arithmetic (frac 16,
         res_frac = frac, grad_bits None, norm rows automatic, attention int64, prefix on); grad_bits 0 and None
         both mean the first results' backward; automatic norm rows are resolved by the core's rule (on unless
         frac and res_frac are both 16);
  loss   describe()'s loss_probability_fraction_bits and loss_gradient_rows_sum_to_zero. A file before revision 8
         has rows_sum_to_zero false and, where the loss used the plain softmax (the first results' forward, or
         no gradient width), describe()'s probability_fraction_bits; its wide loss probabilities had bits that
         were not recorded (null, equal only to another null).
A file whose describe() contradicts its core options (flags.contradictions, e.g. first_results_arithmetic) is not
comparable either; the contradictions are listed. A different core_revision (describe(); absent: before 8) is a
note, as are the references a file records as skipped (check_core.py's refs_skipped).
Exit status (docs/conventions.md): 0 every pair printed (and FILE written); 1 a comparison failed (traceback; the
pairs before it were printed, FILE was not written), or FILE could not be written; 2 refused input before printing
or writing anything: an odd number of files or none, a file that cannot be read as JSON, core options the flags
cannot express, or a --out without FILE, given twice or naming a folder.
"""
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True          # loading intft/flags.py by its path leaves no __pycache__ behind
_spec = importlib.util.spec_from_file_location("flags", Path(__file__).resolve().parent.parent / "intft" / "flags.py")
flags = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(flags)

SKIP = {"build_seconds", "grad_seconds", "generate_seconds", "selftest", "selftest_seconds", "describe",
        "core_options", "peak_gpu_gib", "profile_grad_pass", "model", "cache_shifts", "core_sha256", "versions"}
NOTED = ("error", "refs_skipped")       # printed for both files where either has them


def timing(path):
    """A leaf that holds a duration: its last key is "seconds" or ends in "_seconds"."""
    last = path.rsplit(".", 1)[-1].split("[")[0]
    return last == "seconds" or last.endswith("_seconds")


def recorded(c):
    """The core options as the check file holds them (keys it lacks stay absent), grad_bits 0 read as None."""
    o = dict(c.get("core_options") or {})
    if o.get("grad_bits") == 0:
        o["grad_bits"] = None           # --grad-bits 0 as some tools recorded it: the first results' backward
    return o


def options(c):
    """The core options of a check file, every key explicit (module docstring). Raises ValueError for options the
    flags cannot express."""
    return flags.normalise(recorded(c))


def resolved(o):
    """o with automatic norm rows replaced by the core's choice."""
    rows = (o["frac"] != 16 or o["res_frac"] != 16) if o["norm_rows"] is None else o["norm_rows"]
    return dict(o, norm_rows=rows)


def loss(c, o):
    """The loss arithmetic of a check file: describe()'s keys from revision 8 on, before it the values of that
    time (module docstring)."""
    d = c.get("describe") or {}
    if "loss_gradient_rows_sum_to_zero" in d:
        return dict(probability_fraction_bits=d.get("loss_probability_fraction_bits"),
                    gradient_rows_sum_to_zero=d["loss_gradient_rows_sum_to_zero"])
    o = resolved(o)
    first_forward = (o["frac"], o["res_frac"], o["norm_rows"]) == (16, 16, False)
    plain = first_forward or o["grad_bits"] is None        # the core's wide_head was off
    return dict(probability_fraction_bits=d.get("probability_fraction_bits") if plain else None,
                gradient_rows_sum_to_zero=False)


def arguments(c):
    o = options(c)
    return dict(train=c.get("train"), gemm=c.get("gemm"), state=c.get("state") or "wide",
                batch_rows=c.get("batch_rows") or 0, released_float=bool(c.get("released_float")), core=resolved(o),
                loss=loss(c, o), prompts={k: len(v) for k, v in (c.get("base_fp") or {}).items()})


def revision(c):
    return (c.get("describe") or {}).get("core_revision")


def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{path}.{k}" if path else k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def compare(new_path, ref_path, new, ref):
    an, ar = arguments(new), arguments(ref)
    contra = {side: flags.contradictions(recorded(c), c.get("describe") or {}) for side, c in (("new", new),
                                                                                                 ("ref", ref))}
    contra = {k: v for k, v in contra.items() if v}
    out = dict(new=str(new_path), ref=str(ref_path), comparable=an == ar and not contra,
               peak_gpu_gib=dict(new=new.get("peak_gpu_gib"), ref=ref.get("peak_gpu_gib")))
    if an != ar:
        out["argument_differences"] = {k: dict(new=an[k], ref=ar[k]) for k in an if an[k] != ar[k]}
    if contra:
        out["contradictions"] = contra
    for k in NOTED:
        if k in new or k in ref:
            out[k] = dict(new=new.get(k), ref=ref.get(k))
    if revision(new) != revision(ref):
        out["notes"] = ["core_revision " + ", ".join(f"{'before 8' if v is None else v} {side}"
                                                     for side, v in (("new", revision(new)), ("ref", revision(ref))))]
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


def refuse(message):
    print(f"compare_checks.py: {message}", file=sys.stderr)
    return 2


def split_out(argv):
    """The files of argv and the FILE of its --out (None without one). Raises ValueError for a --out without
    FILE, given twice or naming a folder."""
    files, out, i = [], None, 0
    while i < len(argv):
        if argv[i] != "--out":
            files.append(argv[i])
            i += 1
            continue
        if out is not None:
            raise ValueError("--out given twice")
        if i + 1 == len(argv):
            raise ValueError("--out needs a FILE")
        out, i = Path(argv[i + 1]), i + 2
    if out is not None and out.is_dir():
        raise ValueError(f"--out {out}: a folder, not a file")
    return files, out


def write(out, texts):
    """texts, one per line, to out.new, then moved to out (out.new removed if that fails)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".new")
    try:
        tmp.write_text("".join(t + "\n" for t in texts))
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()


def main(argv):
    try:
        argv, out = split_out(argv)
    except ValueError as error:
        print(__doc__, file=sys.stderr)
        return refuse(str(error))
    if not argv or len(argv) % 2:
        print(__doc__, file=sys.stderr)
        return refuse("expected NEW.json REF.json pairs")
    files = {}
    for path in dict.fromkeys(argv):        # every file read and checked before the first pair is printed
        try:
            files[path] = json.loads(Path(path).read_text())
            if not isinstance(files[path], dict):
                raise ValueError("not a JSON object")
            options(files[path])
        except (OSError, ValueError) as error:
            return refuse(f"{path}: {type(error).__name__}: {error}")
    texts = []
    for i in range(0, len(argv), 2):
        try:
            res = compare(argv[i], argv[i + 1], files[argv[i]], files[argv[i + 1]])
        except Exception:  # noqa: BLE001  (a failed step: the pairs before it were printed)
            traceback.print_exc()
            if out is not None:
                print(f"compare_checks.py: {out} not written", file=sys.stderr)
            return 1
        texts.append(json.dumps(res, indent=1))
        print(texts[-1], flush=True)
    if out is not None:
        try:
            write(out, texts)
        except OSError as error:
            print(f"compare_checks.py: {out} not written: {type(error).__name__}: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
