"""Compare the runs of tools/state_ladder.sh, or only check trained tensor files against their training's hashes.

Usage:
  python3 tools/state_ladder.py RESULTS.json TRAINED_DIR OUT_DIR --model HF_DIR
      per integer state of the sweep: the step-0 gradient against autograd, the trained release codes against the
      wide state S0 and against the float arm, whether every answer equals S0's, seconds per step and peak GPU
      memory. A state passes when its answers equal S0's on every list and at least 99.99% of its release codes
      equal S0's. Writes OUT_DIR/summary.md and OUT_DIR/summary.json, after every master file was checked.
  python3 tools/state_ladder.py --check RESULTS.json TRAINED_DIR --model HF_DIR
      check only (tools/release_check.sh): the master and the exported file of every arm of every run in
      RESULTS.json; writes nothing.
Arguments: RESULTS.json  the finetune.py record of the runs (run name, args.extra_bits, tensors, the recorded
  hashes); TRAINED_DIR  where finetune.py --save-trained wrote NAME.ARM.KIND.safetensors (NAME with every character
  outside [A-Za-z0-9_.-] as _); HF_DIR  the untrained model: each trained tensor's release fraction F
  (compare_trained.base_codes, as finetune.py snaps it).

Every tensor file read is first checked against the hash its training recorded in RESULTS.json; a file that
differs, a missing file or a hash that was not recorded stops the tool before anything is written. The rule is
tools/precision_ladder.py's load_run / load_checked, reproduced here (not imported: that module is a whole tool),
on tools/compare_trained.py's functions:
  master file, integer arm   arms.int.sha256: names plus the master codes m at F + extra bits as int32, m from
                             compare_trained.master_codes (IntLM.sha256);
  master file, float arm     arms.fp.sha256_master: names plus the stored values as float32 (finetune.state_sha);
  exported file, either arm  compare.exported_sha256.ARM: names plus the stored values as float32
                             (finetune.state_sha); finetune.py records it with --arm both only.
Names are hashed in sorted order; the extra bits are the run's args.extra_bits (None, "None" or "" read as 0).
Release codes are the exporter's rule with each tensor's fraction and the run's extra bits:
compare_trained.release_code of the master codes, for either arm.
Exit status: 0 done (comparison: every state passed, no run of the sweep failed); 1 a step failed (an exception,
or no integer S0 to compare with); 2 refused (bad arguments, a record that is not a finetune.py record, a missing
tensor file, a file with other tensors than the run's, a hash not recorded or different): nothing written; 3
written, but a state failed its bar or a run of the sweep failed (both named on the last line of stderr).
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # tools/compare_trained.py: the release-code rule
from compare_trained import base_codes, master_codes, release_code  # noqa: E402  (imports no torch)

PASS = 0.9999
UNSET = (None, "None", "")          # tools/precision_ladder.py's: an extra_bits that was not given


class Refused(Exception):
    """A file or record that cannot be read as this run's: exit status 2, nothing written."""


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def extra_bits(run):
    e = (run.get("args") or {}).get("extra_bits")
    return 0 if e in UNSET else int(e)


def recorded_hash(run, arm, kind):
    """(record key, recorded hash or None) of one trained file of a run."""
    if kind == "exported":
        return f"compare.exported_sha256.{arm}", ((run.get("compare") or {}).get("exported_sha256") or {}).get(arm)
    key = "sha256" if arm == "int" else "sha256_master"
    return f"arms.{arm}.{key}", (run.get("arms", {}).get(arm) or {}).get(key)


def trained_file(trained, run, arm, kind):
    return Path(trained) / f"{safe(run['name'])}.{arm}.{kind}.safetensors"


def load_checked(path, run, arm, kind, fracs):
    """One trained file, checked against its recorded hash: {name: release codes (int64)} by the exporter's rule
    with the run's extra bits. Raises Refused when the hash is not recorded, the file is missing, holds other
    tensors or hashes otherwise."""
    key, want = recorded_hash(run, arm, kind)
    if want is None:
        raise Refused(f"{path}: {key} is not recorded for run {run['name']}, so the file cannot be checked")
    if not Path(path).is_file():
        raise Refused(f"{path}: no such file (run {run['name']}, {arm} arm, {kind})")
    import safetensors.torch
    import torch
    extra = extra_bits(run)
    st = safetensors.torch.load_file(str(path), device="cuda")
    if set(st) != set(fracs):
        raise Refused(f"{path}: holds other tensors than run {run['name']} trained ({len(st)} against {len(fracs)})")
    codes, h = {}, hashlib.sha256()
    for n in sorted(fracs):
        t = st.pop(n)
        m, _ = master_codes(t, fracs[n], extra)
        codes[n] = release_code(m, extra)
        h.update(n.encode())
        if arm == "int" and kind == "master":
            h.update(m.to(torch.int32).cpu().numpy().tobytes())
        else:
            h.update(t.float().cpu().numpy().tobytes())
        del t, m
    if h.hexdigest() != want:
        raise Refused(f"{path}: its contents hash to {h.hexdigest()}, but {key} of run {run['name']} is {want}: the "
                      "file is not this run's. Stopped: nothing written, nothing deleted")
    return codes


def finished(runs):
    """The runs that trained (have arms, no error)."""
    return [r for r in runs if r.get("arms") and "error" not in r]


def names_of(runs):
    """The trained tensor names of the record; Refused when the finished runs trained different tensors."""
    sets = {tuple(sorted(r.get("tensors") or ())) for r in finished(runs)}
    if len(sets) != 1 or not next(iter(sets)):
        raise Refused(f"the finished runs record {len(sets)} different sets of trained tensors (one expected)")
    return list(sets.pop())


def same(a, b):
    n = sum(t.numel() for t in a.values())
    eq = sum(int((a[k] == b[k]).sum()) for k in a)
    return eq, n


def fmt(v, spec, scale=1, suffix=""):
    return "n/a" if v is None else f"{scale * v:{spec}}{suffix}"


def compare(res, trained, fracs):
    """Rows of the comparison (every master file checked first), the narrowest passing state, the failed runs and
    the float arm's record."""
    runs = finished(res["runs"])
    failed = [r["name"] for r in res["runs"] if r not in runs]
    s0 = next((r for r in runs if r["name"] == "S0" and "int" in r["arms"]), None)
    if s0 is None:
        raise SystemExit("state_ladder.py: no finished integer run S0 in the record: nothing to compare with")
    fp_run = next((r for r in runs if "fp" in r["arms"]), None)
    loaded = {(r["name"], arm): load_checked(trained_file(trained, r, arm, "master"), r, arm, "master", fracs)
              for r in runs for arm in r["arms"]}
    ref = loaded[("S0", "int")]
    fp = loaded[(fp_run["name"], "fp")] if fp_run else None
    ref_texts = s0["arms"]["int"]["history"][-1]["texts"]
    rows = []
    for r in runs:
        if "int" not in r["arms"]:
            continue
        a = r["arms"]["int"]
        eq, n = same(loaded[(r["name"], "int")], ref)
        feq = same(loaded[(r["name"], "int")], fp)[0] if fp else None
        texts = a["history"][-1]["texts"]
        diff_lists = [k for k in ref_texts if texts.get(k) != ref_texts[k]]
        gc = a.get("grad_check") or {}
        cos = [v["cos"] for v in gc.get("tensors", {}).values()]
        sg = [v["sign_agree"] for v in gc.get("tensors", {}).values()]
        final = a["history"][-1]
        rows.append(dict(state=r["name"], bits=a["describe"]["state_bits"], extra_bits=extra_bits(r),
                         min_cos=min(cos) if cos else None, min_sign_agree=min(sg) if sg else None, codes=n,
                         same_as_S0=eq, differ_from_S0=n - eq, share_same_as_S0=eq / n, same_as_fp=feq,
                         share_same_as_fp=feq / n if fp else None, answers_equal_S0=not diff_lists,
                         lists_differing=diff_lists, edit_train=final.get("edit_train"),
                         edit_heldout=final.get("edit_heldout"), control_same=final.get("control_same"),
                         sha256=a["sha256"], seconds_per_step=round(a["seconds_per_step"], 4),
                         peak_gpu_gib=a.get("peak_gpu_gib"), passes=not diff_lists and eq / n >= PASS))
    passing = [r for r in rows if r["passes"]]
    narrowest = min(passing, key=lambda r: sum(r["bits"].values()))["state"] if passing else None
    return rows, narrowest, failed, (fp_run or {}).get("arms", {}).get("fp")


def markdown(rows, narrowest, failed, fp_arm):
    lines = ["# Narrow integer training state", "",
             "TinyLlama, the first recipe (mlp@17, deadzone 4096, 12 steps, Lion betas, int8 products), integer arm "
             "once per state. Release codes (the exporter's rule with each tensor's fraction and the run's extra "
             "bits) are compared with the wide state S0 and with the float arm. A state passes when its answers "
             "equal S0's on every list and at least 99.99% of its codes equal S0's. n/a: not recorded (no "
             "--grad-check, or no float arm).", "",
             "| state | bits (act, delta, grad, mom) | step-0 min cos | min sign agree | same as S0 | differ "
             "| same as float | answers = S0 | edits | s/step | peak GiB | passes |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b = r["bits"]
        answers = "yes" if r["answers_equal_S0"] else "no: " + ", ".join(r["lists_differing"])
        lines.append(f"| {r['state']} | {b['act']}, {b['delta']}, {b['grad']}, {b['mom']} | "
                     f"{fmt(r['min_cos'], '.6f')} | {fmt(r['min_sign_agree'], '.4f')} | "
                     f"{fmt(r['share_same_as_S0'], '.4f', 100, '%')} | {r['differ_from_S0']:,} | "
                     f"{fmt(r['share_same_as_fp'], '.4f', 100, '%')} | {answers} | "
                     f"{r['edit_train']}/6, {r['edit_heldout']}/5 | {r['seconds_per_step']} | {r['peak_gpu_gib']} | "
                     f"{'yes' if r['passes'] else 'no'} |")
    if fp_arm:
        lines += ["", f"Float arm: {fp_arm['seconds_per_step']:.3f} s/step, {fp_arm['peak_gpu_gib']} GiB."]
    if failed:
        lines += ["", f"Failed runs of the sweep (not compared): {', '.join(failed)}."]
    lines += ["", f"Narrowest passing state: {narrowest or 'none'}.", ""]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("results", type=Path)
    p.add_argument("trained", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args(argv)
    if a.check == (a.out is not None):
        p.error("give OUT_DIR for the comparison, or --check without it")
    try:
        res = json.loads(a.results.read_text())
        names = names_of(res["runs"])
    except (OSError, ValueError, KeyError, TypeError, Refused) as e:
        print(f"state_ladder.py: {a.results}: not a finetune.py record of trained runs ({type(e).__name__}: {e}); "
              "nothing written", file=sys.stderr)
        return 2
    try:
        fracs = base_codes(a.model, names)[1]
        if a.check:
            checked = []
            for r in finished(res["runs"]):
                for arm in r["arms"]:
                    for kind in ("master", "exported"):
                        load_checked(trained_file(a.trained, r, arm, kind), r, arm, kind, fracs)
                        checked.append(f"{safe(r['name'])}.{arm}.{kind}")
            print(f"state_ladder.py: {len(checked)} files match the hashes of {a.results}: {', '.join(checked)}")
            return 0
        rows, narrowest, failed, fp_arm = compare(res, a.trained, fracs)
    except Refused as e:
        print(f"state_ladder.py: {e}; nothing written", file=sys.stderr)
        return 2
    text = markdown(rows, narrowest, failed, fp_arm)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.md").write_text(text)
    (a.out / "summary.json").write_text(json.dumps(dict(rows=rows, narrowest_passing=narrowest, failed_runs=failed),
                                                   indent=1) + "\n")
    print(text)
    below = [r["state"] for r in rows if not r["passes"]]
    if below or failed:
        why = [f"below the bar: {', '.join(below)}"] if below else []
        why += [f"failed runs: {', '.join(failed)}"] if failed else []
        print(f"state_ladder.py: written, but {'; '.join(why)}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
