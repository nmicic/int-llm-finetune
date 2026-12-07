"""Trained tensors saved by finetune.py --save-trained, compared release code by release code with a reference file:
per file, the codes identical to the reference's and differing, and the agreement on the codes that moved (of the
weights whose code changed from the untrained one in the reference or in the other file, the share identical in both).

Release codes: the one rule of docs/conventions.md ("One rule for one thing"), stated here once;
tools/precision_ladder.py imports these functions. A stored master value v of a tensor whose release fraction is F,
trained with E = --extra-bits, is read as its master code m = v * 2^(F+E), a whole number for every weight on the
grid the trainer keeps; then
    E = 0:  release code = m, clamped to [CODE_MIN, CODE_MAX] = [-32768, 32639]
    E > 0:  release code = sign(m) * ((|m| + 2^(E-1)) >> E), clamped the same way
that is, nearest at F bits with ties away from zero, then the clamp: what IntLM.export_state (intft/core.py) does for
the integer arm and finetune.export_grid for the float arm, so both arms' files give the codes their exporters give.
A value off the master grid (v * 2^(F+E) not a whole number; counted as off_grid) is first rounded as
finetune.export_grid rounds it: ties away from zero when E is 0 (intft.grid.to_grid), torch.round when E > 0.
F of every tensor is the fraction intft.grid.snap_tensor gives the untrained checkpoint (--base-model), as finetune.py
uses it; that is why --base-model is required.

--record RESULTS.json (repeatable; e.g. the results.json of each process that saved a file): before any file is
read, every file is matched by its name (NAME.ARM.master.safetensors, NAME made safe as tools/precision_ladder.py
safe makes it) to the run NAME with arm ARM of those records; then, as it is read, each file is checked against the
hash that run's process recorded (tools/precision_ladder.py load_checked: sha256 of the integer arm, sha256_master
of a float arm). Refused: a file that matches no run of the records, or more than one; an --extra-bits other than the
run's recorded extra_bits. Stopped (exit 1): a file whose contents hash otherwise, whose run recorded no hash, or
that holds other tensors than the first file. Either way nothing is written.

Each file is read once: with --record, the codes compared are the ones load_checked computes from the tensors it
hashed (release_code of master_codes, the rule below, at the run's extra_bits, which equals --extra-bits); without
it, file_codes. The files are taken in the order given, and
only the reference's codes and the current file's are held (with --pairs: every file's).

--pairs: every two files are compared, not only each with the reference (tools/run_models.sh F64: the integer arm
and two or three float references of one model). The file names must differ.

Output (JSON on stdout, and in OUT with --json): extra_bits, reference, reference_moved, reference_off_grid; per
other file: weights, identical, differ, identical_share, moved (differs from the untrained code), moved_either,
identical_of_moved, identical_share_of_moved, off_grid; with --record also checked (per file: the record and the
hash key it matched); with --pairs also moved (per file, the reference too: codes that differ from the untrained
ones), moved_any (weights whose code moved in any of the files) and pairs (every two files a and b, in the order
given: weights, identical, differ, moved_either, identical_of_moved, identical_share_of_moved).

Usage: python3 tools/compare_trained.py REF.safetensors OTHER.safetensors [...] --base-model DIR [--extra-bits E]
                                        [--record RESULTS.json ...] [--pairs] [--json OUT]
Exit status: 0 compared; 2 refused (an argument missing or wrong, a file holding other tensors than REF without
--record, a file that is not a run of the --record files, an --extra-bits other than its run's, --pairs with two
files of the same name): nothing written; 1 anything else failed (e.g. a file cannot be read, a file is not the one
its run's process hashed, with --record a file holding other tensors than REF): nothing written.
Importing this file needs no PyTorch (release_code works on Python integers too); comparing needs torch and
safetensors."""
import argparse
import functools
import json
import operator
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CODE_MIN, CODE_MAX = -32768, 32639      # intft.grid's code range, copied: that module imports torch


def release_code(m, extra):
    """The exporter's rule: master code(s) m at F + extra fractional bits -> release code(s) at F bits (nearest, ties
    away from zero, then clamped). m is a Python int or an int64 tensor; the result has the same type."""
    if extra:
        q = (abs(m) + (1 << (extra - 1))) >> extra
        m = q - 2 * q * (m < 0)             # sign(m) * q (q is 0 when m is 0)
    if isinstance(m, int):
        return min(max(m, CODE_MIN), CODE_MAX)
    return m.clamp(CODE_MIN, CODE_MAX)


def master_codes(t, fraction, extra):
    """A stored tensor's master codes v * 2^(F+extra) as int64, rounded as finetune.export_grid rounds (a no-op for
    values on the master grid), and the number of values off that grid."""
    import torch
    from intft.grid import round_half_away
    x = t.double() * 2.0 ** (fraction + extra)
    m = round_half_away(x) if not extra else torch.round(x)
    return m.to(torch.int64), int((x != m).sum())


def release_codes(t, fraction, extra):
    """A stored tensor's release codes (int64) by the exporter's rule, and the number of values off the master grid."""
    m, off = master_codes(t, fraction, extra)
    return release_code(m, extra), off


def base_codes(model_dir, names, device="cuda"):
    """The untrained codes and fractions of the named tensors: each tensor of the checkpoint snapped to the release
    grid as finetune.py snaps it (intft.grid.snap_tensor); codes value * 2^F as int64."""
    import safetensors
    import torch
    from intft.grid import snap_tensor, start_fraction
    base, fracs = {}, {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        with safetensors.safe_open(str(f), framework="pt", device=device) as h:
            keys = set(h.keys())
            for n in names:
                if n in keys and n not in base:
                    t = h.get_tensor(n).float()
                    start = start_fraction(n, t)
                    if start is None:
                        raise SystemExit(f"{model_dir}: {n} is not a trained weight")
                    fracs[n] = snap_tensor(t, start)
                    base[n] = torch.round(t.double() * 2.0 ** fracs[n]).to(torch.int64)   # snapped: exact
                    del t
    missing = [n for n in names if n not in base]
    if missing:
        raise SystemExit(f"{model_dir}: not in the checkpoint: {missing[:4]}")
    return base, fracs


def file_codes(path, fracs, extra):
    """{name: release codes} of one tensor file, and its number of values off the master grid."""
    import safetensors.torch
    st = safetensors.torch.load_file(str(path), device="cuda")
    if set(st) != set(fracs):
        print(f"{path}: holds other tensors than the reference ({len(st)} against {len(fracs)}): refused, nothing "
              "written", file=sys.stderr)
        sys.exit(2)
    codes, off = {}, 0
    for n in sorted(fracs):
        codes[n], k = release_codes(st.pop(n), fracs[n], extra)
        off += k
    return codes, off


def recorded_run(path, records, extra):
    """The run of file `path` in the --record files, as tools/precision_ladder.py load_checked takes it: tensor_file,
    args, arm, rec (the arm's record), name, kind ("int", or the float process's fp_dtype) and process (the record's
    folder name). Refuses (exit 2) a file that matches no run or more than one, and an `extra` other than the run's."""
    from precision_ladder import UNSET, safe
    found = []
    for rec in records:
        try:
            d = json.loads(rec.read_text())
            runs = d.get("runs") or []
        except (OSError, ValueError, AttributeError) as e:
            print(f"--record {rec}: not a results file ({type(e).__name__}: {e}): refused, nothing written",
                  file=sys.stderr)
            sys.exit(2)
        for r in runs:
            for arm, a in ((r.get("arms") or {}).items() if isinstance(r, dict) else ()):
                if a and path.name == f"{safe(str(r.get('name')))}.{arm}.master.safetensors":
                    found.append(dict(tensor_file=path, args=r.get("args") or {}, arm=arm, rec=a, name=r.get("name"),
                                      kind="int" if arm == "int" else d.get("fp_dtype") or "float32",
                                      process=rec.parent.name, record=str(rec)))
    if len(found) != 1:
        what = "no run" if not found else f"{len(found)} runs ({', '.join(r['record'] for r in found)})"
        print(f"{path}: {what} of the --record files saved it (NAME.ARM.master.safetensors): refused, nothing "
              "written", file=sys.stderr)
        sys.exit(2)
    r = found[0]
    e = r["args"].get("extra_bits")
    e = 0 if e in UNSET else int(e)
    if e != extra:
        print(f"{path}: run {r['name']} ({r['record']}) recorded extra_bits {e}, not --extra-bits {extra}: refused, "
              "nothing written", file=sys.stderr)
        sys.exit(2)
    return r


def pairs_record(every, base):
    """--pairs: moved per file, moved_any and pairs of the release codes {file name: {tensor: codes}} of every file
    (in the order given), against the untrained codes base."""
    names = list(every)
    n = sum(t.numel() for t in base.values())
    out = dict(moved={f: sum(int((c[k] != base[k]).sum()) for k in base) for f, c in every.items()},
               moved_any=sum(int(functools.reduce(operator.or_, (c[k] != base[k] for c in every.values())).sum())
                             for k in base), pairs=[])
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            eq = sum(int((every[x][k] == every[y][k]).sum()) for k in base)
            moved = sum(int(((every[x][k] != base[k]) | (every[y][k] != base[k])).sum()) for k in base)
            out["pairs"].append(dict(a=x, b=y, weights=n, identical=eq, differ=n - eq, moved_either=moved,
                                     identical_of_moved=moved - (n - eq),
                                     identical_share_of_moved=(moved - (n - eq)) / moved if moved else None))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("files", nargs="+", type=Path, help="REF.safetensors, then the files compared with it")
    p.add_argument("--base-model", type=Path, required=True, help="the untrained checkpoint: the fraction F of every "
                   "tensor and the untrained codes")
    p.add_argument("--extra-bits", type=int, default=0, help="finetune.py --extra-bits of the runs that wrote the "
                   "files (a master file keeps F + E fractional bits; an exported file: give 0)")
    p.add_argument("--record", type=Path, action="append", default=[], metavar="RESULTS.json",
                   help="a results.json of the processes that saved the files (repeatable): each file is first "
                   "checked against the hash its run recorded there (see the description above)")
    p.add_argument("--pairs", action="store_true", help="also compare every two files with each other, and count the "
                   "codes moved per file and in any file (see the description above)")
    p.add_argument("--json", type=Path, default=None, help="also write the output to this file")
    a = p.parse_args(argv)
    if a.extra_bits < 0:
        p.error(f"--extra-bits {a.extra_bits}: must be 0 or more")
    if a.pairs and len({f.name for f in a.files}) != len(a.files):
        p.error("--pairs: two files of the same name; the output names each file by its name")
    for f in a.files + a.record:
        if not f.is_file():
            p.error(f"{f}: no such file")
    if a.record:
        sys.path.insert(0, str(Path(__file__).resolve().parent))   # tools/precision_ladder.py
        runs = [recorded_run(f, a.record, a.extra_bits) for f in a.files]
    import safetensors
    with safetensors.safe_open(str(a.files[0]), framework="pt", device="cpu") as h:
        names = sorted(h.keys())
    base, fracs = base_codes(a.base_model, names)
    checked = {}

    def codes_of(i):
        """The release codes of file i and its count off the master grid, from one read of the file: with --record,
        those of the tensors load_checked hashed (it stops, exit 1, on a file that hashes otherwise)."""
        if not a.record:
            return file_codes(a.files[i], fracs, a.extra_bits)
        from precision_ladder import load_checked
        r = runs[i]
        codes, off, _, key = load_checked(r, fracs)
        if key is None:
            raise SystemExit(f"{r['tensor_file']}: run {r['name']} of {r['record']} recorded no hash of its "
                             "trained tensors: unchecked, nothing compared or written")
        checked[r["tensor_file"].name] = dict(record=r["record"], key=key)
        print(f"{r['tensor_file']}: hashes as process {r['process']} recorded ({key})", file=sys.stderr)
        return codes, off

    ref, ref_off = codes_of(0)
    out = dict(extra_bits=a.extra_bits, reference=a.files[0].name,
               reference_moved=sum(int((ref[k] != base[k]).sum()) for k in ref), reference_off_grid=ref_off, files={})
    every = {a.files[0].name: ref}                   # --pairs: the codes of every file
    for i, f in enumerate(a.files[1:], 1):
        b, off = codes_of(i)
        if a.pairs:
            every[f.name] = b
        n = sum(t.numel() for t in ref.values())
        eq = sum(int((ref[k] == b[k]).sum()) for k in ref)
        moved = sum(int(((ref[k] != base[k]) | (b[k] != base[k])).sum()) for k in ref)
        out["files"][f.name] = dict(weights=n, identical=eq, differ=n - eq, identical_share=eq / n,
                                    moved=sum(int((b[k] != base[k]).sum()) for k in ref), moved_either=moved,
                                    identical_of_moved=moved - (n - eq),
                                    identical_share_of_moved=(moved - (n - eq)) / moved if moved else None,
                                    off_grid=off)
    if a.pairs:
        out.update(pairs_record(every, base))
    if a.record:
        out["checked"] = checked
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
