"""Compare the runs of tools/precision_ladder.sh. Reads OUT/exit_codes.txt (the processes of this ladder: the
sweep and every float64 arm), OUT/PROCESS/results.json of those processes only, OUT/sweep.txt,
OUT/source_sha256.txt, and the trained master tensors in WORK (NAME.ARM.master.safetensors, finetune.py
--save-trained). Per run: kind (float32, float64, float64x or
int), core options (with --state when it narrows the integer state; records without "state" in args: the entries
of describe.state_bits narrower than 64 bits), loss and full loss at every step, final loss, answer scores on
every list, seconds per step, peak GPU memory, the trainer's own hash (integer runs: sha256; float arms:
sha256_master), the codes sha256, and for the gated loss the end step, the confirmation and the active tokens per
step with the first step where they differ from REF's.

Codes are value * 2^F with F the fraction finetune.py uses for the tensor (the untrained checkpoint snapped
as intft.grid.snap_tensor snaps it). Against REF and against the float32 arm, as tools/compare_trained.py
--base-model counts them: codes differing; moved in either (differing from the untrained code in this run
or in the other); identical share of moved ((moved in either - differing) / moved in either); the largest
|code difference|; and whether every answer equals REF's on every list. When REF is missing, failed or has
no tensors, REF falls back to the float32 arm and the summary says so.

Tensor files are found by run name and arm only, so every file is checked before it is used: its contents are
hashed as its training process hashed them (integer arm: names plus the codes value * 2^(F + extra_bits) as int32,
IntLM.sha256 in intft/core.py; float arm: names plus the values as float32, sha256_master in finetune.py) and
compared with the hash that process recorded in results.json. On a difference (a file of another ladder or
another run of the same name) the script stops before it writes or deletes anything. The codes sha256 is one
function for every run, whatever its arm: names plus the codes value * 2^F (rounded to nearest) as int32,
IntLM.sha256's definition (the integer arm's own sha256 when extra_bits is 0), so runs with identical trained codes
show identical hashes. summary.md shows it as the column "codes sha256"; the trainer's hashes stay in summary.json
under their recorded names. A summary without codes hashes (written before they existed) shows the trainer's
hashes in that column, labelled as such.

A training process that exited non-zero is named in the summary with its exit code, and a row without trained
tensors says why. The Recipe line leaves tau_keep out when tau_edit is not set (no gated loss). When
OUT/source_sha256.txt holds a second block (the sources hashed again after the last training process, appended
by the train phase only when they changed), the summary says so in bold and lists the files that changed (no
"warn" in the text: tools/precision_ladder.sh drops lines with it from compare.log).

--previous: the summary.json of an earlier ladder (e.g. another core revision); its "differ from REF" count
is shown next to this ladder's for every run of the same name.

Writes OUT/summary.md and OUT/summary.json, then deletes the tensor files it loaded (this ladder's runs, nothing
else in WORK) and WORK when it is then empty; when nothing could be compared (neither REF nor the float32 arm has
tensors) it deletes nothing (--keep: never delete). The comparison never replaces one it cannot redo: when
OUT/summary.json already holds a code comparison of a run that has no tensor file in WORK now (a finished ladder:
its tensors were deleted after the comparison), it stops without writing anything.

--render (no WORK, no checkpoint, no PyTorch): re-reads the per-process results and writes summary.md and
summary.json again, with every tensor-derived field carried over unchanged from the existing OUT/summary.json
(REF, the float32 arm, the fractions, the comparisons with REF and fp32, moved and off-grid counts, codes hashes
where present, the notes on missing tensors); the summary says that those fields are carried over from the
comparison made when the tensors existed. Without --previous the previous ladder's column is carried over too.
Usage: python3 tools/precision_ladder.py --out OUT --work WORK --model DIR [--label NAME] [--ref fp64x]
                                         [--fp32 fp32] [--previous SUMMARY.json] [--keep]
       python3 tools/precision_ladder.py --render --out OUT [--label NAME] [--previous SUMMARY.json]"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TORCH_MISSING = None
try:                                # the comparison needs PyTorch; --render reads JSON only (also without it)
    import safetensors  # noqa: E402
    import safetensors.torch  # noqa: E402
    import torch  # noqa: E402

    from intft.grid import snap_tensor, start_fraction  # noqa: E402
except ModuleNotFoundError as error:
    torch, TORCH_MISSING = None, error

TRAIN_KEYS = {"step", "loss", "full_loss", "moved", "clamped", "seconds", "cache_shifts", "active", "codes_changed",
              "own_active", "gate_disagree"}
SCORES = (("edit_train", "edit_train"), ("edit_heldout", "edit_heldout"), ("preserve_same", "preserve_train"),
          ("control_same", "control_heldout"))
RECIPE = ("data", "train", "steps", "lr_codes", "extra_bits", "deadzone_q8", "betas", "tau_edit", "tau_keep",
          "state", "batch_rows", "gemm", "eval_every", "seed")
UNSET = (None, "None", "")
# what only the trained tensors give: carried over unchanged by --render
TENSOR_ROW_FIELDS = ("off_grid_weights", "moved", "weights", "codes_sha256", "tensor_file_checked", "vs_ref",
                     "vs_fp32", "tensors", "tensors_note")
TENSOR_TOP_FIELDS = ("ref", "ref_requested", "ref_note", "fp32", "fractions")
CARRIED_NOTE = ("re-rendered with --render from the per-process results: REF, the float32 arm, the fractions, the "
                "comparisons with REF and fp32 (differ, moved in either, identical share of moved, max abs diff), "
                "the moved and off-grid counts and the codes hashes (where present) are carried over unchanged from "
                "the comparison made when the trained tensors existed")


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def sweep_names(path):
    names = []
    if path.exists():
        for ln in path.read_text().splitlines():
            m = re.search(r"--name\s+(\S+)", ln.split("#")[0])
            if m:
                names.append(m.group(1))
    return names


def log_tail(out, proc, n=40):
    f = out / f"{proc}.log"
    return f.read_text().splitlines()[-n:] if f.exists() else []


def run_state(args, rec):
    """An integer run's narrow state as finetune.py --state writes it ('' for the full 64-bit state). Records
    without "state" in args: the entries of the integer arm's describe.state_bits narrower than 64 bits."""
    if "state" in args:
        return "" if args["state"] in UNSET else args["state"]
    bits = (rec.get("describe") or {}).get("state_bits") or {}
    return ",".join(f"{k}={v}" for k, v in bits.items() if v < 64)


def collect(out):
    """Every run of every process, in the order: float64 processes (exit_codes.txt), then the sweep lines;
    failed or missing runs carry `failed` with the error or the log's last lines."""
    codes = {}
    ec = out / "exit_codes.txt"
    if ec.exists():
        for ln in ec.read_text().splitlines():
            if ln.strip():
                proc, status = ln.split()
                codes[proc] = int(status)
    order = [p for p in codes if p != "sweep"] + sweep_names(out / "sweep.txt")
    found = {}
    for proc in codes:                      # only this ladder's processes: no stale folder is mixed in
        f = out / proc / "results.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        dtype = d.get("fp_dtype", "float32")
        for r in d["runs"]:
            args = r.get("args") or {}
            if r.get("error") or not r["arms"]:
                found[r["name"]] = dict(name=r["name"], process=proc, failed=r.get("error") or "no arm finished",
                                        args=args)
                continue
            arm, a = next(iter(r["arms"].items()))
            found[r["name"]] = dict(name=r["name"], process=proc, arm=arm, kind="int" if arm == "int" else dtype,
                                    rec=a, args=args, fp_patch=d.get("float64x"),
                                    state=run_state(args, a) if arm == "int" else "")
    runs = []
    for name in order + [n for n in found if n not in order]:
        if name in found:
            runs.append(found[name])
        else:
            proc = name if name in codes else "sweep"
            runs.append(dict(name=name, process=proc, failed=f"no result (process {proc} exit {codes.get(proc)})",
                             log_tail=log_tail(out, proc)))
    for r in runs:
        if r.get("failed") and "log_tail" not in r:
            r["log_tail"] = log_tail(out, r["process"])
    return runs, codes


def base_codes(model_dir, names):
    """Untrained codes and fractions: each named tensor of the checkpoint snapped as finetune.py snaps it."""
    base, fracs = {}, {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        with safetensors.safe_open(str(f), framework="pt", device="cuda") as h:
            keys = set(h.keys())
            for n in names:
                if n in keys and n not in base:
                    t = h.get_tensor(n).float()
                    start = start_fraction(n, t)
                    if start is None:
                        raise SystemExit(f"{n} is not a trained weight")
                    fracs[n] = snap_tensor(t, start)
                    base[n] = torch.round(t.double() * 2.0 ** fracs[n]).to(torch.int64)
                    del t
    missing = [n for n in names if n not in base]
    if missing:
        raise SystemExit(f"--model: not in the checkpoint: {missing[:4]}")
    return base, fracs


def load_run(path, fracs, arm, extra_bits):
    """One tensor file: its codes value * 2^F (int64), the number of weights off that grid, the codes sha256 and
    the hash its training process computed of these contents, recomputed (integer arm: IntLM.sha256, names plus
    the codes at F + extra_bits as int32; float arm: finetune.py's sha256_master, names plus float32 values)."""
    st = safetensors.torch.load_file(str(path), device="cuda")
    if set(st) != set(fracs):
        raise SystemExit(f"{path}: holds other tensors than this ladder's runs ({len(st)} against {len(fracs)})")
    codes, off = {}, 0
    h_codes, h_file = hashlib.sha256(), hashlib.sha256()
    for n in sorted(fracs):
        t = st.pop(n)
        v = t.double() * 2.0 ** fracs[n]
        c = torch.round(v)
        off += int((v != c).sum())
        codes[n] = c.to(torch.int64)
        h_codes.update(n.encode())
        h_codes.update(codes[n].to(torch.int32).cpu().numpy().tobytes())
        h_file.update(n.encode())
        if arm == "int":
            k = codes[n] if not extra_bits else torch.round(t.double() * 2.0 ** (fracs[n] + extra_bits))
            h_file.update(k.to(torch.int32).cpu().numpy().tobytes())
        else:
            h_file.update(t.float().cpu().numpy().tobytes())
        del t, v, c
    return codes, off, h_codes.hexdigest(), h_file.hexdigest()


def load_checked(r, fracs):
    """load_run, then the check against the hash r's process recorded: stop on a difference (nothing written or
    deleted yet). Returns codes, off-grid count, codes sha256 and the recorded key that matched (None: the record
    holds no hash, the file is unchecked)."""
    extra = r["args"].get("extra_bits") if r["arm"] == "int" else None
    extra = 0 if extra in UNSET else int(extra)
    codes, off, codes_sha, file_sha = load_run(r["tensor_file"], fracs, r["arm"], extra)
    key = "sha256" if r["arm"] == "int" else "sha256_master"
    want = r["rec"].get(key)
    if want is not None and want != file_sha:
        raise SystemExit(f"{r['tensor_file']}: its contents hash to {file_sha}, but process {r['process']} recorded "
                         f"{key} {want} for run {r['name']}: the file is not this run's (another ladder's tensors in "
                         "WORK?). Stopped: nothing written, nothing deleted")
    return codes, off, codes_sha, key if want is not None else None


def compare(a, b, base):
    weights = differ = either = 0
    biggest = 0
    for n in a:
        d = (a[n] - b[n]).abs()
        weights += d.numel()
        differ += int((d != 0).sum())
        biggest = max(biggest, int(d.max()))
        either += int(((a[n] != base[n]) | (b[n] != base[n])).sum())
    return dict(weights=weights, differ=differ, moved_either=either, identical_of_moved=either - differ,
                identical_share_of_moved=(either - differ) / either if either else None, max_abs_diff=biggest)


def compare_tensors(a, runs, by, old, exit_codes):
    """The comparison: find, check and compare this ladder's tensor files. Returns the top-level fields, the
    tensor fields of every row and the files loaded."""
    work = a.work
    for r in runs:
        if not r.get("failed"):
            f = work / f"{safe(r['name'])}.{r['arm']}.master.safetensors"
            r["tensor_file"] = f if f.exists() else None
    compared = [r["name"] for r in (old or {}).get("rows", []) if r.get("vs_ref") or r.get("vs_fp32")]
    gone = [n for n in compared if not (by.get(n) or {}).get("tensor_file")]
    if gone:
        raise SystemExit(f"{a.out}/summary.json holds the code comparison of {', '.join(gone)}, made when the trained "
                         f"tensors existed, and {work} has no tensor file of {'it' if len(gone) == 1 else 'them'} now: "
                         "stopped, nothing written (a new comparison would lose it). To write the summary again from "
                         "the results with that comparison carried over: --render (tools/precision_ladder.sh: "
                         "PHASES=render)")
    ok = [r for r in runs if not r.get("failed") and r["tensor_file"]]
    ref_name, ref_note = a.ref, None
    if a.ref not in by or by[a.ref].get("failed") or not by[a.ref].get("tensor_file"):
        why = "not run" if a.ref not in by else by[a.ref].get("failed") or "no trained tensors"
        ref_name, ref_note = a.fp32, f"REF {a.ref} unavailable ({why}); compared with {a.fp32} instead"
        if a.fp32 not in by or not by[a.fp32].get("tensor_file"):
            ref_name, ref_note = None, f"REF {a.ref} and {a.fp32} unavailable ({why}); no code comparison"
    fp_name = a.fp32 if a.fp32 in by and by[a.fp32].get("tensor_file") else None

    names = None
    if ok:
        with safetensors.safe_open(str(ok[0]["tensor_file"]), framework="pt", device="cpu") as h:
            names = sorted(h.keys())
    base, fracs = base_codes(a.model, names) if names else ({}, {})
    held = {}                               # REF and fp32 stay loaded for the comparisons
    for n in (ref_name, fp_name):
        if n and n not in held:
            held[n] = load_checked(by[n], fracs)
    ref_codes = held[ref_name][0] if ref_name else None
    fp_codes = held[fp_name][0] if fp_name else None
    fields, files = {}, []
    for r in runs:
        if r.get("failed"):
            continue
        f = {}
        if r.get("tensor_file") and base:
            c, off, codes_sha, checked = held.get(r["name"]) or load_checked(r, fracs)
            f.update(off_grid_weights=off, moved=sum(int((c[n] != base[n]).sum()) for n in c),
                     weights=sum(t.numel() for t in c.values()), codes_sha256=codes_sha, tensor_file_checked=checked)
            if ref_codes is not None:
                f["vs_ref"] = compare(c, ref_codes, base)
            if fp_codes is not None:
                f["vs_fp32"] = compare(c, fp_codes, base)
            files.append(r["tensor_file"])
            del c
            torch.cuda.empty_cache()
        else:
            f.update(tensors="missing", tensors_note=f"no tensor file {safe(r['name'])}.{r['arm']}.master.safetensors "
                                                     f"in WORK (process {r['process']} exit "
                                                     f"{exit_codes.get(r['process'])})")
        fields[r["name"]] = f
    top = dict(ref=ref_name, ref_requested=a.ref, ref_note=ref_note, fp32=fp_name, fractions=fracs)
    return top, fields, files


def final_eval(rec):
    h = rec["history"]
    return h[-1] if h and "texts" in h[-1] else None


def scores(row):
    if row is None:
        return None
    t = row["texts"]
    out = {k: dict(n=row[k], of=len(t[lst])) for k, lst in SCORES if k in row and lst in t}
    if "control_facts" in row:
        out["control_facts"] = dict(n=row["control_facts"], of=row.get("control_facts_applicable"))
    for k, v in row.items():
        if k not in TRAIN_KEYS and k not in out and isinstance(v, (int, float)) and not isinstance(v, bool) \
                and not k.startswith("control_facts"):
            out[k] = dict(n=v, of=len(t[k]) if k in t else None)
    return out


def sources(out):
    """{path: sha256} from OUT/source_sha256.txt (sha256sum output, written by the train phase before the first
    process), and the block the train phase appends after a '#' line when the sources changed before the last
    process ended: ({path: sha256} of that block, its note), or ({}, None)."""
    f = out / "source_sha256.txt"
    if not f.exists():
        return {}, {}, None
    blocks, notes = [{}], []
    for ln in f.read_text().splitlines():
        if ln.startswith("#"):
            blocks.append({})
            notes.append(ln.lstrip("# ").strip())
        elif len(ln.split()) == 2:
            blocks[-1][ln.split()[1]] = ln.split()[0]
    return blocks[0], (blocks[-1] if len(blocks) > 1 else {}), (notes[-1] if notes else None)


def previous(path):
    """{run name: differ from REF} and a note from an earlier ladder's summary.json."""
    d = json.loads(Path(path).read_text())
    core = (d.get("sources") or {}).get("intft/core.py")
    note = f"{path} (REF {d.get('ref')}" + (f", intft/core.py sha256 {core}" if core else "") + ")"
    return {r["name"]: (r.get("vs_ref") or {}).get("differ") for r in d.get("rows", [])}, note


def first_difference(a, b):
    for i in range(max(len(a), len(b))):
        if i >= len(a) or i >= len(b) or a[i] != b[i]:
            return i + 1
    return None


def pct(x):
    if x is None:
        return "n/a"
    for d in (4, 6, 8, 10):
        s = f"{100 * x:.{d}f}"
        if x == 1 or float(s) != 100.0:
            return s + "%"
    return f"{100 * x!r}%"


def count(x):
    return "n/a" if x is None else f"{x:,}"


def num(x, digits=8):
    return "n/a" if x is None else f"{x:.{digits}g}"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, default=None, help="the trained tensors (required, except with --render)")
    p.add_argument("--model", type=Path, default=None, help="the untrained checkpoint (not recorded; required, "
                   "except with --render)")
    p.add_argument("--label", default=None, help="the model's name for the summary (default: the folder name; "
                   "--render: the name in OUT/summary.json)")
    p.add_argument("--ref", default="fp64x")
    p.add_argument("--fp32", default="fp32")
    p.add_argument("--previous", type=Path, default=None, help="an earlier ladder's summary.json: its differ-from-REF "
                   "counts as a column")
    p.add_argument("--keep", action="store_true", help="leave the trained tensors in --work")
    p.add_argument("--render", action="store_true", help="write the summary again from the results, every "
                   "tensor-derived field carried over from OUT/summary.json (no tensors, no PyTorch; --ref and --fp32 "
                   "are not used: REF is the recorded one)")
    a = p.parse_args()
    if not a.render and (a.work is None or a.model is None):
        p.error("--work and --model are required (except with --render)")
    if not a.render and torch is None:
        raise SystemExit(f"the comparison needs PyTorch and safetensors ({TORCH_MISSING}); --render does not")
    out = a.out
    runs, exit_codes = collect(out)
    if not exit_codes:
        raise SystemExit(f"{out}/exit_codes.txt: missing or empty (run the train phase of tools/precision_ladder.sh)")
    old_file = out / "summary.json"
    old = json.loads(old_file.read_text()) if old_file.exists() else None
    src, src_after, src_note = sources(out)
    by = {r["name"]: r for r in runs}
    files, carried = [], None
    if a.render:
        if old is None:
            raise SystemExit(f"{old_file}: missing; --render writes an existing summary again")
        top = {k: old.get(k) for k in TENSOR_TOP_FIELDS}
        fields = {r["name"]: {k: r[k] for k in TENSOR_ROW_FIELDS if k in r} for r in old.get("rows", [])}
        carried = dict(fields=list(TENSOR_TOP_FIELDS) + list(TENSOR_ROW_FIELDS), note=CARRIED_NOTE)
        if a.previous:
            prev, prev_note = previous(a.previous)
        elif old.get("previous"):
            prev = {r["name"]: r.get("previous_differ_from_ref") for r in old.get("rows", [])}
            prev_note = old["previous"]
        else:
            prev, prev_note = None, None
        label = a.label or old.get("model") or out.name
    else:
        top, fields, files = compare_tensors(a, runs, by, old, exit_codes)
        prev, prev_note = previous(a.previous) if a.previous else (None, None)
        label = a.label or a.model.name
    ref_name, fp_name, ref_note = top["ref"], top["fp32"], top["ref_note"]
    ref_rec = (by.get(ref_name) or {}).get("rec") if ref_name else None
    ref_eval = final_eval(ref_rec) if ref_rec else None
    ref_active = [h.get("active") for h in ref_rec["history"]] if ref_rec else None
    ref_full = [h.get("full_loss", h["loss"]) for h in ref_rec["history"]] if ref_rec else None
    with_args = [r for r in runs if r.get("args")]
    recipe_run = by[ref_name] if ref_name in by and by[ref_name].get("args") else \
        next((r for r in with_args if not r.get("failed")), with_args[0] if with_args else {})
    recipe = {k: recipe_run.get("args", {}).get(k) for k in RECIPE} if runs else {}

    rows, failures = [], []
    for r in runs:
        if r.get("failed"):
            failures.append(dict(name=r["name"], process=r["process"], error=r["failed"], log_tail=r.get("log_tail", [])))
            continue
        rec = r["rec"]
        hist = rec["history"]
        row = dict(name=r["name"], kind=r["kind"], process=r["process"],
                   core_options=rec.get("core_options") if r["kind"] == "int" else r["kind"],
                   steps_run=len(hist), losses=[h["loss"] for h in hist],
                   full_losses=[h.get("full_loss", h["loss"]) for h in hist],
                   final_loss=hist[-1]["loss"] if hist else None,
                   final_full_loss=hist[-1].get("full_loss", hist[-1]["loss"]) if hist else None,
                   seconds_per_step=rec.get("seconds_per_step"), first_step_seconds=rec.get("first_step_seconds"),
                   peak_gpu_gib=rec.get("peak_gpu_gib"), sha256=rec.get("sha256"),
                   sha256_master=rec.get("sha256_master"),
                   settings_differing_from_ref={k: r["args"].get(k) for k in RECIPE
                                                if r["args"].get(k) != recipe.get(k)})
        if r.get("state"):
            row["state"] = r["state"]
        if prev is not None:
            row["previous_differ_from_ref"] = prev.get(r["name"])
        if r.get("fp_patch"):
            row["float64x_patch"] = r["fp_patch"]
        if "steps_to_end" in rec:
            act = [h.get("active") for h in hist]
            row.update(steps_to_end=rec["steps_to_end"], confirm_ok=rec.get("confirm_ok"), active=act,
                       first_active_difference_from_ref=first_difference(act, ref_active) if ref_active else None)
        if ref_full:
            k = min(len(ref_full), len(row["full_losses"]))
            row["max_abs_full_loss_diff_from_ref"] = max((abs(x - y) for x, y in
                                                          zip(row["full_losses"][:k], ref_full[:k])), default=None)
        ev = final_eval(rec)
        row["scores"] = scores(ev)
        row["evaluated_at_last_step"] = ev is not None
        if ev is not None and ref_eval is not None:
            diff = {k: sum(x != y for x, y in zip(ev["texts"][k], ref_eval["texts"].get(k, [])))
                    + abs(len(ev["texts"][k]) - len(ref_eval["texts"].get(k, [])))
                    for k in sorted(set(ev["texts"]) | set(ref_eval["texts"])) if k in ev["texts"]}
            row["answers_differing_from_ref"] = {k: v for k, v in diff.items() if v}
            row["answers_equal_ref"] = not any(diff.values()) and set(ev["texts"]) == set(ref_eval["texts"])
        else:
            row["answers_equal_ref"] = None
        if r["name"] in fields:
            row.update(fields[r["name"]])
        elif a.render:
            row.update(tensors="missing", tensors_note="no row of this run in the summary.json carried over")
        rows.append(row)

    failed_procs = {p_: c for p_, c in exit_codes.items() if c != 0}
    gated = any("steps_to_end" in r for r in rows)
    shown = {k: v for k, v in recipe.items() if v not in UNSET and not (k == "tau_keep" and recipe.get("tau_edit") in UNSET)}
    L = [f"# Precision ladder: {label}", "",
         "Recipe: " + ", ".join(f"{k} {v}" for k, v in shown.items()) + ".", "",
         f"Reference (REF): {ref_name or 'none'}" + (f". {ref_note}." if ref_note else ".") +
         f" Float32 arm: {fp_name or 'none'}. Codes are value x 2^F on the release grid; moved = differs from the "
         "untrained code; identical share of moved = (moved in either - differing) / moved in either "
         "(tools/compare_trained.py --base-model). Final loss is the full loss at the last step recorded "
         "(each step's loss is computed before that step's update). Peak GiB: an integer run's peak includes the "
         "float32 model, which stays on the GPU in these processes (finetune.py --release-float frees it; a run "
         "that used it says so in its options); a float arm's peak is its own model and training state.", "",
         "Sources (sha256): " + ("; ".join(f"{k} {v}" for k, v in src.items()) or "not recorded") + "."]
    changed = {k: v for k, v in src_after.items() if src.get(k) != v}
    if changed:
        L += ["", "**Sources changed during the train phase**: processes that started later may have run other "
                  "code. Hashed again after the last training process (source_sha256.txt, second block): "
                  + "; ".join(f"{k} {v}" for k, v in changed.items()) + "."]
        print(f"the sources changed during the train phase: {', '.join(changed)}", file=sys.stderr)
    if failed_procs:
        L += ["", "Training processes that exited non-zero: "
                  + ", ".join(f"{p_} (exit {c})" for p_, c in failed_procs.items()) + "."]
    if prev is not None:
        L += ["", f"Previous ladder: {prev_note}; its differ-from-REF counts are the column \"differ from REF "
                  "(previous)\"."]
    if carried:
        L += ["", f"Carried over: {CARRIED_NOTE}."]
    codes_sha = any(r.get("codes_sha256") for r in rows)
    if codes_sha:
        unchecked = [r["name"] for r in rows if r.get("codes_sha256") and not r.get("tensor_file_checked")]
        L += ["", "codes sha256: SHA-256 over the names and the codes value x 2^F as int32 (IntLM.sha256's "
                  "definition) of every run, whatever its arm: identical trained codes give identical hashes. Every "
                  "tensor file matched the hash its training process recorded (summary.json: sha256 of an integer "
                  "run, sha256_master of a float arm)"
              + (f", except {', '.join(unchecked)}, whose record holds no hash (not checked)" if unchecked else "")
              + "."]
    L += [""]
    head = ("| run | kind / core options | final loss | differ from REF | moved in either | identical share of moved "
            "| max abs diff | differ from fp32 | moved in either (fp32) | identical share of moved (fp32) "
            "| max abs diff (fp32) | answers = REF | s/step | peak GiB |")
    sep = "|---" * 14 + "|"
    if prev is not None:
        head = head.replace("| differ from REF |", "| differ from REF | differ from REF (previous) |")
        sep += "---|"
    if gated:
        head += " end step | first gate difference |"
        sep += "---|---|"
    L += [head, sep]

    def opts(r):
        if r["kind"] != "int":
            return r["kind"]
        o = r["core_options"] or {}
        return "int " + ", ".join([f"{k} {o[k]}" for k in ("frac", "res_frac", "grad_bits", "norm_rows", "attn", "prefix")
                                   if k in o] + ([f"state {r['state']}"] if r.get("state") else []))

    for r in rows:
        vr, vf = r.get("vs_ref") or {}, r.get("vs_fp32") or {}
        ans = "n/a" if r["answers_equal_ref"] is None else "yes" if r["answers_equal_ref"] else \
            "no: " + ", ".join(f"{k} {v}" for k, v in r.get("answers_differing_from_ref", {}).items())
        cells = [r["name"], opts(r), num(r["final_full_loss"]), count(vr.get("differ")),
                 count(vr.get("moved_either")), pct(vr.get("identical_share_of_moved")) if vr else "n/a",
                 str(vr["max_abs_diff"]) if vr else "n/a", count(vf.get("differ")),
                 count(vf.get("moved_either")), pct(vf.get("identical_share_of_moved")) if vf else "n/a",
                 str(vf["max_abs_diff"]) if vf else "n/a", ans,
                 f"{r['seconds_per_step']:.4f}" if r["seconds_per_step"] is not None else "n/a", str(r["peak_gpu_gib"])]
        if prev is not None:
            cells.insert(4, count(r.get("previous_differ_from_ref")))
        if gated:
            cells += [str(r.get("steps_to_end")) + ("" if r.get("confirm_ok") else " (not confirmed)"),
                      str(r.get("first_active_difference_from_ref"))]
        L.append("| " + " | ".join(cells) + " |")
    missing = [r for r in rows if r.get("tensors") == "missing"]
    if missing:
        L += ["", "Rows without trained tensors (n/a in every code column): " + "; ".join(
            f"{r['name']}: {r.get('tensors_note') or 'no tensor file'}" for r in missing) + "."]
    sha_head = "codes sha256" if codes_sha else "trainer's sha256 (integer runs: int32 codes; float arms: float32 values)"
    L += ["", "Scores at the last step (n of the list):", "",
          "| run | " + " | ".join(k for k, _ in SCORES) + " | control facts | versailles in control | moved | "
          f"off-grid | {sha_head} |", "|---" * (len(SCORES) + 6) + "|"]
    for r in rows:
        s = r["scores"] or {}
        cell = lambda k: f"{s[k]['n']}/{s[k]['of']}" if k in s else "n/a"
        sha = (r.get("codes_sha256") or "n/a") if codes_sha else (r.get("sha256") or r.get("sha256_master") or "")
        L.append(f"| {r['name']} | " + " | ".join(cell(k) for k, _ in SCORES) + f" | {cell('control_facts')} | "
                 f"{s.get('versailles_in_control', {}).get('n', 'n/a')} | {count(r.get('moved'))} | "
                 f"{r.get('off_grid_weights', 'n/a')} | {sha[:16]} |")
    L += ["", "Full loss per step:", ""]
    for r in rows:
        L.append(f"- {r['name']}: " + ", ".join(num(x, 7) for x in r["full_losses"]))
    if gated:
        L += ["", "Active tokens per step:", ""]
        for r in rows:
            if "active" in r:
                L.append(f"- {r['name']} (end {r['steps_to_end']}, confirmed {r['confirm_ok']}): "
                         + ", ".join(str(x) for x in r["active"]))
    diffs = [r for r in rows if r["settings_differing_from_ref"]]
    if diffs:
        L += ["", "Settings that differ from the reference's: " + "; ".join(
            f"{r['name']}: {r['settings_differing_from_ref']}" for r in diffs) + "."]
    if failures:
        L += ["", "## Failed runs", ""]
        for f in failures:
            L += [f"### {f['name']} (process {f['process']})", "", f"{f['error']}", "", "```"] + f["log_tail"] + ["```", ""]
    L.append("")
    summary = dict(model=label, recipe=recipe, ref=ref_name, ref_requested=top["ref_requested"], ref_note=ref_note,
                   fp32=fp_name, sources=src, previous=prev_note, exit_codes=exit_codes, fractions=top["fractions"],
                   rows=rows, failures=failures)
    if changed:
        summary["sources_after_train"] = dict(note=src_note, sha256=src_after)
    if carried:
        summary["carried_over"] = carried
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(L))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("\n".join(L))
    if a.render or a.keep:
        return
    if ref_name is None:
        print(f"no code comparison: the tensor files stay in {a.work}", file=sys.stderr)
        return
    for f in files:                         # this ladder's files, each checked and compared: nothing else in WORK
        f.unlink()
    try:
        a.work.rmdir()
    except OSError as e:
        print(f"{a.work} not removed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
