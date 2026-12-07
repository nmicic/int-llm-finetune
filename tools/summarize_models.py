"""Markdown tables from the files tools/run_models.sh writes (<model>.check.json, <model>/results.json, and for a
model run one arm per process <model>-fp/results.json, <model>-int/results.json and <model>-arms-codes.json).

Usage:
  python3 tools/summarize_models.py FOLDER                  the checks table (one row per <model>.check.json)
  python3 tools/summarize_models.py FOLDER --compact        one row per trained model (the README's short table)
  python3 tools/summarize_models.py FOLDER --combinations   every list's score for each trained/forward pair
  python3 tools/summarize_models.py FOLDER --moved [--against DIR]...
                                                            codes moved in either arm, scores, cost; next to the
                                                            same models' rows of the --against folders
  python3 tools/summarize_models.py FOLDER --arms           per model run one arm per process: the checkpoint,
                                                            the trained weights, every process (the float64x
                                                            references of run_models.sh F64 too) and every pair
e.g. python3 tools/summarize_models.py results/models-f24-g32 --moved --against results/models-moved \
         --against results/models
It prints to stdout and writes nothing (tools/run_models.sh writes its OUT/summary.md from the output). It reads
intft/flags.py by its path (standard library only), no torch.

--moved: one row per model of FOLDER, and before it one row from every --against folder that has the model, in
the order given (a run of both arms, <model>/results.json with a comparison, or one arm per process, <model>-fp,
<model>-int and <model>-arms-codes.json): settings and the integer arm's core options; codes moved in either arm
(from the untrained codes), differing between the arms, and the identical share of the moved ones ((moved in
either - differing) / moved in either; "-" where the folder counted all weights only); the answers of
int-trained/int-forward and fp-trained/fp-forward; the step-0 gradient check (integer against float32 autograd);
seconds per step and peak GPU memory of both arms. A per-arm moved count the record lacks (trainers that counted
only moved in either) is "-". A model whose run has no result to show is a row saying so: a process that did not
fit in GPU memory (did_not_fit in the record of <model>-fp, <model>-int or the run of both arms) reads "did not
fit: " with each such process, the stage, the message's first line, what it had allocated and reserved, the peak
and the device's total, and what finetune.py matched; otherwise "error: " with an error recorded, no comparison
of the arms, only the float process's record, or an integer process without an integer arm. --compact shows
trained models only: a model whose float process did not fit gets its integer process's row, its settings saying
so. The checks table's short-run cell of a run of both arms in one process that did not fit says "did not fit"
the same way. The legend after the table says how to read the rows:
- core options: the flags that give the recorded options (intft/flags.py words, what CORE of run_models.sh
  takes); the first results' values read "--legacy (the first results' arithmetic)". A record without core
  options comes from a trainer older than them, an earlier code revision whose integer arm had the first results'
  arithmetic (today's --legacy); its settings cell says so, and its s/step and peak (and codes and scores, which
  can differ from what the same settings give now) are that revision's, not comparable with rows that record core
  options. A record with core options names the core revision that wrote it from revision 8 on (the integer arm's
  describe().core_revision); a row whose record names none, or one below 8, ends its options with "(recorded
  before core revision 8)": those options gave other arithmetic then (revision 8 changed the target's entry of
  the loss gradient), so its codes and scores can differ from what the same options give now. Every row's
  figures are those of the code that wrote its folder;
- the peak of each arm is reset at the start of the arm, and in a run of both arms in one process the integer
  peak includes the float model, which stays resident;
- a model run one arm per process (run_models.sh SPLIT_GB) is marked "one arm per process" in the settings; its
  integer process released the float model after the build (--release-float), so its peak cell gives the
  integer peak after the release ("released") and, when recorded, peak_gpu_gib_with_float, the peak up to the
  release with the float model resident ("with float"); neither equals the integer peak a run of both arms in one
  process would show. Without <model>-arms-codes.json (the comparison failed or was not made) its codes read
  "not compared".

--arms: per model run one arm per process (<model>-int, <model>-fp, and with run_models.sh F64 <model>-fp64x-lean
and <model>-fp64x; from the records and <model>-arms-codes.json only): the checkpoint (parameters, bytes as stored
and by stored dtype, as finetune.py recorded it), the trained module (tensors, weights, share of the parameters),
the recipe (the arguments of the first process with a run, the integer one first, which the tensor check of
run_models.sh found equal in every process; of the run in progress when a process stopped, if none has one; the
line names the process), one row per process (arm; the integer core options, or the float reference as the record
words it; codes moved from the untrained codes; s/step; peak GiB; outcome: compared, not compared, did not fit with
the stage, the message, what it had allocated and reserved and what finetune.py matched, its peak column the
peak at the stop, or the error), the answers of every process that finished, the float64x ones included (one
row each, from its own record's last evaluation: edits train, held-out, test; preserve; controls unchanged; facts
kept, as --moved words them; a process that did not finish is named under the table), the weights whose code
moved in any compared arm, and one row per pair (differ, weights, moved in either, identical share of moved),
each float side named with its reference. A record that words no reference (written before finetune.py recorded
one) is named by its fp_dtype and says so. A comparison without pairs (two files: run_models.sh without F64) gives
the one pair it holds.
A folder named <model>-fp64x or <model>-fp64x-lean belongs to <model> in every mode; --combinations labels its
rows with the process.

model_run(folder, model) is also read by tools/readme_tables.py.
Exit status: 0 printed; 1 a record could not be read (not JSON, unreadable: the message names it; a record of
an unexpected shape stops with a traceback); 2 wrong arguments (FOLDER or an --against DIR not a folder, an
unknown option, --against without --moved, more than one mode).
"""
import importlib.util
import json
from pathlib import Path
import sys

FLAGS_PY = Path(__file__).resolve().parents[1] / "intft" / "flags.py"
NO_CORE = ("core options not recorded: the first results' arithmetic (--legacy) of an earlier code revision; "
           "s/step and peak not comparable")
BEFORE8 = " (recorded before core revision 8)"
F64_TAILS = ("-fp64x-lean", "-fp64x")      # run_models.sh F64: the float64x processes of a model
_flags = None


class Unreadable(Exception):
    """A record that is not JSON or cannot be read; the message names the file."""


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise Unreadable(f"{path}: {type(e).__name__}: {e}") from None


def flags():
    """intft/flags.py, loaded by its path: intft/__init__.py imports torch, flags.py does not."""
    global _flags
    if _flags is None:
        before = sys.dont_write_bytecode
        sys.dont_write_bytecode = True        # no __pycache__ in intft/ from a summary
        try:
            spec = importlib.util.spec_from_file_location("intft_flags", FLAGS_PY)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        finally:
            sys.dont_write_bytecode = before
        _flags = mod
    return _flags


def core_text(core):
    """The settings cell's core options: the flags that give them, or the label of a record without them."""
    if not core:
        return NO_CORE
    try:
        w = flags().words(core)
    except ValueError as e:                   # options the flags cannot express: list them as recorded
        return ", ".join(f"{k} {v}" for k, v in core.items()) + f" (no flags give them: {e})"
    if w[0] == "--legacy":
        return " ".join(["--legacy (the first results' arithmetic)"] + w[1:])
    return " ".join(w)


def before8(it):
    """Whether the integer arm it was recorded before core revision 8: its describe() names no core_revision
    (revision 8 began recording it), or one below 8."""
    rev = (it.get("describe") or {}).get("core_revision") if isinstance(it.get("describe"), dict) else None
    return not (isinstance(rev, int) and rev >= 8)


def fmt(x, digits=4):
    return "-" if x is None else (f"{x:.{digits}g}" if isinstance(x, float) else str(x))


def nofit_text(dnf, peak=True):
    """What finetune.py recorded of a process that did not fit in GPU memory (did_not_fit), in one line: the stage,
    the message's first line, what it had allocated and reserved (when recorded), with peak=True its peak and the
    device's total, and what finetune.py matched; the same wording as run_models.sh NOFIT_PY."""
    msg = (str(dnf.get("message") or "-").splitlines() or ["-"])[0][:160].replace("|", "\\|")
    mem = []
    if dnf.get("allocated_gib") is not None or dnf.get("reserved_gib") is not None:
        mem.append(f"allocated {dnf.get('allocated_gib', '-')} GiB, reserved {dnf.get('reserved_gib', '-')} GiB")
    if peak:
        mem.append(f"peak {dnf.get('peak_gpu_gib', '-')} of {dnf.get('total_gib', '-')} GiB")
    return (f"{dnf.get('stage')}: {msg}" + (f"; {', '.join(mem)}" if mem else "")
            + (f" (matched {dnf['matched']})" if dnf.get("matched") else ""))


def split_row(root, m, r, run):
    """A model run one arm per process (run_models.sh SPLIT_GB): scores of the integer arm's own answers,
    s/step from both processes, identical codes from <m>-arms-codes.json; no cross combinations."""
    it = run["arms"]["int"]
    h = it["history"][-1]
    fpf = root / f"{m}-fp" / "results.json"
    fr = load(fpf) if fpf.exists() else {}
    fp = (((fr.get("runs") or [{}])[0] or {}).get("arms") or {}).get("fp") or {}
    codes = root / f"{m}-arms-codes.json"
    share = (next(iter(load(codes)["files"].values()))["identical_share"] * 100
             if codes.exists() else None)
    n = {k: len(v) for k, v in r["base_answers"].items()}
    fh, ft = h.get("facts_control_heldout", {}), h.get("facts_control_test", {})
    steps = f"dz {run['args'].get('deadzone_q8')}, {run['args'].get('steps')}, one arm per process"
    if fr.get("did_not_fit"):
        steps += ", the float process did not fit"
    if "steps_to_end" in it:
        steps += f"; ends fp {fp.get('steps_to_end') or 'never'}, int {it.get('steps_to_end') or 'never'}"
        if "edit_test2" in h:
            steps += (f"; test2 edits {h['edit_test2']}/{n['edit_test2']}, controls "
                      f"{h.get('control_test2_same')}/{n['control_test2']}")
    print(f"| {m} | {run['args'].get('train')}, {steps} | {h['edit_train']}/{n['edit_train']} / "
          f"{h['edit_heldout']}/{n['edit_heldout']} / {h.get('edit_test', '-')}/{n.get('edit_test', '-')} | "
          f"{h['control_same']}/{n['control_heldout']}, {fh.get('kept')}/{fh.get('applicable')}; "
          f"{h.get('control_test_same', '-')}/{n.get('control_test', '-')}, "
          f"{ft.get('kept')}/{ft.get('applicable')} | "
          f"{h['preserve_same']}/{n['preserve_train']} | {'-' if share is None else f'{share:.4f}%'} | "
          f"{fmt(fp.get('seconds_per_step'), 2)} / {fmt(it.get('seconds_per_step'), 2)} |")


def compact(root):
    """One row per trained model: the short table the README shows."""
    print("| model | layer, deadzone, steps | edit train / held-out / test | controls unchanged, facts kept "
          "(held-out; test) | preserve | identical codes | s/step fp / int |")
    print("|---|---|---|---|---|---|---|")
    for res in sorted(root.glob("*/results.json")):
        r = load(res)
        run = (r.get("runs") or [None])[0]
        if run and "compare" not in run and res.parent.name.endswith("-int"):
            split_row(root, res.parent.name[:-len("-int")], r, run)
            continue
        if not run or "compare" not in run:
            continue
        s = run["compare"]["answers"]["int-trained/int-forward"]
        same = all(run["compare"]["answers"][k].get(f) == s.get(f) for k in run["compare"]["answers"]
                   for f in ("edit_train", "edit_heldout", "edit_test", "control_same", "control_test_same",
                             "preserve_same"))
        n = {k: len(v) for k, v in r["base_answers"].items()}
        fh, ft = s.get("facts_control_heldout", {}), s.get("facts_control_test", {})
        probe = root / res.parent.name / "probe" / "results.json"
        passed = load(probe)["summary"][0].get("first_pass_step") if probe.exists() else None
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
              f"{s.get('control_test_same', '-')}/{n.get('control_test', '-')}, "
              f"{ft.get('kept')}/{ft.get('applicable')} | "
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
        r = load(res)
        run = (r.get("runs") or [None])[0]
        if not run or "arms" not in run:
            continue
        m = res.parent.name
        if "compare" in run:
            combos = run["compare"]["answers"].items()
        else:
            tail = next((t for t in F64_TAILS if m.endswith(t)), None)     # run_models.sh F64: label the process
            m = m[:-len(tail)] if tail else m.rsplit("-", 1)[0]
            arm = next(iter(run["arms"]))
            label = f"{arm}-trained/{arm}-forward" + (f" ({res.parent.name})" if tail else "")
            combos = [(label, run["arms"][arm]["history"][-1])]
        for k, sc in combos:
            arm = run["arms"].get(k.split("-")[0], {})
            end = f"{arm.get('steps_to_end') or 'never'} ({'yes' if arm.get('confirm_ok') else 'no'})"
            facts = "; ".join(f"{sc[f]['kept']}/{sc[f]['applicable']}" if f in sc else "-"
                              for f in ("facts_control_heldout", "facts_control_test", "facts_control_test2"))
            print(f"| {m} | {k} | {end} | " + " | ".join(str(sc.get(f, "-")) for f in LISTS) + f" | {facts} |")


def model_run(root, m):
    """Model m in folder root, run with both arms in one process or one arm per process; None if absent.
    Returns args, the integer arm's core options, the codes (moved in either, per arm, differing, all weights;
    {} for a model run one arm per process without <m>-arms-codes.json), the int/int and fp/fp scores, list
    sizes, both arms and whether the four combinations score the same. A run with no result to show returns
    dict(error=..., args=..., split=...) instead: a process that did not fit in GPU memory (did_not_fit in the
    record of <m>-fp, <m>-int or the run of both arms; also nofit=True, error "did not fit: " and each such
    process, the float one first, with what it recorded), an error recorded, no comparison of the arms, only the
    float process's record (<m>-fp without <m>-int), or an integer process whose record holds no integer arm."""
    both, fpf, itf = root / m / "results.json", root / f"{m}-fp" / "results.json", root / f"{m}-int" / "results.json"
    split = itf.exists() or (fpf.exists() and not both.exists())
    recs = {p: load(f) for p, f in ([(f"{m}-fp", fpf), (f"{m}-int", itf)] if split else [(m, both)]) if f.exists()}
    nofit = [f"{p} ({nofit_text(r['did_not_fit'])})" for p, r in recs.items() if r.get("did_not_fit")]
    if nofit:          # the arguments: of a process's run, else of the run in progress when it stopped
        run = next((x for r in recs.values() for x in ((r.get("runs") or [None])[0],
                                                       (r.get("did_not_fit") or {}).get("run")) if x), {})
        return dict(error="did not fit: " + "; ".join(nofit), nofit=True, args=run.get("args", {}), split=split)
    if itf.exists():
        r = load(itf)
        run = (r.get("runs") or [{}])[0]
        it = run.get("arms", {}).get("int")
        if not it or run.get("error") or r.get("error"):
            return dict(error=run.get("error") or r.get("error")
                        or f"the integer process recorded no integer arm ({m}-int/results.json)",
                        args=run.get("args", {}), split=True)
        fp = load(fpf)["runs"][0]["arms"]["fp"] if fpf.exists() else {}
        cf = root / f"{m}-arms-codes.json"
        codes = {}
        if cf.exists():
            c = load(cf)
            row = next(iter(c["files"].values()))       # reference: the float arm's tensors, other: the integer arm's
            codes = dict(total=row["weights"], differ=row["differ"], moved_either=row.get("moved_either"),
                         moved_int=row.get("moved"), moved_fp=c.get("reference_moved"),
                         share_moved=row.get("identical_share_of_moved"))
        scores = {"int/int": it.get("history", [{}])[-1], "fp/fp": fp.get("history", [{}])[-1] if fp else {}}
        same = None
    elif both.exists():
        r = load(both)
        run = (r.get("runs") or [{}])[0]
        if "compare" not in run:
            return dict(error=run.get("error") or r.get("error") or "no comparison of the arms",
                        args=run.get("args", {}), split=False)
        fp, it = run["arms"]["fp"], run["arms"]["int"]
        c = run["compare"]["codes_exported"]
        codes = dict(total=c["total"], differ=c["total"] - c["identical"], moved_either=c.get("moved_either"),
                     moved_int=c.get("moved_first"), moved_fp=c.get("moved_second"),
                     share_moved=c.get("identical_share_of_moved"))
        a = run["compare"]["answers"]
        scores = {"int/int": a["int-trained/int-forward"], "fp/fp": a["fp-trained/fp-forward"]}
        same = all(a[k].get(f) == scores["int/int"].get(f) for k in a
                   for f in ("edit_train", "edit_heldout", "edit_test", "control_same", "control_test_same",
                             "preserve_same"))
    elif fpf.exists():
        run = (load(fpf).get("runs") or [{}])[0]
        return dict(error=f"only the float process's record ({m}-fp): the integer process wrote no results.json",
                    args=run.get("args", {}), split=True)
    else:
        return None
    return dict(args=run.get("args", {}), core=it.get("core_options"), codes=codes, scores=scores, same=same,
                split=itf.exists(),
                n={k: len(v) for k, v in r.get("base_answers", {}).items()}, fp=fp, it=it,
                batch_rows=r.get("batch", {}).get("shape", [None])[0])


SCORE_COLUMNS = ("edits train, held-out, test; preserve; controls unchanged held-out, test; facts kept held-out, "
                 "test")


def score_text(s, n):
    """edits train, held-out, test; preserve; controls unchanged (held-out, test); facts kept (held-out, test)."""
    if not s or "edit_train" not in s:
        return "-"

    def part(key, lst):
        return f"{s[key]}/{n.get(lst, '?')}" if key in s else "-"

    def facts(key):
        f = s.get(key)
        return f"{f['kept']}/{f['applicable']}" if f else "-"
    return (f"{part('edit_train', 'edit_train')}, {part('edit_heldout', 'edit_heldout')}, "
            f"{part('edit_test', 'edit_test')}; "
            f"pre {part('preserve_same', 'preserve_train')}; ctl {part('control_same', 'control_heldout')}, "
            f"{part('control_test_same', 'control_test')}; facts {facts('facts_control_heldout')}, "
            f"{facts('facts_control_test')}")


def model_name(folder):
    """The model a run folder belongs to: <m>, <m>-int, <m>-fp, <m>-fp64x-lean or <m>-fp64x."""
    for tail in F64_TAILS + ("-int", "-fp"):
        if folder.endswith(tail):
            return folder[:-len(tail)]
    return folder


# --arms: the processes of a model run one arm per process, in the order of the table
PROCESSES = ("-int", "-fp", "-fp64x-lean", "-fp64x")


def process_of(m, name, checked):
    """The process folder whose run a tensor file of <m>-arms-codes.json holds: from the record compare_trained.py
    --record matched it with, else from the file name (run_models.sh names: <run>[-fp64x[-lean]].<arm>.master)."""
    rec = (checked.get(name) or {}).get("record")
    if rec:
        return Path(rec).parent.name
    for tail in F64_TAILS:
        if name.endswith(f"{tail}.fp.master.safetensors"):
            return m + tail
    return m + ("-int" if name.endswith(".int.master.safetensors") else "-fp")


def float_reference(r):
    """How a float process's record words its reference: reference, else its fp_dtype, saying so."""
    return r.get("reference") or (f"{r.get('fp_dtype') or 'float32'} (the record words no reference: written "
                                  "before finetune.py recorded one)")


def count(v):
    """A count with thousands separators; "-" when not recorded."""
    return "-" if v is None else f"{v:,}"


def arms_model(root, m):
    """--arms for model m: the lines (a table per process and per pair)."""
    recs = {m + t: load(root / (m + t) / "results.json") for t in PROCESSES
            if (root / (m + t) / "results.json").exists()}
    cf = root / f"{m}-arms-codes.json"
    c = load(cf) if cf.exists() else None
    out = [f"### {m}: the arms from one start", ""]
    first = next((r for r in recs.values() if r.get("checkpoint")), None)
    if first:
        k = first["checkpoint"]
        dt = ", ".join(f"{d} {b:,}" for d, b in (k.get("stored_bytes_by_dtype") or {}).items())
        out.append(f"Checkpoint: {m}, {k['parameters']:,} parameters; {k.get('stored_bytes', 0):,} bytes as stored"
                   + (f" ({dt})" if dt else "") + f", {k.get('files', '-')} files of {k.get('file_bytes', 0):,} bytes; "
                   f"loaded as {', '.join(k.get('loaded_dtypes') or ['-'])}")
    else:
        out.append(f"Checkpoint: {m}, parameters not recorded (records written before finetune.py recorded the "
                   "checkpoint)")
    runs = {p: (r.get("runs") or [None])[0] for p, r in recs.items()}
    src = next((p for p in recs if runs[p]), None)             # PROCESSES order: the integer process first
    base = runs[src] if src else None
    if not base:       # no process recorded a run: the run in progress when one stopped (did_not_fit)
        src = next((p for p, r in recs.items() if (r.get("did_not_fit") or {}).get("run")), None)
        base = recs[src]["did_not_fit"]["run"] if src else None
    if base:
        a = base.get("args") or {}
        share = (f" ({base['weights'] / first['checkpoint']['parameters'] * 100:.3f}% of the parameters)"
                 if first and base.get("weights") else "")
        out.append(f"Trained: {a.get('train')}, {len(base.get('tensors') or [])} tensors, {base.get('weights', 0):,} "
                   f"weights{share}: {', '.join(base.get('tensors') or [])}; every other weight frozen")
        rows = (recs[src].get("batch") or {}).get("shape", [None])[0]
        out.append(f"Recipe: {a.get('steps')} steps, lr_codes {a.get('lr_codes')}, extra_bits {a.get('extra_bits')}, "
                   f"deadzone_q8 {a.get('deadzone_q8')}, batch {rows} rows, data {a.get('data')}, betas "
                   f"{a.get('betas')}, tau_edit {a.get('tau_edit')}, tau_keep {a.get('tau_keep')}, format "
                   f"{a.get('format')} (the arguments {src} recorded)")
    out.append("")
    files = {}
    if c:
        names = [c["reference"], *c["files"]]
        files = {process_of(m, f, c.get("checked") or {}): f for f in names}
        moved_by = c.get("moved") or {c["reference"]: c.get("reference_moved"),
                                      **{f: v.get("moved") for f, v in c["files"].items()}}
    label, finished = {}, {}
    out.append("| arm | process | integer core options / float reference | codes moved | s/step | peak GiB | outcome |")
    out.append("|---|---|---|---|---|---|---|")
    for p, r in recs.items():
        run = runs[p]
        arm = "int" if p.endswith("-int") else "fp"
        name = ("integer" if arm == "int" else
                (r.get("fp_dtype") or "float32") + (" lean" if r.get("float64x_lean") else ""))
        what = "" if arm == "int" else float_reference(r)
        label[p] = f"{name} ({p})" if arm == "int" else f"{name} ({p}: {what})"
        x = ((run or {}).get("arms") or {}).get(arm) or {}
        if arm == "int":
            core = x.get("core_options")
            what = core_text(core) + (BEFORE8 if core and before8(x) else "") if x else "-"
        f = files.get(p)
        mv = moved_by.get(f) if f else None
        peak = fmt(x.get("peak_gpu_gib"))
        if arm == "int" and x and (x.get("peak_gpu_gib_with_float") is not None):
            peak += f" released, {fmt(x['peak_gpu_gib_with_float'])} with float"
        dnf = r.get("did_not_fit")
        if dnf:
            outcome = f"did not fit ({nofit_text(dnf, peak=False)})"
            peak = f"{fmt(dnf.get('peak_gpu_gib'))} of {fmt(dnf.get('total_gib'))} at the stop"
        elif (run or {}).get("error") or r.get("error") or not x:
            outcome = f"error: {(run or {}).get('error') or r.get('error') or 'no ' + arm + ' arm recorded'}"
        else:
            outcome = "compared" if f else "not compared"
        out.append(f"| {name} | {p} | {what} | {count(mv)} | {fmt(x.get('seconds_per_step'), 4)} | {peak} | "
                   f"{outcome} |")
        if x and not dnf and not outcome.startswith("error: "):
            finished[p] = (name, score_text((x.get("history") or [{}])[-1],
                                            {k: len(v) for k, v in (r.get("base_answers") or {}).items()}))
    out.append("")
    out.append(f"| arm | process | answers: {SCORE_COLUMNS} |")      # every process that finished, float64x too
    out.append("|---|---|---|")
    out.extend(f"| {name} | {p} | {s} |" for p, (name, s) in finished.items())
    out.append("")
    unfinished = [p for p in recs if p not in finished]
    if unfinished:
        out.append(f"Not finished: {', '.join(unfinished)} (no answers: see its outcome above).")
        out.append("")
    if not c:
        out.append(f"No comparison ({m}-arms-codes.json): codes not compared.")
        return out
    pairs = c.get("pairs") or [dict(a=c["reference"], b=f, **v) for f, v in c["files"].items()]
    anym = c.get("moved_any")
    if anym is None and len(pairs) == 1:
        anym = pairs[0].get("moved_either")
    w = pairs[0]["weights"] if pairs else None
    proc = {f: p for p, f in files.items()}
    out.append(f"Moved in any compared arm: {count(anym)} of {count(w)} weights "
               f"({', '.join(label.get(proc[f], f) for f in proc)})")
    out.append("")
    out.append("| pair | differ | of weights | moved in either | identical share of moved |")
    out.append("|---|---|---|---|---|")
    for q in pairs:
        share = q.get("identical_share_of_moved")
        out.append(f"| {label.get(proc.get(q['a']), q['a'])} vs {label.get(proc.get(q['b']), q['b'])} | "
                   f"{count(q['differ'])} | {count(q['weights'])} | {count(q.get('moved_either'))} | "
                   f"{'-' if share is None else f'{share * 100:.4f}%'} |")
    left = [p for p, r in recs.items() if p not in files]
    if left:
        out.append("")
        out.append(f"Not in the comparison: {', '.join(left)} (no tensor file compared: see its outcome above).")
    return out


def arms(root):
    """--arms: one section per model run one arm per process."""
    names = sorted({model_name(p.parent.name) for p in root.glob("*/results.json")
                    if p.parent.name != model_name(p.parent.name)})
    if not names:
        print("No model in this folder ran one arm per process.")
    for m in names:
        print("\n".join(arms_model(root, m)))
        print()


def moved(root, against):
    """--moved: codes moved in either arm, scores and cost per model; the --against folders with the model on
    the rows before; then the legend (the rows without core options and the split rows only when there are
    any)."""
    names = sorted({model_name(p.parent.name) for p in root.glob("*/results.json")})
    print("| model | folder | settings; integer core options | moved in either arm (fp / int) | differ | identical "
          "share of moved | int-trained/int-forward: edits train, held-out, test; preserve; controls unchanged "
          "held-out, test; facts kept held-out, test | fp-trained/fp-forward (same order) | step-0 gradient, "
          "integer vs float32: max 1 - cos, max rel L2, min sign agreement | s/step fp / int | peak GiB fp / int |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    legacy = split = old = False

    def count(v):
        return "-" if v is None else f"{v:,}"
    for m in names:
        for folder in against + [root]:
            x = model_run(folder, m)
            if x is None:
                continue
            a = x["args"]
            if "error" in x:
                what = "" if x.get("nofit") else "error: "      # a nofit error starts "did not fit: "
                print(f"| {m} | {folder} | {a.get('train')}: {what}{x['error']} | | | | | | | | |")
                continue
            core = x["core"]
            noted = bool(core) and before8(x["it"])       # a row without options already says "earlier revision"
            legacy, split, old = legacy or not core, split or x["split"], old or noted
            rows, n = x["batch_rows"], x["n"]
            settings = (f"{a.get('train')}, dz {a.get('deadzone_q8')}, {a.get('steps')} steps"
                        + (f", first {rows} batch rows"
                           if rows and rows < n.get("edit_train", 0) + n.get("preserve_train", 0) else "")
                        + ("" if x["it"].get("grad_check") else ", no gradient check")
                        + (", one arm per process" if x["split"] else "") + f"; {core_text(core)}"
                        + (BEFORE8 if noted else ""))
            c = x["codes"]
            mv = (f"{count(c['moved_either'])} ({count(c.get('moved_fp'))} / {count(c.get('moved_int'))})"
                  if c.get("moved_either") is not None else "-")
            share = f"{c['share_moved'] * 100:.4f}%" if c.get("share_moved") is not None else "-"
            differ = f"{c['differ']:,} of {c['total']:,}" if c else ("not compared" if x["split"] else "-")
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
              "earlier code revision, whose integer arm had the first results' arithmetic (today's --legacy: --frac "
              "16 --res-frac 16 --grad-bits 0). Its codes, scores, step times and peaks are that revision's: the "
              "integer step has become faster since and its peak lower, so its s/step and peak are not comparable "
              "with rows that record core options, and its counts can differ from what the same settings give now. "
              "The records do not name a revision: every row's figures are those of the code that wrote its "
              "folder.")
        print()
    if old:
        print("Recorded before core revision 8: the integer arm's describe() names no core_revision (revision 8 "
              "began recording it) or one below 8, so the code that wrote the record is older than revision 8. "
              "Revision 8 changed the arithmetic of some recorded options: the target's entry of the loss gradient "
              "is minus the sum of the row's other entries, no longer p - 1, wherever the probabilities are kept "
              "wide (grad_bits set, off the first results' forward). The row's codes and scores can therefore "
              "differ from what the same options give now; run_models.sh FROM=<folder> reruns them with today's "
              "code.")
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


def checks(root):
    """The checks table: one row per <model>.check.json, with the short run of both arms when there is one."""
    rows = []
    for check in sorted(root.glob("*.check.json")):
        name = check.name[:-len(".check.json")]
        c = load(check)
        row = dict(model=name, format=c.get("format"), error=c.get("error"))
        g = c.get("grad_check")
        if g:
            t = g["tensors"].values()
            row.update(grad=f"{c['train']}: 1 - cos <= {max(1 - v['cos'] for v in t):.1e}, rel L2 <= "
                            f"{max(v['rel_l2'] for v in t):.1e}, 1 - weighted sign <= "
                            f"{max(1 - v['sign_agree_weighted'] for v in t):.1e}, "
                            f"sign >= {min(v['sign_agree'] for v in t):.4f}")
        lg = c.get("first_answer_logits")
        if lg:
            row["logits"] = (f"top-1 {lg['top1_agree']}/{lg['n']}, max diff {lg['max_abs_diff']:.4f}, "
                             f"mean KL {lg['mean_kl']:.1e}")
        ans = c.get("int_vs_fp_answers")
        if ans:
            row["answers"] = f"{sum(ans['identical'].values())}/{sum(ans['counts'].values())} identical"
        res = root / name / "results.json"
        if res.exists():
            r = load(res)
            run = r["runs"][0] if r.get("runs") else None
            if r.get("did_not_fit"):
                row["train"] = f"did not fit ({nofit_text(r['did_not_fit'])})"
            elif run and "arms" in run:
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
                    ps = load(probe)["summary"][0]
                    row["probe"] = ps.get("first_pass_step") or "none"
                cmp_codes = cmp_.get("codes_exported") or cmp_.get("codes") or {}
                row["train"] = (f"{run['args'].get('train')}, {run['args'].get('steps')} steps (probe pass: "
                                f"{row.get('probe', '-')}): loss fp {fmt(lf[0])}->{fmt(lf[-1])}, int {fmt(li[0])}->"
                                f"{fmt(li[-1])}; s/step fp {fmt(fp.get('seconds_per_step'), 2)}, int "
                                f"{fmt(it.get('seconds_per_step'), 2)}; exported codes identical "
                                f"{fmt(cmp_codes.get('identical_share'), 6)}; "
                                f"int/int {score(ii)}; fp/fp {score(ff)}") if lf and li else None
            elif r.get("error") or (run and run.get("error")):
                row["train"] = "error: " + str(r.get("error") or run.get("error"))
        rows.append(row)
    print("| model | format | gradient check | first-answer logits int vs float | greedy answers int vs float | "
          "short run of both arms |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        if r.get("error"):
            print(f"| {r['model']} | {r.get('format') or '-'} | error: {r['error']} | | | |")
            continue
        print(f"| {r['model']} | {r['format']} | {r.get('grad', '-')} | {r.get('logits', '-')} | "
              f"{r.get('answers', '-')} | {r.get('train') or '-'} |")


def main(argv):
    def usage(message):
        print(f"summarize_models.py: {message}\nusage: python3 tools/summarize_models.py FOLDER "
              "[--compact | --combinations | --moved [--against DIR]... | --arms]", file=sys.stderr)
        return 2
    if not argv or argv[0].startswith("-"):
        return usage("give the FOLDER first")
    root, rest, mode, against = Path(argv[0]), argv[1:], None, []
    i = 0
    while i < len(rest):
        a = rest[i]
        if a in ("--compact", "--combinations", "--moved", "--arms"):
            if mode not in (None, a):
                return usage(f"{mode} and {a}: one mode at a time")
            mode = a
        elif a == "--against":
            if i + 1 >= len(rest):
                return usage("--against needs a folder")
            against.append(Path(rest[i + 1]))
            i += 1
        else:
            return usage(f"unknown argument {a!r}")
        i += 1
    if against and mode != "--moved":
        return usage("--against goes with --moved")
    for d in [root] + against:
        if not d.is_dir():
            return usage(f"{d} is not a folder")
    try:
        {"--moved": lambda: moved(root, against), "--compact": lambda: compact(root),
         "--combinations": lambda: combinations(root), "--arms": lambda: arms(root),
         None: lambda: checks(root)}[mode]()
    except Unreadable as e:
        sys.stdout.flush()
        print(f"summarize_models.py: cannot read the record {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
