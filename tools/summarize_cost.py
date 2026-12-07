#!/usr/bin/env python3
"""Cost of training runs: one row per DIR/regression-NAME/results.json (finetune.py; tools/core_options_check.sh
phase b writes one such folder per row, one process each), the weight-bytes reports DIR/memory.*.json
(tools/memory_report.py), and a fixed note on what each recorded peak covers.

Usage:
  python3 tools/summarize_cost.py DIR [--write] [--steps-from K] [--plain NAME ...] [--json]

  Prints the summary as Markdown (--json: the JSON instead).
  --write          also writes DIR/summary.md and DIR/summary.json.
  --steps-from K   seconds per step = the mean of steps K..last (default 2: finetune.py's own seconds_per_step,
                   which leaves out the first step's warm-up). K=2 and K=1 use the recorded unrounded times
                   (seconds_per_step and first_step_seconds); any other K uses the history's per-step seconds,
                   which finetune.py rounds to 1 ms, and the float arm's history has none ("-").
  --plain NAME     the reference row of its arm (give it once per arm). Default: per arm, the row whose recorded
                   arguments differ least from finetune.py's defaults (its literal argparse defaults read from its
                   source, no import, and the core flags' defaults from intft/flags.py's add_core_flags, which
                   finetune.py's parser takes: today --frac 24 --res-frac 32 --grad-bits 32; ties by name). A folder
                   recorded under other defaults may pick another row than its summary.md did: give --plain as its
                   summary.md's command line records.

Per row (a results.json with several runs or both arms gives one row per run and arm): the arm; the arguments
that differ from the plain row of the same arm, from the recorded args, from core_options for the core options a
file did not record, and the state from describe.state_bits when args has no state entry (older files dropped
it; a state is shown as its entries narrower than 64 bits, "no --state" being the wide one); the integer arm's
sha256 (names and master codes as int32) or the float arm's master hash (sha256_master: names and float32
values, so never equal to an integer sha256); seconds per step; the first step's seconds; the peak GiB as
recorded and, for --release-float rows, the build's peak with the float model still resident;
cache_shifts_max when recorded. Then the groups of rows with one hash (bit-identical trained matrices), the
profile buckets of the rows run with --profile (seconds and share of the step), the weight bytes of every memory
file (with the command line the file records, a row shown when any file records one, "not recorded" for files
made before memory_report.py recorded it), and what each peak covers. The weight bytes are stored weights only
(no Lion momentum, caches, activations or gradients); the table names its scope per file: the checkpoint as
recorded (the --model directory's name) with its float32 parameter count, extra_bits, and the head tied or
untied when the file records it ("not recorded" for older files); and adds the ratio with the recorded Lion
momentum, (integer total + momentum) / float32 parameters, from the file or, for older files, computed from its
byte counts. Rows without a results.json, or whose run stopped with an error, are listed with the error. An
absolute path in a recorded argument or command line is written as its last component only.

Exit status (docs/conventions.md): 0 summarised (and written with --write); 1 a step failed (a traceback; with
--write, the files written before it stay); 2 refused input before writing anything: a bad option, DIR not a
directory, or a --plain NAME that is no row.
"""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import shlex
import sys

GIB = 2 ** 30
FINETUNE = Path(__file__).resolve().parents[1] / "finetune.py"
FLAGS = Path(__file__).resolve().parents[1] / "intft" / "flags.py"
PER_ROW = ("out", "name")                     # differ in every row by construction
COMMON = ("model", "data", "train", "steps", "lr_codes", "extra_bits", "deadzone_q8", "betas", "batch_rows",
          "tau_edit", "tau_keep", "gemm", "device")
WIDE = 64                                      # intft.core: a state entry of 64 bits or more is the wide one


def finetune_defaults(path=FINETUNE):
    """dest -> str(default) of the literal argparse defaults in finetune.py (store_true: 'False', no default:
    'None'); defaults that are not literals (paths built at import) are left out."""
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        return {}
    out = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
                and node.args and isinstance(node.args[0], ast.Constant) and str(node.args[0].value).startswith("--")):
            continue
        kw = {k.arg: k.value for k in node.keywords}
        dest = (kw["dest"].value if isinstance(kw.get("dest"), ast.Constant)
                else node.args[0].value[2:].replace("-", "_"))
        if isinstance(kw.get("action"), ast.Constant) and kw["action"].value == "store_true":
            out[dest] = "False"
        elif "default" not in kw:
            out[dest] = "None"
        else:
            try:
                out[dest] = str(ast.literal_eval(kw["default"]))
            except (ValueError, TypeError, SyntaxError):
                pass
    return {**core_defaults(), **out}


def core_defaults(path=FLAGS):
    """dest -> str(default) of the core flags finetune.py's parser gets from intft/flags.py's add_core_flags (not
    literals in finetune.py's source), as finetune.py records its arguments; {} if that file cannot be loaded."""
    sys.dont_write_bytecode = True      # loading intft/flags.py by its path leaves no __pycache__ behind
    try:
        spec = importlib.util.spec_from_file_location("flags", path)
        flags = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(flags)
        p = argparse.ArgumentParser()
        flags.add_core_flags(p)
        return {k: str(v) for k, v in vars(p.parse_args([])).items()}
    except Exception:  # noqa: BLE001  (an unreadable flags file: the literal defaults alone, as before)
        return {}


def state_text(bits):
    """A state as finetune.py's --state takes it: the entries narrower than the wide 64 bits ('' = wide)."""
    full = {"act": WIDE, "delta": WIDE, "grad": WIDE, "mom": WIDE, **bits}
    return ",".join(f"{k}={v}" for k, v in full.items() if int(v) < WIDE)


def clean(v):
    """A recorded argument; an absolute path keeps its last component only."""
    return Path(v).name if isinstance(v, str) and v.startswith(("/", "~")) else v


def settings(run, arm):
    """The arguments a row ran with (strings, as finetune.py records them), completed from core_options and
    describe.state_bits; the per-row 'out' and 'name' left out."""
    s = {k: clean(v) for k, v in (run.get("args") or {}).items() if k not in PER_ROW}
    for k, v in (arm.get("core_options") or {}).items():
        if k == "prefix":
            s.setdefault("no_prefix", str(not v))
        elif k == "norm_rows":
            s.setdefault("norm_rows", {None: "None", True: "on", False: "off"}.get(v, str(v)))
        else:
            s.setdefault(k, str(v))
    if "state" in s:
        s["state"] = state_text({k: int(v) for k, v in (i.split("=") for i in s["state"].split(",") if i)})
    elif (arm.get("describe") or {}).get("state_bits"):
        s["state"] = state_text(arm["describe"]["state_bits"])
    return s


def diff(s, ref):
    """Arguments of s that differ from ref (keys both recorded), in s's order."""
    return {k: v for k, v in s.items() if k in ref and ref[k] != v}


def flags(d, ref):
    out = []
    for k, v in d.items():
        f = "--" + k.replace("_", "-")
        if v == "True" and ref.get(k) == "False":
            out.append(f)
        elif v in ("False", "None", ""):
            out.append(f"no {f}")
        else:
            out.append(f"{f} {v}")
    return " ".join(out)


def step_seconds(arm, k):
    """(mean seconds of steps k..last, where it comes from)."""
    hist = arm.get("history") or []
    n, sps, first = len(hist), arm.get("seconds_per_step"), arm.get("first_step_seconds")
    if n < k:
        return None, None
    if k == 2 and sps is not None:
        return sps, "recorded seconds_per_step"
    if k == 1 and sps is not None and first is not None:
        return (first + sps * (n - 1)) / n, "recorded first_step_seconds and seconds_per_step"
    secs = [h.get("seconds") for h in hist[k - 1:]]
    if None in secs:
        return None, None
    return sum(secs) / len(secs), "history seconds (1 ms resolution)"


def rows_of(path, steps_from):
    """One row per run and arm of a results.json."""
    name = path.parent.name[len("regression-"):]
    if not path.exists():
        return [dict(name=name, error="no results.json")]
    try:
        r = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        return [dict(name=name, error=f"unreadable results.json: {type(e).__name__}: {e}")]
    runs = r.get("runs") or []
    if not runs:
        return [dict(name=name, error=r.get("error") or "no run recorded")]
    out = []
    for run in runs:
        arms = run.get("arms") or {}
        base = name if len(runs) == 1 else f"{name}/{run.get('name')}"
        if not arms:
            out.append(dict(name=base, error=run.get("error") or "no arm recorded"))
            continue
        for arm_name, a in arms.items():
            row = dict(name=base if len(arms) == 1 else f"{base} ({arm_name})", arm=arm_name)
            if "error" in run:
                row["error"] = run["error"]
            sha = a.get("sha256") if arm_name == "int" else a.get("sha256_master", a.get("sha256"))
            sps, src = step_seconds(a, steps_from)
            row.update(hash_kind="int sha256" if arm_name == "int" else "fp master sha256", sha256=sha,
                       steps=len(a.get("history") or []), seconds_per_step=sps, seconds_source=src,
                       first_step_seconds=a.get("first_step_seconds"), peak_gpu_gib=a.get("peak_gpu_gib"),
                       peak_gpu_gib_with_float=a.get("peak_gpu_gib_with_float"),
                       cache_shifts_max=a.get("cache_shifts_max"), core_options=a.get("core_options"),
                       state_bits=(a.get("describe") or {}).get("state_bits"), profile=a.get("profile"),
                       fp_dtype=r.get("fp_dtype", (run.get("args") or {}).get("fp_dtype")),
                       device=r.get("device"), torch=r.get("torch"),
                       args={k: clean(v) for k, v in (run.get("args") or {}).items()})
            row["_settings"] = settings(run, a)
            out.append(row)
    return out


def pick_plain(rows, given):
    """arm -> name of its plain row, and how it was chosen."""
    defaults = finetune_defaults()
    plain, how = {}, {}
    for arm in sorted({r["arm"] for r in rows if "arm" in r}, key=lambda a: (a != "int", a)):
        mine = [r for r in rows if r.get("arm") == arm]
        named = [r for r in mine if r["name"] in given]
        if named:
            plain[arm], how[arm] = named[0]["name"], "given with --plain"
        elif defaults:
            best = min(mine, key=lambda r: (len(diff(r["_settings"], defaults)), r["name"]))
            plain[arm], how[arm] = best["name"], "fewest arguments different from finetune.py's defaults"
        else:
            plain[arm], how[arm] = min(r["name"] for r in mine), "first by name (finetune.py's defaults unreadable)"
    return plain, how


class Refused(Exception):
    """Refused input (exit status 2): nothing is written."""


def summarize(root, steps_from=2, given=()):
    rows = [row for d in sorted(root.glob("regression-*")) if d.is_dir()
            for row in rows_of(d / "results.json", steps_from)]
    unknown = set(given) - {r["name"] for r in rows if "arm" in r}
    if unknown:
        raise Refused(f"--plain: no such row: {', '.join(sorted(unknown))}")
    plain, how = pick_plain(rows, set(given))
    by_name = {r["name"]: r for r in rows}
    for r in rows:
        if "arm" in r:
            ref = by_name[plain[r["arm"]]]["_settings"]
            r["differs_from_plain"] = diff(r["_settings"], ref)
            r["flags"] = flags(r["differs_from_plain"], ref)
    arms = list(plain)
    plain_vs = {}
    for arm in arms[1:]:              # how each plain row differs from the first arm's
        a, b = by_name[plain[arm]]["_settings"], by_name[plain[arms[0]]]["_settings"]
        plain_vs[arm] = flags(diff(a, b), b)
    good = [r for r in rows if "_settings" in r]
    common = {k: good[0]["_settings"][k] for k in COMMON              # set to a value in every row
              if good and good[0]["_settings"].get(k) not in (None, "None", "False", "")
              and all(r["_settings"].get(k) == good[0]["_settings"][k] for r in good)}
    order = {a: i for i, a in enumerate(arms)}
    rows.sort(key=lambda r: (order.get(r.get("arm"), len(order)), r["name"] != plain.get(r.get("arm")), r["name"]))
    groups = {}
    for r in rows:
        if r.get("sha256"):
            groups.setdefault((r["hash_kind"], r["sha256"]), []).append(r["name"])
    memory = {}
    for f in sorted(root.glob("memory.*.json")):
        try:
            memory[f.name[len("memory."):-len(".json")]] = json.loads(f.read_text())
        except json.JSONDecodeError as e:
            memory[f.name[len("memory."):-len(".json")]] = dict(error=f"unreadable: {e}")
    return dict(tool="tools/summarize_cost.py", dir=root.name, steps_from=steps_from,
                seconds_per_step_means=f"steps {steps_from}..last of each row",
                plain=plain, plain_chosen_by=how, plain_against_first_arm=plain_vs, common=common,
                devices=sorted({r["device"] for r in rows if r.get("device")}),
                torch=sorted({r["torch"] for r in rows if r.get("torch")}),
                rows={r["name"]: {k: v for k, v in r.items() if k not in ("name", "_settings")} for r in rows},
                identical=[dict(hash_kind=k, sha256=s, rows=names) for (k, s), names in groups.items()],
                profiles={r["name"]: r["profile"] for r in rows if r.get("profile")},
                memory=memory, peak_note=PEAK_NOTE)


PEAK_NOTE = [
    "All peaks are torch.cuda.max_memory_allocated() in GiB (2^30 bytes), rounded to 0.01 by finetune.py: tensors "
    "PyTorch allocated since the last torch.cuda.reset_peak_memory_stats(), counting what was already allocated at "
    "the reset; not the CUDA context or the caching allocator's free blocks.",
    "Integer arm (run_int): reset at the start of run_int, after the model was loaded and the untrained noise-floor "
    "probe (a second IntLM) was built, compared and freed; read after the last training step. It covers the float "
    "model, which stays loaded, the IntLM build, a --grad-check if given, and every training step; not the "
    "evaluation after training nor the master and exported copies taken afterwards.",
    "Integer arm with --release-float: right after the build the float parameters are replaced by empty tensors and "
    "the cache emptied; max_memory_allocated() then (the build with the float model resident) is "
    "peak_gpu_gib_with_float, the column 'build peak' (with --grad-check it includes the float gradients, which are "
    "taken before the build). The stats are reset again, so peak_gpu_gib covers the integer side of a --grad-check "
    "and the training steps with the float parameters freed.",
    "Float arm (run_fp): reset after the trained tensors were set to require gradients and copied (the copy that "
    "restores them afterwards, so it counts from the start); read after the last step. It covers the float model "
    "(float64 with --fp-dtype float64 or float64x), that copy, the optimizer (GridLion) state, gradients and each "
    "step's activations, and the evaluations of --eval-every N > 0 (none with --eval-every 0); not the final copy "
    "of the trained tensors taken after the read.",
    "A results.json's top-level peak_gpu_gib (not used here) runs from the last reset to the file's last save; for "
    "the integer arm it also covers the evaluation after training. A record that has peak_gpu_gib_is (newer "
    "finetune.py) holds instead the largest peak of the process there, over every run of a sweep.",
]


def num(x, spec=".4f"):
    return "-" if x is None else format(x, spec)


def gib(b):
    return f"{b:,}" + (f" ({b / GIB:.4f} GiB)" if b >= 2 ** 20 else "")


def code(text):
    return f"`{text}`" if text else ""


def command_text(command):
    """A recorded command line as a table cell: each absolute path (a word, or the value of --opt=PATH) cut to its
    last component as clean() does, "|" escaped."""
    try:
        words = shlex.split(command)
    except ValueError:                              # not a shell line: shown as recorded
        return code(command).replace("|", "\\|")
    out = []
    for w in words:
        opt, eq, value = w.partition("=")
        out.append(f"{opt}={clean(value)}" if eq and opt.startswith("--") else clean(w))
    return code(shlex.join(out)).replace("|", "\\|")


def markdown(s):
    rows = s["rows"]
    k = s["steps_from"]
    given = "".join(f" --plain {n}" for a, n in s["plain"].items() if s["plain_chosen_by"][a] == "given with --plain")
    out = [f"# Cost: {s['dir']}", "",
           f"Written by `python3 tools/summarize_cost.py DIR --steps-from {k}{given} --write` from every "
           "regression-NAME/results.json (finetune.py, one process per row) and memory.*.json "
           "(tools/memory_report.py) of this folder.", ""]
    if s["common"]:
        out += ["Common to every row: " + code(" ".join(f"--{a.replace('_', '-')} {v}" for a, v in s["common"].items()))
                + "."]
    if s["devices"] or s["torch"]:
        out += [f"Recorded GPU: {', '.join(s['devices']) or '-'}; torch {', '.join(s['torch']) or '-'}."]
    if s["plain"]:
        parts = []
        for arm, name in s["plain"].items():
            vs = s["plain_against_first_arm"].get(arm)
            parts.append(f"{arm} arm: {name}" + (f" ({code(vs)} beyond {s['plain'][next(iter(s['plain']))]})"
                                                   if vs else ""))
        out += ["Plain row per arm (" + "; ".join(sorted(set(s["plain_chosen_by"].values()))) + "): "
                + "; ".join(parts) + ". The flags column lists the arguments a row ran with beyond the plain row "
                "of its arm (core options from core_options and the state from describe.state_bits where the "
                "recorded arguments lack them)."]
    out += ["", "## Rows", "",
            f"s/step: the mean of steps {k}..last"
            + (" (finetune.py's seconds_per_step, unrounded)" if k == 2 else "") + ". Peak: the arm's recorded "
            "peak_gpu_gib; build peak: the --release-float build with the float model still resident (see the last "
            "section). Hash: the first 16 hex digits (full values below).", "",
            "| row | arm | flags beyond the plain row | hash | steps | s/step | first step s | peak GiB "
            "| build peak GiB | cache shifts max |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        if "arm" not in r:
            out += [f"| {name} | - | error: {r['error']} | | | | | | | |"]
            continue
        fl = "(plain)" if s["plain"].get(r["arm"]) == name else code(r["flags"]) or "(same arguments)"
        if r.get("error"):
            fl += f"; error: {r['error']}"
        out += [f"| {name} | {r['arm']} | {fl} | {code((r['sha256'] or '')[:16]) or '-'} | {r['steps']} | "
                f"{num(r['seconds_per_step'])} | {num(r['first_step_seconds'])} | {num(r['peak_gpu_gib'], '.2f')} | "
                f"{num(r['peak_gpu_gib_with_float'], '.2f')} | {num(r['cache_shifts_max'], '')} |"]
    srcs = sorted({r["seconds_source"] for r in rows.values() if r.get("seconds_source")})
    if srcs and srcs != ["recorded seconds_per_step"]:
        out += ["", "s/step from: " + "; ".join(srcs) + "."]
    if any("arm" in r and r["seconds_per_step"] is None for r in rows.values()):
        out += ["", f"s/step '-': fewer than {k} steps, or per-step seconds not recorded (the float arm's history "
                "has none; only its mean of steps 2..last and its first step)."]
    if s["identical"]:
        out += ["", "## Identical results", "",
                "Rows with one hash trained bit-identical matrices. The integer sha256 (names and master codes as "
                "int32) and the float arm's master hash (names and float32 values) are different functions.", "",
                "| hash | rows |", "|---|---|"]
        for g in s["identical"]:
            out += [f"| {g['hash_kind']} `{g['sha256']}` | {', '.join(g['rows'])} |"]
    if s["profiles"]:
        names = list(s["profiles"])
        buckets = sorted({b for p in s["profiles"].values() for b in p} - {"step", "other", "steps_averaged"})
        out += ["", "## Profile", "",
                "--profile rows: seconds per bucket averaged over steps 2..last as finetune.py records them (rounded "
                "to 0.1 ms), and the share of the profiled step; other = step minus the buckets. The profile "
                "synchronises the GPU, so its step is slower than the same row without it.", "",
                "| bucket | " + " | ".join(f"{n} s | share" for n in names) + " |",
                "|---" * (1 + 2 * len(names)) + "|"]
        for b in buckets + ["other", "step"]:
            cells = []
            for n in names:
                p = s["profiles"][n]
                v, st = p.get(b), p.get("step")
                cells += [num(v), f"{100 * v / st:.2f}%" if v is not None and st else "-"]
            out += [f"| {b} | " + " | ".join(cells) + " |"]
        out += ["| steps averaged | " + " | ".join(f"{s['profiles'][n].get('steps_averaged', '-')} | " for n in names)
                + "|"]
    mem = {k: v for k, v in s["memory"].items() if "integer" in v}
    if mem:
        names = list(mem)
        out += ["", "## Weight bytes", "",
                "From memory.NAME.json (tools/memory_report.py): bytes = elements x element size, every tensor "
                "once; nothing run. Stored weights only: the integer model's tensors against the float model's "
                "parameters, without the Lion momentum (its own row, and the last ratio row adds it), caches, "
                "activations and gradients; a tied head is one float32 tensor but two integer ones (int16 embedding "
                "codes and the head's int8 limbs). The integer weights are int8 limbs; allocated: "
                "torch.cuda.memory_allocated around the IntLM build with the float model resident and after "
                "releasing it.", "",
                "| | " + " | ".join(names) + " |", "|---" * (1 + len(names)) + "|"]

        def line(label, get):
            vals = []
            for n in names:
                try:
                    v = get(mem[n])
                except (KeyError, TypeError):
                    v = None
                vals.append("-" if v is None else v)
            out.append(f"| {label} | " + " | ".join(vals) + " |")

        def head(m):
            if "tied_head" not in m:
                return "head tied or untied not recorded"
            return "tied head" if m["tied_head"] else "untied head"

        if any("command" in m for m in mem.values()):
            out.append("| command line | " + " | ".join(command_text(mem[n]["command"]) if "command" in mem[n]
                                                         else "not recorded" for n in names) + " |")
        line("scope: checkpoint (as recorded), extra_bits, head",
             lambda m: (f"{code(m['model'])} ({m['float32']['parameters']:,} float32 parameters), "
                        f"extra_bits {m['describe']['extra_bits']}, {head(m)}"))
        line("core options", lambda m: code(" ".join(f"{a}={v}" for a, v in m["core_options"].items())))
        line("gemm, state", lambda m: f"{m['gemm']}, {state_text(m['describe']['state_bits']) or 'wide'}")
        line("trained", lambda m: f"{m['train']}: {m['trained_matrices']} matrices, {m['trained_weights']:,} weights")
        line("float32 parameters", lambda m: gib(m["float32"]["parameter_bytes"]))
        kinds = []
        for m in mem.values():
            kinds += [x for x in m["integer"]["weights"] if x not in kinds]
        for kd in kinds:
            line(f"int8 limbs: {kd}", lambda m, kd=kd: (
                f"{m['integer']['weights'][kd]['matrices']} x, {gib(m['integer']['weights'][kd]['bytes'])}"))
        limbs = []
        for m in mem.values():
            limbs += [x for x in m["integer"]["by_limbs"] if x not in limbs]
        for lb in limbs:
            line(f"matrices with {lb}", lambda m, lb=lb: (
                f"{m['integer']['by_limbs'][lb]['matrices']} x, {gib(m['integer']['by_limbs'][lb]['bytes'])}"))
        line("int8 limbs, all", lambda m: gib(m["integer"]["weight_bytes"]))
        line("of which trained / frozen", lambda m: f"{gib(m['integer']['trained'])} / {gib(m['integer']['frozen'])}")
        line("embedding codes (int16)", lambda m: gib(m["integer"]["embedding"]))
        line("norm vectors and biases (int64)", lambda m: gib(m["integer"]["vectors"]))
        line("tables", lambda m: gib(m["integer"]["tables_bytes"]))
        line("integer model, total", lambda m: gib(m["integer"]["total_bytes"]))
        line("integer total / float32 parameters (stored weights only)",
             lambda m: f"{m['ratio_integer_weights_to_float32']:.6f}")
        line("Lion momentum", lambda m: f"{m['momentum']['dtype']}, {gib(m['momentum']['bytes'])}")
        def with_momentum(m):       # memory_report.py records it; older files: from their byte counts
            r = m.get("ratio_with_momentum_to_float32")
            if r is None:
                r = (m["integer"]["total_bytes"] + m["momentum"]["bytes"]) / m["float32"]["parameter_bytes"]
            return f"{r:.6f}"

        line("(integer total + Lion momentum) / float32 parameters", with_momentum)
        line("allocated before the build", lambda m: gib(m["allocated"]["before_build"]))
        line("allocated after the build", lambda m: gib(m["allocated"]["after_build"]))
        line("build delta", lambda m: gib(m["allocated"]["build_delta"]))
        line("allocated after releasing the float model", lambda m: gib(m["allocated"]["after_release_float"]))
    out += ["", "## What each peak covers", ""] + [f"- {t}" for t in s["peak_note"]] + [""]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--steps-from", type=int, default=2)
    p.add_argument("--plain", action="append", default=[], metavar="NAME")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    if a.steps_from < 1:
        p.error("--steps-from: a step number, 1 or more")
    if not a.dir.is_dir():
        p.error(f"{a.dir}: not a directory")
    try:
        s = summarize(a.dir, a.steps_from, a.plain)
    except Refused as error:
        print(f"summarize_cost.py: {error}", file=sys.stderr)
        return 2
    text, md = json.dumps(s, indent=1), markdown(s)
    print(text if a.json else md)
    if a.write:
        (a.dir / "summary.json").write_text(text + "\n")
        (a.dir / "summary.md").write_text(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
