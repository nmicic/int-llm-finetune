"""Stand-in for python3 in the sandbox of tests/tools/runners/check_runners.sh (standard library only).

bin/python3 runs this file with the real interpreter (STANDIN_PYTHON). The programs that need PyTorch, a GPU, a
model or the release engine are faked: each writes small files of the shapes the shell tools read (results.json,
text.ARM.json, trained tensor files, ...) and exits as the real program would. The core flags are parsed with the
real intft/flags.py of the sandbox, so a refused combination (--legacy with --frac) exits 2 as in finetune.py.
Everything else runs on the real interpreter: intft/flags.py, tools/summarize_core_options.py, "python3 -" with
a here-document, and -c code that names no faked library.

Faked: finetune.py (edit mode, --sweep, --text), tools/check_core.py, tools/probe_ranges.py, tools/tail_mass.py,
tools/state_ladder.py, tools/compare_trained.py, tools/patch_mgwi.py, tools/code_moves.py, .../generate.py (the
release engine), tools/summarize_text.py, tools/summarize_edits.py, tools/summarize_run.py,
tools/summarize_controls.py, tools/pick_v2.py, and -c code using intft.core's selftest ("-c:selftest"), pyarrow
("-c:parquet") or torch.load ("-c:codes").

Environment:
  STANDIN_PYTHON  the real interpreter (sandbox.sh sets it)
  STANDIN_LOG     every faked call is appended here as one line: "PROGRAM ARG ARG ..."
  STANDIN_FAIL    lines "STATUS GLOB": a faked call whose line "PROGRAM ARG ..." matches GLOB (fnmatch) prints an
                  error and exits STATUS. In a finetune.py --sweep the line of each run (the command line and that
                  run's sweep line) is matched: STATUS 3 records that run as a failed setting and the sweep goes on
                  (exit status 3 at the end, failed_runs in results.json); any other STATUS saves and ends the
                  process with it
  STANDIN_SKEW    GLOB: a finetune.py run whose line matches gets another integer sha256
  STANDIN_SKIP    GLOB: a check_core.py or probe_ranges.py call whose line matches records a skipped float64
                  reference (refs_skipped) and exits 3, a tail_mass.py call writes the real skip record
                  (float64x None, refs_skipped, bits {}) and exits 1
Trained files: finetune.py --save-trained writes NAME.ARM.KIND.safetensors whose content is the hash its record
gives (master: arms.int.sha256 or arms.fp.sha256_master; exported: compare.exported_sha256.ARM, recorded with
--arm both only, as finetune.py does), so the state_ladder.py stand-in checks the files against the record as the
real one checks the tensors: "tools/state_ladder.py RESULTS WORK OUT --model DIR" (the master files) and
"tools/state_ladder.py --check RESULTS WORK --model DIR" (master and exported) exit 2 when a file is missing or
differs or its hash is not recorded (STANDIN_FAIL "3 ..." makes the comparison write its summary and exit 3: a
state below its bar). Its log reads as the real one's does through run_logged's pipe: the stderr line "written, but
..." first, then the stdout summary, which ends with a blank line. "tools/compare_trained.py FILE... --record
RESULTS.json ..." checks each NAME.ARM.master.safetensors against the one run of the records that names it: none or
several exit 2, another hash exits 1 (the real tool also checks the extra bits; the stand-in does not).
finetune.py --text writes text.ARM.json with the keys of the real one that the tools read: args (each argument as
its str) and release_float (true only for the integer arm with --release-float), the losses, and for the integer arm
core_options and sha256.
Hashes: the integer arm of the first results' arithmetic (--legacy) gets 91937f38..., revision 8's defaults
(--frac 24 --res-frac 32 --grad-bits 32) 91f7795b..., as the real runs gave; any other setting a hash of its
options. --attn, --no-prefix, --profile, --gemm and --release-float do not change it; --state does.
Exit status: the faked program's (0, or STATUS of STANDIN_FAIL); 2 arguments the faked parser refuses.
"""
import argparse
import fnmatch
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import sys

sys.dont_write_bytecode = True
LEGACY_SHA = "91937f3826e6eaac9fa9cedc643bed17251480b5acde546cf0229fd388cdb1ab"
DEFAULT_SHA = "91f7795bdfc159589d005ad1995460a732bf7c050caf713a5043053174a0579c"
FAKED = ("finetune.py", "tools/check_core.py", "tools/probe_ranges.py", "tools/tail_mass.py", "tools/state_ladder.py",
         "tools/compare_trained.py", "tools/patch_mgwi.py", "tools/code_moves.py", "tools/summarize_text.py",
         "tools/summarize_edits.py", "tools/summarize_run.py", "tools/summarize_controls.py", "tools/pick_v2.py")


def load_flags():
    spec = importlib.util.spec_from_file_location("flags", Path("intft/flags.py").resolve())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def log(line):
    if os.environ.get("STANDIN_LOG"):
        with open(os.environ["STANDIN_LOG"], "a", encoding="utf-8") as f:
            f.write(line + "\n")


def failure(line):
    """STATUS of the first STANDIN_FAIL entry whose GLOB matches line, else None."""
    for entry in os.environ.get("STANDIN_FAIL", "").splitlines():
        status, _, glob = entry.strip().partition(" ")
        if status and fnmatch.fnmatchcase(line, glob.strip()):
            return int(status)
    return None


def fail_now(line):
    status = failure(line)
    if status is not None:
        print(f"standin: {line.split()[0]} fails on demand with exit status {status}", file=sys.stderr, flush=True)
        sys.exit(status)


def warn():
    """A Python warning as the real programs print them, which run_logged leaves out of the log."""
    print("standin.py:1: UserWarning: a stand-in warning\n  warnings.warn('stand-in')", file=sys.stderr, flush=True)


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")


def int_sha(flags, options, state, line):
    o = flags.normalise(options)
    key = (o["frac"], o["res_frac"], o["grad_bits"],
           o["norm_rows"] if o["norm_rows"] is not None else (o["frac"] != 16 or o["res_frac"] != 16))
    if state:
        sha = hashlib.sha256(f"{key} {state}".encode()).hexdigest()
    elif key == (16, 16, None, False):
        sha = LEGACY_SHA
    elif key == (24, 32, 32, True):
        sha = DEFAULT_SHA
    else:
        sha = hashlib.sha256(repr(key).encode()).hexdigest()
    skew = os.environ.get("STANDIN_SKEW")
    if skew and fnmatch.fnmatchcase(line, skew):
        sha = hashlib.sha256(("skew " + sha).encode()).hexdigest()
    return sha


def describe(options, state):
    bits = dict(act=64, delta=64, grad=64, mom=64)
    for item in filter(None, (state or "").split(",")):
        k, v = item.split("=")
        bits[k] = int(v)
    return dict(core_revision=8, activation_fraction_bits=options["frac"], residual_fraction_bits=options["res_frac"],
                gradient_bits=options["grad_bits"], state_bits=bits)


def skipped(line):
    glob = os.environ.get("STANDIN_SKIP")
    return bool(glob) and fnmatch.fnmatchcase(line, glob)


def finetune_parser(flags):
    p = argparse.ArgumentParser(prog="finetune.py")
    flags.add_core_flags(p)
    for name, default in (("--arm", "both"), ("--name", None), ("--train", "mlp@20"),
                          ("--steps", "24"), ("--extra-bits", "0"), ("--lr-codes", "1"), ("--deadzone-q8", "0"),
                          ("--gemm", "int8"), ("--state", ""), ("--fp-dtype", "float32"), ("--windows", "8"),
                          ("--determinism", ""), ("--tau-edit", None), ("--eval-every", "2")):
        p.add_argument(name, default=default)
    for name in ("--out", "--sweep", "--save-trained", "--save-codes", "--save-gate", "--replay-gate", "--text",
                 "--data"):
        p.add_argument(name, type=Path)
    for name in ("--save-master-only", "--release-float", "--test", "--grad-check"):
        p.add_argument(name, action="store_true")
    return p


def finetune(argv, line):
    flags = load_flags()
    p = finetune_parser(flags)
    args, _ = p.parse_known_args(argv)
    if args.out is None:
        p.error("--out is required")
    warn()
    if args.text:
        return finetune_text(flags, args, line)
    if args.sweep:
        lines = [ln.split("#")[0].strip() for ln in args.sweep.read_text().splitlines()]
        runs = [(p.parse_known_args(argv + shlex.split(ln))[0], f"{line} {ln}") for ln in lines if ln]
    else:
        runs = [(args, line)]
    args.out.mkdir(parents=True, exist_ok=True)
    results = dict(model="model", batch=dict(shape=[4, 16], answer_tokens=20), runs=[], summary=[])
    failed = []

    def save():
        if failed:
            results["failed_runs"] = list(failed)
        write_json(args.out / "results.json", results)
        (args.out / "answers.md").write_text("stand-in answers\n")

    for i, (ra, rline) in enumerate(runs):
        name = ra.name or f"{ra.train}_s{ra.steps}_lr{ra.lr_codes}_x{ra.extra_bits}_dz{ra.deadzone_q8}"
        print(f"=== run {i + 1}/{len(runs)} {name}", flush=True)
        run = dict(name=name, args={k: str(v) for k, v in vars(ra).items()}, tensors=["t0", "t1"], weights=1000,
                   arms={})
        results["runs"].append(run)
        status = failure(rline)
        if status is not None:
            if args.sweep and status == 3:
                run["error"] = "stand-in failure on demand"
                failed.append(name)
                print(json.dumps({"error": run["error"]}), flush=True)
                save()
                continue
            save()
            print(f"standin: finetune.py run {name} fails on demand with exit status {status}", flush=True)
            sys.exit(status)
        history = [dict(step=s, loss=1.0 / s, seconds=0.5, texts={"edit_train": ["Paris"]})
                   for s in range(1, int(ra.steps) + 1)]
        if ra.arm in ("fp", "both"):
            run["arms"]["fp"] = dict(sha256_master=hashlib.sha256(f"fp {name}".encode()).hexdigest(),
                                     seconds_per_step=0.25, first_step_seconds=0.3, peak_gpu_gib=1.0, history=history)
            results["summary"].append(dict(run=name, arm="fp", weights=1000, seconds_per_step=0.25, losses=[1.0]))
        if ra.arm in ("int", "both"):
            opts = flags.core_options(ra)
            run["arms"]["int"] = dict(sha256=int_sha(flags, opts, ra.state, rline), core_options=opts,
                                      describe=describe(opts, ra.state), seconds_per_step=0.5,
                                      first_step_seconds=0.6, peak_gpu_gib=2.0, history=history)
            results["summary"].append(dict(run=name, arm="int", weights=1000, seconds_per_step=0.5, losses=[1.0]))
        exported = {arm: hashlib.sha256(f"exported {arm} {name}".encode()).hexdigest() for arm in run["arms"]}
        if ra.arm == "both":
            run["compare"] = dict(exported_sha256=exported)
        if ra.save_trained:
            ra.save_trained.mkdir(parents=True, exist_ok=True)
            for arm, rec in run["arms"].items():
                content = dict(master=rec.get("sha256") or rec.get("sha256_master"), exported=exported[arm])
                for kind in ("master",) if ra.save_master_only else ("master", "exported"):
                    (ra.save_trained / f"{safe(name)}.{arm}.{kind}.safetensors").write_text(content[kind] + "\n")
        if ra.save_gate:
            ra.save_gate.parent.mkdir(parents=True, exist_ok=True)
            ra.save_gate.write_text("gate\n")
        save()
    print("=== summary", flush=True)
    if failed:
        print(f"failed settings ({len(failed)} of {len(runs)}): {', '.join(failed)}", flush=True)
        sys.exit(3)
    return 0


def finetune_text(flags, args, line):
    """text.ARM.json with the keys of the real one that the tools read: args (every argument as its str, as
    finetune.py's recorded_args writes them) and release_float (true only for the integer arm with --release-float),
    the losses, and for the integer arm core_options and sha256."""
    fail_now(line)
    args.out.mkdir(parents=True, exist_ok=True)
    steps = int(args.steps)
    every = int(args.eval_every) or steps
    info = dict(arm=args.arm, args={k: str(v) for k, v in vars(args).items()},
                release_float=args.arm == "int" and bool(args.release_float), train=args.train,
                windows=int(args.windows), steps=steps,
                extra_bits=int(args.extra_bits),
                heldout=[dict(step=s, loss=3.0 - s / 100) for s in range(0, steps + 1, every)],
                history=[dict(step=s, loss=3.0 - s / 100) for s in range(1, steps + 1)])
    if args.arm == "int":
        info["core_options"] = flags.core_options(args)
        info["sha256"] = int_sha(flags, info["core_options"], args.state, line)
    if args.save_codes:
        args.save_codes.mkdir(parents=True, exist_ok=True)
        (args.save_codes / f"codes.{args.arm}.pt").write_text("codes\n")
        info["saved_codes"] = str(args.save_codes / f"codes.{args.arm}.pt")
    write_json(args.out / f"text.{args.arm}.json", info)
    print(json.dumps({"step": steps, "loss": info["history"][-1]["loss"]}), flush=True)
    return 0


def check_like(argv, line, prog):
    """tools/check_core.py, tools/probe_ranges.py: the core flags, --model, --out."""
    flags = load_flags()
    p = argparse.ArgumentParser(prog=prog)
    flags.add_core_flags(p)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--train", default="")
    p.add_argument("--state", default="")
    args, _ = p.parse_known_args(argv)
    warn()
    fail_now(line)
    opts = flags.core_options(args)
    out = dict(model=Path(args.model).name, core_options=opts, describe=describe(opts, args.state),
               train=args.train or "default", peak_gpu_gib=1.0)
    if skipped(line):
        out["refs_skipped"] = dict(fp64xn="rotary: stand-in skip")
    write_json(args.out, out)
    print(f"wrote {args.out}", flush=True)
    return 3 if skipped(line) else 0


def tail_mass(argv, line):
    p = argparse.ArgumentParser(prog="tail_mass.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True)
    args, _ = p.parse_known_args(argv)
    fail_now(line)
    if skipped(line):
        write_json(args.out, dict(model=Path(args.model).name, fp_dtype="float64x", float64x=None,
                                  refs_skipped=dict(float64x="norm: stand-in skip"), rows=1, vocabulary=32000, bits={}))
        print("float64x skipped: norm: stand-in skip", file=sys.stderr, flush=True)
        return 1
    part = dict(rel_rows=1e-3, coherence=0.5, rel_summed=1e-4)          # the fields summarize_core_options.py reads
    bits = {"16": dict(tail=dict(part, entries_share=0.5, mass_mean=1e-6, mass_largest=1e-5), rounding=part,
                       both=part)}
    write_json(args.out, dict(model=Path(args.model).name, fp_dtype="float64x", rows=1, vocabulary=32000, bits=bits,
                              loss={}, target_probability={}))
    print("{}", flush=True)
    return 0


def state_ladder(argv, line):
    p = argparse.ArgumentParser(prog="state_ladder.py")
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    if len(args.paths) != (2 if args.check else 3):
        p.error("give RESULTS.json TRAINED_DIR OUT_DIR, or --check RESULTS.json TRAINED_DIR")
    status = failure(line)
    if status not in (None, 3):
        fail_now(line)
    results, work = json.loads(args.paths[0].read_text()), args.paths[1]
    rows, files = [], 0
    for run in results["runs"]:
        if "error" in run:
            continue
        exported = run.get("compare", {}).get("exported_sha256", {})
        for arm, rec in run["arms"].items():
            want = dict(master=rec.get("sha256") or rec.get("sha256_master"))
            if args.check:                           # the real tool: master and exported in --check, else master
                want["exported"] = exported.get(arm)
            for kind, sha in want.items():
                f = work / f"{safe(run['name'])}.{arm}.{kind}.safetensors"
                if sha is None:
                    print(f"state_ladder.py: {f}: the {kind} hash of run {run['name']} is not recorded: refused",
                          file=sys.stderr)
                    return 2
                if not f.is_file() or f.read_text().strip() != sha:
                    print(f"state_ladder.py: {f}: missing or not the tensors recorded ({sha}): refused",
                          file=sys.stderr)
                    return 2
                files += 1
            rows.append(dict(state=run["name"], arm=arm))
    if args.check:
        print(f"state_ladder.py: {files} files match the hashes of {args.paths[0]}", flush=True)
        return 0
    write_json(args.paths[2] / "summary.json", dict(rows=rows))
    (args.paths[2] / "summary.md").write_text("stand-in state ladder\n")
    if status == 3:                                  # stderr unbuffered, stdout block-buffered: this line first
        print("state_ladder.py: written, but below the bar: S9", file=sys.stderr, flush=True)
    print("stand-in state ladder\n\nNarrowest passing state: S0.\n", flush=True)
    return status or 0


def needs_files(files, prog):
    missing = [f for f in files if not Path(f).is_file()]
    if missing:
        print(f"standin: {prog}: no such file {missing[0]}", file=sys.stderr)
        sys.exit(1)


def compare_trained(argv, line):
    p = argparse.ArgumentParser(prog="compare_trained.py")
    p.add_argument("files", nargs="+")
    p.add_argument("--base-model", required=True)
    p.add_argument("--json", type=Path)
    p.add_argument("--record", action="append", type=Path, default=[])
    args, _ = p.parse_known_args(argv)
    fail_now(line)
    if len(args.files) < 2:
        p.error("give REF and at least one OTHER file")
    needs_files(args.files, "compare_trained.py")
    if args.record:                              # each file against the one run of the records that names it
        runs = [(safe(r["name"]), arm, a.get("sha256") or a.get("sha256_master"))
                for path in args.record for r in json.loads(path.read_text())["runs"] if "error" not in r
                for arm, a in r["arms"].items()]
        for f in args.files:
            m = re.fullmatch(r"(.+)\.([a-z]+)\.master\.safetensors", Path(f).name)
            hits = [sha for name, arm, sha in runs if m and (name, arm) == m.groups()]
            if len(hits) != 1:
                print(f"compare_trained.py: {f}: {len(hits)} runs of the records name it: refused", file=sys.stderr)
                return 2
            if Path(f).read_text().strip() != hits[0]:
                print(f"compare_trained.py: {f}: not the tensors its run recorded", file=sys.stderr)
                return 1
    data = dict(reference=args.files[0], others={f: dict(identical_share=1.0) for f in args.files[1:]})
    if args.json:
        write_json(args.json, data)
    print(json.dumps(data), flush=True)
    return 0


def patch_mgwi(argv, line):
    fail_now(line)
    release, exported, packed = argv[:3]
    needs_files([release, exported], "patch_mgwi.py")
    Path(packed).write_text("packed\n")
    if "--json" in argv:
        write_json(argv[argv.index("--json") + 1], dict(patched=exported))
    return 0


def code_moves(argv, line):
    p = argparse.ArgumentParser(prog="code_moves.py")
    p.add_argument("bases", nargs="+")
    p.add_argument("--model", required=True)
    p.add_argument("--extra-bits", default="0")
    args = p.parse_args(argv)
    fail_now(line)
    needs_files([f"{b}.exported.safetensors" for b in args.bases], "code_moves.py")
    print(json.dumps(dict(files=[Path(b).name for b in args.bases])), flush=True)
    return 0


def generate(argv, line):
    fail_now(line)
    needs_files([argv[0]], "generate.py")
    print("The capital of France is Paris.")
    return 0


def summarize(argv, line, prog):
    fail_now(line)
    if prog == "tools/summarize_text.py":
        work, out = Path(argv[0]), Path(argv[1])
        arms = {a: json.loads(f.read_text()) for a in ("fp", "int") if (f := work / a / f"text.{a}.json").is_file()}
        write_json(out / "summary.json", dict(arms=sorted(arms)))
        (out / "summary.md").write_text(f"stand-in text summary: {', '.join(sorted(arms)) or 'no arm'}\n")
    elif prog == "tools/summarize_edits.py":
        done = sorted(d.name for d in Path(argv[0]).iterdir() if (d / "results.json").is_file())
        print(f"stand-in edits summary: {', '.join(done) or 'none'}")
    elif prog == "tools/summarize_run.py":
        needs_files([f"{argv[0]}/results.json"], prog)
        print("stand-in run summary")
    elif prog == "tools/summarize_controls.py":
        needs_files([f"{argv[0]}/results.json", f"{argv[0]}/controls/vs_int.json"], prog)
        print("stand-in controls summary")
    elif prog == "tools/pick_v2.py":
        files = [a for a in argv if a.endswith("results.json")]
        needs_files(files, prog)
        if "--json" in argv:
            write_json(argv[argv.index("--json") + 1], dict(pick="B_mlp14_t0.9_dz8192", rows=[dict(
                name="B_mlp14_t0.9_dz8192", train="mlp@14", tau_edit=0.9, dz=8192)]))
        print("stand-in pick")
    return 0


def inline(code, argv):
    """-c code: the faked label, or None to run it on the real interpreter."""
    if "selftest" in code:
        return "-c:selftest"
    if "pyarrow" in code:
        return "-c:parquet"
    if "torch" in code:
        return "-c:codes"
    return None


def run_inline(label, argv, line):
    fail_now(line)
    if label == "-c:selftest":
        print(json.dumps({"ok": True}))
    elif label == "-c:parquet":
        Path(argv[1]).write_text("stand-in text from a parquet file\n")
        write_json(argv[2], dict(source_kind="stand-in parquet"))
    elif label == "-c:codes":
        needs_files([f"{argv[0]}/codes.fp.pt", f"{argv[0]}/codes.int.pt"], label)
        write_json(argv[1], {"t0": dict(weights=4, identical=4)})
    return 0


def main(argv):
    opts = []
    while argv and argv[0] in ("-B", "-u", "-I", "-E", "-s", "-S"):
        opts.append(argv.pop(0))
    real = [os.environ["STANDIN_PYTHON"]] + opts
    if argv[:1] == ["-c"] and len(argv) > 1:
        label = inline(argv[1], argv[2:])
        if label is None:
            os.execv(real[0], real + argv)
        line = " ".join([label] + argv[2:])
        log(line)
        return run_inline(label, argv[2:], line)
    prog = argv[0] if argv else "-"
    key = "generate.py" if prog.endswith("/generate.py") else prog
    if key not in FAKED and key != "generate.py":
        os.execv(real[0], real + argv)
    line = " ".join([key] + argv[1:])
    log(line)
    rest = argv[1:]
    if key == "finetune.py":
        return finetune(rest, line)
    if key in ("tools/check_core.py", "tools/probe_ranges.py"):
        return check_like(rest, line, key)
    if key == "tools/tail_mass.py":
        return tail_mass(rest, line)
    if key == "tools/state_ladder.py":
        return state_ladder(rest, line)
    if key == "tools/compare_trained.py":
        return compare_trained(rest, line)
    if key == "tools/patch_mgwi.py":
        return patch_mgwi(rest, line)
    if key == "tools/code_moves.py":
        return code_moves(rest, line)
    if key == "generate.py":
        return generate(rest, line)
    return summarize(rest, line, key)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
