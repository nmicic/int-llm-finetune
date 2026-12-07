"""Stand-in for finetune.py in the sandbox of tests/tools/models (this workstation has no PyTorch). sandbox.sh
copies it to the sandbox as finetune.py; it runs on numpy through the torch and safetensors stand-ins of stubs/.

What it keeps of finetune.py, for the calls tools/run_models.sh makes (one run per process, no --sweep):
  - the command line: the same flags, the core flags from intft/flags.py (add_core_flags, core_options), so
    --legacy together with --frac is refused with exit status 2 as finetune.py refuses it;
  - results.json: model, fp_dtype, reference (with a float arm: finetune.py's wording of the float model it
    trained), float64x_lean (--fp-lean), checkpoint (parameters, files and bytes of the checkpoint), start_weights
    (finetune.py start_weights: sha256 over the checkpoint's tensors sorted by name, one line "NAME [SHAPE]
    SHA256" per tensor, the inner SHA256 of its float32 values; the same in every process of one checkpoint),
    base_answers (the lists of --data), batch.shape, runs[0] with name, args (every value as str), tensors,
    weights, arms.fp (history, seconds_per_step, peak_gpu_gib, sha256_master, exported_sha256), arms.int
    (core_options, history, seconds_per_step, peak_gpu_gib, sha256, exported_sha256, grad_check with
    --grad-check, peak_gpu_gib_with_float with --release-float), compare (--arm both: answers and
    codes_exported), summary (first_pass_step of the first arm);
  - the float precision: --fp-dtype float64 and float64x only with --arm fp, --fp-lean only with float64x (exit
    status 1 with finetune.py's reason otherwise); a float64 arm (float64 or float64x, lean or not) slips by its
    own seed, so float64x with and without --fp-lean end at the same codes, other than float32's;
  - the order of side effects: the float arm, results saved, the integer arm, results saved, then with
    --save-trained the master tensors DIR/<name>.<arm>.master.safetensors (characters other than A-Z a-z 0-9
    _ . - of the run name as _), then results saved again;
  - the hashes: sha256_master of the float arm (names, then float32 values, sorted by name), sha256 of the
    integer arm (names, then the master codes value * 2^(F + extra_bits) as int32), as tools/precision_ladder.py
    load_run recomputes them from the files.
"Training" moves 2% of the codes of each trained tensor by one release step per step, chosen by a seed of model,
--train, tensor and step, so two runs of the same settings end at the same codes. The float arm and an integer
arm that is not exact add a few slips of their own: an integer arm is exact (it ends at the trajectory itself)
when --frac >= 24, --grad-bits >= 32 and no --state, so the default core and --legacy end at different codes.
Every trained tensor is a 2-D MLP projection of the sandbox model, fraction F = 12 (intft.grid.start_fraction).

Failure hooks (environment), for the run named NAME (finetune.py's name: TRAIN_sSTEPS_lrLR_xEXTRA_dzDZ):
  SB_FAIL=NAME:WHERE[+WHERE...][,NAME:WHERE...]  each WHERE given for NAME applies; WHERE is
    start    stop before anything is written (exit status 1)
    fp       the float arm raises (exit status 1; no results.json, as finetune.py without --sweep)
    int      the integer arm raises (exit status 1; with --arm both, results.json holds the float arm only; with
             --arm int, a process of one arm, no results.json is written, as finetune.py without --sweep)
    tensors  writing the tensors fails (OSError, no space left; exit status 1)
    corrupt  the integer arm's tensor file (with --arm fp: the float arm's) holds other codes than the ones its
             recorded hash (sha256, sha256_master) hashes (one code changed): a file that is not this run's
    oom      the float arm runs out of GPU memory: results.json holds the record so far and did_not_fit (stage
             "float arm", the message, error_type OutOfMemoryError, matched, peak, allocated, reserved and total
             GiB, the run), exit status 1, as finetune.py records torch.cuda.OutOfMemoryError
    oom-int  the integer arm does not fit: did_not_fit as above with stage "integer arm", a RuntimeError holding
             CUBLAS_STATUS_ALLOC_FAILED (matched), as finetune.py records cuBLAS failing to allocate
  SB_WEIGHTS=PROCESS:HOW[,PROCESS:HOW...]  the process whose --out folder is named PROCESS (e.g. smol135-int)
             records other start weights (HOW other: the digest of the checkpoint with one value one ulp off) or
             none (HOW none: no start_weights, as a record written before finetune.py recorded them)
  SB_NO_PASS=1  no evaluation passes: summary first_pass_step is null (the probe then uses MAX_STEPS)
Exit status: 0 done; 1 a run failed (as above, or a missing model folder); 2 refused arguments (argparse).
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "intft"))
import flags                  # noqa: E402  (intft/flags.py, standard library only)
import safetensors            # noqa: E402  (stubs/: the sandbox reader and writer, on PYTHONPATH)
import safetensors.torch      # noqa: E402

F = 12
LISTS = ("edit_train", "edit_heldout", "preserve_train", "control_heldout")
TESTS = ("edit_test", "control_test", "edit_test2", "control_test2")


def make_parser():
    p = argparse.ArgumentParser(description="finetune.py stand-in (tests/tools/models)")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/capital_edit.json"))
    p.add_argument("--format", default="auto")
    p.add_argument("--train", default="mlp@20")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--lr-codes", type=int, default=1)
    p.add_argument("--extra-bits", type=int, default=0)
    p.add_argument("--deadzone-q8", type=int, default=0)
    p.add_argument("--arm", default="fp", choices=["fp", "int", "both"])
    p.add_argument("--gemm", default="int8")
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--max-new", type=int, default=24)
    p.add_argument("--need-heldout", type=int, default=4)
    p.add_argument("--name", default=None)
    p.add_argument("--grad-check", action="store_true")
    p.add_argument("--save-trained", type=Path)
    p.add_argument("--save-master-only", action="store_true")
    p.add_argument("--batch-rows", type=int, default=0)
    p.add_argument("--test", action="store_true")
    p.add_argument("--state", default="")
    p.add_argument("--betas", default="58982,64881")
    p.add_argument("--tau-edit", type=float, default=None)
    p.add_argument("--tau-keep", type=float, default=0.9)
    p.add_argument("--release-float", action="store_true")
    p.add_argument("--fp-dtype", default="float32", choices=["float32", "float64", "float64x"])
    p.add_argument("--fp-lean", action="store_true")
    p.add_argument("--expect-master", type=Path)
    p.add_argument("--max-logit-gap", type=float, default=0.05)
    flags.add_core_flags(p)
    return p


def seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def train(base, model, spec, steps, extra, flavour, slips):
    """Master codes (value * 2^(F + extra)) after `steps` steps: the shared trajectory, plus `slips` moves per
    step seeded by `flavour` (none: the exact trajectory)."""
    unit = 1 << extra
    out = {}
    for n, c in base.items():
        cur = c.copy() << extra
        for s in range(1, steps + 1):
            r = np.random.default_rng(seed(model, spec, n, s))
            move = r.random(c.shape) < 0.02
            cur = cur - np.where(move, r.choice([-unit, unit], size=c.shape), 0)
            if slips:
                rf = np.random.default_rng(seed(model, spec, n, s, flavour))
                idx = rf.integers(0, c.size, size=slips)
                cur.reshape(-1)[idx] += rf.choice([-unit, unit], size=slips)
        out[n] = cur
    return out


def release(master, extra):
    """Release codes of master codes: round half away from zero of master / 2^extra (the exporter's rule)."""
    if not extra:
        return master
    x = master.astype(np.float64) / (1 << extra)
    return (np.copysign(np.floor(np.abs(x) + 0.5), x)).astype(np.int64)


def scores(n, test, seed_parts):
    """An evaluation: counts within the list sizes n, the same for the same seed_parts."""
    r = np.random.default_rng(seed(*seed_parts))
    s = dict(edit_train=n["edit_train"], edit_heldout=int(r.integers(n["edit_heldout"] - 1, n["edit_heldout"] + 1)),
             control_same=n["control_heldout"], preserve_same=n["preserve_train"],
             facts_control_heldout=dict(kept=n["control_heldout"], applicable=n["control_heldout"]))
    if test:
        s.update(edit_test=n.get("edit_test", 0), control_test_same=n.get("control_test", 0),
                 facts_control_test=dict(kept=n.get("control_test", 0), applicable=n.get("control_test", 0)))
    return s


# finetune.py's wording of the float model a float arm trained (REFERENCE, intft/floatref.py FULL and LEAN)
REFERENCE = dict(float32="float32, the model as transformers runs it in float32",
                 float64="float64, model.double() as transformers runs it (rotary tables and norms in float32)",
                 float64x="float64x: float64 arithmetic throughout, the rotary tables computed exactly and the norms "
                          "in float64; every weight stored as float64",
                 lean="float64x: float64 arithmetic throughout, the rotary tables computed exactly and the norms in "
                      "float64; the frozen projection weights stored as float32 and converted to float64, exactly, "
                      "where they are used")


def state_sha(state):
    """finetune.py state_sha: names, then float32 values, sorted by name."""
    h = hashlib.sha256()
    for s in sorted(state):
        h.update(s.encode())
        h.update(np.asarray(state[s], dtype=np.float32).tobytes())
    return h.hexdigest()


START_WEIGHTS = ("sha256 over the parameters sorted by name (a tied embedding and head once), one line per tensor: "
                 "NAME [SHAPE] SHA256 of its float32 values (C order, little-endian), as the float model holds "
                 "them after loading and snapping onto the release grid")


def start_weights(ckpt, other=False):
    """finetune.py start_weights over the checkpoint's tensors (the sandbox's are on the grid already); other: the
    first value of the first tensor one ulp off (other start weights)."""
    outer = hashlib.sha256()
    for i, k in enumerate(sorted(ckpt)):
        v = np.ascontiguousarray(ckpt[k], dtype=np.float32).copy()
        if other and i == 0:
            v.reshape(-1)[0] = np.nextafter(v.reshape(-1)[0], np.float32(np.inf))
        outer.update(f"{k} {list(v.shape)} {hashlib.sha256(v.astype('<f4').tobytes()).hexdigest()}\n".encode())
    return dict(sha256=outer.hexdigest(), tensors=len(ckpt), method=START_WEIGHTS, seconds=0.0)


def main():
    parser = make_parser()
    a = parser.parse_args()
    if a.release_float and a.arm != "int":
        raise SystemExit("--release-float: one run with --arm int only (the float weights are freed)")
    if a.fp_dtype != "float32" and a.arm != "fp":
        raise SystemExit(f"--fp-dtype {a.fp_dtype}: one float precision per process, --arm fp only")
    if a.fp_lean and a.fp_dtype != "float64x":
        raise SystemExit("--fp-lean: with --fp-dtype float64x only (the lean form of the exact float64 reference)")
    fail = {}
    for x in os.environ.get("SB_FAIL", "").split(","):
        if x:
            k, v = x.split(":", 1)
            fail.setdefault(k, set()).update(v.split("+"))
    weights_how = dict(x.split(":", 1) for x in os.environ.get("SB_WEIGHTS", "").split(",") if x).get(a.out.name)
    cfg = json.loads((a.model / "config.json").read_text())        # a missing model folder stops here
    layers = cfg["num_hidden_layers"]
    with safetensors.safe_open(str(a.model / "model.safetensors")) as h:
        ckpt = {k: h.get_tensor(k).a for k in h.keys()}
    data = json.loads(a.data.read_text())
    lists = LISTS + (TESTS if a.test else ())
    base_answers = {k: ["sandbox answer"] * len(data[k]) for k in lists if k in data}
    n = {k: len(v) for k, v in base_answers.items()}
    rows = a.batch_rows or n["edit_train"] + n["preserve_train"]
    m = re.fullmatch(r"mlp@(\d+)", a.train)
    if not m or int(m[1]) >= layers:
        raise SystemExit(f"--train {a.train}: the stand-in trains mlp@L of a layer L < {layers}")
    sel = [f"model.layers.{m[1]}.mlp.{k}_proj.weight" for k in ("gate", "up", "down")]
    base = {s: np.round(ckpt[s].astype(np.float64) * 2.0 ** F).astype(np.int64) for s in sel}
    name = a.name or f"{a.train}_s{a.steps}_lr{a.lr_codes}_x{a.extra_bits}_dz{a.deadzone_q8}"

    def failing(where):
        return where in fail.get(name, ())
    print(f"=== run 1/1 {name}: {len(sel)} tensors, {sum(b.size for b in base.values())} weights", flush=True)
    if failing("start"):
        raise SystemExit(f"sandbox: {name} stopped at the start (SB_FAIL)")
    a.out.mkdir(parents=True, exist_ok=True)
    run = dict(name=name, args={k: str(v) for k, v in vars(a).items()}, tensors=sel,
               weights=sum(b.size for b in base.values()), arms={})
    ref = {} if a.arm == "int" else dict(reference=REFERENCE["lean" if a.fp_lean else a.fp_dtype])
    if a.fp_lean:
        ref["float64x_lean"] = dict(kept=dict(modules=2 * layers, weights=2 * layers * 64, dtypes=["float32"]))
    size = (a.model / "model.safetensors").stat().st_size
    checkpoint = dict(parameters=int(sum(v.size for v in ckpt.values())), files=1, file_bytes=size,
                      stored_bytes=int(sum(v.nbytes for v in ckpt.values())),
                      loaded_bytes=int(sum(v.size for v in ckpt.values())) * 4, loaded_dtypes=["torch.float32"])
    start = {} if weights_how == "none" else dict(start_weights=start_weights(ckpt, weights_how == "other"))
    results = dict(model=a.model.name, fp_dtype=a.fp_dtype, **ref, checkpoint=checkpoint, **start,
                   base_answers=base_answers, batch=dict(shape=[rows, 40]), runs=[run], summary=[])

    def save():
        (a.out / "results.json").write_text(json.dumps(results, indent=1) + "\n")

    def nofit(stage, msg, error_type, matched, runs):
        """finetune.py did_not_fit: the record so far (runs: the runs saved so far) and did_not_fit; exit 1."""
        rec = dict(results, runs=runs, did_not_fit=dict(
            stage=stage, message=msg, error_type=error_type, matched=matched, peak_gpu_gib=30.9, allocated_gib=30.1,
            reserved_gib=31.0, total_gib=31.36, run={k: run[k] for k in ("name", "args", "tensors", "weights")}))
        (a.out / "results.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({"did_not_fit": rec["did_not_fit"]}), flush=True)
        sys.exit(1)

    passed = None if os.environ.get("SB_NO_PASS") == "1" else min(3, a.steps)
    states = {}
    model = a.model.name
    if a.arm in ("fp", "both"):
        if failing("fp"):
            raise RuntimeError("sandbox: the float arm failed (SB_FAIL)")
        if failing("oom"):
            nofit("float arm", "CUDA out of memory. Tried to allocate 1.50 GiB (sandbox, SB_FAIL)", "OutOfMemoryError",
                  "torch.cuda.OutOfMemoryError", [])
        st = train(base, model, a.train, a.steps, a.extra_bits, "fp32" if a.fp_dtype == "float32" else "fp64", 1)
        fl = {s: (c.astype(np.float64) * 2.0 ** -(F + a.extra_bits)).astype(np.float32) for s, c in st.items()}
        h = hashlib.sha256()
        for s in sorted(fl):
            h.update(s.encode())
            h.update(fl[s].tobytes())
        hist = [dict(step=i, loss=100.0 - i, moved=5, full_loss=100.0 - i) for i in range(1, a.steps + 1)]
        hist[-1].update(scores(n, a.test, (model, name, "fp")))
        run["arms"]["fp"] = dict(history=hist, seconds_per_step=0.1, first_step_seconds=0.2, peak_gpu_gib=1.0,
                                 weights_changed=int(sum((release(st[s], a.extra_bits) != base[s]).sum() for s in st)),
                                 sha256_master=h.hexdigest(),
                                 exported_sha256=state_sha({s: release(c, a.extra_bits) * 2.0 ** -F
                                                            for s, c in st.items()}))
        results["summary"].append(dict(run=name, arm="fp", train=a.train, first_pass_step=passed))
        if failing("corrupt") and a.arm == "fp":
            first = sorted(fl)[0]
            fl[first].reshape(-1)[0] += np.float32(2.0 ** -(F + a.extra_bits))
        states["fp"] = (st, fl)
        save()
    if a.arm in ("int", "both"):
        if failing("int"):
            raise RuntimeError("sandbox: the integer arm failed (SB_FAIL)")
        if failing("oom-int"):
            nofit("integer arm", "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)` "
                  "(sandbox, SB_FAIL)", "RuntimeError", "CUBLAS_STATUS_ALLOC_FAILED", [run] if run["arms"] else [])
        core = flags.core_options(a)
        exact = core["frac"] >= 24 and (core["grad_bits"] or 0) >= 32 and not a.state
        flavour = f"int{core['frac']}-{core['res_frac']}-{core['grad_bits']}-{a.state}"
        st = train(base, model, a.train, a.steps, a.extra_bits, flavour, 0 if exact else 2)
        h = hashlib.sha256()
        for s in sorted(st):
            h.update(s.encode())
            h.update(st[s].astype(np.int32).tobytes())
        hist = [dict(step=i, loss=100.0 - i, full_loss=100.0 - i, moved=5, clamped=0, seconds=0.1)
                for i in range(1, a.steps + 1)]
        it = dict(build_seconds=0.1, gemm=a.gemm, core_options=core, history=hist, seconds_per_step=0.3,
                  first_step_seconds=0.4, peak_gpu_gib=2.0, sha256=h.hexdigest(),
                  exported_sha256=state_sha({s: release(c, a.extra_bits) * 2.0 ** -F for s, c in st.items()}))
        if a.release_float:
            it["peak_gpu_gib_with_float"] = 3.0
        if a.grad_check:
            it["grad_check"] = dict(tensors={s: dict(cos=1 - 1e-7, rel_l2=1e-4, sign_agree=0.9999,
                                                     sign_agree_weighted=0.99999) for s in sel})
        if a.arm == "int":
            hist[-1].update(scores(n, a.test, (model, name, "int")))
            results["summary"].append(dict(run=name, arm="int", train=a.train, first_pass_step=passed))
        run["arms"]["int"] = it
        fl = {s: (c.astype(np.float64) * 2.0 ** -(F + a.extra_bits)).astype(np.float32) for s, c in st.items()}
        if failing("corrupt"):
            first = sorted(fl)[0]
            fl[first].reshape(-1)[0] += np.float32(2.0 ** -(F + a.extra_bits))
        states["int"] = (st, fl)
        save()
    if "fp" in states and "int" in states:
        fpc = {s: release(states["fp"][0][s], a.extra_bits) for s in sel}
        itc = {s: release(states["int"][0][s], a.extra_bits) for s in sel}
        total = sum(b.size for b in base.values())
        same = sum(int((fpc[s] == itc[s]).sum()) for s in sel)
        either = sum(int(((fpc[s] != base[s]) | (itc[s] != base[s])).sum()) for s in sel)
        ev = scores(n, a.test, (model, name, "both"))
        run["compare"] = dict(
            answers={k: dict(ev) for k in ("int-trained/int-forward", "int-trained/fp-forward",
                                           "fp-trained/int-forward", "fp-trained/fp-forward")},
            codes_exported=dict(total=total, identical=same, identical_share=same / total, moved_either=either,
                                moved_first=sum(int((itc[s] != base[s]).sum()) for s in sel),
                                moved_second=sum(int((fpc[s] != base[s]).sum()) for s in sel),
                                identical_share_of_moved=(either - (total - same)) / either if either else None))
        save()
    if a.save_trained:
        a.save_trained.mkdir(parents=True, exist_ok=True)
        stem = a.save_trained / re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        for arm, (_, fl) in states.items():
            if failing("tensors"):
                raise OSError(28, "No space left on device")
            safetensors.torch.save_file(fl, f"{stem}.{arm}.master.safetensors")
    save()
    print("=== summary")
    for row in results["summary"]:
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
