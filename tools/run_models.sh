#!/bin/sh
# Fine-tunes other checkpoints than TinyLlama with both arms, on the GPU host, and writes OUT/summary.md. Per model
# (a folder $MODELS_DIR/<model>, config.local.sh):
#   1. the core check (tools/check_core.py: gradients on all@<middle> and all@<layers-2>, integer against float
#      answers on the untrained model) -> OUT/<model>.check.json; CHECK=0 reuses an existing one, CHECK=none skips it;
#   2. with STEPS=probe only: the float arm alone, evaluated every EVAL steps up to MAX_STEPS (OUT/<model>/probe);
#      the first step with every edit_train prompt edited and >= NEED edit_heldout prompts is the step count
#      (MAX_STEPS when no evaluation gets there);
#   3. both arms for that many steps on the MLP of one layer, round(DEPTH * layers) (layers-2 when DEPTH is empty):
#      in one process (OUT/<model>), or one arm per process for a model folder larger than SPLIT_GB (below).
# The invocation takes the host's shared lock once (tools/lib.sh hold_lock), after the checks of its input that need
# no lock and before it writes anything, and holds it to its end: two invocations never run side by side on a host,
# and the checks of what OUT and the work folder hold are made with the lock held. Every process is logged with
# run_logged.
#
# Variables (environment):
#   OUT (required) the results folder. Refused: a committed folder (the seven below), a folder inside one or holding
#       one, a path git tracks, the FROM folder, and (checked with the lock held) an OUT that already holds output of
#       a requested model (<model>, <model>-fp, <model>-int, <model>-fp64x-lean, <model>-fp64x and their logs,
#       <model>-arms-codes.json, <model>.check.json unless CHECK=0)
#   MODELS ("smol135 smol360 smol17 jp150 jp440 qwen25 qwen3 olmo phi3"; with FROM: the models FROM holds)
#   CORE  the integer core options (intft/flags.py: "--legacy", or e.g. "--frac 24 --res-frac 32 --grad-bits 32"),
#       for tools/check_core.py and the integer arm (the run of both arms, or <model>-int), not for the float-only
#       processes (probe, <model>-fp). Empty: with FROM, the options each record holds (python3 intft/flags.py
#       words RECORD: --legacy for a record made before core options were recorded); without FROM, the defaults
#       --frac 24 --res-frac 32 --grad-bits 32. Always passed as explicit flags, so commands.txt shows them.
#   EXTRA (0) extra_bits   DZ (4096) deadzone_q8   LR (1) lr_codes   STEPS (probe, or a number)   MAX_STEPS (64)
#   EVAL (4)   NEED (4) need_heldout   DEPTH (0.77; empty = layers-2)   CHECK (1, 0 or none)
#   TEST (1: also answer the test lists)   GRAD (1: the step-0 gradient check in the run; 0 skips it)
#   ROWS (0 = the whole batch; N: both arms train on the first N batch rows only)
#   ARGS  more finetune.py arguments for every training process, e.g. recipe v2: "--data data/capital_edit_v2.json
#       --betas 0,0 --tau-edit 0.7 --tau-keep 0.9" with STEPS=128 EVAL=8 (the runs end by themselves). Refused when
#       it holds a core option (they go in CORE) or one this script sets per process (--model, --out, --arm,
#       --save-trained, --save-master-only, --release-float, --sweep, --fp-dtype, --fp-lean, --expect-master; with
#       F64 also --name)
#   SPLIT_GB (6) a model folder larger than this many GiB runs the two arms as separate processes, OUT/<model>-fp
#       and OUT/<model>-int (--release-float), with no cross answers. Their trained master tensors go to
#       WORK/<model>, WORK being the work folder of this OUT (tools/lib.sh work_dir models KEY, KEY the OUT as a
#       path from the repo root: runs/models/<KEY made safe>.<checksum of KEY>), claimed with claim_work, which
#       writes KEY into WORK/.out. Two OUT never share a WORK. Refused: a WORK whose .out names another OUT, and a
#       WORK that still holds what an earlier invocation of this OUT kept (trained tensors of a model whose
#       comparison was not made; the refusal prints them and how to remove them); a WORK holding only .out is
#       reused. Each file is first checked against the hash its training process recorded
#       (tools/precision_ladder.py load_checked: sha256 of the integer arm, sha256_master of the float arm; step
#       <model>-tensors, which also requires one start-weights digest, below), then compared
#       (tools/compare_trained.py -> OUT/<model>-arms-codes.json). The tensors are removed only after that
#       comparison succeeded; otherwise they stay, and the script prints where they are, how to compare them (when
#       their check passed: compare_trained.py --record checks them against the records again) and how to remove
#       them. WORK, with its .out, goes when it holds nothing else.
#   F64 (empty or none: off; words lean, full, each once) float64 references as processes of their own, for every
#       model, which then runs one arm per process whatever its size (SPLIT_GB below): after <model>-fp (float32)
#       and <model>-int, lean adds <model>-fp64x-lean (finetune.py --arm fp --fp-dtype float64x --fp-lean: float64
#       arithmetic throughout, the rotary tables computed exactly and the norms in float64, the frozen projection
#       weights stored as float32 and converted to float64, exactly, where they are used) and full adds
#       <model>-fp64x (--fp-dtype float64x, the same arithmetic with every weight stored as float64), in that
#       order, with the same arguments as <model>-fp and --name <run>-fp64x-lean or <run>-fp64x (<run>: the run
#       name the integer process recorded, or the float32 one when the integer one did not fit). Every process
#       loads the same checkpoint folder. They run only when <model>-fp finished (they need at least its memory)
#       and <model>-int finished or did not fit (below). A float64x process that fails otherwise than by not
#       fitting (e.g. finetune.py refuses the exact float64 reference for the model's rotary type) fails the
#       model; the processes that finished are still checked and compared. The tensor check then takes the tensor
#       file of every process that finished and also requires one run (the float64x names as above), one recipe
#       (train, steps, lr_codes, extra_bits, deadzone_q8, betas, batch_rows, data, format, tau_edit, tau_keep,
#       replay_gate, max_new, test), one start (base answers, batch, fractions and the checkpoint as stored, where
#       recorded) and one start-weights digest (below) in every process; the comparison is compare_trained.py
#       --pairs with --record of every process (float32 the reference, then the integer arm, then the float64x
#       ones; the first that finished is the reference), and summary.md adds summarize_models.py --arms (the
#       checkpoint, the trained weights, each process naming its reference, every pair).
#   FROM  a results folder this script wrote: rerun its recorded runs. Each model takes --train, the step count,
#       deadzone, batch rows, extra_bits, lr_codes, the evaluation interval, the in-run gradient check, --test and
#       --need-heldout of its record ($FROM/<model>-int/results.json when it exists, else $FROM/<model>/results.json)
#       instead of DEPTH, STEPS, DZ, ROWS, EXTRA, LR, EVAL, GRAD, TEST and NEED; no probe. EVAL, GRAD, TEST or NEED
#       set in the environment override the record, and a value the record lacks is printed as "not recorded" with
#       the variable's value used. It also carries --data, --betas, --tau-edit, --tau-keep, --state, --gemm,
#       --format and --max-new: a recorded value other than finetune.py's default is passed and printed; one given in
#       ARGS ("--flag value" or "--flag=value") wins and is printed as an override; one the record lacks is printed
#       as "not recorded" and finetune.py's default is used (a --state the args lack is taken from the integer arm's
#       describe.state_bits when that shows a state narrower than 64 bits). OUT/from_hashes.txt then says, per
#       model that finished, whether the rerun's trained tensors hash as recorded (fp sha256_master, int sha256).
#       Refused: a requested model without a record, or (without CORE) a record that holds no integer arm. The
#       float64x processes of a folder F64 wrote are not models (nor rerun: give F64 again to rerun them; their
#       hashes are not in from_hashes.txt).
#
# Did not fit: a finetune.py process that stops because the run did not fit in GPU memory (CUDA out of memory, or a
# RuntimeError naming CUBLAS_STATUS_ALLOC_FAILED or "CUDA out of memory"; its results.json records did_not_fit, its
# exit status is 1), whichever it is (float32, integer, float64x lean or full, the run of both arms, the probe), is
# shown as "did not fit" with its stage, the message, what it had allocated and reserved, its peak and what
# finetune.py matched: in status.txt, and in summary.md (--moved, and --arms when a float32 or integer process did
# not fit). One arm per process: two or more processes that finished are checked and compared and the model is
# partial; one that finished alone keeps its tensors in WORK/<model> (nothing to compare it with) and the model is
# partial; when none finished the model "did not fit: no process finished", which is not a failure. A process that
# fails otherwise fails the model.
# Start weights: every finetune.py process records start_weights.sha256 (finetune.py start_weights: a SHA-256 of
# the weights it starts from, taken before the float reference, the integer copy and training). The tensor check
# requires one digest in every process that recorded one and prints it ("same start weights:
# start_weights.sha256 <digest> in <processes>"); a process whose record has none is named as not checked.
#
# OUT gets, per invocation (appended; each block headed "# invocation <UTC time> ..."): commands.txt (every step as
# "NAME: python3 ...", the model folder written as $MODELS_DIR), status.txt (each model's outcome),
# source_sha256.txt (the sources, hashed at the start, and again at the end when they changed), with FROM
# from_hashes.txt; exit_codes.txt ("NAME STATUS" per step); then summary.md over every model in OUT
# (tools/summarize_models.py: the checks table when OUT holds checks, then --moved, and --arms when OUT holds a
# float64x process or a float32 or integer process that did not fit), replaced only when it is written in full. The
# last line counts the models: "=== N ok (of them P partial), D did not fit, F failed".
# Exit status (docs/conventions.md): 0 every model finished; 1 every model failed (a step failed: none finished or
# did not fit), or the summary could not be written; 2 refused input, nothing written or deleted; 3 not every model
# finished, but one finished or did not fit: a model failed (an arm, the core check, also one that skipped a
# float64 reference (check_core.py exit 3, or refs_skipped in a check CHECK=0 reuses), the tensor check or the
# comparison), is partial (one of its processes did not fit) or did not fit (none of its processes finished):
# status.txt names it, the other models (processes) ran and summary.md is written;
# 75 the shared lock stayed busy for two hours: nothing ran and nothing was written, and the same command can be
# given again.
#
# The committed folders, and how each is rerun with today's code from what its files record (to a new OUT; with no
# core options recorded the rerun uses --legacy, which reproduces the first results' hashes for TinyLlama; whether it
# gives these models' recorded codes is not checked here: the rerun's from_hashes.txt says):
#   results/models            FROM=results/models OUT=<new>: --legacy for every model, the core check rerun too.
#       Not recorded: betas, tau_edit and tau_keep for jp150, jp440, qwen25, qwen3, smol135, smol17 and smol360
#       (finetune.py's defaults are used, printed as "not recorded"), batch_rows for jp150, jp440, qwen25 and qwen3
#       (0, the whole batch, is used), state for all (none of their describe.state_bits is narrower than 64 bits, or
#       it is absent: the full state is used). phi3 ran one arm per process: its settings are phi3-int's (phi3/
#       holds only the float arm of the run of both arms that ran out of memory, phi3.both-arms-oom.log).
#   results/models-moved      FROM=results/models-moved CHECK=none OUT=<new>: --legacy; test False and eval every 4
#       come from the records; state not recorded (full state). The folder holds no checks.
#   results/models-f24-g32    FROM=results/models-f24-g32 CHECK=none OUT=<new>: --frac 24 --res-frac 32 --grad-bits 32
#       from the records. It was run with these flags in ARGS before CORE existed: the same settings, except that
#       phi3's float process got them too, which the float arm does not use.
#   results/models-v2         FROM=results/models-v2 CHECK=none OUT=<new>: --legacy; --data data/capital_edit_v2.json
#       --betas 0,0 --tau-edit 0.9 and 128 steps come from the records.
#   results/models-tries      FROM=results/models-tries/dz2048 CHECK=none OUT=<new> (smol135, smol360) and
#       FROM=results/models-tries/dz4096 MODELS="smol135 smol360" CHECK=none OUT=<new>: --legacy; batch_rows not
#       recorded for smol135 (both) and dz4096/smol360. dz4096/smol17 holds a float arm only: this script cannot
#       rerun it as it ran (it trains both arms); FROM=results/models-tries/dz4096 MODELS=smol17 CORE=--legacy
#       CHECK=none OUT=<new> runs its settings with both arms.
#   results/models-smol17-full FROM=results/models-smol17-full OUT=<new>: --legacy, the whole batch (batch_rows 0).
#   results/models-master-x5  cannot be reproduced: it trained with an eight-prompt preserve set (base_answers),
#       while data/capital_edit.json has held 24 since its only commit (7f84059); test, batch_rows, betas and tau were
#       not recorded; its olmo and phi3 checks recorded an error (layout not supported then) and they did not train.
#       The closest: FROM=results/models-master-x5 CHECK=none TEST=0 OUT=<new> (extra_bits 5, dz 0, 16 steps,
#       eval 8 from the records; --legacy).
# From the workstation (a value with spaces is quoted inside the word, docs/conventions.md):
#   PULL=models-rerun tools/remote.sh FROM=results/models OUT=results/models-rerun tools/run_models.sh
#   PULL=models-f20 tools/remote.sh OUT=results/models-f20 "CORE='--frac 20 --res-frac 28 --grad-bits 32'" \
#     tools/run_models.sh
#   PULL=large-model tools/remote.sh FROM=results/models-f24-g32 MODELS=phi3 CHECK=none "F64='lean full'" \
#     OUT=results/large-model tools/run_models.sh
#   PULL=large-model-7b tools/remote.sh MODELS=qwen7 STEPS=20 EVAL=20 CHECK=none OUT=results/large-model-7b \
#     tools/run_models.sh      (phi3's recipe of results/models-f24-g32 on a 7B checkpoint, float32 and integer
#                               processes; expected: neither fits, "did not fit: no process finished", exit 3)
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
cd "$(dirname "$0")/.."
. ./config.local.sh
. ./tools/lib.sh
refuse() { echo "run_models.sh: $*; nothing written or deleted" >&2; exit 2; }
MODELS_SET=${MODELS:+1}; EVAL_SET=${EVAL:+1}; GRAD_SET=${GRAD:+1}; TEST_SET=${TEST:+1}; NEED_SET=${NEED:+1}
MODELS=${MODELS:-"smol135 smol360 smol17 jp150 jp440 qwen25 qwen3 olmo phi3"}
EXTRA=${EXTRA:-0}; DZ=${DZ:-4096}; LR=${LR:-1}; STEPS=${STEPS:-probe}; MAX_STEPS=${MAX_STEPS:-64}; EVAL=${EVAL:-4}
NEED=${NEED:-4}; DEPTH=${DEPTH-0.77}; CHECK=${CHECK:-1}; TEST=${TEST:-1}; OUT=${OUT:-}; GRAD=${GRAD:-1}
ROWS=${ROWS:-0}; ARGS=${ARGS:-}; SPLIT_GB=${SPLIT_GB:-6}; FROM=${FROM:-}; CORE=${CORE:-}; F64=${F64:-}
COMMITTED="results/models results/models-moved results/models-f24-g32 results/models-v2 results/models-tries
results/models-smol17-full results/models-master-x5"

# FROM: the recorded run's settings. argv: record, ARGS. stdout: train, steps, deadzone, batch rows, extra_bits,
# lr_codes, evaluation interval, grad check (0/1), test (1, 0, or - when not recorded), need_heldout (- when not
# recorded), then the carried flags as words; stderr: what was carried, overridden or not recorded. Exit status 1
# with the reason when the record cannot be used. Paths are relative to the repo root (the working directory).
FROM_PY='import json, os, sys
rec, given_words = sys.argv[1], sys.argv[2].split()
UNSET = (None, "None", "")
try:
    run = json.load(open(rec))["runs"][0]
    a = run["args"]
    base = [a["train"], a["steps"], a["deadzone_q8"], 0 if a.get("batch_rows") in UNSET else a["batch_rows"],
            a["extra_bits"], a["lr_codes"], a["steps"] if a.get("eval_every") in UNSET else a["eval_every"],
            1 if a.get("grad_check") == "True" else 0, {"True": 1, "False": 0}.get(a.get("test"), "-"),
            "-" if a.get("need_heldout") in UNSET else a["need_heldout"]]
except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
    sys.exit(f"  {rec}: no run settings ({type(e).__name__}: {e})")
if any(len(str(v).split()) != 1 for v in base):
    sys.exit(f"  {rec}: a recorded setting is not one word: {base}")
# finetune.py defaults, as its args record them (str of the value)
DEFAULTS = dict(data="data/capital_edit.json", betas="58982,64881", tau_edit="None", tau_keep="0.9", state="",
                gemm="int8", format="auto", max_new="24")
given = {}
for i, w in enumerate(given_words):
    for k in DEFAULTS:
        f = "--" + k.replace("_", "-")
        if w == f and i + 1 < len(given_words):
            given[k] = given_words[i + 1]
        elif w.startswith(f + "="):
            given[k] = w[len(f) + 1:]
def norm(k, v):
    if k == "data":
        v = str(v)
        if v.startswith("<") and "/repo/" in v:      # a path the pull replaced by a placeholder: repo-relative
            v = v.split("/repo/", 1)[1]
        p = os.path.realpath(v)
        return os.path.relpath(p) if p.startswith(os.path.realpath(".") + os.sep) else v
    if k in ("tau_edit", "tau_keep", "max_new"):
        try:
            return float(v)
        except ValueError:
            return v
    return v
carry = []
for k, d in DEFAULTS.items():
    f, r = "--" + k.replace("_", "-"), a.get(k)
    if k in given:
        was = "not recorded" if r is None else f"recorded {r!r}"
        print(f"  {f} {given[k]}: from ARGS, overrides the record ({was})", file=sys.stderr)
        continue
    if r is None and k == "state":                  # older trainers: the integer arm describe()s its state widths
        bits = (((run.get("arms") or {}).get("int") or {}).get("describe") or {}).get("state_bits")
        narrow = ",".join(f"{n}={b}" for n, b in (bits or {}).items() if isinstance(b, int) and b < 64)
        if narrow:
            r = narrow
        else:
            seen = "shows none narrower than 64 bits" if bits else "is not recorded either"
            print(f"  {f}: not recorded; the integer arm describe.state_bits {seen}: the command line uses the full "
                  "state (finetune.py default)", file=sys.stderr)
            continue
    if r is None:
        print(f"  {f}: not recorded (the default of that trainer is not known here); the command line uses "
              f"finetune.py default {d!r}", file=sys.stderr)
    elif norm(k, r) != norm(k, d):
        v = norm(k, r) if k == "data" else r
        if not v or len(str(v).split()) != 1:
            sys.exit(f"  {f}: recorded value {r!r} cannot be passed as one word")
        if k == "data" and not os.path.isfile(str(v)):
            sys.exit(f"  {f}: the recorded file {r!r} is not here")
        carry += [f, str(v)]
        print(f"  {f} {v}: carried from the record (finetune.py default {d!r})", file=sys.stderr)
print(*base, *carry)'

# The tensor check of a model run one arm per process. argv: the model folder, then per process that finished its
# results.json and its tensor file, two processes or more, in the order float32, integer, float64x lean, float64x
# (each at most once; one that did not fit is left out). Each file must be its run's (name; the float64x runs named
# <run>-fp64x-lean or <run>-fp64x), every process must have recorded the same tensors, recipe and start (where
# recorded) and the same start weights (start_weights.sha256, finetune.py start_weights: printed; a process that
# recorded none is named as not checked), and each file must hash as its process recorded
# (tools/precision_ladder.py load_checked); exit status 1 with the reason otherwise.
VERIFY_PY='import json, sys
from pathlib import Path
sys.path.insert(0, "tools")
from precision_ladder import load_checked, safe
from compare_trained import base_codes
RECIPE = ("train", "steps", "lr_codes", "extra_bits", "deadzone_q8", "betas", "batch_rows", "data", "format",
          "tau_edit", "tau_keep", "replay_gate", "max_new", "test")
STORED = ("parameters", "files", "file_bytes", "stored_bytes", "stored_bytes_by_dtype")
TAILS = {"float32": "", "int": "", "float64x lean": "-fp64x-lean", "float64x": "-fp64x"}   # in this order
model_dir, given = sys.argv[1], sys.argv[2:]
if len(given) < 4 or len(given) % 2:
    sys.exit("give the model folder, then a results.json and a tensor file per process (two processes or more)")
runs = []
for rec, f in zip(given[0::2], given[1::2]):
    arm = "int" if f.endswith(".int.master.safetensors") else "fp"
    d = json.load(open(rec))
    rs = d.get("runs") or []
    a = (rs[0].get("arms") or {}).get(arm) if len(rs) == 1 else None
    if not a:
        sys.exit(rec + ": not one run with a recorded " + arm + " arm: not compared")
    name = rs[0]["name"]
    if Path(f).name != safe(name) + "." + arm + ".master.safetensors":
        sys.exit(f + ": not the tensor file of run " + name + " (" + rec + "): not compared")
    kind = "int" if arm == "int" else (d.get("fp_dtype") or "float32") + (" lean" if d.get("float64x_lean") else "")
    runs.append(dict(tensor_file=f, args=rs[0].get("args") or {}, arm=arm, rec=a, name=name, kind=kind, d=d,
                     process=Path(rec).parent.name, tensors=rs[0].get("tensors")))
kinds = [r["kind"] for r in runs]
order = list(TAILS)
if any(k not in TAILS for k in kinds) or [order.index(k) for k in kinds] != sorted({order.index(k) for k in kinds}):
    sys.exit("the processes are " + ", ".join(kinds) + ": expected two or more of float32, int, float64x lean and "
             "float64x, in that order, once each: not compared")
it = runs[0]
tail = TAILS[it["kind"]]
if not it["name"].endswith(tail):
    sys.exit(it["process"] + " recorded run " + it["name"] + ", not one ending in " + tail + ": not compared")
run = it["name"][:len(it["name"]) - len(tail)]
for r in runs:
    want = run + TAILS[r["kind"]]
    if r["name"] != want:
        sys.exit(r["process"] + " recorded run " + r["name"] + ", not " + want + " (the run of " + it["process"] +
                 "): not compared")
    if not r["tensors"] or sorted(r["tensors"]) != sorted(it["tensors"] or []):
        sys.exit("the processes did not record the same run on the same tensors: not compared")
for k in RECIPE:
    seen = {r["process"]: r["args"].get(k) for r in runs}
    if len(set(map(str, seen.values()))) > 1:
        sys.exit("the processes recorded other " + k + ": " + json.dumps(seen) + ": not compared")
start = []
for k in ("base_answers", "batch", "fractions", "checkpoint"):
    seen = {}
    for r in runs:
        v = r["d"].get(k)
        if v is not None:
            seen[r["process"]] = json.dumps({x: v.get(x) for x in STORED} if k == "checkpoint" else v, sort_keys=True)
    if len(set(seen.values())) > 1:
        sys.exit("the processes start from another " + k + " (" + ", ".join(seen) + "): not compared")
    if len(seen) == len(runs):
        start.append(k)
print("same start: " + ", ".join(start or ["nothing recorded in every process"]) + " equal in the " + str(len(runs)) +
      " processes (" + ", ".join(r["process"] for r in runs) + "); one recipe and one run", flush=True)
digest = {r["process"]: (r["d"].get("start_weights") or {}).get("sha256") for r in runs}
have = {k: v for k, v in digest.items() if v}
if len(set(have.values())) > 1:
    sys.exit("the processes start from other weights (start_weights.sha256): " + json.dumps(have) + ": not compared")
if have:
    print("same start weights: start_weights.sha256 " + next(iter(have.values())) + " in " + ", ".join(have),
          flush=True)
if len(have) < len(runs):
    print("start weights not checked: " + ", ".join(k for k in digest if k not in have) +
          " (no start_weights recorded)", flush=True)
base, fracs = base_codes(model_dir, it["tensors"])
for r in runs:
    codes, off, codes_sha, key = load_checked(r, fracs)
    if key is None:
        sys.exit(r["tensor_file"] + ": its process recorded no hash of its trained tensors: unchecked, not compared")
    print(r["tensor_file"] + ": hashes as process " + r["process"] + " recorded (" + key + "); release codes sha256 "
          + codes_sha + ", " + str(off) + " values off the master grid", flush=True)'

# A process that did not fit in GPU memory (finetune.py did_not_fit: CUDA out of memory, or a cuBLAS allocation
# failure): argv its results.json. Prints the stage, the message's first line, what it had allocated and reserved,
# its peak and the device's total, and what finetune.py matched; exit status 1 when the record holds no did_not_fit
# (or cannot be read).
NOFIT_PY='import json, sys
d = json.load(open(sys.argv[1])).get("did_not_fit")
if not d:
    sys.exit(1)
msg = (str(d.get("message") or "-").splitlines() or ["-"])[0][:120]
print("%s: %s; allocated %s GiB, reserved %s GiB, peak %s of %s GiB%s" % (
    d.get("stage"), msg, d.get("allocated_gib"), d.get("reserved_gib"), d.get("peak_gpu_gib"), d.get("total_gib"),
    " (matched %s)" % d["matched"] if d.get("matched") else ""))'

# After a FROM model finished: the recorded and the rerun hashes. argv: model, FROM, OUT.
HASHES_PY='import json, sys
from pathlib import Path
m, rec_dir, out_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
def hashes(d):
    h = {}
    for sub in (m, m + "-fp", m + "-int"):         # a split model: its -fp and -int records win
        f = d / sub / "results.json"
        if f.exists():
            runs = json.loads(f.read_text()).get("runs") or []
            arms = (runs[0].get("arms") or {}) if runs else {}
            for arm, key in (("fp", "sha256_master"), ("int", "sha256")):
                if (arms.get(arm) or {}).get(key):
                    h[arm] = arms[arm][key]
    return h
old, new = hashes(rec_dir), hashes(out_dir)
for arm, key in (("fp", "sha256_master"), ("int", "sha256")):
    o, n = old.get(arm), new.get(arm)
    word = "not recorded" if o is None else "not in the rerun" if n is None else "same" if o == n else "differs"
    print(f"{m} {arm} {key}: {word} (recorded {o or chr(45)}, rerun {n or chr(45)})")'

# The core options of CORE, checked as finetune.py parses them (argparse exit status 2 with the reason).
CORE_PY='import argparse, sys
sys.path.insert(0, "intft")
import flags
p = argparse.ArgumentParser(prog="CORE", add_help=False)
flags.add_core_flags(p)
p.parse_args(sys.argv[1:])'

phys() {   # $1 as a physical absolute path: its nearest existing folder resolved (pwd -P), the rest appended
  _p=$1 _rest=
  while :; do case $_p in */) _p=${_p%/} ;; *) break ;; esac; done
  while [ -n "$_p" ] && [ ! -d "$_p" ]; do _rest=/${_p##*/}$_rest; _p=$(dirname "$_p"); done
  printf '%s%s\n' "$(cd "${_p:-/}" && pwd -P)" "$_rest"
}
whole() {  # whole NAME VALUE: refuse VALUE unless it is a whole number
  case $2 in ''|*[!0-9]*) refuse "$1 $2: a whole number" ;; esac
}
recorded_models() {   # the models FROM recorded: <model>/ and <model>-int/ (a -fp/, -fp64x/ or -fp64x-lean/ goes
                      # with its -int/)
  for _f in "$FROM"/*/results.json; do
    [ -f "$_f" ] || continue
    _m=${_f%/results.json}; _m=${_m##*/}
    case $_m in *-fp|*-fp64x|*-fp64x-lean) continue ;; *-int) _m=${_m%-int} ;; esac
    echo "$_m"
  done
}

# Refusals: all before anything is written; those of what OUT and the work folder hold once the lock is held.
[ -n "$OUT" ] || refuse "OUT is required: a new results folder (e.g. OUT=results/models-rerun)"
case "/$OUT/" in */../*) refuse "OUT $OUT: a path without .." ;; esac
[ ! -e "$OUT" ] || [ -d "$OUT" ] || refuse "OUT $OUT exists and is not a folder"
case $CHECK in 1|0|none) ;; *) refuse "CHECK $CHECK: 1, 0 or none" ;; esac
case $STEPS in probe) ;; *) whole STEPS "$STEPS" ;; esac
case $TEST in 0|1) ;; *) refuse "TEST $TEST: 0 or 1" ;; esac
case $GRAD in 0|1) ;; *) refuse "GRAD $GRAD: 0 or 1" ;; esac
case $DEPTH in *[!0-9.]*) refuse "DEPTH $DEPTH: a number such as 0.77, or empty" ;; esac
whole SPLIT_GB "$SPLIT_GB"; whole MAX_STEPS "$MAX_STEPS"; whole EVAL "$EVAL"; whole NEED "$NEED"
whole ROWS "$ROWS"; whole EXTRA "$EXTRA"; whole DZ "$DZ"; whole LR "$LR"
for w in $ARGS; do
  case $w in
    --frac|--frac=*|--res-frac|--res-frac=*|--norm-rows|--norm-rows=*|--grad-bits|--grad-bits=*|--legacy|--legacy=*|\
--attn|--attn=*|--no-prefix|--no-prefix=*)
      refuse "ARGS holds the integer core option $w: give core options in CORE (the core check and the integer arm" \
        "get them, the float-only processes do not)" ;;
    --model|--model=*|--out|--out=*|--arm|--arm=*|--save-trained|--save-trained=*|--save-master-only|\
--release-float|--sweep|--sweep=*|--fp-dtype|--fp-dtype=*|--fp-lean|--fp-lean=*|--expect-master|--expect-master=*)
      refuse "ARGS holds $w, which this script sets for each process (float64 references: F64)" ;;
    --name|--name=*)
      [ -z "$F64" ] || [ "$F64" = none ] ||
        refuse "ARGS holds $w, which F64 sets for the float64x processes (the run's name plus -fp64x[-lean])" ;;
  esac
done
f64=
for w in $F64; do
  case $w in
    lean|full) case " $f64 " in *" $w "*) refuse "F64 $F64: each word once" ;; esac; f64="${f64:+$f64 }$w" ;;
    none) [ "$F64" = none ] || refuse "F64 $F64: none alone" ;;
    *) refuse "F64 $F64: lean, full (or both), or none" ;;
  esac
done
if [ -n "$CORE" ]; then
  # shellcheck disable=SC2086  # CORE is words on purpose
  err=$(python3 -B -c "$CORE_PY" $CORE 2>&1) || refuse "CORE '$CORE': $(printf '%s\n' "$err" | tail -1)"
fi
root=$(pwd -P)
po=$(phys "$OUT")
case "$root/" in "$po"/*) refuse "OUT $OUT is the repo folder or holds it" ;; esac
for c in $COMMITTED; do
  pc=$(phys "$c")
  case "$po/" in "$pc"/*) refuse "OUT $OUT is the committed results folder $c or inside it: a rerun goes to a new" \
    "OUT" ;; esac
  case "$pc/" in "$po"/*) refuse "OUT $OUT holds the committed results folder $c: a rerun goes to a new OUT" ;; esac
done
if git rev-parse --is-inside-work-tree > /dev/null 2>&1 && [ -n "$(git ls-files -- "$OUT" 2>/dev/null | head -1)" ]
then
  refuse "OUT $OUT holds files git tracks (committed results): a rerun goes to a new OUT"
fi
if [ -n "$FROM" ]; then
  [ -d "$FROM" ] || refuse "FROM $FROM: no such folder"
  pf=$(phys "$FROM")
  case "$po/" in "$pf"/*) refuse "OUT $OUT is the FROM folder or inside it: the rerun would change the records it" \
    "reads; set OUT to a new folder" ;; esac
  case "$pf/" in "$po"/*) refuse "OUT $OUT holds the FROM folder: set OUT to a new folder" ;; esac
  if [ -z "$MODELS_SET" ]; then
    MODELS=$(recorded_models | sort -u | tr '\n' ' ')
    [ -n "$MODELS" ] || refuse "FROM $FROM holds no <model>/results.json"
  fi
fi
# shellcheck disable=SC2086  # MODELS is words on purpose
[ -n "$(echo $MODELS)" ] || refuse "MODELS is empty"
for m in $MODELS; do
  case $m in *[!A-Za-z0-9_.-]*|.|..) refuse "MODELS: $m is not a model folder name" ;; esac
  [ -f "$MODELS_DIR/$m/config.json" ] || refuse "model $m: no \$MODELS_DIR/$m/config.json"
  if [ -n "$FROM" ]; then
    rec=$FROM/$m-int/results.json; [ -f "$rec" ] || rec=$FROM/$m/results.json
    [ -f "$rec" ] || refuse "model $m: no recorded run in FROM $FROM ($m/results.json or $m-int/results.json)"
    err=$(python3 -B -c "$FROM_PY" "$rec" "$ARGS" 2>&1 > /dev/null) ||
      refuse "model $m, $rec: $(printf '%s\n' "$err" | tail -1 | sed 's/^ *//')"
    if [ -z "$CORE" ]; then
      err=$(python3 -B intft/flags.py words "$rec" 2>&1 > /dev/null) ||
        refuse "model $m: $rec gives no integer core options ($(printf '%s\n' "$err" | tail -1)); give CORE" \
          "(e.g. CORE=--legacy) to run its settings with both arms"
    fi
  fi
done
case $po in "$root"/*) key=${po#"$root"/} ;; *) key=$po ;; esac
WORK=$(work_dir models "$key")
hold_lock      # from here on the lock is held: what OUT and WORK hold cannot change under these checks
for m in $MODELS; do
  for f in "$m" "$m-fp" "$m-int" "$m-fp64x-lean" "$m-fp64x" "$m.log" "$m-fp.log" "$m-int.log" "$m-fp64x-lean.log" \
           "$m-fp64x.log" "$m.probe.log" "$m-tensors.log" "$m-arms-codes.json" "$m-arms-codes.log"; do
    [ ! -e "$OUT/$f" ] || refuse "OUT $OUT already holds $f of model $m: results are not overwritten; choose a new OUT"
  done
  if [ "$CHECK" != 0 ]; then
    for f in "$m.check.json" "$m.check.log"; do
      [ ! -e "$OUT/$f" ] || refuse "OUT $OUT already holds $f (CHECK=0 reuses it); choose a new OUT"
    done
  fi
done
removal() {   # removal DIR: the command that removes DIR (WORK or a folder in it), as words to print: its files, then
              # its folders; WORK's .out and WORK itself last, and only when nothing else is left in WORK
  _rf=$(find "$1" -type f ! -path "$WORK/.out" | LC_ALL=C sort | tr '\n' ' ')
  _rd=$(find "$1" -depth -type d ! -path "$WORK" | tr '\n' ' ')
  printf '%s' "${_rf:+rm -f ${_rf% }; }${_rd:+rmdir ${_rd% }; }"
  echo "[ -n \"\$(ls $WORK)\" ] || { rm -f $WORK/.out; rmdir $WORK; }"
}
DEFAULT_CORE=$(python3 -B -c 'import sys; sys.path.insert(0, "intft"); import flags
print(" ".join(flags.words(flags.DEFAULTS)))')
c=0; claim_work "$WORK" "$key" || c=$?     # the WORK of another OUT: claim_work refuses it (exit 2)
if [ "$c" = 1 ] && [ -n "$(ls "$WORK")" ]; then
  refuse "the work folder $WORK of this OUT holds what an earlier invocation of it kept: $(find "$WORK" -type f \
    ! -name .out | LC_ALL=C sort | tr '\n' ' ')(its output said why); compare them as it said, or remove them:" \
    "$(removal "$WORK")"
fi

# From here on this invocation owns WORK (never runs/models): it goes at the end, with its .out, when it holds
# nothing else.
leave() {
  _st=$?
  if [ -d "${WORK:?}" ]; then
    if [ -z "$(ls "${WORK:?}")" ]; then
      rm -f "${WORK:?}/.out"
      rmdir "${WORK:?}" 2> /dev/null || true
    else
      echo "$WORK stays, holding: $(ls "$WORK" | tr '\n' ' ')(see the messages above)" >&2
    fi
  fi
  exit "$_st"
}
trap leave EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
hash_sources() {   # every source the numbers and the summary depend on
  sha256sum finetune.py intft/*.py tools/check_core.py tools/compare_trained.py tools/precision_ladder.py \
    tools/run_models.sh tools/lib.sh tools/summarize_models.py data/*.json
}
mkdir -p "$OUT"
stamp="# invocation $(date -u '+%Y-%m-%d %H:%M:%S UTC'): OUT=$OUT FROM=$FROM MODELS=$(echo $MODELS) CORE=$CORE"
stamp="$stamp CHECK=$CHECK STEPS=$STEPS MAX_STEPS=$MAX_STEPS EXTRA=$EXTRA DZ=$DZ LR=$LR EVAL=$EVAL NEED=$NEED"
stamp="$stamp DEPTH=$DEPTH TEST=$TEST GRAD=$GRAD ROWS=$ROWS SPLIT_GB=$SPLIT_GB F64=$F64 ARGS=$ARGS WORK=$WORK"
before=$(hash_sources)
for f in commands.txt status.txt source_sha256.txt; do echo "$stamp" >> "$OUT/$f"; done
echo "$before" >> "$OUT/source_sha256.txt"
if [ -n "$FROM" ]; then echo "$stamp" >> "$OUT/from_hashes.txt"; fi
gpu_status

ran=0 n_ok=0 n_failed=0 n_partial=0 n_nofit=0
step() {   # step NAME LOG ARG...: python3 ARG... with the environment of config.local.sh (the lock is held), logged
           # to LOG; the command goes to commands.txt, "NAME STATUS" to exit_codes.txt. Returns the status.
  _n=$1 _log=$2; shift 2
  _shown=
  for _w in "$@"; do
    [ "$_w" != "$VERIFY_PY" ] || _w='"<VERIFY_PY of tools/run_models.sh>"'
    _shown="$_shown $_w"
  done
  printf '%s: python3%s\n' "$_n" "$_shown" | MD=$MODELS_DIR awk '{
    s = $0; t = ENVIRON["MD"]; o = ""
    if (t != "") while ((i = index(s, t)) > 0) { o = o substr(s, 1, i - 1) "$MODELS_DIR"; s = substr(s, i + length(t)) }
    print o s }' >> "$OUT/commands.txt"
  _st=0
  run_logged "$_log" locked python3 "$@" > /dev/null || _st=$?
  echo "$_n $_st" >> "$OUT/exit_codes.txt"
  ran=$((ran + 1))
  if [ "$_st" = 0 ]; then echo "$_n: exit 0; $(tail -1 "$_log" | cut -c1-300)"
  else echo "$_n: exit $_st ($_log):"; tail -2 "$_log" | cut -c1-300; fi
  return "$_st"
}
outcome() {   # outcome MODEL STATE TEXT (STATE ok, partial, nofit or failed): status.txt, the counts, from_hashes.txt
  _s=$2; [ "$_s" != nofit ] || _s="did not fit"
  echo "$1 $_s: $3" >> "$OUT/status.txt"
  echo "=== $1: $_s ($3)"
  case $2 in
    ok) n_ok=$((n_ok + 1)) ;;
    partial) n_ok=$((n_ok + 1)); n_partial=$((n_partial + 1)) ;;
    nofit) n_nofit=$((n_nofit + 1)) ;;
    *) n_failed=$((n_failed + 1)) ;;
  esac
  if [ -n "$FROM" ] && { [ "$2" = ok ] || [ "$2" = partial ]; }; then
    python3 -B -c "$HASHES_PY" "$1" "$FROM" "$OUT" >> "$OUT/from_hashes.txt" ||
      echo "$1: the recorded and rerun hashes could not be compared" >&2
  fi
}
kept() {   # kept MODEL WHY [compare|mismatch]: the model's trained tensors stay in WORK/MODEL; where, and what next
  if [ -z "$(ls -A "$WORK/$1" 2> /dev/null)" ]; then
    rmdir "$WORK/$1" 2> /dev/null || true
    echo "$1: $2; no trained tensors were left" >&2
    return 0
  fi
  {
    echo "$1: $2. The trained tensors stay in $WORK/$1:"
    for _f in "$WORK/$1"/*; do echo "    $_f"; done
    case ${3:-} in
      compare) echo "  to compare them (their tensor check passed): tools/locked.sh tools/compare_trained.py" \
                 "$cfiles --base-model \"\$MODELS_DIR/$1\" --extra-bits $extra$crecs${f64:+ --pairs}" \
                 "--json $OUT/$1-arms-codes.json" ;;
      mismatch) echo "  do not compare them: they are not the tensors their processes recorded ($OUT/$1-tensors.log)" ;;
    esac
    echo "  to remove them: $(removal "$WORK/$1")"
    echo "  until then a rerun of this OUT is refused (its work folder $WORK holds them)"
  } >&2
}

for m in $MODELS; do
  dir=$MODELS_DIR/$m
  layers=$(python3 -B -c 'import json, sys; print(int(json.load(open(sys.argv[1]))["num_hidden_layers"]))' \
           "$dir/config.json" 2> /dev/null) || layers=0
  if [ -n "$DEPTH" ]; then
    layer=$(python3 -B -c 'import sys; print(int(float(sys.argv[1]) * int(sys.argv[2]) + 0.5))' "$DEPTH" "$layers")
  else
    layer=$((layers - 2))
  fi
  train=mlp@$layer steps=$STEPS every=$EVAL dz=$DZ rows=$ROWS extra=$EXTRA lr=$LR grad=$GRAD test=$TEST need=$NEED
  carry= core=$CORE
  if [ -n "$FROM" ]; then   # the recorded run's settings (checked above)
    rec=$FROM/$m-int/results.json; [ -f "$rec" ] || rec=$FROM/$m/results.json
    echo "$m: settings of $rec"
    recorded=$(python3 -B -c "$FROM_PY" "$rec" "$ARGS") || { outcome "$m" failed "$rec: no usable settings"; continue; }
    # shellcheck disable=SC2086  # words on purpose
    set -- $recorded
    train=$1 steps=$2 dz=$3 rows=$4 extra=$5 lr=$6
    [ -n "$EVAL_SET" ] || every=$7
    [ -n "$GRAD_SET" ] || grad=$8
    if [ -n "$TEST_SET" ]; then :; elif [ "$9" = - ]; then echo "  --test: not recorded; TEST=$TEST is used"
    else test=$9; fi
    shift 9
    if [ -n "$NEED_SET" ]; then :; elif [ "$1" = - ]; then echo "  --need-heldout: not recorded; NEED=$NEED is used"
    else need=$1; fi
    shift; carry=$*
    if [ -z "$core" ]; then
      core=$(python3 -B intft/flags.py words "$rec") || { outcome "$m" failed "$rec: no core options"; continue; }
    fi
  fi
  [ -n "$core" ] || core=$DEFAULT_CORE
  gradflag=; [ "$grad" != 1 ] || gradflag=--grad-check
  testflag=; [ "$test" != 1 ] || testflag=--test
  echo "=== $m ($layers layers, $train, dz $dz, steps $steps, batch rows $rows, eval every $every, grad check $grad," \
    "test $test, need $need; core: $core${carry:+; from the record: $carry})"
  if [ "$CHECK" = 1 ] || { [ "$CHECK" = 0 ] && [ ! -f "$OUT/$m.check.json" ]; }; then
    st=0
    # shellcheck disable=SC2086  # core is words on purpose
    step "$m.check" "$OUT/$m.check.log" tools/check_core.py --model "$dir" --no-selftest --out "$OUT/$m.check.json" \
      $core || st=$?
    case $st in
      0) ;;
      3) outcome "$m" failed "the core check skipped a float64 reference (exit 3, $OUT/$m.check.json); nothing" \
           "trained"; continue ;;
      *) outcome "$m" failed "the core check exit $st ($OUT/$m.check.log); nothing trained"; continue ;;
    esac
  fi
  if [ "$CHECK" != none ] && grep -q '"error"' "$OUT/$m.check.json" 2> /dev/null; then
    outcome "$m" failed "the core check recorded an error ($OUT/$m.check.json); nothing trained"; continue
  fi
  if [ "$CHECK" != none ] && grep -q '"refs_skipped"' "$OUT/$m.check.json" 2> /dev/null; then
    outcome "$m" failed "the core check skipped a float64 reference ($OUT/$m.check.json); nothing trained"; continue
  fi
  if [ "$layers" -lt 3 ]; then outcome "$m" failed "$layers layers: fewer than 3, nothing trained"; continue; fi
  common="--model $dir --train $train --extra-bits $extra --lr-codes $lr --deadzone-q8 $dz --need-heldout $need"
  common="$common --batch-rows $rows $carry $ARGS"
  if [ "$steps" = probe ]; then
    st=0
    # shellcheck disable=SC2086  # common is words on purpose
    step "$m.probe" "$OUT/$m.probe.log" finetune.py $common --out "$OUT/$m/probe" --arm fp --steps "$MAX_STEPS" \
      --eval-every "$every" || st=$?
    if [ "$st" = 0 ]; then :
    elif why=$(python3 -B -c "$NOFIT_PY" "$OUT/$m/probe/results.json" 2> /dev/null); then
      outcome "$m" nofit "no process finished (the probe: $why); nothing trained"; continue
    else outcome "$m" failed "the probe exit $st ($OUT/$m.probe.log)"; continue; fi
    steps=$(python3 -B -c 'import json, sys
s = json.load(open(sys.argv[1]))["summary"][0]; print(s["first_pass_step"] or sys.argv[2])' \
            "$OUT/$m/probe/results.json" "$MAX_STEPS") || { outcome "$m" failed "the probe left no summary"; continue; }
    every=$steps
    echo "$m: $steps steps"
  fi
  if [ -n "$f64" ] || [ "$(du -sk "$dir" | cut -f1)" -gt $((SPLIT_GB * 1048576)) ]; then   # one arm per process
    mkdir "$WORK/$m"
    df -h runs | tail -1
    fst=0
    # shellcheck disable=SC2086  # common and the flags are words on purpose
    step "$m-fp" "$OUT/$m-fp.log" finetune.py $common --out "$OUT/$m-fp" --arm fp --steps "$steps" \
      --eval-every "$every" $testflag --save-trained "$WORK/$m" --save-master-only || fst=$?
    ist=0
    # shellcheck disable=SC2086
    step "$m-int" "$OUT/$m-int.log" finetune.py $common $core --out "$OUT/$m-int" --arm int --steps "$steps" \
      --eval-every "$every" $gradflag $testflag --release-float --save-trained "$WORK/$m" --save-master-only || ist=$?
    fit= nofit= failed= bad= f64note= f64failed=
    for p in "$m-fp" "$m-int"; do   # each finished, did not fit (its record holds did_not_fit) or failed
      st=$fst; [ "$p" = "$m-fp" ] || st=$ist
      if [ "$st" = 0 ]; then fit="$fit $p"
      elif why=$(python3 -B -c "$NOFIT_PY" "$OUT/$p/results.json" 2> /dev/null); then
        echo "$p: did not fit ($why)"
        nofit="${nofit:+$nofit; }$p did not fit ($why)"
      else failed=1; fi
    done
    if [ -n "$failed" ]; then
      df -h runs | tail -1
      kept "$m" "not compared: the float arm exit $fst, the integer arm exit $ist${f64:+ (F64: not run)}"
      why="the float arm exit $fst, the integer arm exit $ist${f64:+; the float64x processes not run}"
      outcome "$m" failed "$why${nofit:+; $nofit}"
      continue
    fi
    if [ -n "$f64" ]; then   # the float64x references, after the float32 process finished (they need its memory)
      case " $fit " in
        *" $m-fp "*)       # the run's name: from the integer process's record, or the float32 one's
          src=$m-int; case " $fit " in *" $m-int "*) ;; *) src=$m-fp ;; esac
          run=$(python3 -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["runs"][0]["name"])' \
                "$OUT/$src/results.json") || run=
          [ -n "$run" ] || bad="$OUT/$src/results.json names no run: the float64x processes not run" ;;
        *) f64note="the float64x processes not run (the float32 process did not fit)"; echo "$m: $f64note" ;;
      esac
      for w in $f64; do
        [ -z "$bad" ] && [ -z "$f64note" ] || break
        case $w in lean) p=$m-fp64x-lean leanflag=--fp-lean ;; *) p=$m-fp64x leanflag= ;; esac
        st=0
        # shellcheck disable=SC2086
        step "$p" "$OUT/$p.log" finetune.py $common --out "$OUT/$p" --arm fp --steps "$steps" --eval-every "$every" \
          $testflag --fp-dtype float64x $leanflag --name "$run${p#"$m"}" --save-trained "$WORK/$m" \
          --save-master-only || st=$?
        if [ "$st" = 0 ]; then fit="$fit $p"
        elif why=$(python3 -B -c "$NOFIT_PY" "$OUT/$p/results.json" 2> /dev/null); then
          echo "$p: did not fit ($why)"
          nofit="${nofit:+$nofit; }$p did not fit ($why)"
        else            # failed otherwise (e.g. refused): the model fails; the processes that finished are compared
          f64failed="${f64failed:+$f64failed; }$p exit $st ($OUT/$p.log)"
        fi
      done
    fi
    df -h runs | tail -1
    if [ -n "$bad" ]; then
      kept "$m" "not compared: $bad"
      outcome "$m" failed "$bad${nofit:+; $nofit}"; continue
    fi
    fpf= intf= leanf= fullf= other=
    for f in "$WORK/$m"/*; do
      [ -e "$f" ] || continue
      case $f in      # the process that wrote it; only one that finished is compared (a file another one left is not)
        *-fp64x-lean.fp.master.safetensors) p=$m-fp64x-lean ;;
        *-fp64x.fp.master.safetensors) p=$m-fp64x ;;
        *.fp.master.safetensors) p=$m-fp ;;
        *.int.master.safetensors) p=$m-int ;;
        *) p= ;;
      esac
      if [ -n "$p" ]; then case " $fit " in *" $p "*) ;; *) p= ;; esac; fi
      case $p in
        '') other="$other $f" ;;
        *-fp64x-lean) if [ -z "$leanf" ]; then leanf=$f; else other="$other $f"; fi ;;
        *-fp64x) if [ -z "$fullf" ]; then fullf=$f; else other="$other $f"; fi ;;
        *-fp) if [ -z "$fpf" ]; then fpf=$f; else other="$other $f"; fi ;;
        *) if [ -z "$intf" ]; then intf=$f; else other="$other $f"; fi ;;
      esac
    done
    missing=
    for p in $fit; do
      case $p in *-fp64x-lean) f=$leanf ;; *-fp64x) f=$fullf ;; *-fp) f=$fpf ;; *) f=$intf ;; esac
      [ -n "$f" ] || missing="$missing $p"
    done
    if [ -n "$other" ] || [ -n "$missing" ]; then
      kept "$m" "not compared: $WORK/$m holds other files than one tensor file per process that finished"
      outcome "$m" failed "unexpected tensor files in $WORK/$m${nofit:+; $nofit}"; continue
    fi
    # the processes compared: float32 first (the reference), the integer arm, then the float64x ones
    cfiles= crecs= vargs= names= nfin=0
    for p in fp int fp64x-lean fp64x; do
      case $p in fp) f=$fpf ;; int) f=$intf ;; fp64x-lean) f=$leanf ;; *) f=$fullf ;; esac
      [ -n "$f" ] || continue
      nfin=$((nfin + 1))
      cfiles="${cfiles:+$cfiles }$f"
      crecs="$crecs --record $OUT/$m-$p/results.json"
      vargs="$vargs $OUT/$m-$p/results.json $f"
      names="${names:+$names, }$m-$p"
    done
    if [ "$nfin" -lt 2 ]; then   # nothing to compare: the tensors of the one that finished stay
      if [ "$nfin" = 0 ]; then why="no process finished"; else why="only $names finished"; fi
      kept "$m" "not compared: $why"
      if [ -n "$f64failed" ]; then outcome "$m" failed "$why, not compared; $f64failed${nofit:+; $nofit}"
      elif [ "$nfin" = 0 ]; then outcome "$m" nofit "$why; $nofit${f64note:+; $f64note}"
      else
        why="one arm per process${f64:+, F64 $f64}; $why, not compared${f64note:+; $f64note}"
        outcome "$m" partial "$why; $nofit"
      fi
      continue
    fi
    st=0
    # shellcheck disable=SC2086  # vargs is words on purpose (the paths hold no spaces: checked above)
    step "$m-tensors" "$OUT/$m-tensors.log" -c "$VERIFY_PY" "$dir" $vargs || st=$?
    if [ "$st" != 0 ]; then
      how=; ! grep -q "the file is not this run's" "$OUT/$m-tensors.log" 2> /dev/null || how=mismatch
      kept "$m" "not compared: the tensor check failed (exit $st, $OUT/$m-tensors.log)" $how
      outcome "$m" failed "the tensor check exit $st ($OUT/$m-tensors.log)${nofit:+; $nofit}"; continue
    fi
    st=0
    if [ -n "$f64" ]; then
      # shellcheck disable=SC2086  # cfiles and crecs are words on purpose
      step "$m-arms-codes" "$OUT/$m-arms-codes.log" tools/compare_trained.py $cfiles --base-model "$dir" \
        --extra-bits "$extra" $crecs --pairs --json "$OUT/$m-arms-codes.json" || st=$?
    else
      step "$m-arms-codes" "$OUT/$m-arms-codes.log" tools/compare_trained.py "$fpf" "$intf" --base-model "$dir" \
        --extra-bits "$extra" --json "$OUT/$m-arms-codes.json" || st=$?
    fi
    if [ "$st" = 0 ] && [ -f "$OUT/$m-arms-codes.json" ]; then
      # shellcheck disable=SC2086
      rm -f $cfiles
      rmdir "$WORK/$m" || echo "$m: $WORK/$m is not empty after removing the compared tensor files" >&2
      if [ -n "$f64failed" ]; then
        why="$f64failed; the processes that finished compared, their trained tensors removed"
        outcome "$m" failed "$why${nofit:+; $nofit}"
      elif [ -n "$nofit" ]; then
        why="one arm per process${f64:+, F64 $f64}; $names compared, the trained tensors removed"
        outcome "$m" partial "$why; $nofit"
      else
        outcome "$m" ok "one arm per process${f64:+, F64 $f64}; compared, the trained tensors removed"
      fi
    else
      kept "$m" "the comparison failed (exit $st, $OUT/$m-arms-codes.log)" compare
      outcome "$m" failed "the comparison exit $st ($OUT/$m-arms-codes.log)${f64failed:+; $f64failed}${nofit:+; $nofit}"
    fi
    continue
  fi
  st=0
  # shellcheck disable=SC2086
  step "$m" "$OUT/$m.log" finetune.py $common $core --out "$OUT/$m" --arm both --steps "$steps" --eval-every "$every" \
    $gradflag $testflag || st=$?
  if [ "$st" = 0 ]; then outcome "$m" ok "both arms in one process"
  elif why=$(python3 -B -c "$NOFIT_PY" "$OUT/$m/results.json" 2> /dev/null); then
    outcome "$m" nofit "no process finished (the run of both arms in one process: $why)"
  else outcome "$m" failed "the run of both arms exit $st ($OUT/$m.log)"; fi
done

after=$(hash_sources)
if [ "$after" != "$before" ]; then
  { echo "# sources changed during this invocation; hashed again after the last step:"; echo "$after"; } \
    >> "$OUT/source_sha256.txt"
  echo "the sources changed while the models ran: both hashes in $OUT/source_sha256.txt" >&2
fi
summarize() {   # the checks table when OUT holds checks, then --moved; --arms when OUT holds float64x processes or
                # a float32 or integer process that did not fit
  if ls "$OUT"/*.check.json > /dev/null 2>&1; then
    python3 -B tools/summarize_models.py "$OUT" || return 1
    echo
  fi
  python3 -B tools/summarize_models.py "$OUT" --moved || return 1
  if ls "$OUT"/*-fp64x*/results.json > /dev/null 2>&1 ||
     grep -qs '"did_not_fit"' "$OUT"/*-fp/results.json "$OUT"/*-int/results.json; then
    echo
    python3 -B tools/summarize_models.py "$OUT" --arms
  fi
}
sst=0
if [ "$ran" -gt 0 ]; then
  summarize > "$OUT/summary.md.part" || sst=$?
  if [ "$sst" = 0 ]; then
    mv "$OUT/summary.md.part" "$OUT/summary.md"
    echo "summary: $OUT/summary.md"
  else
    rm -f "$OUT/summary.md.part"
    echo "the summary failed (exit $sst): $OUT/summary.md is unchanged" >&2
  fi
else
  echo "nothing ran: no summary written"
fi
echo "=== $n_ok ok (of them $n_partial partial), $n_nofit did not fit, $n_failed failed: $OUT/status.txt"
if [ "$sst" != 0 ]; then exit 1; fi
if [ "$n_failed" -gt 0 ] || [ "$n_partial" -gt 0 ] || [ "$n_nofit" -gt 0 ]; then
  if [ "$n_ok" -gt 0 ] || [ "$n_nofit" -gt 0 ]; then exit 3; fi
  exit 1
fi
exit 0
