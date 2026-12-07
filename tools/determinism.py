#!/usr/bin/env python3
"""Determinism of the integer core: train a few integer steps with intft.IntLM for every core setting on every
(device, product backend) pair and print the sha256 of the trained codes. The same setting must give the same
sha256 whatever the device, the backend and the machine; --expect compares with another machine's file.

Usage:
  determinism.py --out FILE [--model tiny|tiny-wide|DIR] [--train SPEC] [--steps N] [--lr-codes N]
                 [--deadzone-q8 N] [--betas B1,B2] [--extra-bits N] [--pairs DEV:BACKEND,...]
                 [--settings SETTING,...] [--data FILE] [--lists L,...] [--rows N]
                 [--format auto|template|zephyr|qa] [--seed N] [--threads N] [--expect FILE]
                 [--allow-core-difference]

  --out FILE       the JSON written once the runs have started (also when a run fails, a hash differs or the
                   comparison with --expect raises). An error before the first run writes no JSON.
  --model          "tiny" (default): a random Llama model built in memory, no download and no tokenizer:
                   LlamaConfig hidden 64, 4 heads, 2 kv heads, 3 layers, intermediate 128, vocab 256, rope theta
                   10000, untied head. Its weights come from a fixed integer generator in plain Python (splitmix64,
                   --seed) on the release grid: layer projections are codes in [-400, 400] times 2^-12; the
                   embedding and the head codes in [-200, 200] times 2^-11; norm weights codes in [1536, 2560] times
                   2^-11. The batch is 4 rows of 32 token ids from the same generator (seed + 1), labels = ids.
                   No cached activation of the tiny model needs more than 31 bits, so +act32 never rounds on it.
                   "tiny-wide": the same model, generator and batch with layer projection codes in [-8000, 8000]
                   times 2^-12 (still on the release grid). Its activations are wider: under f24-g32 a cached
                   value needs up to 34 bits, so f24-g32+act32 rounds some cached values every step (cache_shifts
                   3 per step on the numpy stand-in of tests/standin) and its gradient hashes differ from
                   f24-g32's; the legacy settings stay within 31 bits.
                   DIR: a Llama-family checkpoint, loaded with intft.load_model on each device and snapped with
                   intft.snap_to_grid. The batch is the tokenised prompts of --lists of --data (chat template or
                   format as finetune.py's Prompter chooses), right-padded with the pad token; labels = ids on the
                   real tokens, -100 on the padding (position t is trained to predict labels[t + 1]). The +act32
                   rounding is reached only through a trained matrix whose backward reads a cached value wider
                   than 31 bits (e.g. the down projection of a layer with wide hidden activations).
  --train SPEC     trained matrices, finetune.py's syntax (KIND@LAYERS, e.g. mlp@23, all@all, attn@0-2,down@5).
                   Default all@all for the tiny models; required for a checkpoint.
  --steps N        integer training steps (default 3; 0 records the initial hashes only).
  --lr-codes N     codes moved per step (default 1).
  --deadzone-q8 N  Lion deadzone: an entry whose |update| is at most N/256 times the tensor's mean |update| does
                   not move (default 0 for the tiny models, 4096 for a checkpoint).
  --betas B1,B2    Lion betas in 1/65536 (default 58982,64881, finetune.py's; 0,0: no momentum).
  --extra-bits N   IntLM's extra_bits: the trained codes carry N more fractional bits while training (default 0,
                   the release grid after every step). Recorded as extra_bits.
  --pairs          comma-separated DEVICE:BACKEND, backend one of int8, crt, f64, ref (the core's product backends;
                   int8 and crt need CUDA). Default cuda:int8,cuda:crt,cuda:f64,cpu:ref,cpu:f64 when CUDA is
                   available, cpu:ref,cpu:f64 otherwise. A cuda pair without CUDA is an error.
  --settings       comma-separated core settings. A setting is a base, optionally followed by +MODIFIER ...:
                     base      legacy (intft.core.LEGACY: --frac 16 --res-frac 16 --grad-bits 0, the first
                               results' arithmetic) or, starting from intft.core.DEFAULTS (--frac 24 --res-frac 32
                               --grad-bits 32), fNN (--frac NN --res-frac min(NN+8, 32)), gMM (--grad-bits MM; g0:
                               the first results' backward) or fNN-gMM (both); f24-g32 is intft.core.DEFAULTS;
                     modifiers attn-f64 (--attn f64), no-prefix (--no-prefix), rows-on / rows-off (--norm-rows),
                               actNN, deltaNN, gradNN, momNN (--state act=NN, ...: the narrow training state).
                   Every core option is passed to IntLM explicitly (rows of a norm automatic, attention int64 and
                   prefix reuse on unless a modifier says otherwise), never IntLM's defaults, so a setting name
                   gives the same arithmetic whatever the defaults become; each run records them (core_options,
                   with the state). The results in results/determinism, recorded with partial options before
                   revision 8, give the same options under the same names (tests/tools/diagnostics).
                   Default legacy,legacy+attn-f64,legacy+act32,f24-g32,f24-g32+attn-f64,f24-g32+act32. These
                   are two computations (legacy and f24-g32) with variants, not six independent results:
                   +attn-f64 is a different computation of the same integers (attention products through exact
                   float64 limb products instead of int64 broadcasting), so its hashes must equal its base
                   setting's; +act32 stores cached activations in int32 and repeats its base setting's
                   computation unless a cached value needs more than 31 bits. Only then (the run's cache_shifts
                   above 0) does it round, and its gradient hashes may differ from its base's.
  --data FILE      prompts for a checkpoint (default data/capital_edit.json); --lists the lists used (default
                   edit_train,edit_heldout,preserve_train,control_heldout; [question, answer] items give the
                   question); --rows N keeps the first N prompts (0: all, the default).
  --format         prompt format for a checkpoint (default auto, as finetune.py).
  --seed N         generator seed of the tiny models (default 20261207).
  --threads N      torch.set_num_threads(N) (default: torch's own choice); the value used is recorded.
  --expect FILE    another run's JSON (e.g. another machine's), read and checked before the first run. These
                   are differences: a required key (model, model_sha256, batch_sha256, steps, lr_codes,
                   deadzone_q8, betas_q16, extra_bits, trained_names) missing on either side or not equal (a file
                   without extra_bits was written before the option and counts as 0); a setting that has runs in
                   both files but no finished run on one side; a finished run without its hashes; any initial,
                   per-step, gradient or final sha256 of a setting that is not the same in every finished run of
                   both files; per-step cache_shifts that differ (compared when both files record them); a
                   different core_sha256 (intft/core.py). Settings that only one side ran are listed as not
                   compared. Core options (intft/flags.py's normalise: a missing key has its value from before
                   revision 8) or a state that differ between runs of one setting name, here or there, are a
                   difference. Torch, transformers, machine and core revision (describe()'s core_revision; absent:
                   before 8) differences are notes.
  --allow-core-difference
                   with --expect: a different core_sha256 is a note, not a difference.

Exit status (docs/conventions.md): 0 everything equal; 1 a difference (between the runs of one setting here,
between the devices' model or batch hashes, or against --expect), a comparison with --expect that raised
(recorded in the JSON), no run finished, snap_to_grid moving a fraction of a tiny model, or another error outside
the runs (a traceback; no JSON if it came before the runs); 2 refused input (a bad option or setting, an
unreadable or invalid --expect file, a bad --betas, a cuda pair without CUDA, a --lists key not in --data):
nothing written; 3 some runs raised (recorded with their tracebacks; the other runs went on) and the finished
ones are equal.

The JSON records, per run (setting, device, backend): sha256 of the trained codes (IntLM.sha256), the initial
sha256, the sha256 after every step, a hash of the weight gradients the optimizer received at every step
(names, int64 codes and exponents, before the optimizer rounds them), the per-step cache_shifts (cached values
an int32 activation state stored rounded) and clamped (gradient entries held at a narrow momentum state's
limit; both from IntLM.train_step's info), the losses (float64, informational only: they are not part of the
check), the moved codes, the seconds per step, the core options and the core's describe() (core_revision,
loss_probability_fraction_bits, ...; each setting's verdict line shows the loss probability bits). It also records
the model hash (the snapped float32 tensors and their fractions), the batch hash, the core source hash, the core
revision, extra_bits, torch and transformers versions, the CUDA device name and the thread count. It records no
host name. A failed run's traceback is stored with the repository's own path removed; its frames in the Python
installation keep their paths, which tools/second_machine.sh and tools/sync.sh replace with placeholders when
they pull a result.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import traceback

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import finetune as ft  # noqa: E402
import intft  # noqa: E402
import intft.core  # noqa: E402
from intft import flags  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SETTINGS = "legacy,legacy+attn-f64,legacy+act32,f24-g32,f24-g32+attn-f64,f24-g32+act32"
DEFAULT_LISTS = ",".join(ft.LISTS)
BACKENDS = ("int8", "crt", "f64", "ref")
STATE_KEYS = ("act", "delta", "grad", "mom")
TINY = dict(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=3, intermediate_size=128,
            vocab_size=256, rope_theta=10000.0, max_position_embeddings=128, rms_norm_eps=1e-5, hidden_act="silu",
            tie_word_embeddings=False)
TINY_BATCH = (4, 32)
PROJ_RANGE, PROJ_F = (-400, 400), 12            # layer projections
WIDE_PROJ_RANGE = (-8000, 8000)                 # layer projections of tiny-wide (cached values up to 34 bits)
TINY_MODELS = {"tiny": PROJ_RANGE, "tiny-wide": WIDE_PROJ_RANGE}
OTHER_RANGE, OTHER_F = (-200, 200), 11          # embedding and head
NORM_RANGE, NORM_F = (1536, 2560), 11           # norm weights (1 +- 0.25)
MASK = (1 << 64) - 1
REQUIRED = ("model", "model_sha256", "batch_sha256", "steps", "lr_codes", "deadzone_q8", "betas_q16", "extra_bits",
            "trained_names")                    # keys of a result file that --expect requires to be equal
RUN_HASHES = ("initial_sha256", "step_sha256", "grad_sha256", "sha256")   # keys of a finished run


def die(msg):
    """Refused input: the message on stderr and exit status 2, before anything is written."""
    print(f"determinism.py: {msg}", file=sys.stderr, flush=True)
    sys.exit(2)


# ----------------------------------------------------------------------------- settings
def parse_setting(text):
    """IntLM keyword arguments of one setting (--settings): every core option of intft/flags.py's KEYS explicit,
    plus "state" where a modifier gives one. legacy is intft.core.LEGACY; any other base starts from
    intft.core.DEFAULTS."""
    base, *mods = text.strip().split("+")
    if base == "legacy":
        kw = dict(intft.core.LEGACY)
    else:
        kw = dict(intft.core.DEFAULTS)
        for part in base.split("-"):
            if len(part) > 1 and part[0] == "f" and part[1:].isdigit():
                kw["frac"] = int(part[1:])
                kw["res_frac"] = flags.auto_res_frac(kw["frac"])
            elif len(part) > 1 and part[0] == "g" and part[1:].isdigit():
                kw["grad_bits"] = int(part[1:]) or None        # g0: the first results' backward, as --grad-bits 0
            else:
                die(f"--settings: unknown base {base!r} (legacy, fNN, gMM or fNN-gMM)")
    kw.update(norm_rows=None, attn="int64", prefix=True)
    state = {}
    for m in mods:
        if m == "attn-f64":
            kw["attn"] = "f64"
        elif m == "no-prefix":
            kw["prefix"] = False
        elif m in ("rows-on", "rows-off"):
            kw["norm_rows"] = m == "rows-on"
        else:
            key = next((k for k in STATE_KEYS if m.startswith(k) and m[len(k):].isdigit()), None)
            if key is None:
                die(f"--settings: unknown modifier {m!r} in {text!r}")
            state[key] = int(m[len(key):])
    try:
        flags.normalise(kw)                             # values the flags cannot express (e.g. f40) are refused here
    except ValueError as error:
        die(f"--settings {text}: {error}")
    if state:
        kw["state"] = state
    return kw


def recorded_options(r):
    """(normalised core options, state) of a run record: core_options without "state", read by intft/flags.py's
    normalise (a run recorded before revision 8 has partial options; one without any has the legacy ones).
    Raises ValueError for options the flags cannot express."""
    o = dict(r.get("core_options") or {})
    state = o.pop("state", None)
    return flags.normalise(o), state


def core_revision(result):
    """The core revision of a result file: its "core_revision", else describe()'s of its finished runs; None
    when not recorded (written before revision 8, or no run finished)."""
    if result.get("core_revision") is not None:
        return result["core_revision"]
    revs = {(r.get("describe") or {}).get("core_revision") for r in result.get("runs") or [] if "sha256" in r}
    revs.discard(None)
    return max(revs) if revs else None


def parse_pairs(text):
    pairs = []
    for item in text.split(","):
        dev, _, backend = item.strip().partition(":")
        if dev not in ("cpu", "cuda") or backend not in BACKENDS:
            die(f"--pairs: expected cpu|cuda:{'|'.join(BACKENDS)}, got {item!r}")
        if dev == "cuda" and not torch.cuda.is_available():
            die(f"--pairs {item}: CUDA is not available here")
        pairs.append((dev, backend))
    return pairs


# ----------------------------------------------------------------------------- tiny model
def splitmix64(seed):
    """Endless stream of 64-bit integers (splitmix64), plain Python, the same on every machine."""
    x = seed & MASK
    while True:
        x = (x + 0x9E3779B97F4A7C15) & MASK
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        yield z ^ (z >> 31)


def draw(gen, n, lo, hi):
    span = hi - lo + 1
    return [lo + next(gen) % span for _ in range(n)]


def tiny_config():
    import transformers
    return transformers.LlamaConfig(**TINY)


def tiny_codes(seed, proj_range=PROJ_RANGE):
    """{name: (shape, codes as a flat Python list, fractional bits)} for every tensor of the tiny model's state
    dict, drawn in sorted name order; layer projection codes in proj_range (TINY_MODELS)."""
    import transformers
    cls = transformers.LlamaForCausalLM                # imported outside the device context (lazy import)
    with torch.device("meta"):
        meta = cls(tiny_config())
    shapes = {n: tuple(t.shape) for n, t in meta.state_dict().items() if "inv_freq" not in n and "rotary" not in n}
    gen, out = splitmix64(seed), {}
    for name in sorted(shapes):
        shape, n = shapes[name], 1
        for s in shape:
            n *= s
        if name.endswith("norm.weight"):
            (lo, hi), f = NORM_RANGE, NORM_F
        elif name.endswith("_proj.weight") and ".layers." in name:
            (lo, hi), f = proj_range, PROJ_F
        else:
            (lo, hi), f = OTHER_RANGE, OTHER_F
        out[name] = (shape, draw(gen, n, lo, hi), f)
    return out


def tiny_model(codes, device):
    import transformers
    cls = transformers.LlamaForCausalLM
    with torch.device(device):
        model = cls(tiny_config())
    sd = {n: (torch.tensor(c, dtype=torch.float64).reshape(shape) * 2.0 ** -f).to(torch.float32).to(device)
          for n, (shape, c, f) in codes.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    model.requires_grad_(False)
    return model


def tiny_batch(seed, vocab, device):
    b, t = TINY_BATCH
    ids = torch.tensor(draw(splitmix64(seed + 1), b * t, 0, vocab - 1), dtype=torch.long).reshape(b, t)
    return ids.to(device), ids.clone().to(device)


# ----------------------------------------------------------------------------- checkpoint
def prompt_batch(args, tok, config):
    pr = ft.Prompter(tok, config, args.model, args.format)
    data = json.loads(Path(args.data).read_text())
    questions = []
    for key in args.lists.split(","):
        if key not in data:
            die(f"--lists: {key} not in {args.data}")
        questions += [q[0] if isinstance(q, (list, tuple)) else q for q in data[key]]
    if args.rows:
        questions = questions[:args.rows]
    prompts = [pr.prompt(q) for q in questions]
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pr.pad, dtype=torch.long)
    labels = torch.full((len(prompts), width), -100, dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, :len(p)] = torch.tensor(p)
        labels[i, :len(p)] = torch.tensor(p)
    return ids, labels, pr.fmt


# ----------------------------------------------------------------------------- hashes
def model_sha(model, fracs):
    h = hashlib.sha256()
    for n, t in sorted(model.state_dict().items()):
        if "inv_freq" in n or "rotary" in n:
            continue
        h.update(n.encode())
        h.update(str(fracs.get(n)).encode())
        h.update(t.detach().to(torch.float32).cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def batch_sha(ids, labels):
    h = hashlib.sha256()
    for t in (ids, labels):
        h.update(str(tuple(t.shape)).encode())
        h.update(t.to(torch.int64).cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------- one run
def run_one(args, model, fracs, names, ids, labels, setting, dev, backend):
    kw = parse_setting(setting)
    state = kw.pop("state", None)
    rec = dict(setting=setting, device=dev, backend=backend, core_options=dict(kw, state=state))
    t0 = time.perf_counter()
    ilm = intft.IntLM(model, fracs, names, gemm=backend, extra_bits=args.extra_bits, state=state,
                      betas=args.betas_q16, **kw)
    sync(dev)
    rec["build_seconds"] = time.perf_counter() - t0
    rec["initial_sha256"] = ilm.sha256()
    grads = {}
    lion = ilm.lion

    def hashing_lion(w, g, lr_codes, deadzone_q8):     # the gradient the optimizer receives, then the optimizer
        h = grads["h"]
        h.update(str(w.name).encode())
        h.update(str(int(g.e)).encode())
        h.update(g.c.to(torch.int64).cpu().contiguous().numpy().tobytes())
        return lion(w, g, lr_codes, deadzone_q8)

    ilm.lion = hashing_lion                            # instance attribute: the class is not touched
    rec.update(step_sha256=[], grad_sha256=[], cache_shifts=[], clamped=[], loss=[], moved=[], seconds=[])
    for _ in range(args.steps):
        grads["h"] = hashlib.sha256()
        sync(dev)
        t0 = time.perf_counter()
        info = ilm.train_step(ids, labels, lr_codes=args.lr_codes, deadzone_q8=args.deadzone_q8)
        sync(dev)
        rec["seconds"].append(time.perf_counter() - t0)
        rec["grad_sha256"].append(grads["h"].hexdigest())
        rec["step_sha256"].append(ilm.sha256())
        rec["cache_shifts"].append(int(info["cache_shifts"]))    # cached values stored rounded (act state < 64)
        rec["clamped"].append(int(info["clamped"]))              # gradient entries at a narrow momentum's limit
        rec["loss"].append(info["loss"])
        rec["moved"].append(info["moved"])
    rec["sha256"] = rec["step_sha256"][-1] if rec["step_sha256"] else rec["initial_sha256"]
    rec["describe"] = ilm.describe()
    return rec


# ----------------------------------------------------------------------------- comparison
def finished(runs):
    """{setting: [runs that finished]} for every setting that has a run, finished or not (a failed run is an
    error record without the hashes)."""
    out = {}
    for r in runs:
        out.setdefault(r["setting"], [])
        if "error" not in r and "sha256" in r:
            out[r["setting"]].append(r)
    return out


def signature(r):
    """{field: value} of everything that must be equal between two finished runs of one setting: the initial,
    per-step, gradient and final sha256 and, when recorded, the per-step cache_shifts."""
    sig = {"initial sha256": r.get("initial_sha256")}
    for k, h in enumerate(r.get("step_sha256") or [], 1):
        sig[f"step {k} sha256"] = h
    for k, h in enumerate(r.get("grad_sha256") or [], 1):
        sig[f"step {k} gradient sha256"] = h
    for k, v in enumerate(r.get("cache_shifts") or [], 1):
        sig[f"step {k} cache_shifts"] = v
    sig["final sha256"] = r.get("sha256")
    return sig


def load_expect(path):
    """The --expect file, read and checked before the first run (refused input, status 2, if it is not a result
    of this tool)."""
    try:
        other = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        die(f"--expect {path}: {type(error).__name__}: {error}")
    if not isinstance(other, dict) or other.get("tool") != "tools/determinism.py":
        die(f"--expect {path}: not a result file of tools/determinism.py")
    runs = other.get("runs")
    if not isinstance(runs, list) or not runs or not all(isinstance(r, dict) and isinstance(r.get("setting"), str)
                                                         for r in runs):
        die(f"--expect {path}: no list of runs with a setting each")
    return other


def _short(here, there):
    """A short 'X here, Y there' for two values that differ (long lists by their length and first difference)."""
    if isinstance(here, list) and isinstance(there, list) and max(len(here), len(there)) > 4:
        at = next((i for i, (x, y) in enumerate(zip(here, there)) if x != y), min(len(here), len(there)))
        return f"{len(here)} entries here, {len(there)} there, first difference at index {at}"
    return f"{here!r} here, {there!r} there"


def compare(mine, other, allow_core=False):
    """mine (this run) against other (--expect): dict(differences, notes, settings_compared,
    settings_not_compared). No difference: the same integers."""
    diffs, notes = [], []
    for key in REQUIRED:
        here, there = mine.get(key), other.get(key)
        if key == "extra_bits" and there is None:
            there = 0                                       # a file written before --extra-bits ran with 0
        if here is None or there is None:
            diffs.append(f"{key} missing {'here' if here is None else 'there'}")
        elif here != there:
            diffs.append(f"{key} differs: {_short(here, there)}")
    core_a, core_b = mine.get("core_sha256"), other.get("core_sha256")
    if core_a is None or core_b is None or core_a != core_b:
        msg = (f"core_sha256 missing {'here' if core_a is None else 'there'}" if core_a is None or core_b is None
               else f"core_sha256 differs: {core_a[:12]} here, {core_b[:12]} there")
        (notes if allow_core else diffs).append(msg + (" (allowed by --allow-core-difference)" if allow_core else ""))
    for key in ("torch", "transformers", "machine", "cuda_device"):
        if mine.get(key) != other.get(key):
            notes.append(f"{key}: {mine.get(key)} here, {other.get(key)} there")
    rev_a, rev_b = core_revision(mine), core_revision(other)
    if rev_a != rev_b:
        notes.append("core_revision " + ", ".join(f"{'before 8' if v is None else v} {side}"
                                                   for v, side in ((rev_a, "here"), (rev_b, "there"))))
    fa, fb = finished(mine["runs"]), finished(other["runs"])
    compared, not_compared = [], {}
    for s in sorted(set(fa) | set(fb)):
        if s not in fb or s not in fa:
            not_compared[s] = "run here only" if s in fa else "run there only"
            continue
        if not fa[s] or not fb[s]:
            diffs.append(f"{s}: no finished run {'here' if not fa[s] else 'there'} (all its runs failed)")
            continue
        compared.append(s)
        runs = [("here", r) for r in fa[s]] + [("there", r) for r in fb[s]]
        seen = {}
        for side, r in runs:
            try:
                o, st = recorded_options(r)
                seen.setdefault(json.dumps([o, st], sort_keys=True), []).append(side)
            except ValueError as error:
                diffs.append(f"{s}: core options of a run {side} cannot be read: {error}")
        if len(seen) > 1:
            diffs.append(f"{s}: core options or state differ between runs: " + "; ".join(
                f"{k} ({', '.join(sorted(set(v)))})" for k, v in seen.items()))
        for side, r in runs:
            missing = [k for k in RUN_HASHES if k not in r]
            if missing:
                diffs.append(f"{s}: a finished run {side} ({r.get('device')}:{r.get('backend')}) has no "
                             f"{', '.join(missing)}")
        if any("cache_shifts" not in r for _, r in runs) and any("cache_shifts" in r for _, r in runs):
            notes.append(f"{s}: cache_shifts not recorded in every run (an older file), not compared")
            runs = [(side, {k: v for k, v in r.items() if k != "cache_shifts"}) for side, r in runs]
        side0, r0 = runs[0]
        sig0 = signature(r0)
        for side, r in runs[1:]:
            sig = signature(r)
            fields = [k for k in dict.fromkeys([*sig0, *sig]) if sig0.get(k) != sig.get(k)]
            if fields:
                a, b = (f"{x.get('device')}:{x.get('backend')}" for x in (r0, r))
                diffs.append(f"{s}: {', '.join(fields)} differ between {side0} {a} and {side} {b}")
    if not compared:
        diffs.append("no setting compared")
    return dict(differences=diffs, notes=notes, settings_compared=compared, settings_not_compared=not_compared)


# ----------------------------------------------------------------------------- main
def exit_status(differs, raised, any_finished):
    """docs/conventions.md (module docstring): a difference, or no finished run to compare, is a failed check (1)
    even when some runs raised; runs that raised beside equal finished ones are a partial result (3)."""
    if differs or not any_finished:
        return 1
    return 3 if raised else 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model", default="tiny")
    p.add_argument("--train", default=None)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--lr-codes", type=int, default=1)
    p.add_argument("--deadzone-q8", type=int, default=None)
    p.add_argument("--betas", default="58982,64881")
    p.add_argument("--extra-bits", type=int, default=0)
    p.add_argument("--pairs", default=None)
    p.add_argument("--settings", default=DEFAULT_SETTINGS)
    p.add_argument("--data", default=str(ROOT / "data" / "capital_edit.json"))
    p.add_argument("--lists", default=DEFAULT_LISTS)
    p.add_argument("--rows", type=int, default=0)
    p.add_argument("--format", default="auto", choices=["auto", "template", "zephyr", "qa"])
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--expect", type=Path, default=None)
    p.add_argument("--allow-core-difference", action="store_true")
    args = p.parse_args()
    for name in ("steps", "extra_bits", "rows", "threads"):
        if getattr(args, name) < 0:
            die(f"--{name.replace('_', '-')} must be 0 or more")
    other = load_expect(args.expect) if args.expect else None   # before the first run, not after it
    if intft.IntLM is None:
        die("intft/core.py is missing")
    if args.threads:
        torch.set_num_threads(args.threads)
    tiny = args.model in TINY_MODELS
    if not tiny and not args.train:
        die("--train is required with a checkpoint (e.g. mlp@23)")
    args.train = args.train or "all@all"
    if args.deadzone_q8 is None:
        args.deadzone_q8 = 0 if tiny else 4096
    try:
        args.betas_q16 = ft.parse_betas(args.betas)
    except (SystemExit, ValueError) as error:       # finetune's message (status 1) or int()'s: refused input here
        die(f"--betas {args.betas}: {error}")
    cuda = torch.cuda.is_available()
    pairs = parse_pairs(args.pairs or ("cuda:int8,cuda:crt,cuda:f64,cpu:ref,cpu:f64" if cuda else "cpu:ref,cpu:f64"))
    settings = [s.strip() for s in args.settings.split(",") if s.strip()]
    for s in settings:
        parse_setting(s)
    ft.set_precision()
    import transformers
    out = dict(tool="tools/determinism.py", model=args.model if tiny else Path(args.model).name, train=args.train,
               steps=args.steps, lr_codes=args.lr_codes, deadzone_q8=args.deadzone_q8, betas_q16=list(args.betas_q16),
               extra_bits=args.extra_bits, settings=settings, pairs=[f"{d}:{b}" for d, b in pairs],
               torch=torch.__version__, transformers=transformers.__version__, machine=platform.machine(),
               threads=torch.get_num_threads(), cuda_device=torch.cuda.get_device_name() if cuda else None,
               core_sha256=hashlib.sha256((ROOT / "intft" / "core.py").read_bytes()).hexdigest(),
               core_revision=intft.core.REVISION, runs=[])
    if tiny:
        proj = TINY_MODELS[args.model]
        out["tiny"] = dict(config=TINY, seed=args.seed, batch=list(TINY_BATCH), proj=[*proj, PROJ_F],
                           other=[*OTHER_RANGE, OTHER_F], norm=[*NORM_RANGE, NORM_F])
        codes = tiny_codes(args.seed, proj)
        out["tiny"]["codes_sha256"] = hashlib.sha256(json.dumps({n: c for n, (_, c, _) in codes.items()},
                                                                sort_keys=True).encode()).hexdigest()
    else:
        out["data"] = str(Path(args.data).resolve().relative_to(ROOT)) if Path(args.data).resolve().is_relative_to(
            ROOT) else Path(args.data).name
        out["lists"], out["rows"] = args.lists, args.rows
    models, model_shas = {}, {}
    for dev in dict.fromkeys(d for d, _ in pairs):          # one model per device, in the order given
        t0 = time.perf_counter()
        if tiny:
            model = tiny_model(codes, dev)
            fracs = intft.snap_to_grid(model)               # on the grid already: snapping must not move anything
            ids, labels = tiny_batch(args.seed, TINY["vocab_size"], dev)
            expected = {n: f for n, (_, _, f) in codes.items()}
            if any(fracs[n] != expected[n] for n in fracs):    # the core misbehaved: a failed step, not input
                print(f"determinism.py: snap_to_grid changed a fraction of the {args.model} model", file=sys.stderr,
                      flush=True)
                sys.exit(1)
        else:
            model, tok = intft.load_model(args.model, dev)
            fracs = intft.snap_to_grid(model)
            ids, labels, fmt = prompt_batch(args, tok, model.config)
            ids, labels = ids.to(dev), labels.to(dev)
            out["format"] = fmt
        sync(dev)
        names = ft.select_names(args.train, [n for n, _ in model.named_parameters()], model.config.num_hidden_layers)
        models[dev] = (model, fracs, names, ids, labels)
        model_shas[dev] = model_sha(model, fracs)
        out.setdefault("batch_sha256_by_device", {})[dev] = batch_sha(ids, labels)
        out.setdefault("load_seconds", {})[dev] = time.perf_counter() - t0
        out["trained_names"] = names
        out["batch"] = dict(shape=list(ids.shape), label_tokens=int((labels != -100).sum()))
        out["fractions"] = intft.fraction_summary(fracs)
    out["model_sha256_by_device"] = model_shas
    out["model_sha256"] = next(iter(model_shas.values()))
    out["batch_sha256"] = next(iter(out["batch_sha256_by_device"].values()))
    differs, raised = False, False                      # the exit status is decided at the end
    if len(set(model_shas.values())) != 1 or len(set(out["batch_sha256_by_device"].values())) != 1:
        print("the snapped model or the batch differs between devices", flush=True)
        differs = True
    print(f"model {out['model']} ({out['model_sha256'][:12]}), batch {out['batch']['shape']} "
          f"({out['batch_sha256'][:12]}), {len(out['trained_names'])} trained matrices, steps {args.steps}, "
          f"extra bits {args.extra_bits}, threads {out['threads']}, core revision {out['core_revision']}", flush=True)
    for s in settings:
        for dev, backend in pairs:
            model, fracs, names, ids, labels = models[dev]
            try:
                rec = run_one(args, model, fracs, names, ids, labels, s, dev, backend)
                shifts = f"  cache_shifts {rec['cache_shifts']}" if any(rec["cache_shifts"]) else ""
                print(f"{s:28s} {dev}:{backend:5s} sha256 {rec['sha256']}  "
                      f"{sum(rec['seconds']) / max(1, len(rec['seconds'])):.3f} s/step{shifts}", flush=True)
            except Exception as error:  # noqa: BLE001  (recorded with its traceback; the other runs go on)
                rec = dict(setting=s, device=dev, backend=backend,
                           error=f"{type(error).__name__}: {error}".replace(f"{ROOT}/", ""),
                           traceback=traceback.format_exc().replace(f"{ROOT}/", ""))
                print(f"{s:28s} {dev}:{backend:5s} FAILED {rec['error']}", flush=True)
                raised = True
            out["runs"].append(rec)
            if dev == "cuda":
                torch.cuda.empty_cache()
    fin = finished(out["runs"])
    out["summary"] = {}
    for s in settings:
        runs = fin.get(s, [])
        signatures = {json.dumps(signature(r), sort_keys=True) for r in runs}
        out["summary"][s] = dict(sha256=sorted({r["sha256"] for r in runs}),
                                 runs=sum(r["setting"] == s for r in out["runs"]),
                                 finished=len(runs), equal=len({r["sha256"] for r in runs}) == 1,
                                 gradients_equal=len({tuple(r["grad_sha256"]) for r in runs}) == 1,
                                 hashes_equal=len(signatures) == 1,
                                 cache_shifts=[list(v) for v in sorted({tuple(r["cache_shifts"]) for r in runs})],
                                 clamped=[list(v) for v in sorted({tuple(r["clamped"]) for r in runs})])
        if len(signatures) > 1:
            differs = True
    if other is not None:
        try:
            res = compare(out, other, args.allow_core_difference)
            out["expect"] = dict(file=args.expect.name, **res, equal=not res["differences"])
            if res["differences"]:
                differs = True
        except Exception as error:  # noqa: BLE001  (recorded; the runs' results are written all the same)
            out["expect"] = dict(file=args.expect.name, equal=False, error=f"{type(error).__name__}: {error}",
                                 traceback=traceback.format_exc().replace(f"{ROOT}/", ""))
            differs = True                              # not shown equal
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    for s, v in out["summary"].items():
        # describe()'s loss probability bits of the setting's runs (one value unless the core changed under them);
        # on the verdict line, as the run lines keep the form the committed logs and their review check read
        bits = sorted({str(r["describe"].get("loss_probability_fraction_bits")) for r in out["runs"]
                       if r["setting"] == s and "describe" in r})
        note = (f"  loss probability bits {', '.join(bits)}" if bits else "") + \
            ("" if v["finished"] == v["runs"] else f"  ({v['finished']} of {v['runs']} runs finished)") + \
            ("  (one run: nothing to compare)" if v["finished"] == 1 else "") + \
            (f"  cache_shifts {v['cache_shifts']}" if any(any(c) for c in v["cache_shifts"]) else "")
        verdict = "equal" if v["hashes_equal"] else ("NO RUN FINISHED" if not v["finished"] else "DIFFER")
        print(f"{s:28s} {verdict} {' '.join(h[:12] for h in v['sha256'])}{note}")
    if other is not None:
        e = out["expect"]
        if "error" in e:
            print(f"against {e['file']}: the comparison raised {e['error']}")
        else:
            print(f"against {e['file']}: " + ("equal on " + ", ".join(e["settings_compared"]) if e["equal"]
                                              else "; ".join(e["differences"])))
            if e["settings_not_compared"]:
                print("not compared: " + ", ".join(f"{s} ({why})" for s, why in e["settings_not_compared"].items()))
            for n in e["notes"]:
                print(f"note: {n}")
    print(f"wrote {args.out}")
    sys.exit(exit_status(differs, raised, any(fin.values())))


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001  (an error outside the runs: a failed step)
        traceback.print_exc()
        sys.exit(1)
