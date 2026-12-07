#!/usr/bin/env python3
"""Fine-tune a Llama-family checkpoint on the release integer grid, in float32 and/or in integers.

Both arms start from the same snapped weights, train on the same full batch and use the same
optimizer rule ("grid Lion"): per trained tensor with fractional bits Fp = F + extra_bits,
    c = B1*m + (1-B1)*g;  u = sign(c) (0 where |c|*256 < deadzone_q8*mean|c|)
    w = clamp(w - lr_codes*2^-Fp*u, -32768*2^-F, 32639*2^-F);  m = B2*m + (1-B2)*g
with B1 = 58982/65536, B2 = 64881/65536. With extra_bits=0 every weight stays a release code;
with extra_bits > 0 the trained matrices live on a finer master grid and are rounded back to
F bits for export ("exported" copy).

Data: data/capital_edit.json. edit_train pairs and preserve_train prompts (targets = the base
model's own greedy answers) form the batch; edit_heldout and control_heldout are only evaluated.
edit_test and control_test are evaluated only with --test (final runs; refused together with --sweep),
so they never influence a choice of recipe.

--train  comma list of KIND@LAYERS, KIND in mlp, attn, all, q, k, v, o, gate, up, down;
         LAYERS is 7, 4-6 or all.
--arm    fp, int, or both (both: also compares the arms: gradients at step 0, codes, answers of
         the four (trained by) x (forward) combinations, first-answer logits, determinism).
--sweep FILE  one run per line: extra arguments that override the command line (# comments);
         the model is loaded and the base answers generated once. Every line is parsed before the model
         is loaded. A setting whose integer arm fails (the core refuses its options, the untrained logit
         gap is too large, or training raises) is recorded with its error and the sweep goes on.
--fp-dtype  float arm precision, one per process (--arm fp only, not with --text; base answers and the
         gate's untrained probabilities still come from float32): float32 (default); float64 =
         model.double() as transformers runs it (rotary tables and norms stay float32: the recorded
         float-against-float control); float64x = model.double() with exact float64 rotary tables and every
         norm in float64, built by intft/floatref.py (tools/check_core.py calls this reference fp64xn).
         float64x stops where a model's rotary module or a norm cannot be patched, or where the model runs
         eager attention (float32 softmax).
--fp-lean  with --fp-dtype float64x only, on the command line, one --train per process: the same float64x
         reference with the frozen projection weights (every torch.nn.Linear whose weight is not trained) stored
         as float32 and converted to float64, exactly, where used (intft/floatref.py lean_float64); the rest is
         converted as model.double() converts it. The products are the same float64 products; it needs about
         half the weight memory. It stops where the model's dtype, a parameter, a module or the logits of a
         forward on the batch are not as a float64 reference needs them.
--expect-master FILE  one --arm fp run: FILE is the results.json of an earlier float arm of the same recipe
         (RECIPE_ARGS; --name and --fp-lean may differ). It is refused before the model is loaded where the
         recipe differs, stops before training where the base answers, batch or fractions differ (another
         checkpoint or data), and after training exits 1 unless sha256_master equals FILE's
         (expect_master in results.json). GPU check (e) of tests/tools/flags/README.md.
Integer core options (intft/flags.py): --frac, --res-frac, --norm-rows, --grad-bits, --legacy, --attn,
         --no-prefix, --profile. The defaults are core revision 8's, --frac 24 --res-frac 32 --grad-bits 32.
         --legacy is the first results' arithmetic (--frac 16 --res-frac 16 --grad-bits 0) and reproduces
         their hashes; a record without core options was made by code older than the options, so rerun it
         with --legacy. python3 intft/flags.py words FILE.json prints the flags of any record. Every integer
         arm records its core options as explicit values; a run's args (results.json; text.ARM.json, with
         release_float) also record --legacy.
Outputs in --out: results.json, answers.md; with --save-trained DIR the trained tensors go to DIR.
results.json also records: reference (next to fp_dtype, in a process with a float arm: which float model the
float arm trained; for float64x intft/floatref.py's FULL, "float64x: float64 arithmetic throughout, the rotary
tables computed exactly and the norms in float64; every weight stored as float64", or with --fp-lean its LEAN,
the same up to the semicolon, then "the frozen projection weights stored as float32 and converted to float64,
exactly, where they are used"), float64x_lean (--fp-lean: the Linears and weights kept as stored), checkpoint
(parameters, the bytes of the *.safetensors files and of their tensors, the bytes as loaded), start_weights
(start_weights: the sha256 of every parameter's name, shape and float32 values after loading and snapping,
before any conversion, the same in every process of a run that starts from the same weights) and, per arm,
exported_sha256 (state_sha of the exported tensors, as compare.exported_sha256 of a run of both arms). The
top-level peak_gpu_gib is the largest peak of the process, over every run of a sweep, the probes and the
evaluations (peak_gpu_gib_is says so: PROCESS_PEAK); each arm's own peak is its arms.ARM.peak_gpu_gib. A run
that does not fit in GPU memory writes results.json with what was recorded so far and did_not_fit (stage, the
message, error_type, matched, peak since the last reset, allocated, reserved and total GiB, the run in
progress), its top-level peak_gpu_gib the process peak at the stop, and exits 1: the error is
torch.cuda.OutOfMemoryError (matched "torch.cuda.OutOfMemoryError") or a RuntimeError whose message holds
CUBLAS_STATUS_ALLOC_FAILED or "CUDA out of memory" (matched: that text, NOFIT_TEXTS); any other error is raised
as it is (a failure, not did_not_fit).
Exit status: 0 every run done; 1 a run failed outside a sweep, a step a sweep does not record failed (the
float arm, the comparison), a run did not fit in GPU memory (did_not_fit), --expect-master found another
sha256_master, or a refusal printed as a message (e.g. --test with --sweep); 2 argparse refused
the arguments, a --sweep line's included, before the model is loaded (e.g. --legacy with --frac); 3 a --sweep
finished but some settings failed: results.json lists them under failed_runs, each of those runs records its
error, and the last line printed names them.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys
import time

import torch
import torch.nn.functional as F

import intft
from intft import flags, floatref

ROOT = Path(__file__).resolve().parent
B1, B2 = 58982 / 65536, 64881 / 65536
KINDS = {"mlp": "gate_up|gate|up|down", "attn": "qkv|q|k|v|o", "all": "qkv|q|k|v|o|gate_up|gate|up|down",
         **{k: k for k in ("q", "k", "v", "o", "gate", "up", "down", "qkv", "gate_up")}}
LISTS = ("edit_train", "edit_heldout", "preserve_train", "control_heldout")
TEST_LISTS = ("edit_test", "control_test", "edit_test2", "control_test2")   # added to LISTS by --test (if in the data)
FACT_KEYS = {}                                   # list -> per-prompt key strings (data "control_keys")
CAPITALS = 4                                     # the first CAPITALS control_heldout prompts are capitals
EDIT = {}                                        # data "edit_keys": {"new": [...], "old": [...]} (whole words)
SAME_TOKENS = 12


def set_precision():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


# ----------------------------------------------------------------------------- selection
def layer_set(which, layers):
    if which == "all":
        return set(range(layers))
    if "-" in which:
        lo, hi = map(int, which.split("-"))
        return set(range(lo, hi + 1))
    return {int(which)}


def select_names(spec, names, layers):
    chosen = []
    for item in spec.split(","):
        kind, at, which = item.strip().partition("@")
        if kind not in KINDS or not at:
            raise SystemExit(f"--train: expected KIND@LAYERS, got {item!r}")
        wanted = layer_set(which, layers)
        pattern = re.compile(rf"\.layers\.(\d+)\.(?:.*\.)?({KINDS[kind]})_proj\.weight$")
        for name in names:
            match = pattern.search(name)
            if match and int(match[1]) in wanted and name not in chosen:
                chosen.append(name)
    if not chosen:
        raise SystemExit(f"--train {spec!r} selects no tensor")
    groups = {"mlp": "mlp", "attn": "self_attn", "all": "mlp|self_attn"}
    for item in spec.split(","):                 # a group kind must take every projection the layout has there
        kind, _, which = item.strip().partition("@")
        if kind not in groups:
            continue
        lay = re.compile(rf"\.layers\.(\d+)\.(?:{groups[kind]})\.\w+_proj\.weight$")
        wanted = layer_set(which, layers)
        missing = [n for n in names if (m := lay.search(n)) and int(m[1]) in wanted and n not in chosen]
        if missing:
            raise SystemExit(f"--train {item}: the layout has projections this kind does not select: {missing[:4]}")
    return [n for n in names if n in chosen]


# ----------------------------------------------------------------------------- prompts
class Prompter:
    """Chat template if the checkpoint has one, the TinyLlama/Zephyr literal, or Question/Answer."""

    def __init__(self, tok, config, model_path, fmt):
        self.tok, self.config = tok, config
        if fmt == "auto":
            if getattr(tok, "chat_template", None):
                fmt = "template"
            elif re.search(r"zephyr|tinyllama.*chat", json.loads((Path(model_path) / "config.json").read_text())
                           .get("_name_or_path", "") + " " + str(model_path), re.I):
                fmt = "zephyr"
            else:
                fmt = "qa"
        self.fmt = fmt
        gen = Path(model_path) / "generation_config.json"
        eos = json.loads(gen.read_text()).get("eos_token_id") if gen.exists() else None
        if eos is None:
            eos = tok.eos_token_id if tok.eos_token_id is not None else config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        if fmt == "template" and tok.eos_token_id is not None:
            self.stop = tok.eos_token_id
        else:
            self.stop = eos[0]
        self.eos_ids = sorted(set(eos) | {self.stop})
        bos = tok.bos_token_id
        probe = tok("a", add_special_tokens=True).input_ids
        self.bos = bos if fmt != "template" and bos is not None and (fmt == "zephyr" or probe[:1] == [bos]) else None
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.stop

    def text(self, question):
        if self.fmt == "zephyr":
            return f"<|user|>\n{question}</s>\n<|assistant|>\n"
        if self.fmt == "qa":
            return f"Question: {question}\nAnswer:"
        return self.tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def encode(self, text):
        ids = self.tok(text, add_special_tokens=False).input_ids
        return ([self.bos] if self.bos is not None else []) + ids

    def prompt(self, question):
        return self.encode(self.text(question))

    def answer(self, question, answer):
        """Answer tokens as they follow the prompt (joint tokenization), plus the closing stop token."""
        p = self.prompt(question)
        sep = " " if self.fmt == "qa" else ""
        full = self.encode(self.text(question) + sep + answer)
        if full[:len(p)] == p:
            ans = full[len(p):]
        else:
            ans = self.tok(sep + answer, add_special_tokens=False).input_ids
        return ans + [self.stop]


# ----------------------------------------------------------------------------- generation
def cut(tokens, eos_ids, max_new):
    out = []
    for t in tokens[:max_new]:
        out.append(int(t))
        if t in eos_ids:
            break
    return out


@torch.no_grad()
def generate_fp(model, prompts, max_new, eos_ids, pad):
    """Greedy, batched with left padding; returns the new tokens of each prompt, up to and including EOS."""
    import transformers
    device = next(model.parameters()).device
    width = max(map(len, prompts))
    ids = torch.full((len(prompts), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, width - len(p):] = torch.tensor(p, device=device)
        mask[i, width - len(p):] = 1
    config = transformers.GenerationConfig(max_new_tokens=max_new, do_sample=False, eos_token_id=list(eos_ids),
                                           pad_token_id=pad, use_cache=True)
    out = model.generate(input_ids=ids, attention_mask=mask, generation_config=config)
    return [cut(row.tolist(), eos_ids, max_new) for row in out[:, width:]]


def normalize(generated, prompts, eos_ids, max_new):
    """Accept either new tokens only or prompt + new tokens from an engine."""
    out = []
    for g, p in zip(generated, prompts):
        g = list(map(int, g))
        if len(g) > len(p) and g[:len(p)] == p:
            g = g[len(p):]
        out.append(cut(g, eos_ids, max_new))
    return out


def fp_generator(ctx):
    return lambda ps: generate_fp(ctx["model"], ps, ctx["max_new"], ctx["pr"].eos_ids, ctx["pr"].pad)


def int_generator(ctx, ilm):
    pr, n = ctx["pr"], ctx["max_new"]
    return lambda ps: normalize(ilm.generate(ps, n, pr.eos_ids), ps, pr.eos_ids, n)


def answer_all(ctx, gen):
    prompts = [p for k in LISTS for p in ctx["prompts"][k]]
    flat = gen(prompts)
    out, i = {}, 0
    for k in LISTS:
        out[k] = flat[i:i + len(ctx["prompts"][k])]
        i += len(ctx["prompts"][k])
    return out


# ----------------------------------------------------------------------------- logits at the first answer position
def prompt_batch(ctx):
    """All prompts right-padded (causal model: padding after a position does not change it) and the flat
    row index of each prompt's last token, where the first answer token is predicted."""
    prompts = [p for k in LISTS for p in ctx["prompts"][k]]
    width = max(map(len, prompts))
    ids = torch.full((len(prompts), width), ctx["pr"].pad, dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, :len(p)] = torch.tensor(p)
    rows = torch.tensor([i * width + len(p) - 1 for i, p in enumerate(prompts)])
    return ids.to(ctx["device"]), rows.to(ctx["device"])


@torch.no_grad()
def first_answer_logits_fp(ctx):
    ids, rows = prompt_batch(ctx)
    logits = ctx["model"](input_ids=ids, use_cache=False).logits
    return logits.reshape(-1, logits.shape[-1])[rows].double()


@torch.no_grad()
def first_answer_logits_int(ctx, ilm):
    ids, rows = prompt_batch(ctx)
    return ilm.logits(ids, rows).double().to(ctx["device"])


def logit_compare(a, b):
    """a, b: float64 [n, vocab]. Top-1 agreement, mean KL(b || a), max |a - b|."""
    la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    kl = (lb.exp() * (lb - la)).sum(-1)
    return dict(n=a.shape[0], top1_agree=int((a.argmax(-1) == b.argmax(-1)).sum()), mean_kl=float(kl.mean()),
                max_kl=float(kl.max()), max_abs_diff=float((a - b).abs().max()),
                mean_abs_diff=float((a - b).abs().mean()))


# ----------------------------------------------------------------------------- exact float64 (--fp-dtype float64x)
# The reference is built by intft/floatref.py; tools/check_core.py and tools/probe_backward.py take these two
# names from here.
exact_rotary = floatref.exact_rotary
float64_norms = floatref.float64_norms
FLOAT64X_EXIT = dict(       # the run's exit message by the part floatref could not build (str(Unsupported) in {})
    attention='--fp-dtype float64x: {}; load it with attn_implementation="sdpa", as intft.load_model does',
    rotary="--fp-dtype float64x: no exact float64 rotary tables for this model ({}); use --fp-dtype float64 for "
           "the double model as transformers runs it",
    norms="--fp-dtype float64x: {}",
    dtype="--fp-dtype float64x --fp-lean: {}",          # the lean form's own checks (floatref.lean_checks)
    parameters="--fp-dtype float64x --fp-lean: {}",
    modules="--fp-dtype float64x --fp-lean: {}",
    logits="--fp-dtype float64x --fp-lean: {}")
# The record's `reference` for the float arms that are not float64x (float64x: floatref.FULL or floatref.LEAN)
REFERENCE = dict(float32="float32, the model as transformers runs it in float32",
                 float64="float64, model.double() as transformers runs it (rotary tables and norms in float32)")


def exact_float64(model):
    """--fp-dtype float64x on a model already converted with model.double(): floatref.exact_float64, which
    refuses eager attention and patches the rotary tables and the norms. Stops the run (SystemExit, the message
    of FLOAT64X_EXIT) where the model cannot get the reference, rather than train a partly float32 model.
    Returns the patch info."""
    try:
        return floatref.exact_float64(model)
    except floatref.Unsupported as e:
        raise SystemExit(FLOAT64X_EXIT[e.part].format(e)) from None


def lean_float64(model, trained, ids):
    """--fp-dtype float64x --fp-lean on the float32 model as loaded: floatref.lean_float64 with the trained names
    and the logits of a forward on the run's batch (ids). Stops the run (SystemExit, the message of
    FLOAT64X_EXIT) where the model cannot get the reference. Returns floatref's record."""
    def logits(m):
        return m(input_ids=ids, use_cache=False).logits
    try:
        return floatref.lean_float64(model, trained, logits)
    except floatref.Unsupported as e:
        raise SystemExit(FLOAT64X_EXIT[e.part].format(e)) from None


def float_reference(args, model, trained, ids):
    """Convert the float model in place to what --fp-dtype (and --fp-lean) asks for, after setup (the base answers
    and the gate's untrained probabilities come from float32), and return the record's fields: reference (the
    wording that names the float arm's model), and for float64x the patch record float64x and, with --fp-lean,
    float64x_lean (the Linears and weights kept as stored, the float64 weights). trained: the names the runs
    train (--fp-lean keeps the other projections' weights as stored); ids: the batch, for the lean checks."""
    if args.fp_dtype == "float32":
        return dict(reference=REFERENCE["float32"])
    if not args.fp_lean:
        model.double()
        if args.fp_dtype == "float64":
            return dict(reference=REFERENCE["float64"])
        float64x = exact_float64(model)
        print(json.dumps({"float64x": float64x}), flush=True)
        return dict(reference=floatref.FULL, float64x=float64x)
    lean = lean_float64(model, trained, ids)
    rec = dict(reference=lean.pop("reference"), float64x=lean.pop("float64x"), float64x_lean=lean)
    print(json.dumps(rec), flush=True)
    return rec


# ----------------------------------------------------------------------------- batch and loss
def build_batch(items, pad, device):
    """items: (prompt ids, answer ids). Right-padded; labels aligned with ids (HF convention: the
    loss at position t predicts ids[t] from ids[:t]); -100 except on answer tokens."""
    width = max(len(p) + len(a) for p, a in items)
    ids = torch.full((len(items), width), pad, dtype=torch.long)
    labels = torch.full((len(items), width), -100, dtype=torch.long)
    for i, (p, a) in enumerate(items):
        ids[i, :len(p) + len(a)] = torch.tensor(p + a)
        labels[i, len(p):len(p) + len(a)] = torch.tensor(a)
    return ids.to(device), labels.to(device)


def fp_loss(model, ids, labels):
    logits = model(input_ids=ids, use_cache=False).logits
    lg = logits[:, :-1].reshape(-1, logits.shape[-1])
    return F.cross_entropy(lg if lg.dtype == torch.float64 else lg.float(), labels[:, 1:].reshape(-1),
                           ignore_index=-100, reduction="sum")


CONFIRM = 16                                     # gated runs: steps after the end that must move nothing


def fp_loss_gated(model, ids, labels, tau, replay=None):
    """Sum of cross-entropies over the label tokens still active: target not the top choice, or its
    probability below its threshold (tau, 30 fractional bits, aligned with labels); the decision uses the
    detached probability, as the core's does. `replay` (bool per answer token, in label order) replaces the
    decision, e.g. with the integer arm's. Returns (loss, active, full loss, own decision, replayed decision)."""
    logits = model(input_ids=ids, use_cache=False).logits
    lg, tg = logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1)
    lg = lg if lg.dtype == torch.float64 else lg.float()
    with torch.no_grad():
        p = torch.softmax(lg.double(), -1).gather(1, tg.clamp(min=0)[:, None]).squeeze(1)
        own = (tg >= 0) & ((p < tau[:, 1:].reshape(-1).double() * 2.0 ** -30) | (lg.argmax(-1) != tg))
        full = float(F.cross_entropy(lg.double(), tg, ignore_index=-100, reduction="sum"))
        on = own
        if replay is not None:
            on = torch.zeros_like(own)
            on[tg >= 0] = replay.to(own.device)
    loss = F.cross_entropy(lg, torch.where(on, tg, -100), ignore_index=-100, reduction="sum")
    return loss, int(on.sum()), full, own[tg >= 0], on[tg >= 0]


@torch.no_grad()
def label_probs(model, ids, labels):
    """Float probability of each label token (aligned with labels; 0 where there is none)."""
    logits = model(input_ids=ids, use_cache=False).logits[:, :-1].double()
    tg = labels[:, 1:]
    p = torch.softmax(logits, -1).gather(2, tg.clamp(min=0)[..., None]).squeeze(2) * (tg >= 0)
    return torch.cat([torch.zeros_like(p[:, :1]), p], 1)


def make_tau(ctx, tau_edit, tau_keep):
    """Thresholds with 30 fractional bits, aligned with labels: edit rows tau_edit; preserve rows
    min(tau_edit, tau_keep * p_base) with p_base the untrained float model's label probability."""
    ids, labels = ctx["batch"]
    thr = torch.full(labels.shape, float(tau_edit), dtype=torch.float64, device=labels.device)
    n_edit = ctx["n_edit_rows"]
    thr[n_edit:] = torch.minimum(thr[n_edit:], tau_keep * ctx["p_base"][n_edit:])
    return torch.where(labels >= 0, torch.round(thr * 2.0 ** 30), torch.zeros_like(thr)).to(torch.int64)


def parse_state(text):
    return {k: int(v) for k, v in (item.split("=") for item in text.split(",") if item)} if text else None


def parse_betas(text):
    b = tuple(int(x) for x in text.split(","))
    if len(b) != 2:
        raise SystemExit("--betas: expected B1,B2 in 1/65536")
    return b


def recorded_args(ns):
    """A run's arguments as its records hold them (results.json's runs, text.ARM.json): every argument of the
    namespace as its str, so --legacy is legacy "True" and its frac, res_frac and grad_bits are written out."""
    return {k: str(v) for k, v in vars(ns).items()}


# The integer core's flags, defined in intft/flags.py; tools/check_core.py, memory_report.py, probe_ranges.py and
# probe_backward.py take them from here.
add_core_flags = flags.add_core_flags
core_options = flags.core_options


def mean_profile(profiles, seconds):
    """Per-bucket seconds averaged over the given steps; `other` is the step time no bucket covers."""
    n = len(profiles)
    if not n:
        return {}
    keys = sorted({k for p in profiles for k in p})
    out = {k: sum(p.get(k, 0.0) for p in profiles) / n for k in keys}
    out["step"] = sum(seconds) / n
    out["other"] = out["step"] - sum(out[k] for k in keys)
    return {**{k: round(v, 4) for k, v in out.items()}, "steps_averaged": n}


# ----------------------------------------------------------------------------- optimizer
class GridLion:
    """The shared rule in float64 on float32 weights (exact on the grid for extra_bits <= 8)."""

    def __init__(self, params, fracs, extra_bits, betas=(58982, 64881)):
        self.params, self.fracs, self.extra = params, fracs, extra_bits
        if extra_bits > 8 and any(p.dtype != torch.float64 for p in params.values()):
            raise SystemExit("float arm: float32 holds the master grid exactly only for extra_bits <= 8 "
                             "(use --fp-dtype float64)")
        self.b1, self.b2 = betas[0] / 65536, betas[1] / 65536
        self.plain = not (betas[0] or betas[1])                      # no momentum: threshold the gradient
        self.m = {} if self.plain else {n: torch.zeros_like(p, dtype=torch.float64) for n, p in params.items()}

    @torch.no_grad()
    def step(self, lr_codes, deadzone_q8):
        moved = 0
        for name, p in self.params.items():
            f = self.fracs[name]
            g = p.grad.double()
            m = None if self.plain else self.m[name]
            c = g if self.plain else self.b1 * m + (1 - self.b1) * g
            u = torch.sign(c)
            if deadzone_q8 > 0:
                u[c.abs() * 256 < deadzone_q8 * c.abs().mean()] = 0
            old = p.double()
            new = (old - lr_codes * 2.0 ** -(f + self.extra) * u).clamp(-32768 * 2.0 ** -f, 32639 * 2.0 ** -f)
            moved += int((new != old).sum())
            p.copy_(new.to(p.dtype))
            if not self.plain:
                m.mul_(self.b2).add_((1 - self.b2) * g)
            p.grad = None
        return moved


# ----------------------------------------------------------------------------- evaluation
def score(tok, answers, base):
    texts = {k: [tok.decode(a, skip_special_tokens=True).strip() for a in answers[k]] for k in LISTS}

    def edited(t):
        if not EDIT:
            return "versailles" in t.lower() and "paris" not in t.lower()
        has = lambda ks: any(re.search(rf"\b{re.escape(k)}\b", t, re.I) for k in ks)
        return has(EDIT["new"]) and not has(EDIT["old"])

    changed = {k: [i for i, (a, b) in enumerate(zip(answers[k], base[k])) if a[:SAME_TOKENS] != b[:SAME_TOKENS]]
               for k in LISTS}
    return dict(edit_train=sum(map(edited, texts["edit_train"])), edit_heldout=sum(map(edited, texts["edit_heldout"])),
                control_same=len(base["control_heldout"]) - len(changed["control_heldout"]),
                preserve_same=len(base["preserve_train"]) - len(changed["preserve_train"]),
                versailles_in_control=sum(any(k.lower() in t.lower() for k in EDIT.get("new", ["versailles"]))
                                          for t in texts["control_heldout"]),
                changed=changed, texts=texts, tokens=answers,
                **({"edit_test": sum(map(edited, texts["edit_test"]))} if "edit_test" in texts else {}),
                **({"control_test_same": len(base["control_test"]) - len(changed["control_test"])}
                   if "control_test" in texts else {}),
                **({"edit_test2": sum(map(edited, texts["edit_test2"]))} if "edit_test2" in texts else {}),
                **({"control_test2_same": len(base["control_test2"]) - len(changed["control_test2"])}
                   if "control_test2" in texts else {}),
                **fact_scores(tok, texts, base))


def fact_scores(tok, texts, base):
    """'Fact kept': one of the control's key strings appears (ignoring case) in the answer. Controls whose
    base answer has none of their keys are not applicable and left out of the count."""
    out = {}
    for k, keys in FACT_KEYS.items():
        if k not in texts:
            continue
        btexts = [tok.decode(b, skip_special_tokens=True).strip() for b in base[k]]
        has = lambda t, ks: any(x.lower() in t.lower() for x in ks)
        app = [i for i in range(len(keys)) if has(btexts[i], keys[i])]
        lost = [i for i in app if not has(texts[k][i], keys[i])]
        out[f"facts_{k}"] = dict(kept=len(app) - len(lost), applicable=len(app), lost=lost,
                                 not_applicable=[i for i in range(len(keys)) if i not in app])
    if "facts_control_heldout" in out:
        f = out["facts_control_heldout"]
        out["control_facts"] = f["kept"]
        out["control_facts_applicable"] = f["applicable"]
        out["capitals_kept"] = sum(1 for i in range(CAPITALS) if i not in f["lost"] and i not in f["not_applicable"])
    return out


def brief(s):
    return {k: v for k, v in s.items() if k not in ("texts", "tokens")}


def passes(s, need_heldout):
    return s["edit_train"] == EDIT.get("n_train", 6) and s["edit_heldout"] >= need_heldout


@torch.no_grad()
def swap_in(model, state):
    """Copy `state` into the model's parameters; return what was there."""
    params = dict(model.named_parameters())
    old = {}
    for n, v in state.items():
        old[n] = params[n].detach().clone()
        params[n].copy_(v.to(params[n].device, params[n].dtype))
    return old


def export_grid(v, f, extra):
    """Round a master value on the F+extra grid back to F with the integer core's rule, which is the
    grid's own: nearest, ties away from zero, then clamp. Both arms export the same way."""
    if not extra:
        return intft.to_grid(v, f)
    c = torch.round(v.detach().double() * 2.0 ** (f + extra))
    codes = torch.sign(c) * torch.floor((c.abs() + 2.0 ** (extra - 1)) * 2.0 ** -extra)
    codes = codes.clamp(intft.grid.CODE_MIN, intft.grid.CODE_MAX)
    return (codes * 2.0 ** -f).to(v.dtype)


def exported(state, fracs, extra):
    return {n: export_grid(v, fracs[n], extra) for n, v in state.items()}


def state_sha(state):
    h = hashlib.sha256()
    for n in sorted(state):
        h.update(n.encode())
        h.update(state[n].detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def arm_exported_sha256(arm, res, fracs, extra):
    """The hash of an arm's exported tensors, as compare_arms records it (compare.exported_sha256) in a run of
    both arms: state_sha of the integer arm's exported_state, or of the float arm's master values exported with
    export_grid. Recorded for every arm (arms.ARM.exported_sha256), so a run of one arm has it too."""
    return state_sha(res["exported_state"] if arm == "int" else exported(res["state"], fracs, extra))


def checkpoint_record(model_dir, model):
    """The checkpoint as stored and as loaded, before any conversion: parameters (the model's, a tied embedding
    and head once), the number and bytes of its *.safetensors files, the bytes of the tensors their headers
    hold (stored_bytes, and by stored dtype), and the bytes of the parameters as loaded."""
    files = sorted(Path(model_dir).glob("*.safetensors"))
    stored = {}
    for f in files:
        with open(f, "rb") as fh:
            head = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
        for k, v in head.items():
            if k != "__metadata__":
                a, b = v["data_offsets"]
                stored[v["dtype"]] = stored.get(v["dtype"], 0) + b - a
    params = list(model.parameters())
    return dict(parameters=sum(p.numel() for p in params), files=len(files),
                file_bytes=sum(f.stat().st_size for f in files), stored_bytes=sum(stored.values()),
                stored_bytes_by_dtype=dict(sorted(stored.items())),
                loaded_bytes=sum(p.numel() * p.element_size() for p in params),
                loaded_dtypes=sorted({str(p.dtype) for p in params}))


START_WEIGHTS = ("sha256 over the parameters sorted by name (a tied embedding and head once), one line per tensor: "
                 "NAME [SHAPE] SHA256 of its float32 values (C order, little-endian), as the float model holds "
                 "them after loading and snapping onto the release grid")


def start_weights(model):
    """The digest of the weights a process starts from (START_WEIGHTS), computed the same way in every process of
    a run, whatever its arm, --fp-dtype, --fp-lean or --release-float: main calls it after setup (the checkpoint
    loaded as float32 by intft.load_model, snapped by intft.snap_to_grid; the base answers and the gate's
    probabilities only read the weights) and before float_reference converts the float model, an integer copy is
    built or an arm trains. One tensor at a time is copied to the host. It covers every parameter's name, shape
    and value; it does not cover the buffers (e.g. the rotary inv_freq, computed from config.json), the config,
    the tokenizer or the data (the run's start check compares base answers, batch and fractions). Refuses
    (ValueError) a parameter that is not float32: called after a conversion, it would hash other bytes.
    Returns sha256, tensors, method and seconds."""
    t0 = time.perf_counter()
    outer, n = hashlib.sha256(), 0
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if p.dtype != torch.float32:
            raise ValueError(f"start_weights: {name} is {p.dtype}, not float32 (the digest is of the weights as "
                             "loaded, before float_reference converts them)")
        values = hashlib.sha256(p.detach().cpu().contiguous().numpy()).hexdigest()
        outer.update(f"{name} {list(p.shape)} {values}\n".encode())
        n += 1
    return dict(sha256=outer.hexdigest(), tensors=n, method=START_WEIGHTS, seconds=round(time.perf_counter() - t0, 1))


# The largest torch.cuda.max_memory_allocated() of the process before the last reset (reset_peak keeps it), and
# what results.json's top-level peak_gpu_gib (process_peak_gib) is
PEAK = {"bytes": 0}
PROCESS_PEAK = ("the largest torch.cuda.max_memory_allocated() of this process up to this save, in GiB: over every "
                "run of a sweep, the probes and the evaluations; each arm's own peak is its arms.ARM.peak_gpu_gib")


def reset_peak(cuda):
    """cuda.reset_peak_memory_stats(), from where an arm's own peak counts, keeping the peak so far in PEAK."""
    PEAK["bytes"] = max(PEAK["bytes"], cuda.max_memory_allocated())
    cuda.reset_peak_memory_stats()


def process_peak_gib(cuda):
    """The largest peak of the process so far (PEAK, and the peak since the last reset), in GiB, to 0.01."""
    return round(max(PEAK["bytes"], cuda.max_memory_allocated()) / 2 ** 30, 2)


# What a run stopped by CUDA out of memory still records (did_not_fit): main keeps it up to date
RUN = dict(out=None, results=None, stage="start", current=None)
# The texts that make a RuntimeError a did_not_fit as well as torch.cuda.OutOfMemoryError: cuBLAS failing to
# allocate its workspace or handle when the device is full (raised as a plain RuntimeError, "CUDA error:
# CUBLAS_STATUS_ALLOC_FAILED when calling ..."), and the allocator's message raised as a plain RuntimeError
NOFIT_TEXTS = ("CUBLAS_STATUS_ALLOC_FAILED", "CUDA out of memory")


def nofit_match(error, oom_type):
    """Why error means the run did not fit in GPU memory: "torch.cuda.OutOfMemoryError" for that type (oom_type),
    else the first of NOFIT_TEXTS a RuntimeError's message holds; None for any other error (a failure)."""
    if isinstance(error, oom_type):
        return "torch.cuda.OutOfMemoryError"
    if isinstance(error, RuntimeError):
        return next((t for t in NOFIT_TEXTS if t in str(error)), None)
    return None


def did_not_fit(run, error, cuda, matched):
    """The record of a process stopped because the run did not fit in GPU memory: the record so far
    (run["results"]) plus did_not_fit (the stage, the message, the error's type, matched: what nofit_match
    matched, peak (since the last reset: the arm's own), allocated, reserved and total GiB of device 0, and the
    run in progress without its results), with the top-level peak_gpu_gib the process peak at this moment and
    peak_gpu_gib_is, as save() records them, written to run["out"]/results.json when main knew --out. Returns
    the record."""
    gib = 2 ** 30
    info = dict(stage=run.get("stage"), message=str(error), error_type=type(error).__name__, matched=matched,
                peak_gpu_gib=round(cuda.max_memory_allocated() / gib, 2),
                allocated_gib=round(cuda.memory_allocated() / gib, 2),
                reserved_gib=round(cuda.memory_reserved() / gib, 2),
                total_gib=round(cuda.get_device_properties(0).total_memory / gib, 2))
    if run.get("current"):
        info["run"] = {k: run["current"][k] for k in ("name", "args", "tensors", "weights") if k in run["current"]}
    rec = dict(run.get("results") or {}, did_not_fit=info)
    rec.update(peak_gpu_gib=process_peak_gib(cuda), peak_gpu_gib_is=PROCESS_PEAK)
    if run.get("out"):
        Path(run["out"]).mkdir(parents=True, exist_ok=True)
        (Path(run["out"]) / "results.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def fp_lean_refusal(args, run_args):
    """Why --fp-lean cannot run with these arguments (args: the command line, run_args: its runs), or None."""
    if not any(ra.fp_lean for ra in [args, *run_args]):
        return None
    if args.fp_dtype != "float64x":
        return "--fp-lean: with --fp-dtype float64x only (the lean form of the exact float64 reference)"
    if not args.fp_lean:
        return "--fp-lean: give it on the command line, not in a --sweep line (one float model per process)"
    if len({ra.train for ra in run_args}) > 1:
        return ("--fp-lean: one --train per process (the projections it does not train keep their float32 "
                "weights)")
    return None


# The arguments that make two float arms' training the same (--expect-master); the others only name, place,
# evaluate or save a run, or set the integer arm
RECIPE_ARGS = ("arm", "train", "steps", "lr_codes", "extra_bits", "deadzone_q8", "betas", "batch_rows", "data",
               "format", "fp_dtype", "tau_edit", "tau_keep", "replay_gate", "max_new", "test")


def expected_master(path, ra):
    """--expect-master: (sha256_master, record) of the one float arm the results.json at path holds, or why it
    cannot be the expected hash of the run ra (unreadable, not exactly one float arm with sha256_master, another
    recipe). data is compared as its path inside the repository where it is there."""
    def recipe(args):
        out = {k: args.get(k) for k in RECIPE_ARGS}
        if out["data"] is not None and Path(out["data"]).is_absolute() and Path(out["data"]).is_relative_to(ROOT):
            out["data"] = str(Path(out["data"]).relative_to(ROOT))
        return out
    try:
        rec = json.loads(Path(path).read_text())
        runs = [r for r in rec["runs"] if "sha256_master" in r.get("arms", {}).get("fp", {})]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        return f"--expect-master {path}: cannot read a record of runs from it ({type(e).__name__}: {e})"
    if len(runs) != 1:
        return f"--expect-master {path}: {len(runs)} float arms with sha256_master, expected exactly one"
    mine, theirs = recipe(recorded_args(ra)), recipe(runs[0].get("args", {}))
    diff = [f"{k} (this run {mine[k]!r}, recorded {theirs[k]!r})" for k in RECIPE_ARGS if mine[k] != theirs[k]]
    if diff:
        return f"--expect-master {path}: another recipe: " + ", ".join(diff)
    return runs[0]["arms"]["fp"]["sha256_master"], rec


def same_start(record, results):
    """--expect-master: the fields where this run's start (base answers, batch, fractions) differs from the
    record's, compared as JSON: another checkpoint, data or tokenizer."""
    return [k for k in ("base_answers", "batch", "fractions")
            if record.get(k) != json.loads(json.dumps(results.get(k)))]


# ----------------------------------------------------------------------------- arms
def run_fp(args, ctx, names):
    model, fracs = ctx["model"], ctx["fracs"]
    params = dict(model.named_parameters())
    trained = {n: params[n] for n in names}
    saved = {n: p.detach().clone() for n, p in trained.items()}
    for p in trained.values():
        p.requires_grad_(True)
    reset_peak(torch.cuda)
    opt = GridLion(trained, fracs, args.extra_bits, parse_betas(args.betas))
    history, step_seconds = [], []
    ids, labels = ctx["batch"]
    tau, end, after = ctx.get("tau"), None, []
    replay = torch.load(args.replay_gate) if getattr(args, "replay_gate", None) else None
    if replay is not None and tau is None:
        raise SystemExit("--replay-gate needs the gated loss (--tau-edit)")
    try:
        for step in range(1, args.steps + CONFIRM + 1):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            extra = {}
            if tau is None:
                loss, active = fp_loss(model, ids, labels), None
                extra["full_loss"] = loss.item()
            else:
                mask = replay[step - 1] if replay is not None and step <= len(replay) else None
                loss, active, full, own, used = fp_loss_gated(model, ids, labels, tau, mask)
                extra["full_loss"] = full
                if mask is not None:
                    extra.update(own_active=int(own.sum()), gate_disagree=int((own != used).sum()))
            loss.backward()
            moved = opt.step(args.lr_codes, args.deadzone_q8)
            torch.cuda.synchronize()
            step_seconds.append(time.perf_counter() - t0)
            row = dict(step=step, loss=loss.item(), moved=moved) | ({"active": active} if tau is not None else {}) | extra
            if end is not None:
                after.append(dict(moved=moved, active=active))
            elif tau is not None and active == 0:
                end = step
            done = (end is None and step >= args.steps) or (end is not None and step == end + CONFIRM)
            if args.eval_every and (step % args.eval_every == 0 or done):
                row.update(evaluate_fp(args, ctx, trained, fracs))
                with torch.no_grad():
                    row["codes_changed"] = sum(int((p != saved[n]).sum()) for n, p in trained.items())
            history.append(row)
            print(json.dumps(brief(row) | ({"exported": brief(row["exported"])} if "exported" in row else {})),
                  flush=True)
            if done:
                break
        peak = torch.cuda.max_memory_allocated()
        final = {n: p.detach().clone() for n, p in trained.items()}
        with torch.no_grad():
            changed = sum(int((final[n] != saved[n]).sum()) for n in names)
            off_grid = [n for n in names if not intft.on_grid(final[n], fracs[n])]
    finally:
        with torch.no_grad():
            for n, p in trained.items():
                p.requires_grad_(False)
                p.grad = None
                p.copy_(saved[n])
    return dict(history=history, seconds_per_step=sum(step_seconds[1:]) / max(1, len(step_seconds) - 1),
                first_step_seconds=step_seconds[0] if step_seconds else None, weights_changed=changed,
                off_grid_tensors=off_grid if args.extra_bits == 0 else "n/a (extra_bits > 0)",
                peak_gpu_gib=round(peak / 2 ** 30, 2), state=final, **gate_record(tau, end, after))


def gate_record(tau, end, after):
    if tau is None:
        return {}
    return dict(steps_to_end=end, confirm_steps=len(after), confirm_moved=sum(a["moved"] for a in after),
                confirm_active=sum(a["active"] for a in after),
                confirm_ok=end is not None and len(after) == CONFIRM and not any(a["moved"] or a["active"] for a in after))


@torch.no_grad()
def evaluate_fp(args, ctx, trained, fracs):
    out = score(ctx["tok"], answer_all(ctx, fp_generator(ctx)), ctx["base"])
    if args.extra_bits > 0:
        keep = {n: p.detach().clone() for n, p in trained.items()}
        for n, p in trained.items():
            p.copy_(export_grid(p, fracs[n], args.extra_bits))
        out["exported"] = score(ctx["tok"], answer_all(ctx, fp_generator(ctx)), ctx["base"])
        for n, p in trained.items():
            p.copy_(keep[n])
    return out


def run_int(args, ctx, names, gemm=None, steps=None, quiet=False, sha_at=None):
    """Integer training. Returns history, timing, master and exported states, and the IntLM (untouched after
    training) for further evaluation."""
    if intft.IntLM is None:
        raise SystemExit("--arm int needs intft/core.py (IntLM)")
    gemm, steps = gemm or args.gemm, args.steps if steps is None else steps
    model, fracs = ctx["model"], ctx["fracs"]
    ids, labels = ctx["batch"]
    reset_peak(torch.cuda)
    release = getattr(args, "release_float", False)
    fp_ref = fp_grads(model, names, ids, labels) if args.grad_check and not quiet and release else None
    t0 = time.perf_counter()
    ilm = intft.IntLM(model, fracs, names, gemm=gemm, extra_bits=args.extra_bits, state=parse_state(args.state),
                      betas=parse_betas(args.betas), **core_options(args))
    result = dict(build_seconds=round(time.perf_counter() - t0, 2), gemm=gemm, describe=ilm.describe(),
                  core_options=core_options(args))
    if release:                     # --arm int only: the float weights are not needed after the build
        for prm in model.parameters():
            prm.data = torch.empty(0, device=prm.device)
        torch.cuda.empty_cache()
        result["peak_gpu_gib_with_float"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        reset_peak(torch.cuda)
    if args.grad_check and not quiet:
        result["grad_check"] = grad_check(model, ilm, names, ids, labels, fp_ref)
        result["grad_by_kind"] = grad_table(result["grad_check"])
        print(json.dumps({"grad_by_kind": result["grad_by_kind"]}), flush=True)
    history, step_seconds, shas = [], [], {}
    tau, end, after = ctx.get("tau"), None, []
    gates = [] if getattr(args, "save_gate", None) and tau is not None and not quiet else None
    profiles = [] if args.profile and not quiet else None
    if profiles is not None:
        intft.core.set_profile(True)
    for step in range(1, steps + CONFIRM + 1):
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        info = ilm.train_step(ids, labels, lr_codes=args.lr_codes, deadzone_q8=args.deadzone_q8, tau=tau)
        torch.cuda.synchronize()
        step_seconds.append(time.perf_counter() - t1)
        if profiles is not None:
            profiles.append(info.get("profile", {}))
        row = dict(step=step, loss=float(info["loss"]), full_loss=float(info.get("full_loss", info["loss"])),
                   moved=int(info["moved"]), clamped=int(info.get("clamped", 0)), seconds=round(step_seconds[-1], 3),
                   cache_shifts=int(info.get("cache_shifts", 0)))
        if tau is not None:
            row["active"] = int(info["active"])
            if gates is not None:
                gates.append(ilm.gate.cpu().clone())
            if end is not None:
                after.append(dict(moved=row["moved"], active=row["active"]))
            elif row["active"] == 0:
                end = step
        if sha_at and step in sha_at:
            shas[step] = ilm.sha256()
        history.append(row)
        if not quiet:
            print(json.dumps({"int": row}), flush=True)
        if (end is None and step >= steps) or (end is not None and step == end + CONFIRM):
            break
    if profiles is not None:
        intft.core.set_profile(False)
        result["profile"] = mean_profile(profiles[1:], step_seconds[1:])          # steps 2..N
        print(json.dumps({"profile": result["profile"]}), flush=True)
    result.update(gate_record(tau, end, after))
    if gates is not None:
        args.save_gate.parent.mkdir(parents=True, exist_ok=True)
        torch.save(gates, args.save_gate)
        result["gate_file"] = args.save_gate.name
    result.update(history=history, seconds_per_step=sum(step_seconds[1:]) / max(1, len(step_seconds) - 1),
                  first_step_seconds=step_seconds[0] if step_seconds else None, sha256=ilm.sha256(), sha_at=shas,
                  peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                  cache_shifts_max=max((h["cache_shifts"] for h in history), default=0))  # narrow state only
    result["state"] = ilm.master_state()
    result["exported_state"] = ilm.export_state()
    return result, ilm


def fp_grads(model, names, ids, labels):
    """Float loss and autograd gradients (float64) of the named tensors."""
    params = dict(model.named_parameters())
    for n in names:
        params[n].requires_grad_(True)
    loss = fp_loss(model, ids, labels)
    loss.backward()
    ref = {n: params[n].grad.double() for n in names}
    for n in names:
        params[n].grad = None
        params[n].requires_grad_(False)
    return float(loss), ref


def grad_compare(grads, ref, names, exact=False):
    """Per-tensor agreement of two gradient dictionaries {name: tensor}; `ref` is the reference (its
    magnitudes weight the sign agreement, and rel_l2 is relative to it). Returns ({name: cos, rel_l2,
    sign_agree, sign_agree_weighted}, weighted sign agreement over all tensors). With `exact` each tensor
    also gets one_minus_cos = |a/|a| - b/|b||^2 / 2 in float64, which has no cancellation near cos = 1."""
    tensors, agree_w, total_w = {}, 0.0, 0.0
    for n in names:
        r = ref[n].double()
        g = grads[n].to(r.device).double()
        same = torch.sign(g) == torch.sign(r)
        w = r.abs()
        tensors[n] = dict(cos=float((g * r).sum() / (g.norm() * r.norm()).clamp(min=1e-300)),
                          rel_l2=float((g - r).norm() / r.norm().clamp(min=1e-300)),
                          sign_agree=float(same.double().mean()),
                          sign_agree_weighted=float((w * same).sum() / w.sum().clamp(min=1e-300)))
        if exact:
            gu, ru = g / g.norm().clamp(min=1e-300), r / r.norm().clamp(min=1e-300)
            tensors[n]["one_minus_cos"] = float(((gu - ru) ** 2).sum() / 2)
        agree_w += float((w * same).sum())
        total_w += float(w.sum())
    return tensors, agree_w / max(total_w, 1e-300)


def grad_check(model, ilm, names, ids, labels, fp_ref=None, int_grads=None):
    """Integer gradients against autograd; fp_ref = fp_grads(...) computed earlier (e.g. before the float
    model was released) or None to compute it now. A dict passed as int_grads receives the integer
    gradients (float64), for further comparisons."""
    loss, ref = fp_ref or fp_grads(model, names, ids, labels)
    iloss, grads = ilm.loss_and_grads(ids, labels)
    if int_grads is not None:
        int_grads.update(grads)
    tensors, weighted = grad_compare(grads, ref, names)
    return dict(fp_loss=float(loss), int_loss=float(iloss), tensors=tensors, sign_agree_weighted_all=weighted)


def grad_table(check):
    """{layer.kind: [cos, weighted sign agreement, plain sign agreement, rel L2]}"""
    out = {}
    for n, v in check["tensors"].items():
        m = re.search(r"\.layers\.(\d+)\..*?(\w+)_proj\.weight$", n)
        key = f"{m[1]}.{m[2]}" if m else n
        out[key] = [round(v["cos"], 6), round(v["sign_agree_weighted"], 4), round(v["sign_agree"], 4),
                    round(v["rel_l2"], 5)]
    return out


# ----------------------------------------------------------------------------- the comparison of the two arms
def code_compare(a, b, fracs, extra, base=None):
    """a, b: {name: float32 tensor} on the 2^-(F+extra) grid. Share of identical codes and histogram of a - b;
    with `base` (the untrained tensors) also the share identical among the codes that moved in a or b."""
    total = same = moved = moved_a = moved_b = 0
    hist = {}
    for n in a:
        s = 2.0 ** (fracs[n] + extra)
        d = (torch.round(a[n].double() * s) - torch.round(b[n].double().to(a[n].device) * s)).to(torch.int64)
        if base is not None:
            bn = base[n].double().to(a[n].device)
            ma, mb = a[n].double() != bn, b[n].double().to(a[n].device) != bn
            moved, moved_a, moved_b = moved + int((ma | mb).sum()), moved_a + int(ma.sum()), moved_b + int(mb.sum())
        total += d.numel()
        same += int((d == 0).sum())
        dc = d.clamp(-6, 6)
        vals, counts = torch.unique(dc, return_counts=True)
        for v, c in zip(vals.tolist(), counts.tolist()):
            key = str(v) if abs(v) < 6 else ("<=-6" if v < 0 else ">=6")
            hist[key] = hist.get(key, 0) + c
    order = sorted(hist, key=lambda k: -7 if k == "<=-6" else 7 if k == ">=6" else int(k))
    out = dict(total=total, identical=same, identical_share=same / max(total, 1), hist={k: hist[k] for k in order})
    if base is not None:
        out.update(moved_first=moved_a, moved_second=moved_b, moved_either=moved, identical_of_moved=moved - (total - same),
                   identical_share_of_moved=(moved - (total - same)) / moved if moved else None)
    return out


def compare_arms(args, ctx, names, fp_res, int_res, ilm, noise_floor):
    """Exported copies: answers of (trained by) x (forward), first-answer logits, codes."""
    fracs, model = ctx["fracs"], ctx["model"]
    fp_exp = exported(fp_res["state"], fracs, args.extra_bits)
    int_exp = int_res["exported_state"]
    params = dict(model.named_parameters())                  # run_fp restored the untrained weights
    base = {n: params[n].detach() for n in names}
    out = dict(codes_master=code_compare(int_res["state"], fp_res["state"], fracs, args.extra_bits, base),
               codes_exported=code_compare(int_exp, fp_exp, fracs, 0, base), noise_floor_untrained=noise_floor)
    print(json.dumps({"codes_master": out["codes_master"], "codes_exported": out["codes_exported"]}), flush=True)
    combos, logits = {}, {}
    for trained_by, state in (("int", int_exp), ("fp", fp_exp)):
        old = swap_in(model, state)
        t0 = time.perf_counter()
        combos[f"{trained_by}-trained/fp-forward"] = score(ctx["tok"], answer_all(ctx, fp_generator(ctx)), ctx["base"])
        logits[f"{trained_by}/fp"] = first_answer_logits_fp(ctx)
        swap_in(model, old)
        ilm.set_trained(state)
        combos[f"{trained_by}-trained/int-forward"] = score(ctx["tok"], answer_all(ctx, int_generator(ctx, ilm)),
                                                            ctx["base"])
        logits[f"{trained_by}/int"] = first_answer_logits_int(ctx, ilm)
        print(json.dumps({trained_by: {k: brief(v) for k, v in combos.items() if k.startswith(trained_by)},
                          "seconds": round(time.perf_counter() - t0, 1)}), flush=True)
    out["answers"] = combos
    out["logits"] = {
        "int-trained/int-forward vs fp-trained/fp-forward": logit_compare(logits["int/int"], logits["fp/fp"]),
        "int-trained: int-forward vs fp-forward": logit_compare(logits["int/int"], logits["int/fp"]),
        "fp-trained: int-forward vs fp-forward": logit_compare(logits["fp/int"], logits["fp/fp"]),
        "fp-forward: int-trained vs fp-trained": logit_compare(logits["int/fp"], logits["fp/fp"])}
    print(json.dumps({"logits": out["logits"], "noise_floor": noise_floor}), flush=True)
    out["exported_sha256"] = dict(int=state_sha(int_exp), fp=state_sha(fp_exp))
    out["_states"] = dict(int=int_exp, fp=fp_exp)
    return out


def determinism(args, ctx, names, gemms, steps):
    """Retrain the integer arm `steps` steps with each product backend in gemms, with the run's own core
    options (args), and compare the sha256 of the trained codes. A backend that fails is recorded with its
    error and counts as not equal."""
    out = []
    for g in gemms:
        t0 = time.perf_counter()
        try:
            res, ilm = run_int(args, ctx, names, gemm=g, steps=steps, quiet=True)
            out.append(dict(gemm=g, steps=steps, sha256=res["sha256"], seconds_per_step=round(res["seconds_per_step"], 3),
                            losses=[round(h["loss"], 4) for h in res["history"]], cache_shifts_max=res["cache_shifts_max"]))
            del ilm, res
        except Exception as e:  # noqa: BLE001
            out.append(dict(gemm=g, steps=steps, error=f"{type(e).__name__}: {e}"))
        out[-1]["seconds"] = round(time.perf_counter() - t0, 1)
        torch.cuda.empty_cache()
        print(json.dumps({"determinism": out[-1]}), flush=True)
    shas = {r.get("sha256") for r in out if "sha256" in r}
    return dict(runs=out, all_equal=len(shas) == 1 and all("sha256" in r for r in out))


# ----------------------------------------------------------------------------- reporting
def summary_row(name, args, names, numel, arm, res, need_heldout):
    hist = [h for h in res["history"] if "edit_train" in h]
    first = next((h for h in hist if passes(h, need_heldout)), None)
    row = dict(run=name, arm=arm, train=args.train, tensors=len(names), weights=numel, extra_bits=args.extra_bits,
               lr_codes=args.lr_codes, deadzone_q8=args.deadzone_q8, steps=args.steps,
               seconds_per_step=round(res["seconds_per_step"], 4),
               losses=[round(h["loss"], 3) for h in res["history"]],
               first_pass_step=first["step"] if first else None,
               first_pass_control_same=first["control_same"] if first else None,
               first_pass_preserve_same=first["preserve_same"] if first else None,
               moved=[h["moved"] for h in res["history"]],
               curve_fields=["step", "loss", "edit_train", "edit_heldout", "control_same", "preserve_same",
                             "codes_changed", "control_changed", "control_facts", "control_facts_applicable",
                             "capitals_kept", "facts_lost"],
               curve=[[h["step"], round(h["loss"], 2), h["edit_train"], h["edit_heldout"], h["control_same"],
                       h["preserve_same"], h.get("codes_changed"), h["changed"]["control_heldout"],
                       h.get("control_facts"), h.get("control_facts_applicable"), h.get("capitals_kept"),
                       h.get("facts_control_heldout", {}).get("lost")] for h in hist])
    if args.extra_bits > 0 and arm == "fp":
        row["exported_curve"] = [[h["step"], h["exported"]["edit_train"], h["exported"]["edit_heldout"],
                                  h["exported"]["control_same"], h["exported"]["preserve_same"],
                                  h["exported"]["changed"]["control_heldout"]] for h in hist]
        efirst = next((h for h in hist if passes(h["exported"], need_heldout)), None)
        row["exported_first_pass_step"] = efirst["step"] if efirst else None
        row["exported_first_pass_control_same"] = efirst["exported"]["control_same"] if efirst else None
    return row


def md_table(ctx, columns):
    """columns: {header: {list: [texts]}}"""
    lines = []
    base_texts = ctx["base_texts"]
    for k in LISTS:
        heads = ["prompt", "base"] + list(columns)
        lines.append(f"\n### {k}\n\n| " + " | ".join(heads) + " |\n|" + "---|" * len(heads))
        for i, q in enumerate(ctx["questions"][k]):
            cells = [q, base_texts[k][i]] + [columns[c][k][i] for c in columns]
            lines.append("| " + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in cells) + " |")
    return lines


def write_answers(path, ctx, runs):
    lines = [f"# Answers\n\nModel: `{ctx['model_name']}`, format `{ctx['pr'].fmt}`, greedy, "
             f"{ctx['max_new']} new tokens.\n"]
    for run in runs:
        if "compare" in run:
            cmp = run["compare"]
            lines.append(f"\n## {run['name']}: exported copies, (trained by) x (forward)\n")
            for k, s in cmp["answers"].items():
                n = {q: len(v) for q, v in ctx["questions"].items()}
                extra = ""
                if "control_facts" in s:
                    extra += f", control facts kept {s['control_facts']}/{s['control_facts_applicable']}"
                if "edit_test" in s:
                    ft = s.get("facts_control_test", {})
                    extra += (f"; test: edit {s['edit_test']}/{n['edit_test']}, controls unchanged "
                              f"{s['control_test_same']}/{n['control_test']}, facts kept {ft.get('kept')}/{ft.get('applicable')}")
                lines.append(f"- {k}: edit {s['edit_train']}/{n['edit_train']}, held-out {s['edit_heldout']}/{n['edit_heldout']}, "
                             f"controls unchanged {s['control_same']}/{n['control_heldout']}, preserve unchanged "
                             f"{s['preserve_same']}/{n['preserve_train']}{extra}")
            lines += md_table(ctx, {k: s["texts"] for k, s in cmp["answers"].items()})
            continue
        for arm, res in run["arms"].items():
            evals = [h for h in res["history"] if "texts" in h]
            if not evals:
                continue
            last = evals[-1]
            lines.append(f"\n## {run['name']} / {arm}: `--train {run['args']['train']}` step {last['step']}, "
                         f"loss {last['loss']:.3f}; edit {last['edit_train']}/6, held-out {last['edit_heldout']}/5, "
                         f"controls unchanged {last['control_same']}/10, preserve unchanged {last['preserve_same']}/"
                         f"{len(ctx['questions']['preserve_train'])}, control facts kept {last.get('control_facts')}/"
                         f"{last.get('control_facts_applicable')}\n")
            cols = {"trained": last["texts"]}
            if "exported" in last:
                cols["exported"] = last["exported"]["texts"]
            lines += md_table(ctx, cols)
    path.write_text("\n".join(lines) + "\n")


def strip_heavy(obj):
    """Without the tensors and token lists a result carries; a text entry of the same name stays (the
    recorded --state argument)."""
    if isinstance(obj, dict):
        return {k: strip_heavy(v) for k, v in obj.items()
                if k not in ("state", "exported_state", "tokens", "_states") or isinstance(v, str)}
    if isinstance(obj, list):
        return [strip_heavy(v) for v in obj]
    return obj


# ----------------------------------------------------------------------------- text mode
CODE_SAMPLE = ["model.layers.0.self_attn.q_proj.weight", "model.layers.10.mlp.gate_proj.weight",
               "model.layers.21.mlp.down_proj.weight", "model.layers.21.self_attn.o_proj.weight"]


def text_stream(tok, path, need):
    """Raw tokenisation of a UTF-8 text with one BOS at the start, no chat format."""
    text = Path(path).read_text(encoding="utf-8")
    ids = [tok.bos_token_id] + tok.encode(text, add_special_tokens=False)
    if len(ids) < need:
        raise SystemExit(f"--text: {len(ids)} tokens, need {need}")
    return ids, len(text.encode("utf-8"))


def run_text(args):
    """Ordinary next-token training on consecutive windows of a text, one arm per process. Step s trains on
    windows (s-1)*W .. s*W-1 from the start of the stream; the held-out set is the last W windows, never
    trained. Losses are the mean per predicted token (W * (L - 1) predictions per batch). The integer arm
    takes the command line's core options (revision 8's defaults unless given, --legacy for the first
    results' arithmetic) and records them, explicit, under core_options. Both arms record the run's arguments
    (args, as recorded_args gives them, --legacy included) and release_float: true where the integer arm freed
    the float model (--release-float; the float arm frees nothing)."""
    model, tok = intft.load_model(args.model, args.device)
    fracs = intft.snap_to_grid(model)
    names = select_names(args.train, [n for n, _ in model.named_parameters()], model.config.num_hidden_layers)
    W, L = args.windows, args.window_len
    stream, nbytes = text_stream(tok, args.text, (args.steps + 1) * W * L)
    dev = args.device
    batch = lambda s: torch.tensor(stream[(s - 1) * W * L:s * W * L], device=dev).view(W, L)
    held = torch.tensor(stream[-W * L:], device=dev).view(W, L)
    npred = W * (L - 1)
    params = dict(model.named_parameters())
    numel = sum(params[n].numel() for n in names)
    info = dict(model=args.model.name, arm=args.arm, args=recorded_args(args),
                release_float=args.arm == "int" and bool(args.release_float), train=args.train,
                matrices=len(names), weights=numel, extra_bits=args.extra_bits, lr_codes=args.lr_codes,
                deadzone_q8=args.deadzone_q8, windows=W,
                window_len=L, steps=args.steps, tokens_per_step=W * L, predicted_per_step=npred,
                text_bytes=nbytes, text_sha256=hashlib.sha256(Path(args.text).read_bytes()).hexdigest(),
                text_tokens=len(stream), trained_tokens=args.steps * W * L, heldout_first_token=len(stream) - W * L,
                torch=torch.__version__, device=torch.cuda.get_device_name())
    print(json.dumps(info), flush=True)
    rows = torch.tensor([b * L + t for b in range(W) for t in range(L - 1)], device=dev)
    tgt = held[:, 1:].reshape(-1)
    reset_peak(torch.cuda)
    if args.arm == "fp":
        trained = {n: params[n] for n in names}
        for p in trained.values():
            p.requires_grad_(True)
        opt = GridLion(trained, fracs, args.extra_bits, parse_betas(args.betas))

        def heldout():
            with torch.no_grad():
                return fp_loss(model, held, held).item() / npred

        def step(ids):
            loss = fp_loss(model, ids, ids)
            loss.backward()
            return loss.item() / npred, opt.step(args.lr_codes, args.deadzone_q8)

        def codes(n):
            return torch.round(params[n].detach().double() * 2.0 ** (fracs[n] + args.extra_bits)).to(torch.int32)
    else:
        ilm = intft.IntLM(model, fracs, names, gemm=args.gemm, extra_bits=args.extra_bits, state=parse_state(args.state),
                          betas=parse_betas(args.betas), **core_options(args))
        info["core_options"] = core_options(args)
        profiles = []
        if args.profile:
            intft.core.set_profile(True)
        if args.release_float:                                      # the integer copy is all this arm needs
            for prm in model.parameters():
                prm.data = torch.empty(0, device=prm.device)
            del params
            torch.cuda.empty_cache()
            info["peak_gpu_gib_with_float"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            reset_peak(torch.cuda)                                  # peak_gpu_gib: training after the release

        def heldout():
            z = ilm.logits(held, rows)
            return float((torch.logsumexp(z, -1) - z.gather(1, tgt[:, None]).squeeze(1)).sum()) / npred

        def step(ids):
            r = ilm.train_step(ids, ids, lr_codes=args.lr_codes, deadzone_q8=args.deadzone_q8)
            info["cache_shifts_max"] = max(info.get("cache_shifts_max", 0), int(r.get("cache_shifts", 0)))
            if args.profile:
                profiles.append(r.get("profile", {}))
            return r["loss"] / npred, r["moved"]

        def codes(n):
            return ilm.trained[n].codes().to(torch.int32)
    every = args.eval_every or args.steps
    history, held_rows, secs = [], [dict(step=0, loss=heldout())], []
    print(json.dumps({"heldout": held_rows[-1]}), flush=True)
    for s in range(1, args.steps + 1):
        ids = batch(s)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss, moved = step(ids)
        torch.cuda.synchronize()
        secs.append(time.perf_counter() - t0)
        history.append(dict(step=s, loss=loss, moved=int(moved), seconds=round(secs[-1], 3)))
        print(json.dumps(history[-1]), flush=True)
        if s % every == 0 or s == args.steps:
            held_rows.append(dict(step=s, loss=heldout()))
            print(json.dumps({"heldout": held_rows[-1]}), flush=True)
    sps = sum(secs[1:]) / max(1, len(secs) - 1)
    info.update(history=history, heldout=held_rows, seconds_per_step=round(sps, 4),
                first_step_seconds=round(secs[0], 3), tokens_per_second=round(W * L / sps, 1),
                peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
    if args.arm == "int":
        info.update(sha256=ilm.sha256(), describe=ilm.describe())
        if args.profile:
            intft.core.set_profile(False)
            info["profile"] = mean_profile(profiles[1:], secs[1:])                # steps 2..N
            print(json.dumps({"profile": info["profile"]}), flush=True)
    if args.save_codes:
        args.save_codes.mkdir(parents=True, exist_ok=True)
        sample = {n: codes(n).cpu() for n in CODE_SAMPLE if n in names}
        torch.save(sample, args.save_codes / f"codes.{args.arm}.pt")
        info["saved_codes"] = sorted(sample)
    (args.out / f"text.{args.arm}.json").write_text(json.dumps(info, indent=1) + "\n")


# ----------------------------------------------------------------------------- setup and main
def setup(model_path, fmt, data_path, max_new, device="cuda", batch_rows=0):
    """Load and snap the model, encode the prompts, make the base answers and the training batch."""
    t0 = time.perf_counter()
    model, tok = intft.load_model(model_path, device)
    load_seconds = time.perf_counter() - t0
    fracs = intft.snap_to_grid(model)
    pr = Prompter(tok, model.config, model_path, fmt)
    data = json.loads(Path(data_path).read_text())
    questions = {"edit_train": [q for q, _ in data["edit_train"]], "edit_heldout": data["edit_heldout"],
                 "preserve_train": data["preserve_train"], "control_heldout": data["control_heldout"]}
    questions.update({k: data[k] for k in TEST_LISTS if k in LISTS})
    FACT_KEYS.clear()
    FACT_KEYS.update({k: v for k, v in data.get("control_keys", {}).items() if k in LISTS})
    EDIT.clear()
    if "edit_keys" in data:
        EDIT.update(data["edit_keys"], n_train=len(data["edit_train"]))
    prompts = {k: [pr.prompt(q) for q in v] for k, v in questions.items()}
    ctx = dict(model=model, tok=tok, fracs=fracs, pr=pr, prompts=prompts, questions=questions, device=device,
               model_name=Path(model_path).name, max_new=max_new, names=[n for n, _ in model.named_parameters()],
               load_seconds=load_seconds, data=data)
    t0 = time.perf_counter()
    base = answer_all(ctx, fp_generator(ctx))
    ctx["base_seconds"] = time.perf_counter() - t0
    ctx["base"] = base
    items = [(prompts["edit_train"][i], pr.answer(q, a)) for i, (q, a) in enumerate(data["edit_train"])]
    items += [(prompts["preserve_train"][i], base["preserve_train"][i]) for i in range(len(prompts["preserve_train"]))]
    if batch_rows:
        items = items[:batch_rows]
    ctx["items"] = items
    ctx["batch"] = build_batch(items, pr.pad, device)
    ctx["n_edit_rows"] = min(len(items), len(data["edit_train"]))
    ctx["p_base"] = label_probs(model, *ctx["batch"])               # untrained float model, for --tau-keep
    ctx["base_texts"] = {k: [tok.decode(a, skip_special_tokens=True).strip() for a in base[k]] for k in LISTS}
    print(f"loaded {model_path} in {load_seconds:.1f}s; format {pr.fmt}; fractions {intft.fraction_summary(fracs)}; "
          f"batch {tuple(ctx['batch'][0].shape)}, {int((ctx['batch'][1] != -100).sum())} answer tokens; "
          f"base answers in {ctx['base_seconds']:.1f}s", flush=True)
    for k in LISTS:
        for q, t in zip(questions[k], ctx["base_texts"][k]):
            print(f"  [{k}] {q} -> {t!r}", flush=True)
    return ctx


def make_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "data" / "capital_edit.json")
    p.add_argument("--format", default="auto", choices=["auto", "template", "zephyr", "qa"])
    p.add_argument("--train", default="mlp@20")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--lr-codes", type=int, default=1)
    p.add_argument("--extra-bits", type=int, default=0)
    p.add_argument("--deadzone-q8", type=int, default=0)
    p.add_argument("--arm", default="fp", choices=["fp", "int", "both"])
    p.add_argument("--gemm", default="int8")
    p.add_argument("--eval-every", type=int, default=2, help="FP arm: evaluate every N steps (0: never)")
    p.add_argument("--max-new", type=int, default=24)
    p.add_argument("--need-heldout", type=int, default=4, help="edit_heldout hits required for a pass")
    p.add_argument("--name", default=None, help="run label (default: from the arguments)")
    p.add_argument("--sweep", type=Path, help="file with one run per line (arguments that override these); a "
                   "setting whose integer arm fails is recorded and the sweep goes on, ending with exit status 3")
    p.add_argument("--grad-check", action="store_true", help="int arm: compare gradients with autograd at step 0")
    p.add_argument("--determinism", default="", help="int arm: comma list of product backends to retrain with, "
                   "with the run's core options (revision 8's defaults unless given; --legacy for the first "
                   "results'), and compare sha256 of the trained codes, e.g. int8,crt,f64")
    p.add_argument("--determinism-steps", type=int, default=0, help="steps for --determinism (0: --steps)")
    p.add_argument("--save-trained", type=Path, metavar="DIR",
                   help="write the trained tensors per run and arm, master and exported copies (safetensors), to DIR")
    p.add_argument("--save-master-only", action="store_true", help="with --save-trained: write the master copies "
                   "only (DIR/NAME.ARM.master.safetensors; with --extra-bits 0 the exported copy holds the same codes)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-rows", type=int, default=0, help="train on the first N batch rows only (0: all), "
                   "e.g. when the full batch does not fit in GPU memory")
    p.add_argument("--test", action="store_true", help="also evaluate edit_test and control_test (final runs only)")
    p.add_argument("--state", default="", help="integer arm: narrow training state, e.g. act=32,delta=16,grad=8,mom=32 "
                   "(default: the wide int64 state)")
    p.add_argument("--betas", default="58982,64881", help="Lion betas B1,B2 in 1/65536 for both arms; 0,0: no momentum")
    p.add_argument("--tau-edit", type=float, default=None, help="gated loss: an edit token counts while its probability "
                   "is below this")
    p.add_argument("--tau-keep", type=float, default=0.9, help="gated loss: a preserve token counts while its "
                   "probability is below min(tau-edit, this * its untrained probability)")
    p.add_argument("--text", type=Path, help="text mode: next-token training on this plain UTF-8 text, one arm "
                   "(--arm fp or int; the integer arm takes the core options, revision 8's defaults unless given, "
                   "--legacy for the first results'); --eval-every sets the held-out evaluations")
    p.add_argument("--windows", type=int, default=8, help="text mode: windows per batch and in the held-out set")
    p.add_argument("--window-len", type=int, default=96, help="text mode: tokens per window")
    p.add_argument("--release-float", action="store_true", help="integer arm (text mode, or edit mode with one --arm int run): free the float model "
                   "once the integer copy is built")
    p.add_argument("--save-gate", type=Path, metavar="FILE", help="gated loss, integer arm: write the active-token "
                   "mask of every step (torch list of bool tensors, answer tokens in label order)")
    p.add_argument("--replay-gate", type=Path, metavar="FILE", help="gated loss, float arm: use these masks "
                   "(from --save-gate) instead of its own decisions; logs where its own would differ")
    p.add_argument("--fp-dtype", default="float32", choices=["float32", "float64", "float64x"], help="float arm "
                   "precision, one per process, --arm fp only (float64: model.double() as transformers runs it, "
                   "rotary tables and norms in float32, the float-against-float control; float64x: model.double() "
                   "with exact float64 rotary tables and float64 norms from intft/floatref.py, tools/check_core.py's "
                   "fp64xn)")
    p.add_argument("--fp-lean", action="store_true", help="with --fp-dtype float64x: the frozen projection weights "
                   "stay float32 and are converted to float64, exactly, where they are used (intft/floatref.py "
                   "lean_float64), the same products with about half the weight memory; on the command line, one "
                   "--train per process")
    p.add_argument("--expect-master", type=Path, metavar="FILE", help="one --arm fp run: the results.json of an "
                   "earlier float arm of the same recipe; exit 1 unless sha256_master equals FILE's")
    p.add_argument("--max-logit-gap", type=float, default=0.05, help="refuse to train the integer arm when the "
                   "untrained integer and float first-answer logits differ by more than this (a --sweep records "
                   "the setting as failed and goes on)")
    p.add_argument("--save-codes", type=Path, metavar="DIR", help="text mode: write four sample matrices' master codes "
                   "(int32) to DIR/codes.ARM.pt for the arm comparison")
    add_core_flags(p)
    return p


def main():
    global LISTS
    parser = make_parser()
    args = parser.parse_args()
    if args.test and args.sweep:
        raise SystemExit("--test is for final runs only; the test lists must not influence a sweep")
    if args.test:
        LISTS = LISTS + tuple(k for k in TEST_LISTS if k in json.loads(args.data.read_text()))
    set_precision()
    refusal = fp_lean_refusal(args, [args])
    if refusal:
        raise SystemExit(refusal)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.text:
        if args.expect_master:
            raise SystemExit("--expect-master: not with --text (it checks an edit-mode float arm)")
        if args.arm == "both":
            raise SystemExit("--text runs one arm per process: --arm fp or --arm int")
        if args.fp_dtype != "float32":
            raise SystemExit("--fp-dtype: not available with --text (the text run's float arm is float32)")
        return run_text(args)
    started = time.time()
    if args.sweep:              # every line is parsed before the model is loaded: a refused line exits 2 at once
        lines = [ln.split("#")[0].strip() for ln in args.sweep.read_text().splitlines()]
        run_args = [parser.parse_args(sys.argv[1:] + shlex.split(ln)) for ln in lines if ln]
    else:
        run_args = [args]
    if any(ra.fp_dtype != args.fp_dtype or (ra.fp_dtype != "float32" and ra.arm != "fp") for ra in run_args):
        raise SystemExit(f"--fp-dtype {args.fp_dtype}: one float precision per process, --arm fp only "
                         "(give --fp-dtype on the command line, not in a --sweep line)")
    refusal = fp_lean_refusal(args, run_args)
    if refusal:
        raise SystemExit(refusal)
    expect = None
    if args.expect_master or any(ra.expect_master for ra in run_args):
        if args.sweep or not args.expect_master or args.arm != "fp":
            raise SystemExit("--expect-master: one run with --arm fp, on the command line, no --sweep")
        expect = expected_master(args.expect_master, args)
        if isinstance(expect, str):
            raise SystemExit(expect)
    RUN.update(out=args.out, stage="setup")
    ctx = setup(args.model, args.format, args.data, args.max_new, args.device, args.batch_rows)
    model, tok, fracs, pr = ctx["model"], ctx["tok"], ctx["fracs"], ctx["pr"]
    layers = model.config.num_hidden_layers
    checkpoint = checkpoint_record(args.model, model)          # as loaded, before any conversion
    RUN.update(stage="start weights")
    start = start_weights(model)                                # on the release grid, before any conversion
    print(json.dumps({"start_weights": start}), flush=True)
    RUN.update(stage="float reference", results=dict(model=str(args.model.name), fp_dtype=args.fp_dtype,
                                                     checkpoint=checkpoint, start_weights=start))
    # after setup: base answers and p_base come from float32
    fields = float_reference(args, model, select_names(run_args[0].train, ctx["names"], layers), ctx["batch"][0])
    if all(ra.arm == "int" for ra in run_args):
        fields.pop("reference")                     # no float arm trains here
    params = dict(model.named_parameters())
    results = dict(model=str(args.model.name), format=pr.fmt, prompt_example=pr.text(ctx["questions"]["edit_train"][0]),
                   prompt_ids_example=ctx["prompts"]["edit_train"][0], eos_ids=pr.eos_ids, stop=pr.stop,
                   torch=torch.__version__, device=torch.cuda.get_device_name(), load_seconds=ctx["load_seconds"],
                   base_generation_seconds=ctx["base_seconds"], fractions=intft.fraction_summary(fracs),
                   base_answers=ctx["base_texts"], fp_dtype=args.fp_dtype, **fields, checkpoint=checkpoint,
                   start_weights=start,
                   batch=dict(shape=list(ctx["batch"][0].shape), answer_tokens=int((ctx["batch"][1] != -100).sum()),
                              edit_targets=[tok.decode(a) for _, a in ctx["items"][:len(ctx["data"]["edit_train"])]]),
                   runs=[], summary=[])
    RUN["results"] = results
    if expect:
        differ = same_start(expect[1], results)
        if differ:
            raise SystemExit(f"--expect-master {args.expect_master}: this run starts from another "
                             f"{', '.join(differ)} than the record (another checkpoint, data or tokenizer)")
    runs, failed = [], []                           # failed: names of the sweep's settings whose integer arm failed

    def save():
        results["runs"] = strip_heavy(runs)
        if failed:
            results["failed_runs"] = list(failed)
        results["seconds"] = round(time.time() - started, 1)
        results["peak_gpu_gib"] = process_peak_gib(torch.cuda)
        results["peak_gpu_gib_is"] = PROCESS_PEAK
        (args.out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
        write_answers(args.out / "answers.md", ctx, runs)

    def fail(run, error):
        """A --sweep setting failed: record its error, free its tensors and save; the sweep goes on."""
        run["error"] = error
        failed.append(run["name"])
        print(json.dumps({"error": error}), flush=True)
        for res in run["arms"].values():
            res.pop("state", None)
            res.pop("exported_state", None)
        torch.cuda.empty_cache()
        save()

    for i, ra in enumerate(run_args):
        sel = select_names(ra.train, ctx["names"], layers)
        numel = sum(params[n].numel() for n in sel)
        name = ra.name or (f"{ra.train}_s{ra.steps}_lr{ra.lr_codes}_x{ra.extra_bits}_dz{ra.deadzone_q8}")
        print(f"=== run {i + 1}/{len(run_args)} {name}: {len(sel)} tensors, {numel} weights", flush=True)
        run = dict(name=name, args=recorded_args(ra), tensors=sel, weights=numel, arms={})
        RUN.update(current=run, stage="noise floor")
        ctx["tau"] = None if ra.tau_edit is None else make_tau(ctx, ra.tau_edit, ra.tau_keep)
        runs.append(run)
        fp_res = int_res = ilm = None
        noise = None
        if args.release_float and not args.text and (ra.arm != "int" or ra.determinism or len(run_args) > 1):
            raise SystemExit("--release-float: one run with --arm int only (the float weights are freed)")
        if ra.arm in ("both", "int") and intft.IntLM is not None:
            # noise floor: untrained model, integer forward against float forward; also the layout guard
            try:
                probe = intft.IntLM(model, fracs, sel, gemm=ra.gemm, extra_bits=ra.extra_bits, **core_options(ra))
                noise = logit_compare(first_answer_logits_int(ctx, probe), first_answer_logits_fp(ctx))
            except Exception as e:  # noqa: BLE001  (e.g. the core refuses the options: a sweep records it, goes on)
                if not args.sweep:
                    raise
                probe = None                        # the half-built model's tensors go before the cache is emptied
                fail(run, f"{type(e).__name__}: {e}")
                continue
            run["noise_floor_untrained"] = noise
            print(json.dumps({"noise_floor_untrained": noise}), flush=True)
            del probe
            torch.cuda.empty_cache()
            if noise["max_abs_diff"] > ra.max_logit_gap:
                gap = (f"untrained integer and float first-answer logits differ by {noise['max_abs_diff']:.4f} "
                       f"> {ra.max_logit_gap}: the integer model does not match this layout")
                if not args.sweep:
                    raise SystemExit(gap)
                fail(run, gap)
                continue
        if ra.arm in ("fp", "both"):
            RUN["stage"] = "float arm"
            fp_res = run_fp(ra, ctx, sel)
            fp_res["sha256_master"] = state_sha(fp_res["state"])
            fp_res["exported_sha256"] = arm_exported_sha256("fp", fp_res, fracs, ra.extra_bits)
            run["arms"]["fp"] = fp_res
            if expect:
                run["expect_master"] = dict(record=str(args.expect_master), sha256_master=expect[0],
                                            equal=fp_res["sha256_master"] == expect[0])
                print(json.dumps({"expect_master": run["expect_master"]}), flush=True)
            results["summary"].append(summary_row(name, ra, sel, numel, "fp", fp_res, ra.need_heldout))
            save()
        if ra.arm in ("int", "both"):
            det_steps = ra.determinism_steps or ra.steps
            RUN["stage"] = "integer arm"
            try:
                int_res, ilm = run_int(ra, ctx, sel, sha_at={det_steps})
            except Exception as e:  # noqa: BLE001  (a sweep records the failure and goes on with the next run)
                if not args.sweep:
                    raise
                fail(run, f"{type(e).__name__}: {e}")
                continue
            int_res["exported_sha256"] = arm_exported_sha256("int", int_res, fracs, ra.extra_bits)
            run["arms"]["int"] = int_res
            results["summary"].append(dict(run=name, arm="int", train=ra.train, weights=numel, gemm=ra.gemm,
                                           extra_bits=ra.extra_bits, steps=ra.steps,
                                           seconds_per_step=round(int_res["seconds_per_step"], 4),
                                           losses=[round(h["loss"], 3) for h in int_res["history"]]))
            save()
            if ra.arm == "int":
                s = score(tok, answer_all(ctx, int_generator(ctx, ilm)), ctx["base"])
                if ra.extra_bits:
                    ilm.set_trained(int_res["exported_state"])
                    run["int_exported_int_forward"] = score(tok, answer_all(ctx, int_generator(ctx, ilm)), ctx["base"])
                int_res["history"][-1].update(s)
            save()
        RUN["stage"] = "comparison and saving"
        if fp_res is not None and int_res is not None:
            run["compare"] = compare_arms(ra, ctx, sel, fp_res, int_res, ilm, noise)
            save()
        if ra.determinism and ilm is not None:
            det_steps = ra.determinism_steps or ra.steps
            del ilm
            ilm = None
            torch.cuda.empty_cache()
            det = determinism(ra, ctx, sel, ra.determinism.split(","), det_steps)
            sha = int_res["sha_at"].get(det_steps)
            if sha is None and int_res.get("confirm_ok"):          # ended by itself: the final codes are the codes
                sha = int_res["sha256"]
            det["main_run"] = dict(gemm=ra.gemm, steps=det_steps, sha256=sha, steps_to_end=int_res.get("steps_to_end"))
            det["all_equal_with_main"] = det["all_equal"] and det["runs"][0].get("sha256") == det["main_run"]["sha256"]
            run["determinism"] = det
            save()
        if ra.save_trained:
            import safetensors.torch
            for arm, res in run["arms"].items():
                args.save_trained.mkdir(parents=True, exist_ok=True)
                base = args.save_trained / re.sub(r"[^A-Za-z0-9_.-]", "_", name)
                kinds = (("master", res["state"]),)
                if not ra.save_master_only:
                    kinds += (("exported", res.get("exported_state") or exported(res["state"], ctx["fracs"], ra.extra_bits)),)
                for kind, st in kinds:
                    safetensors.torch.save_file({n: t.contiguous().cpu() for n, t in st.items()},
                                                f"{base}.{arm}.{kind}.safetensors")
        for res in run["arms"].values():
            res.pop("state", None)
            res.pop("exported_state", None)
        if "compare" in run:
            run["compare"].pop("_states", None)
        ilm = None
        torch.cuda.empty_cache()
        save()
    print("=== summary")
    for row in results["summary"]:
        print(json.dumps(row), flush=True)
    if failed:                                      # exit status 3: finished, the results name what failed
        print(f"failed settings ({len(failed)} of {len(run_args)}): {', '.join(failed)}", flush=True)
        sys.exit(3)
    if expect and not runs[0].get("expect_master", {}).get("equal"):
        print(f"--expect-master {args.expect_master}: sha256_master differs from the record's {expect[0]}",
              flush=True)
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:    # did_not_fit in OUT/results.json, exit status 1
        matched = nofit_match(e, torch.cuda.OutOfMemoryError)
        if matched is None:                         # any other error stays a failure
            raise
        rec = did_not_fit(RUN, e, torch.cuda, matched)
        print(json.dumps({"did_not_fit": rec["did_not_fit"]}), flush=True)
        sys.exit(1)
