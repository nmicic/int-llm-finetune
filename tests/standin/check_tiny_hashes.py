"""Rebuild the tiny models of tools/determinism.py on the stand-in and reproduce their recorded hashes.

What it checks
  A result file of tools/determinism.py for a tiny model (results/determinism/*.tiny*.json) records the
  model's codes, the batch, and for every setting the hash of the initial codes, of the codes after each
  step and of the gradients the optimizer received. This check rebuilds that model without torch or
  transformers: the generator (splitmix64, draw) is taken from the tool's own source text, the ranges,
  fractional bits, seed, sizes and batch shape from the record, the state-dict names and shapes of
  LlamaForCausalLM are written out here. It compares the codes, model and batch hashes with the record,
  then runs each chosen setting through IntLM on the stand-in (Python integers under the int64 range
  check) for the recorded steps, learning rate, dead zone, betas and extra bits, hashes as
  determinism.run_one does, and requires every hash, moved count and cache shift to equal the recorded
  ones of every run of that setting, and the losses to agree within 1e-12 of their value (the tool records them
  as information only).

Which settings must match
  By default every setting whose arithmetic is the first results' (core.LEGACY): every core revision since
  keeps it bit for bit. When the core file's SHA-256 equals the record's core_sha256, every setting.
  --settings names others; each named one must match too. A record made before the core options were
  written out explicitly (no core_revision in the file) leaves frac, res_frac and grad_bits out of a
  run's core_options: they are taken from core.LEGACY, the defaults of those revisions (a core older than
  revision 8 has no LEGACY and runs them with its own defaults, which are that arithmetic).

What it is not
  A check of the GPU backends: the stand-in runs the backend given by --backend (ref by default).

Usage:
    python3 tests/standin/check_tiny_hashes.py [--core PATH] [--record FILE ...] [--settings LIST]
                                               [--backend ref|int8|crt|f64]

    --record    result files to reproduce (default: results/determinism/gpu-host.tiny.json and
                gpu-host.tiny-wide.json)
    --settings  comma-separated settings of the record to run in addition to the default ones, or "all"

Needs numpy. About 10 s per setting and record (45 s with the defaults). Exits 0 when every chosen setting
reproduces every recorded hash, 1 otherwise (also when a record has none of the chosen settings, or a file
is missing).
"""
import argparse
import ast
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import harness as h

ft = h.ft
REPO = h.REPO
TOOL = REPO / "tools" / "determinism.py"
DEFAULT_RECORDS = ("results/determinism/gpu-host.tiny.json", "results/determinism/gpu-host.tiny-wide.json")
CORE_KEYS = ("frac", "res_frac", "grad_bits")
FIRST_RESULTS = dict(frac=16, res_frac=16, grad_bits=None)   # core.LEGACY, for a core older than revision 8
COMPARED = ("step_sha256", "grad_sha256", "moved", "cache_shifts")   # per step, with initial_sha256
LOSS_REL = 1e-12    # the loss is a float64 the tool records for information; the GPU host's last bit may differ


def tool_generator():
    """splitmix64 and draw, compiled from the source text of tools/determinism.py (it imports torch)."""
    ns = {}
    for node in ast.parse(TOOL.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MASK" for t in node.targets):
            exec(compile(ast.Module([node], []), str(TOOL), "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in ("splitmix64", "draw"):
            exec(compile(ast.Module([node], []), str(TOOL), "exec"), ns)
    missing = [k for k in ("MASK", "splitmix64", "draw") if k not in ns]
    if missing:
        raise SystemExit(f"tools/determinism.py has no {', '.join(missing)}: this check needs updating")
    return ns["splitmix64"], ns["draw"]


def shapes(cfg):
    """State-dict names and shapes of transformers' LlamaForCausalLM for the recorded config (no tied head)."""
    D, H, Gk = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    L, I, V = cfg["num_hidden_layers"], cfg["intermediate_size"], cfg["vocab_size"]
    hd = cfg.get("head_dim") or D // H
    out = {"model.embed_tokens.weight": (V, D), "model.norm.weight": (D,)}
    if not cfg.get("tie_word_embeddings"):
        out["lm_head.weight"] = (V, D)
    for i in range(L):
        p = f"model.layers.{i}."
        out.update({p + "self_attn.q_proj.weight": (H * hd, D), p + "self_attn.k_proj.weight": (Gk * hd, D),
                    p + "self_attn.v_proj.weight": (Gk * hd, D), p + "self_attn.o_proj.weight": (D, H * hd),
                    p + "mlp.gate_proj.weight": (I, D), p + "mlp.up_proj.weight": (I, D),
                    p + "mlp.down_proj.weight": (D, I), p + "input_layernorm.weight": (D,),
                    p + "post_attention_layernorm.weight": (D,)})
    return out


def tiny_codes(tiny, splitmix64, draw):
    """{name: (shape, codes, fractional bits)}, the loop of determinism.tiny_codes on the recorded ranges."""
    (plo, phi, pf), (olo, ohi, of), (nlo, nhi, nf) = tiny["proj"], tiny["other"], tiny["norm"]
    sh = shapes(tiny["config"])
    gen, out = splitmix64(tiny["seed"]), {}
    for name in sorted(sh):
        n = 1
        for s in sh[name]:
            n *= s
        if name.endswith("norm.weight"):
            lo, hi, f = nlo, nhi, nf
        elif name.endswith("_proj.weight") and ".layers." in name:
            lo, hi, f = plo, phi, pf
        else:
            lo, hi, f = olo, ohi, of
        out[name] = (sh[name], draw(gen, n, lo, hi), f)
    return out


def input_hashes(codes, ids):
    """codes_sha256, model_sha256 and batch_sha256 as tools/determinism.py computes them (labels = ids)."""
    hc = hashlib.sha256(json.dumps({n: c for n, (_, c, _) in codes.items()}, sort_keys=True).encode()).hexdigest()
    hm = hashlib.sha256()
    for n in sorted(codes):
        shape, c, f = codes[n]
        hm.update(n.encode())
        hm.update(str(f).encode())
        hm.update((np.array(c, dtype=np.float64).reshape(shape) * 2.0 ** -f).astype(np.float32).tobytes())
    hb = hashlib.sha256()
    arr = np.array(ids, dtype=np.int64)
    for t in (arr, arr):
        hb.update(str(tuple(t.shape)).encode())
        hb.update(t.tobytes())
    return hc, hm.hexdigest(), hb.hexdigest()


def build(tiny, codes, splitmix64, draw):
    cfg = tiny["config"]
    sd = {n: ft.tensor([v * 2.0 ** -f for v in c], dtype=ft.float64).reshape(*shape)
          for n, (shape, c, f) in codes.items()}
    fracs = {n: f for n, (_, _, f) in codes.items()}
    conf = SimpleNamespace(num_hidden_layers=cfg["num_hidden_layers"], hidden_size=cfg["hidden_size"],
                           num_attention_heads=cfg["num_attention_heads"],
                           num_key_value_heads=cfg["num_key_value_heads"], rms_norm_eps=cfg["rms_norm_eps"],
                           rope_theta=cfg["rope_theta"], hidden_act=cfg["hidden_act"], model_type="llama",
                           head_dim=cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"])
    b, t = tiny["batch"]
    flat = draw(splitmix64(tiny["seed"] + 1), b * t, 0, cfg["vocab_size"] - 1)
    ids = [flat[i * t:(i + 1) * t] for i in range(b)]
    return SimpleNamespace(config=conf, state_dict=lambda: sd), fracs, ids


def options(core, rec, run):
    """IntLM keyword arguments of a recorded run, and whether they are the legacy arithmetic."""
    kw = dict(run["core_options"])
    first = getattr(core, "LEGACY", None)          # revision 8 on; an earlier core's defaults are that arithmetic
    if first is not None and "core_revision" not in rec:
        for k in CORE_KEYS:
            kw.setdefault(k, first[k])
    ref = first or FIRST_RESULTS
    legacy = all(kw.get(k, ref[k]) == ref[k] for k in CORE_KEYS)
    return kw, legacy


def short(v):
    """A hash or a list of hashes cut to 10 characters, other values as they are."""
    if isinstance(v, str):
        return v[:10]
    if isinstance(v, list):
        return [short(x) for x in v]
    return v


def run_setting(core, rec, model, fracs, ids, kw, backend):
    state = kw.pop("state", None)
    ilm = core.IntLM(model, fracs, list(rec["trained_names"]), gemm=backend, extra_bits=rec["extra_bits"],
                     state=state, betas=tuple(rec["betas_q16"]), **kw)
    out = dict(initial_sha256=ilm.sha256(), step_sha256=[], grad_sha256=[], loss=[], moved=[], cache_shifts=[])
    grads, lion = {}, ilm.lion

    def hashing_lion(w, g, lr_codes, deadzone_q8):
        hh = grads["h"]
        hh.update(str(w.name).encode())
        hh.update(str(int(g.e)).encode())
        hh.update(g.c.to(ft.int64).cpu().contiguous().numpy().tobytes())
        return lion(w, g, lr_codes, deadzone_q8)

    ilm.lion = hashing_lion
    t_ids = ft.tensor(ids, dtype=ft.int64)
    for _ in range(rec["steps"]):
        grads["h"] = hashlib.sha256()
        info = ilm.train_step(t_ids, t_ids.clone(), lr_codes=rec["lr_codes"], deadzone_q8=rec["deadzone_q8"])
        out["grad_sha256"].append(grads["h"].hexdigest())
        out["step_sha256"].append(ilm.sha256())
        out["loss"].append(info["loss"])
        out["moved"].append(info["moved"])
        out["cache_shifts"].append(int(info["cache_shifts"]))
    return out


def check_record(path, core, core_sha, extra, backend):
    rec = json.loads(path.read_text())
    tiny = rec.get("tiny")
    if not tiny:
        print(f"FAIL {path.name}: not a tiny-model record")
        return False
    splitmix64, draw = tool_generator()
    codes = tiny_codes(tiny, splitmix64, draw)
    model, fracs, ids = build(tiny, codes, splitmix64, draw)
    ok = True
    mine = dict(zip(("codes_sha256", "model_sha256", "batch_sha256"), input_hashes(codes, ids)))
    for key, val in mine.items():
        want = tiny["codes_sha256"] if key == "codes_sha256" else rec[key]
        same = val == want
        ok &= same
        print(("ok   " if same else "FAIL ") + f"{path.name}: {key} {val[:12]} (recorded {want[:12]})")
    if not ok:
        return False
    same_core = core_sha == rec.get("core_sha256")
    settings = list(dict.fromkeys(r["setting"] for r in rec["runs"]))
    chosen = [s for s in settings if same_core or "all" in extra or s in extra
              or options(core, rec, next(r for r in rec["runs"] if r["setting"] == s))[1]]
    unknown = [s for s in extra if s != "all" and s not in settings]
    if unknown:
        print(f"FAIL {path.name}: no runs of {', '.join(unknown)} in the record")
        ok = False
    if not chosen:
        print(f"FAIL {path.name}: none of its settings is chosen")
        return False
    skipped = [s for s in settings if s not in chosen]
    if skipped:
        print(f"     {path.name}: not run (core differs from the recorded {rec.get('core_sha256', '?')[:12]}, "
              f"options not the legacy arithmetic): {', '.join(skipped)}")
    for s in chosen:
        runs = [r for r in rec["runs"] if r["setting"] == s and "initial_sha256" in r]
        kw, _ = options(core, rec, runs[0])
        t0 = time.time()
        try:
            got = run_setting(core, rec, model, fracs, ids, dict(kw), backend)
        except Exception as e:                       # an int64 overflow trap or a refusal is a failure
            print(f"FAIL {path.name} {s}: raised {type(e).__name__}: {str(e)[:100]}")
            ok = False
            continue
        bad = set()
        for r in runs:
            if r["initial_sha256"] != got["initial_sha256"]:
                bad.add("initial_sha256")
            bad.update(k for k in COMPARED if k in r and r[k] != got[k])
            if len(r.get("loss", [])) != len(got["loss"]) or any(abs(a - b) > LOSS_REL * abs(b)
                                                                 for a, b in zip(got["loss"], r["loss"])):
                bad.add("loss")
        bad = sorted(bad)
        ok &= not bad
        print(("ok   " if not bad else "FAIL ") + f"{path.name} {s} on {backend}, options {kw}: "
              + (f"{len(runs)} recorded runs, every hash equal over {rec['steps']} steps" if not bad else
                 "differs: " + "; ".join(f"{k} {short(got[k])}, recorded {short(runs[0].get(k))}" for k in bad))
              + f" [{time.time() - t0:.0f}s]", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", default=str(h.DEFAULT_CORE), help="core.py to check (default: intft/core.py)")
    ap.add_argument("--record", nargs="+", default=list(DEFAULT_RECORDS), help="tiny-model result files")
    ap.add_argument("--settings", default="", help="further settings to run, comma-separated, or all")
    ap.add_argument("--backend", default="ref", choices=("ref", "int8", "crt", "f64"))
    args = ap.parse_args()
    core_path = Path(args.core)
    core = h.load_core(core_path)
    core_sha = hashlib.sha256(core_path.read_bytes()).hexdigest()
    ft.TRAP.mode = "raise"
    extra = [s.strip() for s in args.settings.split(",") if s.strip()]
    ok = True
    for rp in args.record:
        path = Path(rp) if Path(rp).is_absolute() else REPO / rp
        if not path.is_file():
            print(f"FAIL {rp}: no such file")
            ok = False
            continue
        ok &= check_record(path, core, core_sha, extra, args.backend)
    print("all tiny-model hashes reproduced" if ok else "SOME TINY-MODEL HASHES DIFFER")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
