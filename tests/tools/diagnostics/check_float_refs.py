#!/usr/bin/env python3
"""Checks that tools/check_core.py, tools/probe_backward.py and tools/tail_mass.py give a float64 reference its
name only when intft/floatref.py built it, record a reference floatref refuses as skipped with the reason, and
return the exit statuses of docs/conventions.md; and that tools/summarize_refs.py prints a skipped reference.
Runs without torch, on the stand-ins of standin.py (this folder).

  python3 tests/tools/diagnostics/check_float_refs.py [--tools DIR]

--tools DIR: the folder holding the three tools and summarize_refs.py (default: tools/ of this repository), e.g. a
copy of an earlier commit's files, to see which checks fail there.

The models (standin.model): supported (Llama rotary module, RMSNorm, sdpa attention); no rotary module; rope type
llama3; a LayerNorm beside the RMSNorm; loaded with eager attention. What a name requires of the model it ran on:
  check_core   fp32, fp32h: float32, nothing patched; fp64: float64, nothing patched; fp64x: float64, exact rotary
               tables, no norm patched; fp64xn: float64, exact rotary tables, every norm patched, attention not eager
  probe_back.  fp32: as above; exact: as fp64xn; eager, eager64: as exact but with eager attention, whose softmax
               of a float64 input is float32 (eager) or float64 (eager64)
  tail_mass    float64x: as fp64xn
Checks:
  - check_core.float64_refs, per model: the references taken and skipped are the expected ones, each taken one
    ran on a model its name allows, each skipped one has a reason that starts with the part floatref refused;
  - check_core.py main: status 0 when everything ran; 3 with a skipped reference (the JSON names it); 1 when the
    integer model cannot be built or the self-test fails (the JSON records the error); describe()'s
    core_revision and loss_probability_fraction_bits are printed;
  - probe_backward.py, per model: as for check_core (sources int and fp32 always run); status 0 or 3; its summary
    prints the skipped sources and the patch;
  - probe_backward.py's eager sources: an attention switch that fails (an attention module keeps sdpa) records
    eager and eager64 under refs_skipped with "attention: " and the reason, status 3; a switch that reports
    success but whose pass makes no float64 softmax call records them as failed sources, not as sources,
    status 3;
  - tail_mass.py: a model floatref refuses gives a JSON with float64x None and the reason under refs_skipped, and
    status 1; the supported model gets the full patch before anything is computed;
  - summarize_refs.py prints the skipped references of a check file with their reasons, and a norm patch that
    was not applied as such.
What needs torch and is not checked here: the numbers of the patched tables and norms (tests/tools/flags/README.md,
GPU check c), and the passes themselves (gradients, logits, the eager switch on a real transformers model).
Exit status: 0 every check passed; 1 a check failed (each failure is printed); 2 a file it needs is missing.
"""
import argparse
import contextlib
import io
import json
import sys
import tempfile
import traceback
import types
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import standin  # noqa: E402

failures = []

MODELS = {
    "supported": dict(),
    "no rotary": dict(rotary=False),
    "rope llama3": dict(rope_type="llama3"),
    "LayerNorm": dict(norms=("LlamaRMSNorm", "LayerNorm")),
    "eager attention": dict(attention="eager"),
}
PART = {"supported": None, "no rotary": "rotary", "rope llama3": "rotary", "LayerNorm": "norms",
        "eager attention": "attention"}


def check(ok, what):
    if not ok:
        failures.append(what)
        print(f"FAIL {what}", flush=True)
    return ok


def plain(s, dtype):
    return s["dtype"] == dtype and not s["rotary"] and not s["norms"]


def exact(s):
    return s["dtype"] == "float64" and s["rotary"] and s["norms"] and not s["unpatched"]


ALLOWED = {
    "fp32": lambda s: plain(s, "float32"),
    "fp32h": lambda s: plain(s, "float32"),
    "fp64": lambda s: plain(s, "float64"),
    "fp64x": lambda s: s["dtype"] == "float64" and s["rotary"] and not s["norms"],
    "fp64xn": lambda s: exact(s) and s["attention"] != "eager",
    "exact": lambda s: exact(s) and s["attention"] != "eager",
    "eager": lambda s: exact(s) and s["attention"] == "eager" and s["softmax"] == "float32",
    "eager64": lambda s: exact(s) and s["attention"] == "eager" and s["softmax"] == "float64",
    "float64x": lambda s: exact(s) and s["attention"] != "eager",
}


def expected_check_core(model):
    part = PART[model]
    if part is None:
        return {"fp32", "fp32h", "fp64", "fp64x", "fp64xn"}, {}
    if part == "rotary":
        return {"fp32", "fp32h", "fp64"}, {"fp64x": part, "fp64xn": part}
    return {"fp32", "fp32h", "fp64", "fp64x"}, {"fp64xn": part}


def expected_probe(model):
    part = PART[model]
    if part is None:
        return {"int", "fp32", "exact", "eager", "eager64"}, {}
    return {"int", "fp32"}, {k: part for k in ("exact", "eager", "eager64")}


def compare(tool, model, states, skipped, expect):
    """states: {name: model state of its pass}; skipped: {name: reason}; expect: (taken, {name: part})."""
    taken, parts = expect
    check(set(states) == taken, f"{tool}, {model}: took {sorted(states)}, expected {sorted(taken)}")
    for name, s in states.items():
        if name in ALLOWED:
            check(ALLOWED[name](s), f"{tool}, {model}: {name} ran on a model its name does not allow: {s}")
    check(set(skipped) == set(parts), f"{tool}, {model}: skipped {sorted(skipped)}, expected {sorted(parts)}")
    for name, part in parts.items():
        why = skipped.get(name)
        check(isinstance(why, str) and why.startswith(f"{part}: ") and len(why) > len(part) + 2,
              f"{tool}, {model}: {name} skipped without the reason of part {part!r}: {why!r}")
    check(not set(states) & set(skipped), f"{tool}, {model}: both taken and skipped: {set(states) & set(skipped)}")


def run_main(mod, argv):
    """mod.main() with sys.argv = argv: (exit status, stdout)."""
    old, sys.argv = sys.argv, [str(a) for a in argv]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            try:
                code = mod.main()
            except SystemExit as e:
                code = e.code
    finally:
        sys.argv = old
    if code is None:
        code = 0
    if isinstance(code, str):           # SystemExit("message"): Python exits 1
        code = 1
    return code, buf.getvalue()


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


# ----------------------------------------------------------------------------- check_core.py
def stub_check_core(cc):
    def rotary_tables(m, x, width):     # as the real one: model.model.rotary_emb must exist
        m.model.rotary_emb
        return standin.Tensor([0.5], None, x.dtype), standin.Tensor([0.25], None, x.dtype)

    cc.rotary_tables = rotary_tables
    cc.fp32h_grads = lambda m, names, ids, labels: (1.0, {n: m.state() for n in names})
    cc.head64_logits = lambda m, ids, rows=None: m.state()


def check_core_refs(cc, ns):
    for model, kw in MODELS.items():
        ctx = standin.context(standin.model(**kw))
        out = {}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                grads, _ = cc.float64_refs(ctx, ctx["names"], out, lambda: None)
        except Exception as e:  # noqa: BLE001
            check(False, f"check_core.float64_refs, {model}: raised {type(e).__name__}: {e}")
            continue
        states = {k: v[ctx["names"][0]] for k, v in grads.items()}
        check(set(states) == set(out.get("refs") or {}), f"check_core, {model}: refs {sorted(out.get('refs') or {})} "
              f"against the gradients taken {sorted(states)}")
        compare("check_core.float64_refs", model, states, out.get("refs_skipped") or {}, expected_check_core(model))


def check_core_main(cc, ns, tmp):
    cases = [("supported", dict(), ["--no-selftest"], 0), ("no rotary", dict(), ["--no-selftest"], 3),
             ("supported", dict(build_fails=True), ["--no-selftest"], 1),
             ("supported", dict(selftest_fails=True), [], 1)]
    for i, (model, fail, extra, want) in enumerate(cases):
        ns.next_model = lambda kw=MODELS[model]: standin.model(**kw)
        ns.build_fails, ns.selftest_fails = fail.get("build_fails", False), fail.get("selftest_fails", False)
        out = tmp / f"check.{i}.json"
        what = f"check_core.py main, {model}" + "".join(f", {k}" for k in fail)
        try:
            code, text = run_main(cc, ["check_core.py", "--model", tmp / "stand-in-model", "--out", out,
                                       "--ref-dtype", "float64", "--no-generate"] + extra)
        except Exception as e:  # noqa: BLE001
            check(False, f"{what}: raised {type(e).__name__}: {e}")
            continue
        finally:
            ns.build_fails = ns.selftest_fails = False
        rec = read(out)
        check(code == want, f"{what}: exit status {code}, expected {want}")
        if not check(rec is not None, f"{what}: no JSON written"):
            continue
        if want == 1:
            check("error" in rec, f"{what}: no error recorded")
        else:
            check("error" not in rec, f"{what}: error {rec.get('error')!r}")
            check("core_revision" in text and "loss_probability_fraction_bits" in text,
                  f"{what}: describe()'s core_revision and loss_probability_fraction_bits not printed")
        if want == 3:
            check(set(rec.get("refs_skipped") or {}) == {"fp64x", "fp64xn"},
                  f"{what}: refs_skipped {rec.get('refs_skipped')}")
    ns.next_model = standin.model


# ----------------------------------------------------------------------------- probe_backward.py
def stub_probe(pb, seen):
    def float_pass(torch, ft, m, names, batch, real, pad, wmod, attn):
        seen.append(m.state())
        return dict(loss=1.0, seconds=0.0, pad_grad_max=0.0, wgrads={})

    pb.float_pass = float_pass
    pb.int_pass = lambda torch, ilm, batch, real, pad, wname, layer: dict(loss=1.0, seconds=0.0, pad_grad_max=0.0,
                                                                         wgrads={})
    pb.boundary_record = lambda i, S, first: dict(boundary=i)
    pb.departures = lambda bounds, kind, order: {}
    pb.wgrad_split = lambda S, first, rows_info, wname, head_dim: dict(pairs={})
    pb.u_split = lambda S, first, real, realm, B, T: dict(skipped="stand-in")


def check_probe(pb, ns, tmp):
    for i, (model, kw) in enumerate(MODELS.items()):
        seen = []
        stub_probe(pb, seen)
        ns.next_model = lambda kw=kw: standin.model(**kw)
        out = tmp / f"probe.{i}.json"
        try:
            code, _ = run_main(pb, ["probe_backward.py", "--model", tmp / "stand-in-model", "--out", out])
        except Exception as e:  # noqa: BLE001
            check(False, f"probe_backward.py, {model}: raised {type(e).__name__}: {e}")
            continue
        rec = read(out)
        if not check(rec is not None, f"probe_backward.py, {model}: no JSON written"):
            continue
        check(not rec.get("failures"), f"probe_backward.py, {model}: failures {list(rec.get('failures') or {})}")
        floats = [k for k in rec.get("sources", {}) if k != "int"]
        states = dict(zip(floats, seen))
        if "int" in rec.get("sources", {}):
            states["int"] = None
        compare("probe_backward.py", model, {k: v for k, v in states.items() if v is not None or k == "int"},
                rec.get("refs_skipped") or {}, expected_probe(model))
        want = 0 if PART[model] is None else 3
        check(code == want, f"probe_backward.py, {model}: exit status {code}, expected {want}")
        if PART[model] is not None:
            check((rec.get("float64_patch") or {}).get("part") == PART[model],
                  f"probe_backward.py, {model}: float64_patch {rec.get('float64_patch')}")
            lines = pb.float64_lines(rec) if hasattr(pb, "float64_lines") else []
            text = "\n".join(lines)
            check(all(f"{k}: {PART[model]}: " in text for k in ("exact", "eager", "eager64")),
                  f"probe_backward.py --summary, {model}: the skipped sources are not printed: {text!r}")
    ns.next_model = standin.model


def check_probe_attention(pb, ns, tmp):
    """The eager sources: a switch that fails skips them; a switch without a float64 softmax call fails them."""
    def switch_refused():               # one attention module keeps its own config: set_attention sees sdpa there
        m = standin.model()
        m.attention.append(standin.module("LlamaAttention",
                                          config=types.SimpleNamespace(_attn_implementation="sdpa")))
        return m

    def no_softmax(torch, ft, m, names, batch, real, pad, wmod, attn):
        return dict(loss=1.0, seconds=0.0, pad_grad_max=0.0, wgrads={})     # a pass that calls no softmax

    logits_fp = ns.ft.first_answer_logits_fp        # the stand-in's reads the model state, a float64 softmax call
    for i, (what, make, quiet) in enumerate((("attention switch refused", switch_refused, False),
                                             ("no float64 softmax call", standin.model, True))):
        stub_probe(pb, [])
        if quiet:
            pb.float_pass = no_softmax
            ns.ft.first_answer_logits_fp = lambda ctx: "logits without a softmax"
        ns.next_model = make
        out = tmp / f"probe-attention.{i}.json"
        try:
            code, _ = run_main(pb, ["probe_backward.py", "--model", tmp / "stand-in-model", "--out", out])
        except Exception as e:  # noqa: BLE001
            check(False, f"probe_backward.py, {what}: raised {type(e).__name__}: {e}")
            continue
        finally:
            ns.ft.first_answer_logits_fp = logits_fp
        rec = read(out)
        if not check(rec is not None, f"probe_backward.py, {what}: no JSON written"):
            continue
        sources, skipped = set(rec.get("sources") or {}), rec.get("refs_skipped") or {}
        failed = rec.get("failures") or {}
        check(sources == {"int", "fp32", "exact"}, f"probe_backward.py, {what}: sources {sorted(sources)}, "
              "expected ['exact', 'fp32', 'int']")
        check(code == 3, f"probe_backward.py, {what}: exit status {code}, expected 3")
        if quiet:
            check(not skipped, f"probe_backward.py, {what}: refs_skipped {skipped}")
            check(set(failed) == {"eager", "eager64"} and all("float64 softmax" in failed[k] for k in failed),
                  f"probe_backward.py, {what}: eager and eager64 not recorded as failed sources: {failed}")
        else:
            check(not failed, f"probe_backward.py, {what}: failures {list(failed)}")
            check(set(skipped) == {"eager", "eager64"} and all(v.startswith("attention: ") and len(v) > 11
                                                               for v in skipped.values()),
                  f"probe_backward.py, {what}: eager and eager64 not under refs_skipped with the reason: {skipped}")
    ns.next_model = standin.model


# ----------------------------------------------------------------------------- tail_mass.py
def check_tail(tm, ns, tmp):
    for i, (model, kw) in enumerate(MODELS.items()):
        if PART[model] is None:
            continue
        ns.next_model = lambda kw=kw: standin.model(**kw)
        out = tmp / f"tail.{i}.json"
        try:
            code, _ = run_main(tm, ["tail_mass.py", "--model", tmp / "stand-in-model", "--out", out])
        except Exception as e:  # noqa: BLE001
            check(False, f"tail_mass.py, {model}: raised {type(e).__name__}: {e}")
            continue
        rec = read(out)
        check(code == 1, f"tail_mass.py, {model}: exit status {code}, expected 1")
        if not check(rec is not None, f"tail_mass.py, {model}: no JSON written"):
            continue
        why = (rec.get("refs_skipped") or {}).get("float64x")
        check(rec.get("float64x") is None and isinstance(why, str) and why.startswith(PART[model] + ": "),
              f"tail_mass.py, {model}: float64x {rec.get('float64x')!r}, refs_skipped {rec.get('refs_skipped')}")
        check(rec.get("bits") == {}, f"tail_mass.py, {model}: bits {rec.get('bits')!r} for a skipped reference")
    ns.next_model = standin.model
    m = standin.model()
    if not check(hasattr(tm, "reference"), "tail_mass.py: no reference() to build the float model with"):
        return
    patch, why = tm.reference(m, "float64x")
    check(why is None and ALLOWED["float64x"](m.state()) and patch.get("rotary", {}).get("covered"),
          f"tail_mass.reference, supported: patch {patch}, skipped {why!r}, model {m.state()}")
    m = standin.model()
    patch, why = tm.reference(m, "float32")
    check(patch is None and why is None and plain(m.state(), "float32"),
          f"tail_mass.reference, --fp-dtype float32: patch {patch}, skipped {why!r}, model {m.state()}")


# ----------------------------------------------------------------------------- summarize_refs.py
def check_summary(sr, tmp):
    for i, name in ((1, "no rotary"), ):
        path = tmp / f"check.{i}.json"
        rec = read(path)
        if rec is None:
            check(False, f"summarize_refs.py: no check file of {name} to read (check_core.py main failed above)")
            continue
        named = tmp / "check.stand-in.json"
        named.write_text(json.dumps(rec))
        try:
            lines = sr.check_md(sr.check(named, sr.KIND_PAIRS.split(",")), sr.KIND_PAIRS.split(","))
        except Exception as e:  # noqa: BLE001
            check(False, f"summarize_refs.py, {name}: raised {type(e).__name__}: {e}")
            continue
        text = "\n".join(lines)
        for ref in ("fp64x", "fp64xn"):
            check(f"- {ref}: rotary: " in text, f"summarize_refs.py, {name}: {ref} not printed as skipped:\n{text}")
    rec = dict(model="m", train="all@0", core_options={}, refs={"fp32": dict(loss=1.0, seconds=0.0)},
               rotary_patch=dict(covered=False, reason="no rotary module"),
               norm_patch=dict(covered=False, reason="norms not computed in float64: patched [], not patched ['X']"),
               float64_patch=dict(covered=False, part="rotary", reason="no rotary module"),
               refs_skipped={"fp64xn": "rotary: no rotary module"})
    named = tmp / "check.norms.json"
    named.write_text(json.dumps(rec))
    try:
        text = "\n".join(sr.check_md(sr.check(named, []), []))
    except Exception as e:  # noqa: BLE001
        check(False, f"summarize_refs.py, a norm patch not applied: raised {type(e).__name__}: {e}")
        return
    check("Norm patch: not applied (norms not computed in float64" in text,
          f"summarize_refs.py: a norm patch not applied is not printed as such:\n{text}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tools", type=Path, default=standin.REPO / "tools")
    a = p.parse_args()
    files = {k: a.tools / f"{k}.py" for k in ("check_core", "probe_backward", "tail_mass", "summarize_refs")}
    missing = [str(f) for f in files.values() if not f.is_file()]
    for f in ("intft/floatref.py", "intft/flags.py", "finetune.py"):
        if not (standin.REPO / f).is_file():
            missing.append(f)
    if missing:
        print(f"check_float_refs: missing {', '.join(missing)}", file=sys.stderr)
        return 2
    ns = standin.install()
    mods = {}
    for k, f in files.items():
        try:
            mods[k] = standin.load_tool(f, f"diagnostics_{k}")
        except Exception:  # noqa: BLE001
            check(False, f"{f.name} does not load on the stand-ins:\n{traceback.format_exc()}")
    if "probe_backward" in mods:
        mods["probe_backward"].ROOT = standin.REPO          # a copy elsewhere still reads this repo's intft/core.py
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if "check_core" in mods:
            stub_check_core(mods["check_core"])
            check_core_refs(mods["check_core"], ns)
            check_core_main(mods["check_core"], ns, tmp)
        if "probe_backward" in mods:
            check_probe(mods["probe_backward"], ns, tmp)
            check_probe_attention(mods["probe_backward"], ns, tmp)
        if "tail_mass" in mods:
            check_tail(mods["tail_mass"], ns, tmp)
        if "summarize_refs" in mods:
            check_summary(mods["summarize_refs"], tmp)
    if failures:
        print(f"check_float_refs: {len(failures)} failed")
        return 1
    print("check_float_refs: all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
