#!/usr/bin/env python3
"""The integer core's command-line options, defined once for finetune.py and the tools, and the flags that give
the core options a record holds.

Standard library only, so "python3 intft/flags.py" and a check that loads this file by its path need no torch.

Flags (add_core_flags):
  --frac N             fractional bits of activations, 8..26 (default 24)
  --res-frac N         fractional bits of the residual stream, 8..32 (default min(frac + 8, 32)); fewer than the
                       --frac in effect (given or its default, in either order) is refused with exit status 2 once
                       the whole command line is read; the core refuses fewer than the embedding's fractional bits
  --norm-rows [on|off] every row of a norm takes its own pre-shift (bare or on: forced on; off: forced off;
                       absent: on unless --frac and --res-frac are both 16)
  --grad-bits N        width a gradient keeps through a backward product, 16..48, or 0: what one exact product
                       leaves it, the first results' backward (default 32)
  --legacy             the first results' arithmetic: --frac 16 --res-frac 16 --grad-bits 0, rows of a norm
                       automatic (off). It reproduces their hashes. Refused together with --frac, --res-frac,
                       --grad-bits or --norm-rows (exit status 2, as argparse refuses any argument).
  --attn, --no-prefix, --profile   attention product form, prefix reuse, step timing
After parsing, args.frac, args.res_frac and args.grad_bits hold the values the core gets (args.grad_bits None for
the first results' backward) and args.legacy whether --legacy was given, so a recorded args dict is explicit.

core_options(args): the IntLM keyword arguments, every value explicit (res_frac is a number, never "auto" or None).
words(options): the flags that give a dict of core options; core_options(parse(words(o))) == o for every dict
core_options returns, except one: the first results' values (frac 16, res_frac 16, grad_bits None) with norm_rows
off give --legacy, whose norm_rows is automatic, which at 16/16 is off: the same arithmetic (rows_in_effect).
None, or a dict missing keys, is read as written before revision 8: a missing key has the value the core had then
(frac 16, res_frac = frac, grad_bits None, norm_rows automatic, attn int64, prefix on).
rows_in_effect(options): whether every row of a norm takes its own pre-shift, as intft/core.py applies norm_rows.

Command line:
  python3 intft/flags.py words FILE.json [NAME]
prints on one line the flags that give the integer core options recorded in FILE.json, e.g. to rerun a recorded
folder with its own options rather than with today's defaults. A record made before the options were recorded
prints --legacy. Shapes read:
  - a top-level "core_options" dict: tools/check_core.py, probe_ranges.py, probe_backward.py, memory_report.py,
    finetune.py --text (text.int.json);
  - finetune.py results.json: "runs", each with "name" and "arms"; the integer arm's "core_options" (absent:
    made before the options), cross-checked against the arm's "describe" where recorded;
  - tools/determinism.py: "runs", each with "setting" and "core_options": every core option from revision 8 on,
    partial before it (missing keys as above); its "state" is not a core flag, a recorded state is printed on
    stderr as the --state finetune.py takes;
  - a top-level integer record without options: tools/check_core.py before the options (a "describe" dict at the
    top), finetune.py --text before them ("arm": "int").
NAME picks one run of a results.json or one setting of a determinism file; without it every integer setting of
the file must give the same flags.
Exit status: 0 printed; 2 the file cannot be read that way (not JSON, no integer core setting, NAME not found,
several different settings and no NAME, options the flags cannot express, options that contradict the record's
describe(), or a revision 8 record with keys missing).
"""
import argparse
import json
import sys

# Copies of intft/core.py's DEFAULTS and LEGACY (core.py imports torch); tests/tools/flags/check_flags.py checks
# that they agree.
DEFAULTS = dict(frac=24, res_frac=32, grad_bits=32)
LEGACY = dict(frac=16, res_frac=16, grad_bits=None)
KEYS = ("frac", "res_frac", "norm_rows", "attn", "prefix", "grad_bits")
BEFORE_REVISION_8 = dict(frac=16, res_frac=None, norm_rows=None, attn="int64", prefix=True, grad_bits=None)
ROWS = {None: None, "on": True, "off": False}
LEGACY_FLAGS = {"frac": "--frac", "res_frac": "--res-frac", "grad_bits": "--grad-bits", "norm_rows": "--norm-rows"}
LEGACY_TEXT = "the first results' arithmetic, --frac 16 --res-frac 16 --grad-bits 0"


def auto_res_frac(frac):
    """The residual stream's fractional bits when --res-frac is not given (the core's res_frac="auto")."""
    return min(frac + 8, 32)


class _Default(int):
    """A core flag's value the command line did not give, so --legacy may still replace it."""


def _whole(text, lo, hi, what):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}") from None
    if not lo <= value <= hi:
        raise argparse.ArgumentTypeError(f"{value}: {what}")
    return value


def _frac(text):
    return _whole(text, 8, 26, "must be between 8 and 26 (the rounded exp clamps its argument at 2^31)")


def _res_frac(text):
    return _whole(text, 8, 32, "must be between 8 and 32")


def _grad_bits(text):
    value = _whole(text, 0, 48, "must be 0 (the first results' backward) or between 16 and 48")
    if 0 < value < 16:
        raise argparse.ArgumentTypeError(f"{value}: must be 0 (the first results' backward) or between 16 and 48")
    return value or None


def _given(ns):
    """The core flags --legacy cannot go with that this command line gave."""
    return [flag for dest, flag in LEGACY_FLAGS.items()
            if (getattr(ns, dest, None) is not None if dest == "norm_rows" else
                not isinstance(getattr(ns, dest, None), _Default))]


class _CoreValue(argparse.Action):
    """--frac, --res-frac, --grad-bits, --norm-rows: refused after --legacy. A --frac moves a --res-frac that was not
    given to min(frac + 8, 32), whichever comes first on the command line."""

    def __call__(self, parser, ns, value, option=None):
        if getattr(ns, "legacy", False):
            raise argparse.ArgumentError(self, f"not allowed with --legacy ({LEGACY_TEXT}); give one or the other")
        setattr(ns, self.dest, value)
        if self.dest == "frac" and isinstance(getattr(ns, "res_frac", None), _Default):
            ns.res_frac = _Default(auto_res_frac(value))


class _Legacy(argparse.Action):
    """--legacy: the first results' frac, res_frac and grad_bits, refused after any of the flags it sets."""

    def __init__(self, option_strings, dest, **kw):
        super().__init__(option_strings, dest, nargs=0, default=False, **kw)

    def __call__(self, parser, ns, value, option=None):
        if ns.legacy:
            return
        given = _given(ns)
        if given:
            raise argparse.ArgumentError(self, f"not allowed with {', '.join(given)} (--legacy is {LEGACY_TEXT}); "
                                               "give one or the other")
        ns.frac, ns.res_frac, ns.grad_bits, ns.legacy = _Default(16), _Default(16), None, True


def _refuse_res_below_frac(p):
    """Wraps p.parse_known_args (parse_args calls it) so that a --res-frac below the --frac in effect is refused
    with p.error (exit status 2) once the whole command line is read: a later --frac, e.g. on a --sweep line, may
    still raise the residual stream's bits, so the actions cannot decide it as they come."""
    parse = p.parse_known_args

    def parse_known_args(args=None, namespace=None):
        ns, rest = parse(args, namespace)
        frac, res = getattr(ns, "frac", None), getattr(ns, "res_frac", None)
        if frac is not None and res is not None and int(res) < int(frac):
            given = "its default" if isinstance(frac, _Default) else "given"
            p.error(f"argument --res-frac: {int(res)} is below --frac {int(frac)} ({given}): the residual stream "
                    "keeps at least the activations' fractional bits")
        return ns, rest

    p.parse_known_args = parse_known_args


def add_core_flags(p):
    """The integer core's options (module docstring) on the argparse parser p, which also refuses a --res-frac
    below --frac (exit status 2)."""
    p.add_argument("--frac", type=_frac, default=_Default(DEFAULTS["frac"]), action=_CoreValue, metavar="N",
                   help="integer arm: fractional bits of activations, 8..26 (default %(default)s; --legacy: 16)")
    p.add_argument("--res-frac", type=_res_frac, default=_Default(DEFAULTS["res_frac"]), action=_CoreValue,
                   metavar="N", help="integer arm: fractional bits of the residual stream, at most 32 and at least "
                   "--frac and the embedding's bits (default min(--frac + 8, 32); --legacy: 16)")
    p.add_argument("--norm-rows", nargs="?", const="on", default=None, choices=["on", "off"], action=_CoreValue,
                   help="integer arm: every row of a norm takes its own pre-shift; bare or 'on' forces it on, 'off' "
                   "forces it off, absent: automatic (on unless --frac and --res-frac are both 16)")
    p.add_argument("--grad-bits", type=_grad_bits, default=_Default(DEFAULTS["grad_bits"]), action=_CoreValue,
                   metavar="N", help="integer arm: width (16..48) a gradient keeps through a backward product; 0: "
                   "what one exact product leaves it, the first results' backward (default %(default)s)")
    p.add_argument("--legacy", action=_Legacy, help="integer arm: the first results' arithmetic (--frac 16 --res-frac "
                   "16 --grad-bits 0), which reproduces their hashes; not with --frac, --res-frac, --grad-bits or "
                   "--norm-rows")
    p.add_argument("--attn", default="int64", choices=["int64", "f64"], help="integer arm: attention products by "
                   "integer broadcasting or by exact float64 limb products (the same integers)")
    p.add_argument("--no-prefix", action="store_true", help="integer arm: recompute the frozen layers below the lowest "
                   "trained one every step instead of reusing their output")
    p.add_argument("--profile", action="store_true", help="integer arm: time the step by bucket (limbs, kernel, "
                   "combine, attention, optimizer) and print the seconds averaged over steps 2..N; the timing "
                   "synchronises the GPU, so the step itself gets slower")
    _refuse_res_below_frac(p)


def core_options(args):
    """IntLM keyword arguments from the add_core_flags flags, every value explicit."""
    g = args.grad_bits
    return dict(frac=int(args.frac), res_frac=int(args.res_frac), norm_rows=ROWS[args.norm_rows], attn=args.attn,
                prefix=not args.no_prefix, grad_bits=None if g is None else int(g))


def _whole_number(v):
    return isinstance(v, int) and not isinstance(v, bool)


def normalise(options):
    """A dict of core options with every key, as core_options writes it: missing keys take their values from
    before revision 8, res_frac None is frac, "state" (not a core flag) is dropped. Raises ValueError for unknown
    keys and for values the flags cannot express."""
    given = {k: v for k, v in (options or {}).items() if k != "state"}
    unknown = sorted(set(given) - set(KEYS))
    if unknown:
        raise ValueError(f"unknown core options {unknown}")
    o = {**BEFORE_REVISION_8, **given}
    if o["res_frac"] is None:
        o["res_frac"] = o["frac"]
    bad = []
    if not (_whole_number(o["frac"]) and 8 <= o["frac"] <= 26):
        bad.append(f"frac {o['frac']!r} (8..26)")
    elif not (_whole_number(o["res_frac"]) and o["frac"] <= o["res_frac"] <= 32):
        bad.append(f"res_frac {o['res_frac']!r} (frac..32)")
    if not (o["grad_bits"] is None or _whole_number(o["grad_bits"]) and 16 <= o["grad_bits"] <= 48):
        bad.append(f"grad_bits {o['grad_bits']!r} (None or 16..48)")
    if not (o["norm_rows"] is None or isinstance(o["norm_rows"], bool)):
        bad.append(f"norm_rows {o['norm_rows']!r} (None, true or false)")
    if o["attn"] not in ("int64", "f64"):
        bad.append(f"attn {o['attn']!r} (int64 or f64)")
    if not isinstance(o["prefix"], bool):
        bad.append(f"prefix {o['prefix']!r} (true or false)")
    if bad:
        raise ValueError("core options the flags cannot give: " + ", ".join(bad))
    return o


def rows_in_effect(options):
    """Whether every row of a norm takes its own pre-shift with these core options: norm_rows where given, else
    on unless frac and res_frac are both 16 (intft/core.py's IntLM: rows = A != 16 or RB != 16)."""
    o = normalise(options)
    return o["norm_rows"] if o["norm_rows"] is not None else (o["frac"] != 16 or o["res_frac"] != 16)


def words(options):
    """The flags that give these core options (module docstring); ['--legacy'] for None and for the first
    results' values (frac 16, res_frac 16, grad_bits None, rows of a norm not shifted alone, whether norm_rows
    was recorded automatic or off), followed by --attn f64 and --no-prefix where recorded."""
    o = normalise(options)
    tail = (["--attn", "f64"] if o["attn"] == "f64" else []) + ([] if o["prefix"] else ["--no-prefix"])
    if (o["frac"], o["res_frac"], o["grad_bits"], rows_in_effect(o)) == (LEGACY["frac"], LEGACY["res_frac"],
                                                                          LEGACY["grad_bits"], False):
        return ["--legacy"] + tail
    w = ["--frac", str(o["frac"]), "--res-frac", str(o["res_frac"]), "--grad-bits", str(o["grad_bits"] or 0)]
    if o["norm_rows"] is not None:
        w += ["--norm-rows", "on" if o["norm_rows"] else "off"]
    return w + tail


def contradictions(options, describe):
    """Where a record's describe() disagrees with the core options recorded next to it (keys describe lacks are
    not checked; norm_shift_per_row is checked against the automatic rule when norm_rows is None)."""
    o = normalise(options)
    rows = rows_in_effect(o)
    expect = dict(activation_fraction_bits=o["frac"], residual_fraction_bits=o["res_frac"],
                  gradient_bits=o["grad_bits"], norm_shift_per_row=rows, attention_products=o["attn"],
                  prefix_cache=o["prefix"],
                  first_results_arithmetic=(o["frac"], o["res_frac"], rows, o["grad_bits"]) == (16, 16, False, None))
    out = [f"{k}: describe {describe[k]!r}, the options give {v!r}" for k, v in expect.items()
           if k in describe and describe[k] != v]
    if (describe.get("core_revision") or 0) >= 8:
        missing = [k for k in KEYS if k not in (options or {})]
        if missing:
            out.append(f"core revision {describe['core_revision']} recorded without {missing}: those keys do not "
                       "have their values from before revision 8")
    return out


def settings(record):
    """[(name, core options or None, describe or None, state)] of the integer core settings a record holds
    (module docstring); [] when it holds none."""
    if not isinstance(record, dict):
        return []
    if isinstance(record.get("core_options"), dict):
        return [(None, record["core_options"], record.get("describe"), record.get("state"))]
    runs = record.get("runs")
    if isinstance(runs, list):
        out = []
        for i, run in enumerate(runs):
            if not isinstance(run, dict):
                continue
            arm = (run.get("arms") or {}).get("int") if isinstance(run.get("arms"), dict) else None
            if isinstance(arm, dict):
                opts = arm.get("core_options")
                state = (run.get("args") or {}).get("state") or None
                out.append((run.get("name", f"run {i + 1}"), opts, arm.get("describe"), state))
            elif "setting" in run and isinstance(run.get("core_options"), dict):
                opts = dict(run["core_options"])
                out.append((run["setting"], opts, None, opts.get("state")))
        return out
    if isinstance(record.get("describe"), dict) or record.get("arm") == "int":
        return [(None, None, record.get("describe"), record.get("state"))]
    return []


def _state_words(state):
    if isinstance(state, dict):
        return ",".join(f"{k}={v}" for k, v in state.items())
    return str(state)


def main(argv):
    if argv[:1] in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    if len(argv) not in (2, 3) or argv[0] != "words":
        print("usage: python3 intft/flags.py words FILE.json [NAME]", file=sys.stderr)
        return 2
    path, name = argv[1], (argv[2] if len(argv) == 3 else None)

    def refuse(message):
        print(f"flags.py words {path}: {message}", file=sys.stderr)
        return 2

    try:
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
    except (OSError, ValueError) as e:
        return refuse(f"cannot read it as JSON ({type(e).__name__}: {e})")
    found = settings(record)
    if not found:
        return refuse("no integer core setting in it (a float-only record, or a file of another kind)")
    names = list(dict.fromkeys(str(n) for n, *_ in found if n is not None))
    if name is not None:
        found = [s for s in found if s[0] is not None and str(s[0]) == name]
        if not found:
            return refuse(f"no integer setting named {name!r}; the names are: {', '.join(names) or 'none'}")
    by_words, states = {}, set()
    for n, opts, describe, state in found:
        label = "the record" if n is None else repr(n)
        try:
            w = " ".join(words(opts))
            wrong = contradictions(opts, describe) if isinstance(describe, dict) else []
        except ValueError as e:
            return refuse(f"{label}: {e}")
        if wrong:
            return refuse(f"{label}: the recorded options contradict describe(): " + "; ".join(wrong))
        by_words.setdefault(w, []).append(label)
        if state and state != "wide":                    # "wide": the int64 reference state, no --state
            states.add(_state_words(state))
    if len(by_words) > 1:
        listing = "; ".join(f"{', '.join(dict.fromkeys(labels))}: {w}" for w, labels in by_words.items())
        return refuse(f"several different integer settings, give one NAME: {listing}")
    print(next(iter(by_words)), flush=True)
    for s in sorted(states):
        print(f"note: the record also has the state {s}, not a core flag (finetune.py --state {s})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
