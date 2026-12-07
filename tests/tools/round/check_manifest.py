#!/usr/bin/env python3
"""Check a round manifest (default tools/rounds/precision.txt) against the committed folders its pieces repeat and
against the tools its steps call. Standard library only (intft/flags.py is loaded by its path); it reads the repo
and git and writes nothing. Run it from anywhere:

  python3 -B tests/tools/round/check_manifest.py [--manifest FILE] [--out results/rev8]

The steps are read as tools/precision_round.sh runs them: the manifest's lines joined at a trailing backslash,
the placeholders filled in for OUT (default results/rev8), the line split as the workstation's shell splits it
and, after tools/remote.sh, split again as the GPU host's shell splits the joined words.

What each piece must satisfy:
  - its recorded folder is committed; every results/ path a step names is under the piece's own folder or is a
    committed file or folder without changes; a committed file the GPU host reads was pushed (tools/sync.sh
    push-results) by an earlier step of the piece, for a folder every results.json in it;
  - every tools/remote.sh step has PULL={PULL} and nothing else before it; OUT=, --out, LOG= and redirections
    point into the piece's folder; a redirection goes to FILE.new and the next command moves it to FILE; the
    output of a Python tool that defines --out (it writes FILE itself) is not redirected;
  - every tool a step names exists; every NAME=value given to a shell tool is a variable that tool reads and not
    one it refuses as not taken (a line '[ -z "${NAME:-}" ] || refuse ...', e.g. TRAINED or WORK since the tools
    keep their own work folders); every --flag given to a Python tool is one it defines (the core flags where it
    calls add_core_flags);
  - core options are explicit: every core setting (REGRESSIONS and SETTINGS entries, CORE, the flags of a Python
    tool that takes core flags) gives --legacy or all of --frac, --res-frac and --grad-bits, unless it is a float
    arm (--arm fp);
  - against the recorded folder, by tool:
      core_options_check.sh phase b: the REGRESSIONS names of all steps are the recorded regression-NAME folders;
        each entry's core options, training state, arm, float dtype, gemm, evaluation, released float and
        profiling equal its results.json, and TRAIN, DZ, STEPS and finetune.py's recipe defaults its args;
      phase c: the check.*.json files of all steps are the recorded ones, each with the record's core options,
        state, gemm, reference dtype, released float and --train;
      phase t: the tail.*.json files are the recorded ones, each with its float dtype;
      phase l: LADDER_REF gives the core options of the recorded state-ladder/results.json and holds that
        ladder's outcome for every state (its SHA-256 or its refusal), by the comparison the tool itself makes
        (tools/summarize_core_options.py ladder): a rerun cannot equal the record and pass against another one;
      precision_ladder.sh: MODEL, DATA, TRAIN, STEPS, DZ, GEMM, EVAL and ARGS equal the recorded commands.txt;
        RUNS are the recorded sweep.txt names in order, F64 its float64 processes; each run's line of today's
        SWEEP gives the core options and state its sweep/results.json holds; PREV is the record's summary.json;
      run_models.sh: FROM is the recorded folder, MODELS its models, CORE the core options its records hold;
      text_finetune.sh: CORE, the state, GEMM, EXTRA, STEPS, EVAL (the held-out steps), TRAIN, WINDOWS, LEN, DZ
        and LR equal text.int.json;
      run.sh: CORE (results.json and check_core.json), TRAIN, STEPS, EVAL, EXTRA, DZ, LR, DET, DET_STEPS, CHECK
        and TEST equal results.json; RELEASE=1 when the record holds release_answers.tsv, and no
        tools/release_check.sh step on the same OUT after it (refused: the outputs exist);
      determinism.py and second_machine.sh: the file of --out (OUT=) is recorded under that name, and the
        model, train, steps, deadzone, data, pairs and settings are the record's; EXPECT is this round's GPU-host
        file of the same model;
      probe_backward.py and memory_report.py: the file of --out is recorded under that name, with the same core
        options, state, train and gemm (probe_backward.py: label, batch rows and the weight gradient's kind).
What the records do not hold is printed as "note PIECE: ..." lines; they do not fail the check.

Output: "ok PIECE (N checks)" or one "FAIL PIECE: why" line per failed check; the last line is
"check_manifest: all N passed (...)" or "check_manifest: F of N failed".
Exit status: 0 every check passed; 1 a check failed; 2 the manifest cannot be read (missing, or not in the format
of its header: the line is named).
"""
import argparse
import importlib.util
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("round_flags", ROOT / "intft" / "flags.py")
flags = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(flags)
_spec = importlib.util.spec_from_file_location("round_summarize_core", ROOT / "tools" / "summarize_core_options.py")
summarize_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(summarize_core)

KEYS = {"recorded", "tool", "model", "recipe", "settings", "references", "not-recorded", "note", "run"}
PLACEHOLDER = re.compile(r"[{][A-Za-z_][A-Za-z0-9_]*[}]")
ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.S)
RESULTS_PATH = re.compile(r"(?<![A-Za-z0-9._/-])results/[A-Za-z0-9._/@+-]*[A-Za-z0-9_@+-]")
CORE_FLAGS = {"--frac", "--res-frac", "--grad-bits", "--legacy", "--norm-rows", "--attn", "--no-prefix", "--profile"}
# a shell tool's refusal of variables it no longer takes: [ -z "${A:-}${B:-}" ] || refuse ... (group 1: the names)
NOT_TAKEN = re.compile(r'^\[ -z "((?:\$\{[A-Za-z_][A-Za-z0-9_]*:-\})+)" \] \|\| refuse', re.M)
OUT_FLAG = re.compile(r"[\"']--out[\"']")       # a Python tool that defines --out (it writes FILE itself)
WIDE = dict(act=64, delta=64, grad=64, mom=64)


class ManifestError(Exception):
    pass


def parse_manifest(path):
    """[(name, recorded, [run text, ...])] by the rules of tools/precision_round.sh's parser."""
    pieces, by_name, piece = [], {}, None
    cont, text, start = False, "", 0

    def fail(msg, line=None):
        raise ManifestError(f"{path}:{line}: {msg}" if line else f"{path}: {msg}")

    def handle(t, line):
        nonlocal piece
        if t.startswith("["):
            m = re.fullmatch(r"\[([a-z0-9][a-z0-9-]*)\][ \t]*", t)
            if not m:
                fail(f"a piece starts with [name], name of a-z, 0-9 and -: {t}", line)
            name = m.group(1)
            if name == "logs" or name in by_name:
                fail(f"piece name {name} is taken", line)
            piece = by_name[name] = [name, None, []]
            pieces.append(piece)
            return
        m = re.match(r"([a-z-]+):(.*)$", t, re.S)
        if not m:
            fail(f"expected [name] or key: value, not: {t}", line)
        key, val = m.group(1), m.group(2).strip(" \t")
        if piece is None or key not in KEYS or not val:
            fail(f"key {key}: before the first piece, unknown, or without a value", line)
        if key == "recorded":
            if piece[1] is not None or not re.fullmatch(r"results/[A-Za-z0-9._/-]+", val) \
                    or re.search(r"(^|/)\.\.?(/|$)", val):
                fail("recorded: once per piece, a folder under results/", line)
            piece[1] = val
        elif key == "run":
            val = val.replace("\t", " ")
            for ph in PLACEHOLDER.findall(val):
                if ph not in ("{OUT}", "{PULL}", "{WORK}"):
                    fail(f"unknown placeholder {ph}", line)
            piece[2].append(val)

    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as e:
        fail(f"cannot read it ({e})")
    for no, line in enumerate(lines, 1):
        if cont:
            text += line.lstrip(" \t")
        elif re.match(r"[ \t]*(#|$)", line):
            continue
        else:
            text, start = line, no
        if text.endswith("\\"):
            text, cont = text[:-1], True
            continue
        cont = False
        handle(text, start)
    if cont:
        fail("the last line ends in a backslash")
    if not pieces:
        fail("no [piece] in it")
    for name, recorded, runs in pieces:
        if recorded is None or not runs:
            fail(f"piece {name} has no recorded: or no run: line")
    return pieces


def git_lines(*args):
    out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout
    return [s for s in out.split("\0") if s]


def split_commands(words):
    """[(assignments, argv, redirect target)] of a list of simple commands joined by &&."""
    out, cur = [], []
    for w in words + ["&&"]:
        if w == "&&":
            assigns, i = {}, 0
            while i < len(cur) and ASSIGN.match(cur[i]):
                k, v = ASSIGN.match(cur[i]).groups()
                assigns[k] = v
                i += 1
            argv, redirect = cur[i:], None
            if ">" in argv:
                j = argv.index(">")
                redirect, argv = (argv[j + 1] if j + 1 < len(argv) else ""), argv[:j]
            out.append((assigns, argv, redirect))
            cur = []
        else:
            cur.append(w)
    return out


def options(words):
    """{--flag: value or True} of a tool's arguments (a flag followed by a non-flag word takes it as its value)."""
    out, i = {}, 0
    while i < len(words):
        w = words[i]
        if w.startswith("--"):
            if i + 1 < len(words) and not words[i + 1].startswith("--"):
                out[w] = words[i + 1]
                i += 2
                continue
            out[w] = True
        i += 1
    return out


def parse_setting(words):
    """argparse namespace of a setting's flags (core flags and finetune.py's per-run flags), or the error."""
    p = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    flags.add_core_flags(p)
    p.add_argument("--arm", default="int")
    p.add_argument("--fp-dtype", default="float32")
    p.add_argument("--eval-every", default="2")
    p.add_argument("--gemm", default="int8")
    p.add_argument("--state", default="")
    p.add_argument("--release-float", action="store_true")
    p.add_argument("--ref-dtype", default="float32")
    p.add_argument("--no-generate", action="store_true")
    p.add_argument("--train")
    p.add_argument("--name")
    try:
        a, rest = p.parse_known_args(words)
    except (argparse.ArgumentError, SystemExit) as e:
        return None, f"flags {' '.join(words)!r} refused: {e}"
    if rest:
        return None, f"flags {' '.join(words)!r}: not a setting's flags: {rest}"
    return a, None


def state_bits(state, describe=None):
    """The four state widths of a --state value ('' or 'wide': all 64), or describe()'s state_bits."""
    if isinstance(state, dict):
        return {**WIDE, **state}
    if state in (None, "", "wide", "None"):
        if describe and isinstance(describe.get("state_bits"), dict):
            return dict(describe["state_bits"])
        return dict(WIDE)
    out = dict(WIDE)
    for part in str(state).split(","):
        k, _, v = part.partition("=")
        out[k] = int(v)
    return out


def norm(opts):
    return flags.normalise(opts)


class Piece:
    def __init__(self, name, recorded, out, pull):
        self.name, self.recorded, self.out, self.pull = name, recorded, out, pull
        self.checks, self.failures, self.notes = 0, [], []
        self.pushed = set()
        self.regressions, self.check_files, self.tail_files = {}, {}, {}
        self.no_state = []
        self.released = False             # a run.sh step with RELEASE=1 ran the release check on the piece's OUT

    def check(self, ok, why):
        self.checks += 1
        if not ok:
            self.failures.append(why)
        return ok

    def note(self, text):
        self.notes.append(text)


class Checker:
    def __init__(self, manifest, out_base):
        self.manifest, self.out_base = manifest, out_base
        self.tracked = set(git_lines("ls-files", "-z", "--", "results"))
        self.changed = {s[3:] for s in git_lines("status", "--porcelain", "-z", "--", "results")}
        self.texts = {}

    def text(self, tool):
        if tool not in self.texts:
            f = ROOT / tool
            self.texts[tool] = f.read_text(encoding="utf-8") if f.is_file() else None
        return self.texts[tool]

    def is_tracked(self, path):
        return path in self.tracked or any(t.startswith(path + "/") for t in self.tracked)

    def is_changed(self, path):
        return any(c == path or c.startswith(path + "/") for c in self.changed)

    def json(self, path):
        with open(ROOT / path, encoding="utf-8") as f:
            return json.load(f)

    # ---- one step ------------------------------------------------------------------------------------------------
    def step(self, p, n, cmd):
        label = f"step {n}"
        for path in RESULTS_PATH.findall(cmd):
            if path == p.out or path.startswith(p.out + "/"):
                continue
            p.check(self.is_tracked(path) and not self.is_changed(path),
                    f"{label}: {path} is neither under {p.out} nor a committed path without changes")
        try:
            words = shlex.split(cmd)
        except ValueError as e:
            p.check(False, f"{label}: the shell cannot split it ({e})")
            return
        cmds = split_commands(words)
        first = cmds[0]
        if first[1][:2] == ["tools/sync.sh", "push-results"]:
            p.check(len(cmds) == 1 and not first[0], f"{label}: push-results stands alone")
            for f in first[1][2:]:
                p.check(f in self.tracked and not self.is_changed(f), f"{label}: push-results {f}: not committed "
                        "or changed")
                p.pushed.add(f)
            return
        if first[1][:1] == ["tools/remote.sh"]:
            p.check(len(cmds) == 1 and first[0] == {"PULL": p.pull} and first[2] is None,
                    f"{label}: tools/remote.sh takes PULL={p.pull} and nothing else before it, alone on the line")
            try:
                inner = split_commands(shlex.split(" ".join(first[1][1:])))
            except ValueError as e:
                p.check(False, f"{label}: the host's shell cannot split the remote line ({e})")
                return
            for path in RESULTS_PATH.findall(" ".join(first[1][1:])):
                if not (path == p.out or path.startswith(p.out + "/")):
                    self.check_pushed(p, label, path)
            self.commands(p, label, inner, remote=True)
        else:
            self.commands(p, label, cmds, remote=False)

    def check_pushed(self, p, label, path):
        if path in self.tracked:
            p.check(path in p.pushed, f"{label}: the GPU host reads {path}, which no earlier push-results copied")
        else:
            wanted = {t for t in self.tracked if t.startswith(path + "/") and t.endswith("/results.json")}
            missing = sorted(wanted - p.pushed)
            p.check(not missing, f"{label}: the GPU host reads {path}; not pushed: {' '.join(missing[:3])}")

    def inside(self, p, path):
        return path.startswith(p.out + "/") or path == p.out

    def commands(self, p, label, cmds, remote):
        redirect = None
        for i, (assigns, argv, red) in enumerate(cmds):
            if not argv:
                p.check(False, f"{label}: an empty command")
                continue
            if argv[0] == ".":
                p.check(remote and i == 0 and argv == [".", "./config.local.sh"] and not assigns,
                        f"{label}: only '. ./config.local.sh' may be sourced, first, on the host")
                continue
            if argv[0] == "mv":
                p.check(redirect is not None and argv[1:] == [redirect, redirect[:-4]] and redirect.endswith(".new"),
                        f"{label}: mv must move the FILE.new just written to FILE")
                redirect = None
                continue
            p.check(redirect is None, f"{label}: {redirect} is written but not moved into place")
            if red is not None:
                p.check(red.endswith(".new") and self.inside(p, red), f"{label}: a redirection goes to "
                        f"{p.out}/FILE.new, not {red}")
                redirect = red
            tool, args, env = argv[0], argv[1:], dict(assigns)
            if tool == "tools/locked.sh":
                p.check("LOG" in (self.text("tools/locked.sh") or "") and set(env) <= {"LOG"}
                        and self.inside(p, env.get("LOG", p.out + "/")), f"{label}: tools/locked.sh takes LOG under "
                        f"{p.out}, nothing else")
                env = {}
                tool, args = (args[0], args[1:]) if args else ("", [])
            elif tool == "python3":
                args = [a for a in args if a != "-B"]
                tool, args = (args[0], args[1:]) if args else ("", [])
            tool = tool[2:] if tool.startswith("./") else tool
            if red is not None and tool.endswith(".py"):
                p.check(not OUT_FLAG.search(self.text(tool) or ""), f"{label}: {tool} takes --out FILE (written "
                        "whole, then moved into place): give it that, not a redirection")
            self.tool(p, label, tool, args, env, remote)
        p.check(redirect is None, f"{label}: {redirect} is written but not moved into place")

    def tool(self, p, label, tool, args, env, remote):
        text = self.text(tool)
        if not p.check(text is not None, f"{label}: no tool {tool}"):
            return
        if tool.endswith(".sh"):
            refused = {n for m in NOT_TAKEN.finditer(text) for n in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", m[1])}
            for name in env:
                p.check(re.search(r"\$\{?" + name + r"(?![A-Za-z0-9_])", text) is not None,
                        f"{label}: {tool} does not read {name}")
                p.check(name not in refused or env[name] == "", f"{label}: {tool} refuses {name} (not taken)")
            if "OUT" in env and tool != "tools/second_machine.sh":
                p.check(env["OUT"] == p.out, f"{label}: OUT={env['OUT']}, not the piece's folder {p.out}")
            if tool == "tools/second_machine.sh":
                self.flags_known(p, label, "tools/determinism.py", args)
            else:
                p.check(not args, f"{label}: {tool} takes NAME=value words, not arguments {args}")
        else:
            p.check(not env, f"{label}: NAME=value words before a Python tool: {sorted(env)}")
            self.flags_known(p, label, tool, args)
            if "--out" in args:
                o = args[args.index("--out") + 1]
                p.check(self.inside(p, o), f"{label}: --out {o} is not under {p.out}")
        self.core_explicit(p, label, tool, args, env)
        kind = Path(tool).name
        handler = getattr(self, "record_" + kind.replace(".", "_").replace("-", "_"), None)
        if handler:
            handler(p, label, args, env)

    def flags_known(self, p, label, tool, args):
        text = self.text(tool) or ""
        for a in args:
            if not a.startswith("--"):
                continue
            known = re.search(r"[\"']" + re.escape(a) + r"[\"']", text) is not None
            if not known and a in CORE_FLAGS:
                known = "add_core_flags" in text
            p.check(known, f"{label}: {tool} defines no flag {a}")

    def core_explicit(self, p, label, tool, args, env):
        settings = []
        for var in ("REGRESSIONS", "SETTINGS"):
            for e in env.get(var, "").split("|") if env.get(var) else []:
                settings.append((f"{var} entry {e.partition('=')[0]}", e.partition("=")[2]))
        if "CORE" in env:
            settings.append(("CORE", env["CORE"]))
        if tool.endswith(".py") and CORE_FLAGS & set(args):
            settings.append((tool, " ".join(args)))
        for what, text in settings:
            w = shlex.split(text)
            if "--arm" in w and w[w.index("--arm") + 1:][:1] == ["fp"]:
                continue
            p.check("--legacy" in w or {"--frac", "--res-frac", "--grad-bits"} <= set(w),
                    f"{label}: {what}: core options not explicit ({text!r})")

    # ---- records, by tool --------------------------------------------------------------------------------------
    def record_core_options_check_sh(self, p, label, args, env):
        phases = env.get("PHASES", "").split()
        p.check(bool(phases), f"{label}: PHASES not given (the tool's default phases would run)")
        for ph in phases:
            if ph == "a":
                p.check(f"{p.recorded}/selftest.json" in self.tracked, f"{label}: phase a, but no recorded selftest")
            elif ph == "b":
                self.phase_b(p, label, env)
            elif ph == "c":
                self.phase_c(p, label, env)
            elif ph == "t":
                p.check("TAIL_MODELS" in env, f"{label}: phase t without TAIL_MODELS")
                per = dict(e.split("=", 1) for e in env.get("TAIL_MODEL_FLAGS", "").split("|") if e)
                for m in env.get("TAIL_MODELS", "").split():
                    p.tail_files[f"tail.{m}.json"] = (label, per.get(m, ""))
            elif ph == "l":
                ref = env.get("LADDER_REF", "")
                rec = f"{p.recorded}/state-ladder/results.json"
                if p.check(ref in self.tracked and rec in self.tracked, f"{label}: LADDER_REF {ref!r} or the "
                           f"recorded {rec} is not committed"):
                    mine = {json.dumps(norm(o), sort_keys=True) for _, o, _, _ in flags.settings(self.json(ref))}
                    theirs = {json.dumps(norm(o), sort_keys=True) for _, o, _, _ in flags.settings(self.json(rec))}
                    p.check(len(mine) == 1 and mine == theirs, f"{label}: LADDER_REF's core options {mine} are not "
                            f"the recorded state ladder's {theirs}")
                    same = summarize_core.ladder(ROOT / rec, ROOT / ref)
                    other = [r["state"] for r in same["rows"] if not r["equal"]]
                    p.check(same["all_equal"], f"{label}: LADDER_REF {ref} does not hold the recorded state "
                            f"ladder's outcome ({rec}) for {', '.join(other)}: a rerun that equals the record "
                            f"fails against it")
            else:
                p.check(False, f"{label}: phase {ph} has no record to compare with in this checker")

    def phase_b(self, p, label, env):
        for var in ("REGRESSIONS", "EXPECT", "TRAIN", "DZ", "STEPS"):
            p.check(var in env, f"{label}: phase b without {var} (the tool's default would apply)")
        for e in env.get("REGRESSIONS", "").split("|"):
            name, _, text = e.partition("=")
            p.check(name not in p.regressions, f"{label}: regression {name} appears twice in the piece")
            p.regressions[name] = label
            rec = f"{p.recorded}/regression-{name}/results.json"
            if not p.check(rec in self.tracked, f"{label}: regression {name}: no recorded {rec}"):
                continue
            a, err = parse_setting(shlex.split(text))
            if not p.check(a is not None, f"{label}: regression {name}: {err}"):
                continue
            run = self.json(rec)["runs"][0]
            ra = run.get("args") or {}
            expect = dict(arm=a.arm, fp_dtype=a.fp_dtype, gemm=a.gemm, eval_every=str(a.eval_every),
                          release_float=str(a.release_float), profile=str(a.profile), train=env.get("TRAIN"),
                          deadzone_q8=env.get("DZ"), steps=env.get("STEPS"), extra_bits="0", lr_codes="1",
                          data="data/capital_edit.json", betas="58982,64881", tau_keep="0.9", tau_edit="None",
                          batch_rows="0", format="auto")
            for k, v in expect.items():
                p.check(ra.get(k) == v, f"{label}: regression {name}: {k} {v!r}, recorded {ra.get(k)!r}")
            ints = [s for s in flags.settings(self.json(rec)) if s[0] == run.get("name")]
            if a.arm == "fp":
                p.check(not ints, f"{label}: regression {name}: a float entry, but the record has an integer arm")
                continue
            if not p.check(len(ints) == 1, f"{label}: regression {name}: no integer arm recorded"):
                continue
            _, opts, describe, state = ints[0]
            p.check(norm(flags.core_options(a)) == norm(opts), f"{label}: regression {name}: core options "
                    f"{flags.words(flags.core_options(a))} but recorded {flags.words(opts)}")
            if "state" not in ra:
                p.no_state.append(name)
            p.check(state_bits(a.state) == state_bits(ra.get("state"), describe),
                    f"{label}: regression {name}: state {a.state or 'wide'!r} but recorded "
                    f"{state_bits(ra.get('state'), describe)}")

    def phase_c(self, p, label, env):
        for var in ("CHECK_MODELS", "SETTINGS"):
            p.check(var in env, f"{label}: phase c without {var} (the tool's default would apply)")
        per_model = dict(e.split("=", 1) for e in env.get("MODEL_FLAGS", "").split("|") if e)
        check_flags = env.get("CHECK_FLAGS", "")
        for m in env.get("CHECK_MODELS", "").split():
            for e in env.get("SETTINGS", "").split("|"):
                name, _, text = e.partition("=")
                for t in env.get("CHECK_TRAINS", "default").split():
                    f = f"check.{m}.{name}" + ("" if t == "default" else "." + t.replace(",", "+")) + ".json"
                    p.check(f not in p.check_files, f"{label}: {f} is written twice in the piece")
                    p.check_files[f] = label
                    rec = f"{p.recorded}/{f}"
                    if not p.check(rec in self.tracked, f"{label}: no recorded {rec}"):
                        continue
                    words = shlex.split(text) + shlex.split(per_model.get(m, "")) + shlex.split(check_flags)
                    a, err = parse_setting(words + ([] if t == "default" else ["--train", t]))
                    if not p.check(a is not None, f"{label}: {f}: {err}"):
                        continue
                    d = self.json(rec)
                    p.check(norm(flags.core_options(a)) == norm(d.get("core_options")),
                            f"{label}: {f}: core options {flags.words(flags.core_options(a))}, recorded "
                            f"{flags.words(d.get('core_options'))}")
                    p.check(state_bits(a.state) == state_bits(d.get("state")),
                            f"{label}: {f}: state {a.state or 'wide'!r}, recorded {d.get('state')!r}")
                    p.check(a.gemm == (d.get("gemm") or "int8"), f"{label}: {f}: gemm {a.gemm}, recorded "
                            f"{d.get('gemm')}")
                    p.check(a.ref_dtype == (d.get("ref_dtype") or "float32"),
                            f"{label}: {f}: --ref-dtype {a.ref_dtype}, recorded {d.get('ref_dtype')}")
                    released = a.release_float or a.ref_dtype == "float64"
                    p.check(released == bool(d.get("released_float")),
                            f"{label}: {f}: released float {released}, recorded {d.get('released_float')}")
                    if t != "default":
                        p.check(d.get("train") == t, f"{label}: {f}: --train {t}, recorded {d.get('train')}")

    def record_precision_ladder_sh(self, p, label, args, env):
        cmds = {}
        for line in (ROOT / p.recorded / "commands.txt").read_text(encoding="utf-8").splitlines():
            lab, _, cmd = line.partition(": ")
            cmds[lab] = shlex.split(cmd)
        sweep = cmds.get("sweep")
        if not p.check(sweep is not None, f"{label}: the recorded commands.txt has no sweep line"):
            return
        o = options(sweep)
        model = re.fullmatch(r"<MODEL=(.*)>", o.get("--model", ""))
        want = dict(MODEL=model.group(1) if model else None, DATA=o.get("--data"), TRAIN=o.get("--train"),
                    STEPS=o.get("--steps"), DZ=o.get("--deadzone-q8"), GEMM=o.get("--gemm"))
        for k, v in want.items():
            p.check(env.get(k) == v, f"{label}: {k}={env.get(k)!r}, the recorded ladder had {v!r}")
        p.check((o.get("--lr-codes"), o.get("--extra-bits")) == ("1", "0"), f"{label}: the recorded ladder's "
                "--lr-codes or --extra-bits is not the tool's fixed 1 and 0")
        p.check(env.get("EVAL", env.get("STEPS")) == o.get("--eval-every"), f"{label}: EVAL (default STEPS) is "
                f"not the recorded --eval-every {o.get('--eval-every')}")
        handled = {"--model", "--out", "--sweep", "--data", "--train", "--steps", "--lr-codes", "--extra-bits",
                   "--deadzone-q8", "--gemm", "--eval-every", "--save-trained", "--name", "--arm", "--fp-dtype"}
        extra, i = [], 0
        while i < len(sweep):
            w = sweep[i]
            if w in handled:
                i += 2
            elif w in ("--save-master-only", "python3", "finetune.py"):
                i += 1
            else:
                extra.append(w)
                i += 1
        p.check(shlex.split(env.get("ARGS", "")) == extra, f"{label}: ARGS {env.get('ARGS', '')!r}, the recorded "
                f"ladder's other flags {' '.join(extra)!r}")
        f64 = [k for k in cmds if k != "sweep"]
        p.check(env.get("F64", "").split() == f64, f"{label}: F64 {env.get('F64')!r}, recorded processes {f64}")
        names = [options(shlex.split(line)).get("--name") for line in
                 (ROOT / p.recorded / "sweep.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
        p.check(env.get("RUNS", "").split() == names, f"{label}: RUNS {env.get('RUNS')!r}, recorded {names}")
        p.check(env.get("PREV") == f"{p.recorded}/summary.json", f"{label}: PREV is not the record's summary.json")
        p.check(env.get("REF") in f64 + names and env.get("FP32") in names, f"{label}: REF or FP32 names no run")
        today = {}
        for line in (ROOT / env.get("SWEEP", "tools/sweeps/precision_ladder.txt")).read_text().splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                w = shlex.split(line)
                today[options(w).get("--name")] = w
        recorded = {s[0]: s for s in flags.settings(self.json(f"{p.recorded}/sweep/results.json"))}
        for name in env.get("RUNS", "").split():
            if not p.check(name in today, f"{label}: run {name} is not a line of {env.get('SWEEP')}"):
                continue
            a, err = parse_setting(today[name])
            if not p.check(a is not None, f"{label}: run {name}: {err}"):
                continue
            if a.arm == "fp":
                p.check(name not in recorded, f"{label}: run {name}: a float line, recorded as an integer run")
                continue
            if not p.check(name in recorded, f"{label}: run {name}: no recorded integer run of that name"):
                continue
            _, opts, describe, state = recorded[name]
            p.check(norm(flags.core_options(a)) == norm(opts), f"{label}: run {name}: today's line gives "
                    f"{flags.words(flags.core_options(a))}, recorded {flags.words(opts)}")
            p.check(state_bits(a.state) == state_bits(state, describe), f"{label}: run {name}: state "
                    f"{a.state or 'wide'!r}, recorded {state!r}")

    def record_run_models_sh(self, p, label, args, env):
        p.check(env.get("FROM") == p.recorded, f"{label}: FROM={env.get('FROM')!r}, not {p.recorded}")
        recs = sorted(t for t in self.tracked if re.fullmatch(re.escape(p.recorded) + r"/[^/]+/results\.json", t))
        models = sorted({re.sub(r"-(fp|int)$", "", t.split("/")[-2]) for t in recs})
        p.check(sorted(env.get("MODELS", "").split()) == models, f"{label}: MODELS {env.get('MODELS')!r}, "
                f"recorded {models}")
        a, err = parse_setting(shlex.split(env.get("CORE", "")))
        if not p.check(a is not None, f"{label}: CORE: {err}"):
            return
        for rec in recs:
            for name, opts, _, _ in flags.settings(self.json(rec)):
                p.check(norm(opts) == norm(flags.core_options(a)), f"{label}: CORE gives "
                        f"{flags.words(flags.core_options(a))}, {rec} records {flags.words(opts)}")
        p.note("CHECK=none: " + ("the record holds no core check" if not any(
            "check_core" in t for t in self.tracked if t.startswith(p.recorded + "/")) else
            "the record holds a core check that is not rerun"))

    def record_text_finetune_sh(self, p, label, args, env):
        d = self.json(f"{p.recorded}/text.int.json")
        a, err = parse_setting(shlex.split(env.get("CORE", "")) + shlex.split(env.get("INT_ARGS", "")))
        if not p.check(a is not None, f"{label}: CORE INT_ARGS: {err}"):
            return
        p.check(norm(flags.core_options(a)) == norm(d.get("core_options")), f"{label}: CORE gives "
                f"{flags.words(flags.core_options(a))}, recorded {flags.words(d.get('core_options'))}")
        p.check(state_bits(a.state) == state_bits(d.get("state"), d.get("describe")),
                f"{label}: state {a.state!r}, recorded {d.get('describe', {}).get('state_bits')}")
        p.check(env.get("GEMM", "int8") == d.get("describe", {}).get("product_backend"),
                f"{label}: GEMM {env.get('GEMM')}, recorded {d.get('describe', {}).get('product_backend')}")
        steps = [h["step"] for h in d.get("heldout", [])]
        want = dict(EXTRA=d.get("extra_bits"), STEPS=d.get("steps"), TRAIN=d.get("train"),
                    WINDOWS=d.get("windows"), LEN=d.get("window_len"), DZ=d.get("deadzone_q8"),
                    LR=d.get("lr_codes"), EVAL=steps[1] - steps[0] if len(steps) > 1 else None)
        for k, v in want.items():
            p.check(env.get(k) == str(v), f"{label}: {k}={env.get(k)!r}, recorded {v!r}")
        if a.release_float:
            p.note("--release-float is not in text.int.json (from the README and the tool's header)")

    def record_run_sh(self, p, label, args, env):
        d = self.json(f"{p.recorded}/results.json")
        ra = d["runs"][0].get("args") or {}
        a, err = parse_setting(shlex.split(env.get("CORE", "")))
        if not p.check(a is not None, f"{label}: CORE: {err}"):
            return
        mine = norm(flags.core_options(a))
        for name, opts, _, _ in flags.settings(d):
            p.check(norm(opts) == mine, f"{label}: CORE gives {flags.words(mine)}, results.json {flags.words(opts)}")
        cc = f"{p.recorded}/check_core.json"
        if cc in self.tracked:
            p.check(norm(self.json(cc).get("core_options")) == mine, f"{label}: CORE is not check_core.json's")
        want = dict(TRAIN="train", STEPS="steps", EVAL="eval_every", EXTRA="extra_bits", DZ="deadzone_q8",
                    LR="lr_codes", DET="determinism", DET_STEPS="determinism_steps")
        for k, key in want.items():
            p.check(env.get(k) == ra.get(key), f"{label}: {k}={env.get(k)!r}, recorded {key} {ra.get(key)!r}")
        p.check((env.get("CHECK") == "1") == (ra.get("grad_check") == "True"), f"{label}: CHECK against "
                f"grad_check {ra.get('grad_check')}")
        p.check((env.get("TEST") == "1") == (ra.get("test") == "True"), f"{label}: TEST against test "
                f"{ra.get('test')}")
        if f"{p.recorded}/release_answers.tsv" in self.tracked:
            p.check(env.get("RELEASE") == "1", f"{label}: RELEASE={env.get('RELEASE')!r}: the record holds the "
                    "release check (release_answers.tsv), which run.sh runs with RELEASE=1")
        p.released = p.released or env.get("RELEASE") == "1"

    def record_release_check_sh(self, p, label, args, env):
        p.check(not p.released, f"{label}: tools/release_check.sh on {p.out}, which run.sh RELEASE=1 checked "
                "already (refused: its outputs exist)")

    def determinism(self, p, label, out, o, model, pairs):
        name = Path(out).name
        rec = f"{p.recorded}/{name}"
        if not p.check(rec in self.tracked, f"{label}: no recorded {rec}"):
            return
        d = self.json(rec)
        want = dict(model=d.get("model"), train=d.get("train"), steps=str(d.get("steps")),
                    deadzone=str(d.get("deadzone_q8")), data=d.get("data"), pairs=",".join(d.get("pairs") or []),
                    settings=",".join(d.get("settings") or []))
        mine = dict(model=model, train=o.get("--train"), steps=o.get("--steps"), deadzone=o.get("--deadzone-q8"),
                    data=o.get("--data"), pairs=pairs, settings=o.get("--settings"))
        for k, v in want.items():
            p.check(mine[k] == v, f"{label}: {name}: {k} {mine[k]!r}, recorded {v!r}")
        p.note(f"{name}: threads recorded {d.get('threads')}, not set by the step (the tool's or host's default)")

    def record_determinism_py(self, p, label, args, env):
        o = options(args)
        self.determinism(p, label, o.get("--out", ""), o, Path(o.get("--model", "tiny")).name, o.get("--pairs"))

    def record_second_machine_sh(self, p, label, args, env):
        o = options(args)
        out = env.get("OUT", "")
        p.check(self.inside(p, out), f"{label}: OUT {out} is not under {p.out}")
        self.determinism(p, label, out, o, env.get("MODEL") or o.get("--model", "tiny"),
                         env.get("PAIRS", "cpu:ref,cpu:f64"))
        mine = Path(out).name.replace("second-machine.", "gpu-host.", 1)
        p.check(env.get("EXPECT") == f"{p.out}/{mine}", f"{label}: EXPECT {env.get('EXPECT')!r}, not this round's "
                f"{p.out}/{mine}")

    def report(self, p, label, args, check_extra):
        o = options(args)
        rec = f"{p.recorded}/{Path(o.get('--out', '')).name}"
        if not p.check(rec in self.tracked, f"{label}: no recorded {rec}"):
            return None, o
        d = self.json(rec)
        core = [w for i, w in enumerate(args) if w in CORE_FLAGS or (i and args[i - 1] in CORE_FLAGS
                                                                     and not w.startswith("--"))]
        a, err = parse_setting(core + (["--state", o["--state"]] if "--state" in o else []))
        if p.check(a is not None, f"{label}: {err}"):
            p.check(norm(flags.core_options(a)) == norm(d.get("core_options")), f"{label}: core options "
                    f"{flags.words(flags.core_options(a))}, recorded {flags.words(d.get('core_options'))}")
            p.check(state_bits(a.state) == state_bits(d.get("state"), d.get("describe")),
                    f"{label}: state {a.state!r}, recorded {d.get('state')!r}")
        for flag, key in check_extra:
            p.check(o.get(flag) == (None if d.get(key) is None else str(d.get(key))),
                    f"{label}: {flag} {o.get(flag)!r}, recorded {key} {d.get(key)!r}")
        return d, o

    def record_memory_report_py(self, p, label, args, env):
        self.report(p, label, args, [("--train", "train"), ("--gemm", "gemm")])

    def record_probe_backward_py(self, p, label, args, env):
        d, o = self.report(p, label, args, [("--train", "train"), ("--gemm", "gemm"), ("--label", "label"),
                                            ("--batch-rows", "batch_rows")])
        if d is not None:
            p.check(str(d.get("wgrad", "")).endswith(f".{o.get('--wgrad-kind')}_proj.weight"),
                    f"{label}: --wgrad-kind {o.get('--wgrad-kind')}, recorded {d.get('wgrad')}")

    # ---- a whole piece -----------------------------------------------------------------------------------------
    def piece(self, name, recorded, runs):
        out = f"{self.out_base}/{name}"
        p = Piece(name, recorded, out, out[len("results/"):])
        work = "runs/precision_round/" + re.sub(r"[^A-Za-z0-9_-]", "_", out)
        p.check(self.is_tracked(recorded), f"recorded {recorded} is not committed")
        for n, text in enumerate(runs, 1):
            cmd = text.replace("{OUT}", out).replace("{PULL}", p.pull).replace("{WORK}", work)
            self.step(p, n, cmd)
        for kind, files, pattern in (("phase b", p.regressions, r"/regression-([^/]+)/results\.json"),
                                     ("phase c", p.check_files, r"/(check\.[^/]+\.json)"),
                                     ("phase t", p.tail_files, r"/(tail\.[^/]+\.json)")):
            if not files:
                continue
            recs = {m.group(1) for t in self.tracked if t.startswith(recorded + "/")
                    for m in [re.fullmatch(re.escape(recorded) + pattern, t)] if m}
            missing, extra = sorted(recs - set(files)), sorted(set(files) - recs)
            p.check(not missing and not extra, f"{kind}: recorded but not rerun {missing}; rerun but not "
                    f"recorded {extra}")
        if p.no_state:
            p.note(f"--state is not in the recorded args of regression {', '.join(p.no_state)} (the finetune.py of "
                   "then did not record it); their state is compared with describe()'s state_bits")
        for f, (label, text) in p.tail_files.items():
            rec = f"{recorded}/{f}"
            if rec in self.tracked:
                w = shlex.split(text)
                want = w[w.index("--fp-dtype") + 1] if "--fp-dtype" in w else "float64x"
                p.check(self.json(rec).get("fp_dtype") == want, f"{label}: {f}: float dtype {want}, recorded "
                        f"{self.json(rec).get('fp_dtype')}")
        return p


def main(argv):
    ap = argparse.ArgumentParser(description="Check a round manifest against its records and tools.")
    ap.add_argument("--manifest", default=str(ROOT / "tools" / "rounds" / "precision.txt"))
    ap.add_argument("--out", default="results/rev8", help="the round's OUT the placeholders are filled with")
    a = ap.parse_args(argv)
    try:
        pieces = parse_manifest(a.manifest)
    except ManifestError as e:
        print(f"check_manifest: {e}", file=sys.stderr)
        return 2
    c = Checker(a.manifest, a.out.rstrip("/"))
    total = failed = steps = 0
    for name, recorded, runs in pieces:
        p = c.piece(name, recorded, runs)
        total += p.checks
        failed += len(p.failures)
        steps += len(runs)
        for why in p.failures:
            print(f"FAIL {name}: {why}")
        for text in dict.fromkeys(p.notes):
            print(f"note {name}: {text}")
        if not p.failures:
            print(f"ok {name} ({p.checks} checks)")
    shown = Path(a.manifest).resolve()
    shown = shown.relative_to(ROOT) if shown.is_relative_to(ROOT) else shown
    where = f"{len(pieces)} pieces, {steps} steps of {shown}"
    if failed:
        print(f"check_manifest: {failed} of {total} failed ({where})")
        return 1
    print(f"check_manifest: all {total} passed ({where})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
