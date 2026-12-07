#!/usr/bin/env python3
"""Say exactly what a rerun round changed against the committed results it repeats, from the files alone.

  python3 -B tools/round_compare.py OUT [--manifest FILE] [--folder PIECE=DIR ...] [--json FILE] [--allow-missing]
  python3 -B tools/round_compare.py results/ROUND --folder PIECE=/elsewhere/PIECE --json /tmp/compare.json

Arguments:
  OUT                 a round of tools/precision_round.sh: OUT/PIECE for each piece of the manifest, compared with
                      the folder its "recorded:" line names (under results/ of the repo this tool lives in)
  --manifest FILE     the round's manifest (default tools/rounds/precision.txt); two pieces recording the same
                      folder collapse to the last one (readme_tables.round_pieces)
  --folder PIECE=DIR  read that piece from DIR instead of OUT/PIECE; repeatable
  --json FILE         also write the report as JSON to FILE (every difference group, not bounded); never under
                      the repo's results/, OUT or a --folder DIR
  --allow-missing     compare the pieces whose folders exist and name the others (default: refuse)
Paths are absolute or relative to the current folder.

What is compared: every *.json file under a piece's folder is paired with the file of the same relative path under
the recorded folder; files on one side only are listed. Each pair is walked together and every value classified:
- trained arms: a list under the key "runs" whose entries (on either side) hold "arms" is a training's runs,
  paired by "name" when the names are unique strings on both sides, else by position. Each arm NAME of
  runs[].arms is one unit: equal when every final hash (ARM_HASHES: sha256, sha256_master) recorded on both sides
  is equal, different when one of them differs, "without hash" when none is recorded on both sides; an arm or run
  on one side only is named. A run holding "error" on both sides with the same text is an equal refusal; refused
  on one side only, or with another text, it is a refusal not equal. The rest of each run and arm is walked below.
- identity values: a string that is a hex digest (HEX: 32 to 128 hex digits) on either side; equal or different.
- timings and memory are never compared. Rule (on the whole key name, the one place it is written):
      NOT_COMPARED = .*seconds.*|.*_per_second|timing_.*|(.*_)?(time|elapsed|duration)s?(_.*)?|peak_.*
                     |allocated|profiles?
  a key whose name matches is skipped with everything under it and its name counted, unless its value is a switch
  on both sides: true or false, or their text True/False/true/false (such as args.profile, compared as a value).
- integers: equal or different. Floats (a number that is a float on either side): exactly equal (NaN equals NaN)
  or different, with the relative difference |a-b|/max(|a|,|b|) (infinite when one side is not finite); the
  largest per piece is given with its key path.
- strings, booleans, nulls and two values of different types: equal or different. A string of the round that
  names the round's piece folder (from its last path part "results" on, e.g. results/ROUND/PIECE) is read with
  the recorded folder (e.g. results/RECORDED) in its place; strings equal only so are counted.
- structure: keys on one side only are counted per key name ("only in the round", "only in the record"); lists
  of another length are reported and compared up to the shorter.

Output: a markdown report on stdout: a table with a row per piece, then for each piece with a difference a list
bounded to 20 lines per kind ("and K more"), then the totals, one sentence each, then the key names not compared
(timings and memory) and the key names on one side only. --json FILE holds the same content. Hashes are shown as
their first 8 and last 6 hex digits, relative differences with two significant digits.
Exit status: 0 every file was read (differences do not change it); 1 a JSON file could not be read or parsed (named
on stderr and in the report; the rest is compared and the report written); 2 refused input, nothing written (OUT
not a folder, --folder not PIECE=DIR or naming a piece not in the manifest, the manifest unreadable or without
pieces, --json in a refused place, a piece folder of the round or of the record missing without --allow-missing:
the missing pieces are named).
"""
import argparse
import importlib.util
import json
import math
import os
import re
import sys
from collections import Counter
from itertools import zip_longest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tools" / "rounds" / "precision.txt"
_spec = importlib.util.spec_from_file_location("readme_tables", Path(__file__).resolve().parent / "readme_tables.py")
readme_tables = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(readme_tables)

ARM_HASHES = ("sha256", "sha256_master")
NOT_COMPARED = re.compile(r".*seconds.*|.*_per_second|timing_.*|(.*_)?(time|elapsed|duration)s?(_.*)?|peak_.*"
                          r"|allocated|profiles?")
HEX = re.compile(r"[0-9a-fA-F]{32,128}")
SWITCH_TEXT = ("True", "False", "true", "false")
BOUND = 20
KINDS = (("identity", "Identity values different"), ("integers", "Integers different"),
         ("floats", "Floats different"), ("other", "Strings, booleans, nulls or types different"),
         ("lists", "Lists of another length (round, record)"))
COUNTS = ("files_paired", "arms_equal", "arms_different", "arms_without_hash", "arms_one_side", "equal_refusals",
          "refusals_different", "identity_equal", "identity_different", "integers_equal", "integers_different",
          "floats_equal", "floats_different", "other_equal", "other_different", "equal_after_folder_name",
          "lists_other_length", "not_compared")
DIFFERENT = ("arms_different", "arms_without_hash", "arms_one_side", "refusals_different", "identity_different",
             "integers_different", "floats_different", "other_different", "lists_other_length")


class Refused(Exception):
    """Input the tool refuses: exit status 2, nothing written."""


def is_hex(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def is_switch(value):
    return isinstance(value, bool) or (isinstance(value, str) and value in SWITCH_TEXT)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def general(path):
    """The key path without list positions: runs[name=r1].history[3].moved -> runs[].history[].moved."""
    return re.sub(r"\[[^\]]*\]", "[]", path)


def trained(r, c):
    """Whether the lists r and c (under the key "runs") are a training's runs: an entry holds "arms"."""
    return (isinstance(r, list) and isinstance(c, list)
            and any(isinstance(e, dict) and "arms" in e for e in r + c))


def pair_runs(r, c):
    """[(path label, run name, run of the round or None, run of the record or None)]: by "name" when the names
    are unique strings on both sides (in the record's order, then the round's new ones), else by position."""
    def names(entries):
        got = [e.get("name") if isinstance(e, dict) else None for e in entries]
        return got if all(isinstance(n, str) for n in got) and len(set(got)) == len(got) else None
    nr, nc = names(r), names(c)
    if nr is not None and nc is not None:
        by_r, by_c = dict(zip(nr, r)), dict(zip(nc, c))
        return [(f"[name={n}]", n, by_r.get(n), by_c.get(n)) for n in nc + [n for n in nr if n not in by_c]]
    pairs = []
    for i, (x, y) in enumerate(zip_longest(r, c)):
        named = next((e.get("name") for e in (x, y) if isinstance(e, dict) and isinstance(e.get("name"), str)), None)
        pairs.append((f"[{i}]", named or f"#{i}", x, y))
    return pairs


class Piece:
    """The comparison of one piece: counts, difference groups, arm units and key names."""

    def __init__(self, name, round_folder, recorded):
        self.name, self.round_folder, self.recorded = name, round_folder, recorded
        self.n = dict.fromkeys(COUNTS, 0)
        self.only_r, self.only_c, self.unreadable = [], [], []
        self.arm_units = []
        self.groups = {kind: {} for kind, _ in KINDS}
        self.keys_r, self.keys_c, self.skipped = Counter(), Counter(), Counter()
        self.largest = None
        self.file = None
        self.folder_re = None
        parts = round_folder.parts
        at = [i for i, p in enumerate(parts) if p == "results"]
        if at and len(parts) - at[-1] >= 2 and "/".join(parts[at[-1]:]) != recorded:
            suffix = "/".join(parts[at[-1]:])
            self.folder_re = re.compile(r"(?<![A-Za-z0-9._-])" + re.escape(suffix) + r"(?![A-Za-z0-9._-])")

    def same_string(self, r, c):
        """Whether r (round) equals c (record), reading the round's piece folder as the recorded folder."""
        if r == c:
            return True
        if not (isinstance(r, str) and isinstance(c, str) and self.folder_re is not None):
            return False
        if self.folder_re.sub(lambda m: self.recorded, r) == c:
            self.n["equal_after_folder_name"] += 1
            return True
        return False

    def note(self, kind, path, r, c, rel=None):
        """One difference, grouped by (file, key path without list positions)."""
        key = (self.file, general(path))
        g = self.groups[kind].get(key)
        if g is None:
            g = self.groups[kind][key] = {"file": self.file, "path": key[1], "count": 0, "example": path,
                                          "round": shown(r), "record": shown(c)}
            if rel is not None:
                g["relative"] = rel
        g["count"] += 1
        if rel is not None and rel > g["relative"]:
            g.update(example=path, round=shown(r), record=shown(c), relative=rel)
        if rel is not None and (self.largest is None or rel > self.largest["relative"]):
            self.largest = {"file": self.file, "path": path, "relative": rel, "round": r, "record": c}

    def count(self, kind, equal, path, r, c):
        self.n[f"{kind}_{'equal' if equal else 'different'}"] += 1
        if not equal:
            self.note(kind, path, r, c)

    def unit(self, run, arm, why, r=None, c=None):
        """An arm or run not equal; r and c are the round's and the record's differing hashes or errors."""
        self.arm_units.append({"file": self.file, "run": run, "arm": arm, "why": why,
                               "round": r if isinstance(r, dict) else shown(r),
                               "record": c if isinstance(c, dict) else shown(c)})

    def compare(self, r, c, path):
        if is_hex(r) or is_hex(c):
            self.count("identity", r == c, path, r, c)
        elif isinstance(r, bool) or isinstance(c, bool):
            self.count("other", type(r) is type(c) and r == c, path, r, c)
        elif isinstance(r, int) and isinstance(c, int):
            self.count("integers", r == c, path, r, c)
        elif number(r) and number(c):
            self.floats(r, c, path)
        elif isinstance(r, dict) and isinstance(c, dict):
            self.walk(r, c, path)
        elif isinstance(r, list) and isinstance(c, list):
            if len(r) != len(c):
                self.n["lists_other_length"] += 1
                self.note("lists", path, len(r), len(c))
            for i, (x, y) in enumerate(zip(r, c)):
                self.compare(x, y, f"{path}[{i}]")
        elif isinstance(r, str) and isinstance(c, str):
            self.count("other", self.same_string(r, c), path, r, c)
        else:
            self.count("other", type(r) is type(c) and r == c, path, r, c)

    def floats(self, r, c, path):
        if r == c or (r != r and c != c):
            self.n["floats_equal"] += 1
            return
        self.n["floats_different"] += 1
        finite = math.isfinite(r) and math.isfinite(c)
        self.note("floats", path, r, c, abs(r - c) / max(abs(r), abs(c)) if finite else math.inf)

    def walk(self, r, c, path, skip=()):
        """Two dicts: keys on one side counted by name, the keys of both compared (none of `skip`)."""
        self.keys_r.update(k for k in r if k not in c and k not in skip)
        self.keys_c.update(k for k in c if k not in r and k not in skip)
        for key in r:
            if key not in c or key in skip:
                continue
            switch = is_switch(r[key]) and is_switch(c[key])
            if NOT_COMPARED.fullmatch(key) and not switch:
                self.skipped[key] += 1
                self.n["not_compared"] += 1
                continue
            sub = f"{path}.{key}" if path else key
            if key == "runs" and trained(r[key], c[key]):
                self.runs(r[key], c[key], sub)
            else:
                self.compare(r[key], c[key], sub)

    def runs(self, r, c, path):
        for label, name, run_r, run_c in pair_runs(r, c):
            sub = path + label
            if run_r is None or run_c is None:
                side = "round" if run_c is None else "record"
                run = run_r if run_c is None else run_c
                arms = run.get("arms") if isinstance(run, dict) else None
                for arm in (arms if isinstance(arms, dict) and arms else [None]):
                    self.n["arms_one_side"] += 1
                    self.unit(name, arm, f"run only in the {side}")
                continue
            if not (isinstance(run_r, dict) and isinstance(run_c, dict)):
                self.compare(run_r, run_c, sub)
                continue
            err_r, err_c = run_r.get("error"), run_c.get("error")
            if err_r or err_c:
                if err_r and err_c and self.same_string(err_r, err_c):
                    self.n["equal_refusals"] += 1
                else:
                    self.n["refusals_different"] += 1
                    side = "round" if err_r else "record"
                    self.unit(name, None, "another error" if err_r and err_c else f"refused in the {side} only",
                              err_r, err_c)
                self.walk(run_r, run_c, sub, skip=("arms", "error"))
                continue
            arms_r, arms_c = run_r.get("arms", {}), run_c.get("arms", {})
            if not (isinstance(arms_r, dict) and isinstance(arms_c, dict)):
                self.walk(run_r, run_c, sub, skip=("error",))
                continue
            for arm in list(arms_c) + [a for a in arms_r if a not in arms_c]:
                if arm not in arms_r or arm not in arms_c:
                    self.n["arms_one_side"] += 1
                    self.unit(name, arm, f"only in the {'round' if arm in arms_r else 'record'}")
                else:
                    self.arm(name, arm, arms_r[arm], arms_c[arm], f"{sub}.arms.{arm}")
            self.walk(run_r, run_c, sub, skip=("arms", "error"))

    def arm(self, run, arm, r, c, path):
        if not (isinstance(r, dict) and isinstance(c, dict)):
            self.n["arms_without_hash"] += 1
            self.unit(run, arm, "no final hash recorded on both sides")
            self.compare(r, c, path)
            return
        self.keys_r.update(k for k in ARM_HASHES if k in r and k not in c)
        self.keys_c.update(k for k in ARM_HASHES if k in c and k not in r)
        common = [k for k in ARM_HASHES if k in r and k in c]
        differ = [k for k in common if r[k] != c[k]]
        if not common:
            self.n["arms_without_hash"] += 1
            self.unit(run, arm, "no final hash recorded on both sides")
        elif differ:
            self.n["arms_different"] += 1
            self.unit(run, arm, f"{', '.join(differ)} {'differs' if len(differ) == 1 else 'differ'}",
                      {k: r[k] for k in differ}, {k: c[k] for k in differ})
        else:
            self.n["arms_equal"] += 1
        self.walk(r, c, path, skip=ARM_HASHES)

    def result(self):
        groups = {kind: sorted(g.values(), key=lambda g: (g["file"], g["path"])) for kind, g in self.groups.items()}
        largest = None
        if self.largest:
            largest = dict(self.largest, round=shown(self.largest["round"]), record=shown(self.largest["record"]))
        return {"piece": self.name, "round_folder": str(self.round_folder), "recorded_folder": self.recorded,
                **self.n, "only_in_round": self.only_r, "only_in_record": self.only_c,
                "unreadable": self.unreadable, "arm_differences": self.arm_units, "largest_relative": largest,
                "groups": groups, "keys_only_in_round": dict(sorted(self.keys_r.items())),
                "keys_only_in_record": dict(sorted(self.keys_c.items())),
                "not_compared_keys": dict(sorted(self.skipped.items()))}


def shown(value):
    """A value as the report keeps it: containers and long strings cut to 200 characters."""
    if isinstance(value, (dict, list)):
        text = json.dumps(plain(value))
        return text if len(text) <= 200 else text[:200] + "…"
    if isinstance(value, str) and len(value) > 200:
        return value[:200] + "…"
    return value


def plain(value):
    """value with every non-finite float as a string, so that the JSON is strict."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [plain(v) for v in value]
    return value


def json_files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.json") if p.is_file())


def load(path):
    """(True, the parsed file) or (False, why it could not be read)."""
    try:
        return True, json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


def compare_piece(name, round_folder, recorded):
    piece = Piece(name, round_folder, recorded)
    record_folder = ROOT / recorded
    files_r, files_c = json_files(round_folder), json_files(record_folder)
    only_r = sorted(set(files_r) - set(files_c))
    piece.only_r, piece.only_c = only_r, sorted(set(files_c) - set(files_r))
    for rel in sorted(set(files_r) & set(files_c)):
        piece.n["files_paired"] += 1
        loaded = [load(folder / rel) for folder in (round_folder, record_folder)]
        bad = [str(folder / rel) for folder, (ok, _) in zip((round_folder, record_folder), loaded) if not ok]
        for path, (ok, why) in zip((round_folder / rel, record_folder / rel), loaded):
            if not ok:
                print(f"round_compare: cannot read {path}: {why}", file=sys.stderr)
        if bad:
            piece.unreadable.extend(bad)
            continue
        piece.file = rel
        piece.compare(loaded[0][1], loaded[1][1], "")
    return piece.result()


def parse(argv):
    ap = argparse.ArgumentParser(description="What a rerun round changed against the recorded results.")
    ap.add_argument("out", metavar="OUT")
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--folder", action="append", default=[], metavar="PIECE=DIR")
    ap.add_argument("--json", metavar="FILE")
    ap.add_argument("--allow-missing", action="store_true")
    return ap.parse_args(argv)


def plan(args):
    """([(piece, round folder, recorded folder under the repo)], [missing pieces with why], JSON path or None)."""
    try:
        recorded = readme_tables.round_pieces(args.manifest)
    except (OSError, UnicodeDecodeError) as exc:
        raise Refused(f"cannot read the manifest {args.manifest}: {exc}")
    if not recorded:
        raise Refused(f"the manifest {args.manifest} holds no piece with a recorded: line")
    order = [(piece, f"results/{rec}") for rec, piece in recorded.items()]
    out = Path(args.out)
    if not out.is_dir():
        raise Refused(f"OUT {args.out} is not a folder")
    folders = {}
    for given in args.folder:
        piece, sep, folder = given.partition("=")
        if not sep or not piece or not folder:
            raise Refused(f"--folder {given!r} is not PIECE=DIR")
        if piece not in dict(order):
            raise Refused(f"--folder {given!r}: the manifest has no piece {piece!r}")
        folders[piece] = Path(folder).resolve()
    rows, missing = [], []
    for piece, rec in order:
        folder = folders.get(piece, (out / piece).resolve())
        if not folder.is_dir():
            missing.append((piece, f"no round folder {folder}"))
        elif not (ROOT / rec).is_dir():
            missing.append((piece, f"no recorded folder {rec}"))
        else:
            rows.append((piece, folder, rec))
    target = None
    if args.json:
        target = Path(args.json).resolve()
        for place in [ROOT / "results", out.resolve(), *folders.values()]:
            if target == place.resolve() or target.is_relative_to(place.resolve()):
                raise Refused(f"--json {args.json} is under {place}, which this tool only reads")
        if not target.parent.is_dir():
            raise Refused(f"--json {args.json}: no folder {target.parent}")
    if missing and not args.allow_missing:
        raise Refused("missing piece folder(s): " + "; ".join(f"{p} ({why})" for p, why in missing)
                      + "; --allow-missing compares the rest")
    return rows, missing, target


def totals(pieces):
    t = {key: sum(p[key] for p in pieces) for key in COUNTS}
    t["pieces_compared"] = len(pieces)
    t["only_in_round"] = sum(len(p["only_in_round"]) for p in pieces)
    t["only_in_record"] = sum(len(p["only_in_record"]) for p in pieces)
    t["unreadable"] = sum(len(p["unreadable"]) for p in pieces)
    big = [dict(p["largest_relative"], piece=p["piece"]) for p in pieces if p["largest_relative"]]
    t["largest_relative"] = max(big, key=lambda b: b["relative"]) if big else None
    return t


def merged(pieces, key):
    c = Counter()
    for p in pieces:
        c.update(p[key])
    return dict(sorted(c.items()))


def rel_text(rel):
    return "inf" if not math.isfinite(rel) else readme_tables.sci(rel)


def value_text(v):
    if is_hex(v):
        return f"{v[:8]}…{v[-6:]}"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {value_text(x)}" for k, x in v.items()) + "}"
    text = v if isinstance(v, str) and v.startswith(("{", "[")) else json.dumps(v)
    return text if len(text) <= 80 else text[:80] + "…"


def plural(n, word):
    return word if n == 1 else word + "s"


def bounded(lines, bound=BOUND):
    return lines[:bound] + ([f"  - and {len(lines) - bound} more"] if len(lines) > bound else [])


def names(counter):
    return ", ".join(f"`{k}` ({n})" for k, n in counter.items()) or "none"


def unit_text(u, piece=None):
    where = f"{piece} " if piece else ""
    arm = f" arm {u['arm']}" if u["arm"] is not None else ""
    vals = f": {value_text(u['round'])} in the round, {value_text(u['record'])} in the record" \
        if u["round"] is not None or u["record"] is not None else ""
    return f"{where}{u['file']} run {u['run']}{arm}: {u['why']}{vals}"


def markdown(data):
    pieces, t = data["pieces"], data["totals"]
    lines = ["# Round compared with the record", "",
             f"Round: {data['round']}. Manifest: {data['manifest']}. "
             f"Pieces compared: {t['pieces_compared']} of {t['pieces_compared'] + len(data['missing'])}."]
    if data["missing"]:
        lines[-1] += f" Missing: {', '.join(data['missing'])} ({'; '.join(data['missing_why'])})."
    if data["folders"]:
        lines.append("Read from another folder: " + ", ".join(f"{k}={v}" for k, v in data["folders"].items()) + ".")
    lines += ["", "| piece | recorded | files paired | only in round / record | arms equal | arms different "
              "| equal refusals | refusals not equal | identity equal | identity different | integers different "
              "| floats different (largest relative) | strings, booleans, nulls different | lists of another length |",
              "|---|---|" + "---:|" * 12]
    for p in pieces:
        fl = str(p["floats_different"])
        if p["largest_relative"]:
            fl += f" ({rel_text(p['largest_relative']['relative'])})"
        lines.append(f"| {p['piece']} | {p['recorded_folder']} | {p['files_paired']} | {len(p['only_in_round'])} / "
                     f"{len(p['only_in_record'])} | {p['arms_equal']} | {p['arms_different']} | {p['equal_refusals']} "
                     f"| {p['refusals_different']} | {p['identity_equal']} | {p['identity_different']} | "
                     f"{p['integers_different']} | {fl} | {p['other_different']} | {p['lists_other_length']} |")
    for p in pieces:
        part = []
        if p["unreadable"]:
            part.append("- Unreadable: " + ", ".join(p["unreadable"]))
        if p["arm_differences"]:
            part += ["- Trained arms and runs not equal:"] + bounded([f"  - {unit_text(u)}"
                                                                     for u in p["arm_differences"]])
        for kind, title in KINDS:
            got = []
            for g in p["groups"][kind]:
                info = [f"{g['count']} values"] if g["count"] > 1 else []
                if kind == "floats":
                    info.append(f"largest relative {rel_text(g['relative'])}")
                paren = f" ({', '.join(info)})" if info else ""
                at = f"`{g['example']}` " if g["example"] != g["path"] else ""
                got.append(f"  - {g['file']} `{g['path']}`{paren}: {at}{value_text(g['round'])} in the round, "
                           f"{value_text(g['record'])} in the record")
            if got:
                part += [f"- {title}:"] + bounded(got)
        for key, title in (("only_in_round", "Files only in the round"), ("only_in_record",
                                                                           "Files only in the record")):
            if p[key]:
                part.append(f"- {title}: " + ", ".join(p[key][:BOUND])
                            + (f" and {len(p[key]) - BOUND} more" if len(p[key]) > BOUND else ""))
        for key, title in (("keys_only_in_round", "Keys only in the round"), ("keys_only_in_record",
                                                                              "Keys only in the record")):
            if p[key]:
                items = list(p[key].items())
                part.append(f"- {title}: " + names(dict(items[:BOUND]))
                            + (f" and {len(items) - BOUND} more" if len(items) > BOUND else ""))
        if part:
            lines += ["", f"## {p['piece']} ({p['recorded_folder']})", ""] + part
    lines += ["", "## Totals", ""] + [f"- {s}" for s in sentences(data)]
    lines += ["", "## Not compared: timings and memory", "", names(data["not_compared"]),
              "", "## Keys on one side only", "", f"Only in the round: {names(data['keys_only_in_round'])}.",
              f"Only in the record: {names(data['keys_only_in_record'])}."]
    return "\n".join(lines) + "\n"


def sentences(data):
    t, pieces = data["totals"], data["pieces"]
    s = [f"Pieces: {t['pieces_compared']} compared" + (f", missing: {', '.join(data['missing'])}."
                                                       if data["missing"] else ", none missing."),
         f"Files: {t['files_paired']} paired, {t['only_in_round']} only in the round, {t['only_in_record']} only "
         f"in the record, {t['unreadable']} unreadable."]
    n = t["arms_equal"] + t["arms_different"]
    diff = [unit_text(u, p["piece"]) for p in pieces for u in p["arm_differences"]
            if u["why"].endswith(("differs", "differ"))]
    more = f"; and {len(diff) - BOUND} more" if len(diff) > BOUND else ""
    named = f" ({'; '.join(diff[:BOUND])}{more})" if diff else ""
    s.append(f"Trained arms: of {n} trained {plural(n, 'arm')} with a recorded counterpart, {t['arms_equal']} "
             f"{'trains' if t['arms_equal'] == 1 else 'train'} to the recorded SHA-256 and {t['arms_different']} "
             f"{'does' if t['arms_different'] == 1 else 'do'} not{named}; {t['equal_refusals']} "
             f"{plural(t['equal_refusals'], 'run')} refused on both sides with the same error, "
             f"{t['refusals_different']} refused on one side only or with another error; {t['arms_without_hash']} "
             f"{plural(t['arms_without_hash'], 'arm')} without a final hash recorded on both sides; "
             f"{t['arms_one_side']} {plural(t['arms_one_side'], 'arm')} or runs on one side only.")
    s.append(f"Identity values (hex digests outside the arms' final hashes): {t['identity_equal']} equal, "
             f"{t['identity_different']} different.")
    s.append(f"Integers: {t['integers_equal']} equal, {t['integers_different']} different.")
    big = t["largest_relative"]
    s.append(f"Floats: {t['floats_equal']} exactly equal, {t['floats_different']} different"
             + (f"; the largest relative difference {rel_text(big['relative'])} ({big['piece']}, {big['file']}, "
                f"`{big['path']}`)." if big else "."))
    s.append(f"Strings, booleans, nulls and values of two types: {t['other_equal']} equal "
             f"({t['equal_after_folder_name']} of them by reading the round's folder as the recorded one), "
             f"{t['other_different']} different.")
    s.append(f"Lists of another length: {t['lists_other_length']} (compared up to the shorter).")
    s.append(f"Not compared (timings and memory): {t['not_compared']} values under {len(data['not_compared'])} key "
             f"names, listed below.")
    s.append(f"Keys on one side only: {len(data['keys_only_in_round'])} key names only in the round "
             f"({sum(data['keys_only_in_round'].values())} times), {len(data['keys_only_in_record'])} only in the "
             f"record ({sum(data['keys_only_in_record'].values())} times), listed below.")
    return s


def main(argv=None):
    args = parse(argv)
    try:
        rows, missing, target = plan(args)
    except Refused as exc:
        print(f"round_compare: {exc}", file=sys.stderr)
        return 2
    pieces = [compare_piece(piece, folder, rec) for piece, folder, rec in rows]
    data = {"round": str(Path(args.out).resolve()), "manifest": args.manifest,
            "folders": {g.partition("=")[0]: str(Path(g.partition("=")[2]).resolve()) for g in args.folder},
            "missing": [p for p, _ in missing], "missing_why": [f"{p}: {why}" for p, why in missing],
            "pieces": pieces, "totals": totals(pieces), "not_compared": merged(pieces, "not_compared_keys"),
            "keys_only_in_round": merged(pieces, "keys_only_in_round"),
            "keys_only_in_record": merged(pieces, "keys_only_in_record"),
            "unreadable": [u for p in pieces for u in p["unreadable"]]}
    sys.stdout.write(markdown(data))
    if target is not None:
        new = target.with_name(target.name + ".new")
        new.write_text(json.dumps(plain(data), indent=1) + "\n", encoding="utf-8")
        os.replace(new, target)
    return 1 if data["unreadable"] else 0


if __name__ == "__main__":
    sys.exit(main())
