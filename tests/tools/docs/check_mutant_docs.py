"""Checks what the tracked files outside results/ say about tests/standin/check_mutants.py: how many mutations it
has and how long it takes.

  python3 -B tests/tools/docs/check_mutant_docs.py [--repo DIR]

--repo DIR: the git checkout read (default this one); its working tree is read.
Rule: N is the number of entries of MUTANTS in tests/standin/check_mutants.py (read with ast, not run). S is the
time of the last run that tests/standin/README.md records ("check_mutants: N mutation(s), N caught; all caught,
Ss"); M is S in minutes, rounded to the nearest. In every tracked file outside results/ that names check_mutants,
the text after each mention, up to the next "check_" (another check) or 600 characters, is read with the lines
joined (leading white space and # removed, so that a sentence may wrap): its first duration ("N min", "about
seven minutes", in digits or words) must be M, and every count before "mutations", "mutation(s)" or "single
textual changes" must be N. A mention with neither is not a statement and is not counted. First a self-test on
an invented text: a wrong count and a wrong duration must be found, so that the check can fail.
Output: "FAIL FILE:LINE: TEXT: why" per wrong statement (LINE: where it begins); the last line
"check_mutant_docs: all K statements agree (N mutations; last run S s, about M minutes)" or
"check_mutant_docs: B of K statements disagree".
Exit status: 0 every statement agrees; 1 one does not, or the self-test failed; 2 DIR is not a git checkout, or
MUTANTS or the recorded last run cannot be read.
"""
import argparse
import ast
import bisect
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
HARNESS = "tests/standin/check_mutants.py"
README = "tests/standin/README.md"
LAST_RUN = re.compile(r"check_mutants: (\d+) mutation\(s\), (\d+) caught; all caught, (\d+)s")
WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen twenty").split()
NUMBER = r"(\d+|" + "|".join(WORDS) + r")"
DURATION = re.compile(r"(?i)\b(?:about )?" + NUMBER + r" (?:min|minutes)\b")
COUNT = re.compile(r"(?i)\b" + NUMBER + r" (?:mutations\b|mutation\(s\)|single textual changes\b)")
WINDOW = 600


class Refused(Exception):
    pass


def value(word):
    return int(word) if word.isdigit() else WORDS.index(word.lower())


def joined(text):
    """The text with its lines joined by one space (each without leading white space and #), and the offset in
    it where each line starts."""
    parts, starts, at = [], [], 0
    for line in text.splitlines():
        line = re.sub(r"^\s*#*\s*", "", line)
        starts.append(at)
        parts.append(line)
        at += len(line) + 1
    return " ".join(parts), starts


def statements(text, n, minutes):
    """[(line, text, why or None)] for each statement of a duration or a count after a mention of check_mutants in
    text; line is where the statement begins."""
    flat, starts = joined(text)
    out = []
    for m in re.finditer(r"check_mutants", flat):
        rest = flat[m.end():m.end() + WINDOW]
        other = rest.find("check_")
        window = rest if other < 0 else rest[:other]
        d = DURATION.search(window)
        if d:
            why = None if value(d.group(1)) == minutes else f"the last run took about {minutes} minutes"
            out.append((bisect.bisect_right(starts, m.end() + d.start()), d.group(0), why))
        for c in COUNT.finditer(window):
            why = None if value(c.group(1)) == n else f"check_mutants.py has {n} mutations"
            out.append((bisect.bisect_right(starts, m.end() + c.start()), c.group(0), why))
    return out


def self_test():
    text = ("Run `check_mutants.py` (twelve mutations, about 7 minutes).\n# check_mutants.py: fifteen single\n"
            "#   textual changes, about\n# nine minutes. check_mutants.py # 9 min; and check_units.py, 3 mutations")
    found = [(line, why is None) for line, _, why in statements(text, 15, 9)]
    return found == [(1, False), (1, False), (3, True), (2, True), (4, True)]


def mutants(path):
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, SyntaxError) as e:
        raise Refused(f"{path}: {e}") from None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MUTANTS" for t in node.targets):
            if isinstance(node.value, ast.List):
                return len(node.value.elts)
    raise Refused(f"{path}: no MUTANTS = [...] at the top level")


def last_run(path):
    try:
        found = LAST_RUN.findall(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as e:
        raise Refused(f"{path}: {e}") from None
    if len(found) != 1:
        raise Refused(f"{path}: {len(found)} recorded last runs ('check_mutants: N mutation(s), ...'), not one")
    return int(found[0][0]), int(found[0][2])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", type=Path, default=REPO)
    a = p.parse_args(argv)
    if not self_test():
        print("check_mutant_docs: the self-test on an invented text failed (a wrong statement was not found)")
        return 1
    try:
        files = subprocess.run(["git", "-C", str(a.repo), "ls-files", "-z"], capture_output=True, check=True,
                               text=True).stdout.split("\0")
        n = mutants(a.repo / HARNESS)
        ran, seconds = last_run(a.repo / README)
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"check_mutant_docs: {a.repo} is not a git checkout: {e}", file=sys.stderr)
        return 2
    except Refused as e:
        print(f"check_mutant_docs: {e}", file=sys.stderr)
        return 2
    minutes = int(seconds / 60 + 0.5)
    bad, k = [], 0
    if ran != n:
        bad.append(f"FAIL {README}: the last run recorded has {ran} mutations: check_mutants.py has {n}")
    for f in sorted(filter(None, files)):
        if f.startswith("results/"):
            continue
        try:
            text = (a.repo / f).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if "check_mutants" not in text:
            continue
        for line, said, why in statements(text, n, minutes):
            k += 1
            if why:
                bad.append(f"FAIL {f}:{line}: '{said}': {why}")
    for b in bad:
        print(b)
    if bad:
        print(f"check_mutant_docs: {len(bad)} of {k + (ran != n)} statements disagree")
        return 1
    print(f"check_mutant_docs: all {k} statements agree ({n} mutations; last run {seconds} s, about {minutes} "
          "minutes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
