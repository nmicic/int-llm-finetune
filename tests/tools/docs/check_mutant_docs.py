"""Checks what the tracked files outside results/ say about tests/standin/check_mutants.py: how many mutations it
has and how long it takes.

  python3 -B tests/tools/docs/check_mutant_docs.py [--repo DIR]

--repo DIR: the git checkout read (default this one); its working tree is read.
Rule: N is the number of entries of MUTANTS in tests/standin/check_mutants.py (read with ast, not run). S is the
time of the last run that tests/standin/README.md records ("check_mutants: N mutation(s), N caught; all caught,
Ss"); M is S in minutes, rounded to the nearest. In every tracked file outside results/ that names check_mutants
(but this one, whose self-test holds wrong statements on purpose), the text after each mention, up to the next
"check_" (another check) or 600 characters, is read with the lines joined (leading white space and # removed, so
that a sentence may wrap). A number is digits, a word from zero to twenty in any case, or "a dozen". Read are:
  - the first duration in minutes, a number then "min", "minute" or "minutes" after a blank or a hyphen ("9 min",
    "about nine minutes", "a nine-minute run"): it must be M;
  - the first duration in seconds, digits then "s" with or without a blank ("519 s", "519s"): it must be S;
  - every count, a number then up to two words (not "of") then "mutations", "mutants", "mutation(s)" or "textual
    changes" ("15 mutants", "Fifteen core mutations", "fifteen single textual changes"): it must be N.
A mention with none of these is not a statement and is not counted. Other phrasings ("a quarter of an hour", "the
mutations, fifteen of them", number words above twenty) are not read. First a self-test on invented texts: each
phrasing above, right and wrong, must come out as stated, so that the check can fail.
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
NUMBER = r"(\d+|a dozen|" + "|".join(WORDS) + r")"
DURATION = re.compile(r"(?i)\b" + NUMBER + r"[ -](?:min|minutes?)\b")
SECONDS = re.compile(r"\b(\d+) ?s\b")
COUNT = re.compile(r"(?i)\b" + NUMBER + r" (?:(?!of\b)[a-z-]+ ){0,2}"
                   r"(?:mutations\b|mutants\b|mutation\(s\)|textual changes\b)")
WINDOW = 600
SELF = "tests/tools/docs/check_mutant_docs.py"


class Refused(Exception):
    pass


def value(word):
    return int(word) if word.isdigit() else 12 if word.lower() == "a dozen" else WORDS.index(word.lower())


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


def statements(text, n, minutes, seconds):
    """[(line, text, why or None)] for each statement of a duration or a count after a mention of check_mutants in
    text, in the order of the text; line is where the statement begins."""
    flat, starts = joined(text)
    out = []
    for m in re.finditer(r"check_mutants", flat):
        rest = flat[m.end():m.end() + WINDOW]
        other = rest.find("check_")
        window = rest if other < 0 else rest[:other]
        found = []
        d = DURATION.search(window)
        if d:
            found.append((d, value(d.group(1)) == minutes, f"the last run took about {minutes} minutes"))
        s = SECONDS.search(window)
        if s:
            found.append((s, int(s.group(1)) == seconds, f"the last run took {seconds} s"))
        for c in COUNT.finditer(window):
            found.append((c, value(c.group(1)) == n, f"check_mutants.py has {n} mutations"))
        for x, agrees, why in sorted(found, key=lambda f: f[0].start()):
            out.append((bisect.bisect_right(starts, m.end() + x.start()), x.group(0), None if agrees else why))
    return out


def self_test():
    """Each phrasing on invented texts, against 15 mutations and a last run of 519 s (9 minutes): CASES gives each
    text and, in the order the statements appear, which agree (True) and which do not. Returns the texts that came
    out otherwise (empty when the rule holds)."""
    wrong = []
    for text, want in SELF_TEST:
        text = text.replace("HARNESS", "check_" + "mutants.py")
        got = [(line, why is None) for line, _, why in statements(text, 15, 9, 519)]
        if got != want:
            wrong.append(text.replace("\n", " / "))
    return wrong


# The self-test's texts (HARNESS stands for the harness's name) and their statements: (line, agrees).
SELF_TEST = [
    ("HARNESS (12 mutants)", [(1, False)]),
    ("HARNESS (15 mutants)", [(1, True)]),
    ("HARNESS: Twelve core mutations", [(1, False)]),
    ("HARNESS: a dozen mutations", [(1, False)]),
    ("HARNESS: fifteen single\n#   textual changes, about\n# nine minutes", [(1, True), (3, True)]),
    ("HARNESS, a nine-minute run", [(1, True)]),
    ("HARNESS, a seven-minute run", [(1, False)]),
    ("HARNESS # about 7 minutes (519 s)", [(1, False), (1, True)]),
    ("HARNESS # 9 min (419 s)", [(1, True), (1, False)]),
    ("HARNESS: 15 mutation(s), 15 caught; all caught, 519s", [(1, True), (1, True)]),
    ("HARNESS: one of the mutations, and check_units.py, 3 mutations, 2 min", []),
]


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
    wrong = self_test()
    if wrong:
        print(f"check_mutant_docs: the self-test on invented texts failed: {'; '.join(wrong)}")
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
        if f.startswith("results/") or f == SELF:   # this file: its self-test texts are wrong on purpose
            continue
        try:
            text = (a.repo / f).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if "check_mutants" not in text:
            continue
        for line, said, why in statements(text, n, minutes, seconds):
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
