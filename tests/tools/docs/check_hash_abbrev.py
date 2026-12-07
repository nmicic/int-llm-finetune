"""Checks every abbreviated SHA-256 in the tracked files outside results/ against the full hashes recorded in the
tracked files under results/.

  python3 -B tests/tools/docs/check_hash_abbrev.py [--repo DIR]

--repo DIR: the git checkout read (default this one); its working tree is read, results/ only for the hashes.
An abbreviation is a HEAD of 6 or more hex digits (either case), an ellipsis ("…" or two or more dots) with blanks
or a hyphen around it or none, then an optional TAIL: the characters (letters, digits, "_", "-") that follow the
ellipsis directly, or after blanks a word that holds a digit (so "HEAD... is the" has no tail). HEAD-TAIL, a hyphen
in place of the ellipsis, is one too when HEAD begins a recorded hash. An abbreviation fails when:
  - HEAD or TAIL holds an upper-case letter, a hyphen stands next to the ellipsis or in place of it;
  - TAIL is not 4 or more lower-case hex digits (a letter O or l for 0 or 1, three digits, a hyphen inside);
  - no recorded hash begins with HEAD and ends with TAIL (or, without a tail, begins with HEAD), unless the file
    and the abbreviation as written are in ALLOW below, with the reason.
Not checked: a bare HEAD without an ellipsis (a commit, a prefix in a table; the README's tables are regenerated
from results/ by tools/readme_tables.py and checked there) and HEAD-TAIL whose head begins no recorded hash. A file
that is not UTF-8 text is skipped. First a self-test: each form above on an invented hash must pass or fail as
stated, so that the check can fail.
Output: "FAIL FILE:LINE: ABBREV: why"; the last line "check_hash_abbrev: all N abbreviations name a recorded hash
(in F files; A allowed)" or "check_hash_abbrev: B of N abbreviations fail".
Exit status: 0 every abbreviation passed; 1 one failed, or the self-test failed; 2 DIR is not a git checkout or
holds no hash under results/.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
FULL = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
# HEAD, an ellipsis with blanks or a hyphen before it, then a TAIL right after it or a word with a digit after blanks
ABBREV = re.compile(r"(?<![\w.-])([0-9A-Fa-f]{6,64})([ \t]*-?(?:…|\.{2,}))(?:([\w-]+)|[ \t]+([\w-]*\d[\w-]*)|[ \t]*)")
# HEAD-TAIL: a hyphen in place of the ellipsis (checked only when HEAD begins a recorded hash)
HYPHEN = re.compile(r"(?<![\w.-])([0-9A-Fa-f]{6,64})-([0-9A-Za-z]{3,64})(?![\w-])")
TAIL = re.compile(r"[0-9a-f]{4,64}")
# Abbreviations whose head begins no recorded hash, allowed in one file: (file, abbreviation as written): reason.
# The texts are written in two pieces, so that this file does not hold them as abbreviations.
ALLOW = {
    ("README.md", "b48d44cd" "..."): "finetune.py at commits 9488024 and 30dd480 (git show C:finetune.py | shasum "
                                     "-a 256); no record under results/ holds the hash of finetune.py",
    ("README.md", "c8f21c6e" "..."): "finetune.py at commit e8827ce, as above",
}


def problems(texts, known, allow=ALLOW):
    """[(file, line, abbreviation, why)], the number of abbreviations and the number allowed, for texts
    {file: text} against the set of full hashes known."""
    bad, n, allowed = [], 0, 0
    for name, text in texts.items():
        for i, line in enumerate(text.splitlines(), 1):
            found = [(m.group(0).rstrip(" \t"), m.group(1), m.group(2), m.group(3) or m.group(4) or "")
                     for m in ABBREV.finditer(line)]
            found += [(m.group(0), m.group(1), "-", m.group(2)) for m in HYPHEN.finditer(line)
                      if any(h.startswith(m.group(1).lower()) for h in known)]
            for abbrev, head, sep, tail in found:
                n += 1
                begin = sorted(h for h in known if h.startswith(head))
                why = None
                if head != head.lower() or tail != tail.lower():
                    why = "upper case: the recorded hashes are lower-case hex"
                elif sep == "-":
                    why = "a hyphen in place of the ellipsis"
                elif "-" in sep:
                    why = "a hyphen before the ellipsis"
                elif tail and not TAIL.fullmatch(tail):
                    why = f"the tail {tail} is not 4 or more lower-case hex digits"
                elif not begin and (name, abbrev) in allow:
                    allowed += 1
                elif not begin:
                    why = f"no recorded hash begins with {head} (and the file and text are not in ALLOW)"
                elif not any(h.endswith(tail) for h in begin):
                    why = f"the recorded hash that begins with {head} is " + \
                          ", ".join(f"{head}…{h[-len(tail):]}" for h in begin)
                if why:
                    bad.append((name, i, abbrev, why))
    return bad, n, allowed


def self_test():
    """Each form on an invented hash h (head H, tail T) and an unknown head U: the texts named ok-* must pass and
    those named bad-* fail. Returns the names that did otherwise (empty when the rule holds)."""
    h = "c0ffee42" + "0123456789" * 5 + "be1f03"
    H, T, U = h[:8], h[-6:], "d" * 8
    texts = {
        "ok-ellipsis": f"`{H}…{T}`", "ok-three-dots": f"{H}...{T}", "ok-two-dots": f"{H}..{T}",
        "ok-blanks": f"{H} … {T}", "ok-prefix": f"({H}…), {H}... is the hash", "ok-allowed": f"`{U}...`",
        "ok-not-abbrev": f"{h[:12]}, the commit c0554eb and {U}-{T}",
        "bad-tail": f"{H}…f{T}", "bad-O": H + "…" + T.replace("0", "O"), "bad-l": H + "…" + T.replace("1", "l"),
        "bad-3-digits": f"{H}…{T[-3:]}", "bad-two-dots": f"{H}..{T[:-1]}4", "bad-upper": f"{H.upper()}…{T.upper()}",
        "bad-upper-tail": f"{H}…{T.upper()}", "bad-blanks": f"{H} … {T[:-1]}4",
        "bad-hyphen-tail": f"{H}…{T[:2]}-{T[2:]}", "bad-hyphen-after": f"{H}…-{T}",
        "bad-hyphen-before": f"{H}-…{T}", "bad-hyphen-instead": f"{H}-{T}",
        "bad-unknown": f"{U}…{T}", "bad-unknown-elsewhere": f"`{U}...`",
    }
    bad, _, _ = problems(texts, {h}, {("ok-allowed", U + "..."): "an allowed text"})
    flagged = {b[0] for b in bad}
    return sorted(name for name in texts if (name in flagged) != name.startswith("bad-"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", type=Path, default=REPO)
    a = p.parse_args(argv)
    wrong = self_test()
    if wrong:
        print(f"check_hash_abbrev: the self-test on invented hashes failed: {', '.join(wrong)}")
        return 1
    try:
        files = subprocess.run(["git", "-C", str(a.repo), "ls-files", "-z"], capture_output=True, check=True,
                               text=True).stdout.split("\0")
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"check_hash_abbrev: {a.repo} is not a git checkout: {e}", file=sys.stderr)
        return 2
    known, texts = set(), {}
    for f in filter(None, files):
        path = a.repo / f
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if f.startswith("results/"):
            known.update(FULL.findall(text))
        else:
            texts[f] = text
    if not known:
        print(f"check_hash_abbrev: no full SHA-256 in the tracked files under {a.repo / 'results'}", file=sys.stderr)
        return 2
    bad, n, allowed = problems(texts, known)
    for name, line, abbrev, why in bad:
        print(f"FAIL {name}:{line}: {abbrev}: {why}")
    if bad:
        print(f"check_hash_abbrev: {len(bad)} of {n} abbreviations fail")
        return 1
    files_with = sum(1 for t in texts.values() if ABBREV.search(t))
    print(f"check_hash_abbrev: all {n} abbreviations name a recorded hash (in {files_with} files; {allowed} allowed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
