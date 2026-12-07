"""Checks every abbreviated SHA-256 in the tracked files outside results/ (HEAD…TAIL as check_gpu_checks.py prints
it, HEAD… and HEAD... too) against the full hashes recorded in the tracked files under results/.

  python3 -B tests/tools/docs/check_hash_abbrev.py [--repo DIR]

--repo DIR: the git checkout read (default this one); its working tree is read, results/ only for the hashes.
Rule: HEAD is 6 or more hex digits, TAIL 4 or more. An abbreviation whose HEAD begins a recorded hash must name one:
a recorded hash that begins with HEAD and, when a TAIL is written, ends with it. One whose HEAD begins no recorded
hash (a commit, a synthetic value of a check) is not checked, only counted. A file that is not UTF-8 text is
skipped. First a self-test on invented hashes: a wrong TAIL must be found, so that the check can fail.
Output: "FAIL FILE:LINE: ABBREV: ..." with the abbreviation of the recorded hash; the last line
"check_hash_abbrev: all N abbreviations name a recorded hash (K in F files; U not recorded under results/)" or
"check_hash_abbrev: B of N abbreviations name no recorded hash".
Exit status: 0 every checked abbreviation names a recorded hash; 1 one does not, or the self-test failed; 2 DIR is
not a git checkout or holds no hash under results/.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
FULL = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
ABBREV = re.compile(r"(?<![0-9A-Za-z_])([0-9a-f]{6,63})(?:…|\.\.\.)([0-9a-f]{4,63}(?![0-9A-Za-z_]))?")


def problems(texts, known):
    """[(file, line, abbreviation, what is wrong)], the number of abbreviations and of those not checked, for
    texts {file: text} against the set of full hashes known."""
    bad, n, unchecked = [], 0, 0
    for name, text in texts.items():
        for i, line in enumerate(text.splitlines(), 1):
            for m in ABBREV.finditer(line):
                head, tail = m.group(1), m.group(2) or ""
                n += 1
                begin = sorted(h for h in known if h.startswith(head))
                if not begin:
                    unchecked += 1
                elif not any(h.endswith(tail) for h in begin):
                    right = ", ".join(f"{head}…{h[-len(tail):]}" for h in begin)
                    bad.append((name, i, m.group(0), f"the recorded hash that begins with {head} is {right}"))
    return bad, n, unchecked


def self_test():
    h = "0123456789abcdef" * 4
    texts = {"good": f"`{h[:8]}…{h[-6:]}` and {h[:8]}… and {h[:8]}...", "bad": f"`{h[:8]}…f{h[-6:]}`",
             "other": f"{'f' * 8}…{'e' * 6} and the commit c0554eb"}
    bad, n, unchecked = problems(texts, {h})
    return [(b[0], b[1]) for b in bad] == [("bad", 1)] and n == 5 and unchecked == 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", type=Path, default=REPO)
    a = p.parse_args(argv)
    if not self_test():
        print("check_hash_abbrev: the self-test on invented hashes failed (a wrong tail was not found)")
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
    bad, n, unchecked = problems(texts, known)
    for name, line, abbrev, why in bad:
        print(f"FAIL {name}:{line}: {abbrev}: {why}")
    if bad:
        print(f"check_hash_abbrev: {len(bad)} of {n - unchecked} abbreviations name no recorded hash")
        return 1
    files_with = sum(1 for t in texts.values() if ABBREV.search(t))
    print(f"check_hash_abbrev: all {n - unchecked} abbreviations name a recorded hash ({n} in {files_with} files; "
          f"{unchecked} not recorded under results/)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
