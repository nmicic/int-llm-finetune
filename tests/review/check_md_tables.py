"""Check that every Markdown pipe table renders as a table: equal cell counts in the header, the delimiter row
and each body row (read-only).

  python3 tests/review/check_md_tables.py [--root DIR] [--body] [--known LIST] [FILE ...]

  FILE        Markdown files to check (default: every .md file git tracks or would add under --root)
  --root DIR  the repo (default: this repo)
  --body      also flag body rows whose cell count differs from the delimiter row's
  --known LIST  a file of known problems, one per line exactly as this check prints a problem ("FILE:LINE:
              what"; lines starting with # and blank lines are ignored): problems of committed records, which
              are never rewritten (tests/review/README.md, "Known problems"; tests/tools/docs/known_md_tables.txt
              is the list tests/tools/run_all.sh gives). A problem the list holds is printed as "known: ..." and
              does not fail the check; any other is printed as without --known and fails it; so does a line of
              the list whose FILE was checked and that the check no longer finds ("not found: ..."), so the
              list stays exactly the problems that are there. Lines of files not checked are out of scope; a
              line that is not a problem line is refused.

GitHub Flavored Markdown makes a table of a header line followed by a delimiter row (cells of -, with optional
colons) only when both have the same number of cells; otherwise both lines are shown as text. A body row with
fewer cells is padded and one with more is cut, silently, which is why --body reports them as well. Cells are
split at pipes not escaped with a backslash; one leading and one trailing pipe are dropped. Lines inside ``` or
~~~ fences are not tables.

Output: one line per problem, "FILE:LINE: header N cells, delimiter M" or "FILE:LINE: row N cells,
delimiter M"; the last line "check_md_tables: T tables in F files, P problems" (with --known followed by ", K
known (LIST), N new, M known not found").
Exit status: 0 no problem (with --known: none new and every known one in scope found); 1 at least one problem
(with --known: a new one, or a known one not found); 2 refused: a FILE or the LIST is missing, a line of the LIST is
not a problem line, or no file to check.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DELIM = re.compile(r"\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?")


def cells(line):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return len(re.split(r"(?<!\\)\|", s))


def check(text, body):
    """(number of tables, [(line number, problem)])."""
    lines, problems, tables, fence = text.splitlines(), [], 0, None
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        m = re.match(r"(`{3,}|~{3,})", s)
        if m and (fence is None or s.startswith(fence)):
            fence = None if fence else m.group(1)
            i += 1
            continue
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if fence is None and "|" in s and "|" in nxt and "-" in nxt and DELIM.fullmatch(nxt):
            tables += 1
            h, d = cells(s), cells(nxt)
            if h != d:
                problems.append((i + 1, f"header {h} cells, delimiter {d}"))
            j = i + 2
            while j < len(lines) and lines[j].strip() and "|" in lines[j]:
                if body and cells(lines[j]) != d:
                    problems.append((j + 1, f"row {cells(lines[j])} cells, delimiter {d}"))
                j += 1
            i = j
            continue
        i += 1
    return tables, problems


def markdown_files(root):
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                          "*.md"], capture_output=True, check=True).stdout.decode().split("\0")
    return [root / n for n in sorted(set(out)) if n and (root / n).is_file()]


PROBLEM = re.compile(r"(.+?):\d+: (header|row) \d+ cells, delimiter \d+$")


def read_known(path):
    """The problem lines of a --known LIST (# comments and blank lines dropped), in their order; ValueError names
    the first line that is not a problem line as this check prints one."""
    known = []
    for i, ln in enumerate(path.read_text().splitlines(), 1):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if not PROBLEM.match(ln):
            raise ValueError(f"line {i} is not a problem line (FILE:LINE: header|row N cells, delimiter M): {ln!r}")
        known.append(ln)
    return list(dict.fromkeys(known))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--body", action="store_true")
    ap.add_argument("--known", type=Path)
    a = ap.parse_args()
    known = None
    if a.known is not None:
        try:
            known = read_known(a.known)
        except (OSError, ValueError) as e:
            print(f"refused: cannot read the known problems {a.known} ({e})", file=sys.stderr)
            return 2
    try:
        files = a.files or markdown_files(a.root)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"refused: cannot list the Markdown files with git ({e})", file=sys.stderr)
        return 2
    missing = [str(f) for f in files if not f.is_file()]
    if missing or not files:
        print(f"refused: {'missing: ' + ', '.join(missing) if missing else 'no Markdown file'}", file=sys.stderr)
        return 2
    n_tables = n_prob = n_known = n_new = 0
    checked, found = set(), set()
    for f in files:
        tables, problems = check(f.read_text(errors="replace"), a.body)
        n_tables += tables
        n_prob += len(problems)
        try:
            label = f.resolve().relative_to(a.root.resolve())
        except ValueError:
            label = f
        checked.add(str(label))
        for line, what in problems:
            text = f"{label}:{line}: {what}"
            found.add(text)
            if known is not None and text in known:
                n_known += 1
                print(f"known: {text}")
            else:
                n_new += 1
                print(text)
    tail = ""
    if known is not None:
        lost = [k for k in known if k not in found and PROBLEM.match(k)[1] in checked]
        for k in lost:
            print(f"not found: {k} (listed in {a.known})")
        tail = f", {n_known} known ({a.known}), {n_new} new, {len(lost)} known not found"
        print(f"check_md_tables: {n_tables} tables in {len(files)} files, {n_prob} problems{tail}")
        return 1 if n_new or lost else 0
    print(f"check_md_tables: {n_tables} tables in {len(files)} files, {n_prob} problems")
    return 1 if n_prob else 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
