"""Every results folder is named where docs/conventions.md says: in the header of the tool that makes it (with the
command that reproduces it today) or in docs/as-run/DATE/README.md (with the closest command of today's tools and
what differs); a folder made by the commands of a tests/tools README (its GPU checks), in those commands. This
check finds the name; it cannot judge the command next to it.

Folders: the first level under results/ of the files in the git index (committed or staged) and of the untracked
files git does not ignore (git ls-files --others --exclude-standard: a folder is named before it is committed).
Where a name counts:
  run.sh, tools/*.sh   the header: the comment lines after the first line, up to the first other line;
  tools/*.py           the module docstring;
  docs/as-run/*/README.md   the whole file;
  tests/tools/*/README.md   its fenced code blocks only (the lines between a line starting ``` and the next such
                       line: the commands; the prose around them does not count).
A name counts as "results/NAME" not followed by a letter, digit, "_" or "-", nor by "." and one of those (so
results/sweep4 is not results/sweep4b, and results/tinyllama-v2 is not results/tinyllama-v2.1; a sentence may end
with "results/NAME.").

  python3 tests/tools/runners/check_results_named.py [--repo DIR] [--folders NAME...]

  --repo DIR          the checkout (default: the one that holds this file)
  --folders NAME...   check these names instead of the index's

Output: "ok   NAME: FILE" (the first file that names it; " (untracked)" after a folder with no file in the index)
or "FAIL NAME: named in no tool header, no docs/as-run README and no tests/tools README's commands" per folder;
the last line "check_results_named: all N named" or "check_results_named: F of N named nowhere".
Exit status: 0 every folder is named; 1 some folder is named nowhere; 2 wrong arguments, or git could not list the
index or the untracked files (nothing checked).
"""
import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path


def sh_header(text):
    """The comment lines after the first line (#!), up to the first line that is not a comment."""
    out = []
    for line in text.splitlines()[1:]:
        if not line.startswith("#"):
            break
        out.append(line)
    return "\n".join(out)


def py_header(text):
    try:
        return ast.get_docstring(ast.parse(text)) or ""
    except SyntaxError:
        return ""


def fenced(text):
    """The lines of the fenced code blocks of a markdown text (between a line starting ``` and the next one)."""
    out, inside = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            inside = not inside
        elif inside:
            out.append(line)
    return "\n".join(out)


def places(repo):
    """(file, the text where names count), in a fixed order: run.sh, tools/*.sh, tools/*.py, docs/as-run, then the
    fenced code blocks of tests/tools/*/README.md."""
    files = [repo / "run.sh"] + sorted((repo / "tools").glob("*.sh")) + sorted((repo / "tools").glob("*.py"))
    for f in files:
        if f.is_file():
            text = f.read_text(encoding="utf-8", errors="replace")
            yield f.relative_to(repo), py_header(text) if f.suffix == ".py" else sh_header(text)
    for f in sorted((repo / "docs" / "as-run").glob("*/README.md")):
        yield f.relative_to(repo), f.read_text(encoding="utf-8", errors="replace")
    for f in sorted((repo / "tests" / "tools").glob("*/README.md")):
        yield f.relative_to(repo), fenced(f.read_text(encoding="utf-8", errors="replace"))


def listed(repo, *flags):
    """The first-level folders under results/ of git ls-files FLAGS (files at least one folder deep)."""
    out = subprocess.run(["git", "-C", str(repo), "ls-files", "-z", *flags, "--", "results"], capture_output=True,
                         check=True).stdout.decode()
    return {p.split("/")[1] for p in out.split("\0") if p.count("/") >= 2}


def main():
    p = argparse.ArgumentParser(prog="check_results_named.py")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument("--folders", nargs="+")
    a = p.parse_args()
    try:
        index = listed(a.repo)
        names = a.folders or sorted(index | listed(a.repo, "--others", "--exclude-standard"))
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"check_results_named: git could not list the index or the untracked files of {a.repo}: {e}",
              file=sys.stderr)
        return 2
    texts = list(places(a.repo))
    bad = 0
    for name in names:
        pat = re.compile("results/" + re.escape(name) + r"(?![A-Za-z0-9_-])(?!\.[A-Za-z0-9_-])")
        where = next((str(f) for f, t in texts if pat.search(t)), None)
        if where:
            print(f"ok   {name}: {where}" + ("" if name in index else " (untracked)"))
        else:
            print(f"FAIL {name}: named in no tool header, no docs/as-run README and no tests/tools README's commands")
            bad += 1
    if bad:
        print(f"check_results_named: {bad} of {len(names)} named nowhere")
        return 1
    print(f"check_results_named: all {len(names)} named")
    return 0


if __name__ == "__main__":
    sys.exit(main())
