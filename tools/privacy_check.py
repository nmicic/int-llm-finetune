"""Scan the repo for private values (hosts, users, ports, paths) before a commit.

  python3 tools/privacy_check.py                 # every tracked file and every untracked file git does not ignore
  python3 tools/privacy_check.py --files A B     # only these files (paths relative to --root, or absolute)
  python3 tools/privacy_check.py --list-files    # the files a scan would read, one per line; nothing scanned
  python3 tools/privacy_check.py --summary       # the number of patterns per source; nothing scanned

Arguments:
  --root DIR       a folder of the repo; its git top level is scanned (default: the current directory)
  --patterns FILE  regex file (default: ROOT/privacy.local.txt)
  --config FILE    a shell config whose values are private; repeatable
                   (default: ROOT/config.local.sh and ROOT/config.cpu.local.sh)
  --example FILE   the tracked example config (default: ROOT/config.example.sh; skipped when missing)

Pattern sources (a missing file is skipped; none at all is refused):
  1. privacy.local.txt, untracked (the .gitignore rule *.local.*): one Python regex per line, case-sensitive;
     blank lines and lines starting with # are skipped. A line that starts or ends with a digit matches only
     at a digit boundary there, so 47123 does not match inside 547123. Invented example:
         # my machines and my home directory
         example-gpu\\.invalid
         /home/alice-example\\b
         47123
  2. Every NAME=value line of the configs (sh syntax, quotes and trailing comments allowed). Each value gives:
     the whole value, and per word (split at spaces; in NAME=value and -oName=value words only the value):
     the user, host and port or path of user@host[:port|:path]; a word of 3 or more digits (a port after -p);
     any other plain word (a host name, a -l user); for a path, the path and its components of 6 or more
     characters (each entry of a PATH-like a:b list counts as a path). Words starting with - are options. A
     path component that is a shell variable ($HOME, ${HOME}, \\$HOME: the scripts write the same text) is not
     a value.
     A value of several words that gives no part (only generic words and options) is not a pattern.
     Names (users, hosts) match only where no letter or digit adjoins them; a word that starts or ends with a
     digit matches only where no digit adjoins that end, so port 4712 does not match inside 147123. A host
     (the host of user@host, a plain word with a dot, the word after -J) matches in any case, as ssh prints it
     in lower case; users, ports and paths only in their own case.
  3. tools/host_text.sh beside this tool (always read; missing or unreadable is refused): its regexes HT_MSG, a
     message line of ssh, rsync, scp or sftp, and HT_ADDR, an IPv4 or IPv6 address. Every address on a message
     line is a match "host_text.sh (an address in an ssh or rsync message)", whatever the configs hold: these are
     the lines tools/sync.sh scrub replaces addresses on. An address on any other line (a documentation example,
     a test value) is not a match, nor are times, ratios, "::" scopes and versions (host_text.sh lists them).
Not private (so that a scan does not flag the repo's own vocabulary):
  - every value and part that config.example.sh gives by the same rules (it is tracked: its placeholders and
    file names such as the TinyLlama checkpoint's are public);
  - the values of LOCK and CPU_LOCK (the shared lock file, documented in config.example.sh and the tools) and
    CPU_THREADS (a thread count);
  - GENERIC below: ssh words and option values, environment variable names, the names of public software and
    models, and the names of this repo and of the release repo, which the results files name.

Output: one line per match, "FILE:LINE: SOURCE (WHAT): MATCH" with MATCH cut to its first three characters
followed by "...", and a last line with the counts. The private value itself is never printed.

Exit status: 0 no match; 1 at least one match; 2 refused: no pattern source exists, a regex does not
compile, tools/host_text.sh is missing or lacks HT_MSG or HT_ADDR, or the file list cannot be read from git.
"""
import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path

SKIP_VARS = {"LOCK", "CPU_LOCK", "CPU_THREADS"}
GENERIC = {
    "ssh", "rsync", "user", "root", "localhost", "127.0.0.1", "22",
    "yes", "no", "ask", "accept-new", "none", "auto", "inet", "inet6",
    "PYTHONPATH", "LD_LIBRARY_PATH", "HF_HOME", "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES",
    "python", "python3", "pytorch", "site-packages", "dist-packages", "transformers", "safetensors", "torch",
    "models", "checkpoints", "huggingface",
    "TinyLlama-1.1B-Chat-v1.0", "int-llm-finetune", "int-llm-exact-inference",
}
MIN_COMPONENT = 6     # shorter path components (tmp, home, bin, lib) are everywhere
SHELL_VAR = re.compile(r"\\?\$(\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)")   # $HOME, ${HOME}, \$HOME
MIN_DIGITS = 3        # a number of one or two digits would match every table
NAME =r"(?<![A-Za-z0-9]){}(?![A-Za-z0-9])"
HOST_TEXT = Path(__file__).resolve().parent / "host_text.sh"
ADDRESS = "an address in an ssh or rsync message"


def literal(word, name=False):
    """Regex for a literal word: names need non-alphanumeric neighbours; digit ends need non-digit neighbours."""
    rx = re.escape(word)
    if name:
        return NAME.format(rx)
    if word[:1].isdigit():
        rx = r"(?<![0-9])" + rx
    if word[-1:].isdigit():
        rx += r"(?![0-9])"
    return rx


def config_values(path):
    """(NAME, value) of every assignment line of a shell config; the values are never printed."""
    out = []
    for line in Path(path).read_text().splitlines():
        m = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)", line)
        if not m:
            continue
        try:
            words = shlex.split(m.group(2), comments=True)
        except ValueError:
            words = [m.group(2).split("#")[0].strip()]
        value = " ".join(words).strip()
        if value:
            out.append((m.group(1), value))
    return out


def value_parts(value):
    """(what, regex) for a config value and its parts: users, hosts, ports, path components."""
    parts = [("value", literal(value))]
    words = value.split()
    for i, w in enumerate(words):
        prev = words[i - 1] if i else ""
        if "=" in w:
            w = w.split("=", 1)[1]           # PYTHONPATH=/a/b or -oProxyJump=u@h: the name is generic, not the value
        for piece in w.split(":") if "/" in w and "@" not in w else [w]:   # a path list a:b, or one word
            if not piece or piece in GENERIC or piece.startswith("-"):     # ssh options such as -q are not private
                continue
            if "@" in piece:                                  # user@host[:port|:path]
                user, _, rest = piece.partition("@")
                host, _, tail = rest.partition(":")
                if user and user not in GENERIC:
                    parts.append(("user", literal(user, name=True)))
                if host and host not in GENERIC:
                    parts.append(("host", any_case(literal(host, name=not host[:1].isdigit()))))
                if tail.isdigit() and tail not in GENERIC:
                    parts.append(("port", literal(tail)))
                elif tail:
                    parts += path_parts(tail)
            elif piece.isdigit():
                if len(piece) >= MIN_DIGITS:
                    parts.append(("port" if prev in ("-p", "-P", "--port") else "number", literal(piece)))
            elif "/" in piece:
                parts += path_parts(piece)
            elif len(piece) > 1 and re.fullmatch(r"[\w.-]+", piece):
                what = "host" if "." in piece or prev == "-J" else "user" if prev == "-l" else "word"
                rx = literal(piece, name=not piece[:1].isdigit())
                parts.append((what, any_case(rx) if what == "host" else rx))
    # a value of generic words and options only (ssh -o BatchMode=yes) is not private
    return parts if len(parts) > 1 or len(words) == 1 else []


def any_case(rx):
    """A host's regex in any case: ssh prints host names in lower case, whatever the config says."""
    return f"(?i:{rx})"


def address_rules(path=HOST_TEXT):
    """(message-line regex, address regex) from HT_MSG and HT_ADDR of tools/host_text.sh; ValueError if missing."""
    try:
        text = Path(path).read_text()
    except OSError as e:
        raise ValueError(f"cannot read the address rules in {path} ({e.strerror})") from None
    rules = []
    for name in ("HT_MSG", "HT_ADDR"):
        m = re.search(rf"^{name}='([^']*)'", text, re.M)
        if not m:
            raise ValueError(f"no {name}='...' in {path}")
        try:
            rules.append(re.compile(m.group(1), re.X | re.ASCII))
        except re.error as e:
            raise ValueError(f"{name} of {path} does not compile ({e})") from None
    return tuple(rules)


def path_parts(path):
    """The whole path and its components of MIN_COMPONENT or more characters that are not generic."""
    parts = [("path", literal(path.rstrip("/")))] if path.strip("/") else []
    for c in path.split("/"):
        if len(c) >= MIN_COMPONENT and c not in GENERIC and not SHELL_VAR.fullmatch(c):
            parts.append(("path component", literal(c)))
    return parts


def regex_line(s):
    """A privacy.local.txt line as a regex; a leading or trailing digit only matches at a digit boundary."""
    if s[:1].isdigit():
        s = r"(?<![0-9])" + s
    if s[-1:].isdigit() and s[-2:-1] not in ("\\", "{", ","):   # not \1, {2} or {1,3}
        s += r"(?![0-9])"
    return s


def load_patterns(root, patterns_file, configs, example=None):
    """[(source, what, compiled regex)] and the sources that exist; raises ValueError for a bad regex."""
    pats, sources = [], []
    ex = Path(example) if example else root / "config.example.sh"
    public = {rx for _, v in config_values(ex) for _, rx in value_parts(v)} if ex.exists() else set()
    pf = Path(patterns_file) if patterns_file else root / "privacy.local.txt"
    if pf.exists():
        sources.append(pf.name)
        for n, line in enumerate(pf.read_text().splitlines(), 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            try:
                pats.append((pf.name, f"line {n}", re.compile(regex_line(s))))
            except re.error as e:
                raise ValueError(f"{pf.name} line {n}: the regex does not compile ({e})") from None
    for cf in configs or [root / "config.local.sh", root / "config.cpu.local.sh"]:
        cf = Path(cf)
        if not cf.exists():
            continue
        sources.append(cf.name)
        seen = set(public)
        for name, value in config_values(cf):
            if name in SKIP_VARS or value in GENERIC:
                continue
            for what, rx in value_parts(value):
                if rx not in seen:
                    seen.add(rx)
                    pats.append((cf.name, f"{name} {what}", re.compile(rx)))
    return pats, sources


def repo_files(root):
    """Tracked files and untracked files git does not ignore, relative to root; deleted files are left out."""
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                         capture_output=True, check=True).stdout
    names = sorted({n for n in out.decode("utf-8", "surrogateescape").split("\0") if n})
    return [n for n in names if (root / n).is_file()]


def scan(root, files, pats, addr=None):
    """Print each match of pats, and with addr (address_rules) each address on a message line; the counts."""
    hits = 0
    hit_files = set()
    for rel in files:
        p = Path(rel) if Path(rel).is_absolute() else root / rel
        try:
            text = p.read_bytes().decode("utf-8", "surrogateescape")
        except OSError as e:
            print(f"{rel}: not read ({e.strerror})", file=sys.stderr)
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for source, what, rx in pats:
                for m in rx.finditer(line):
                    hits += 1
                    hit_files.add(rel)
                    print(f"{rel}:{n}: {source} ({what}): {m.group(0)[:3]}...")
            if addr and addr[0].search(line):
                for m in addr[1].finditer(line):
                    hits += 1
                    hit_files.add(rel)
                    print(f"{rel}:{n}: {HOST_TEXT.name} ({ADDRESS}): {m.group(0)[:3]}...")
    return hits, hit_files


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root")
    ap.add_argument("--patterns")
    ap.add_argument("--config", action="append")
    ap.add_argument("--example")
    ap.add_argument("--files", nargs="+")
    ap.add_argument("--list-files", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    try:
        root = Path(subprocess.run(["git", "-C", a.root or ".", "rev-parse", "--show-toplevel"],
                                   capture_output=True, check=True, text=True).stdout.strip())
        files = a.files if a.files else repo_files(root)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"refused: cannot list the repo's files with git ({e})", file=sys.stderr)
        return 2
    if a.list_files:
        print("\n".join(files))
        return 0
    try:
        pats, sources = load_patterns(root, a.patterns, a.config, a.example)
        addr = address_rules()
    except ValueError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    if not sources:
        print("refused: no pattern source (privacy.local.txt, config.local.sh, config.cpu.local.sh); nothing "
              "scanned", file=sys.stderr)
        return 2
    if a.summary:
        for s in sources:
            print(f"{s}: {sum(1 for p in pats if p[0] == s)} patterns")
        return 0
    hits, hit_files = scan(root, files, pats, addr)
    print(f"privacy_check: {hits} matches in {len(hit_files)} of {len(files)} files; "
          f"{len(pats)} patterns from {', '.join(sources)}")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
