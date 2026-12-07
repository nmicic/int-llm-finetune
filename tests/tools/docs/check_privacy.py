"""Checks of tools/privacy_check.py in a sandbox git repo with invented configs and files.

  python3 tests/tools/docs/check_privacy.py

Every host, user, port and path below is invented (.invalid domains, example names, documentation addresses
of 192.0.2.0/24 and 2001:db8::/32, joined at run time so that no line of this file is an ssh message with an
address); none is a value of this repo's config.local.sh or config.cpu.local.sh. The sandbox is a new
temporary folder made by tempfile.TemporaryDirectory, which removes it (only it) at the end.

What it checks:
  1. the parts a config value gives: user@host, -p port, -l user, -J jump host, PATH-like lists, path
     components of 6 or more characters; ssh option values (yes), LOCK and the example config's values are
     not private;
  2. boundaries: a port does not match inside a longer number, a user name not inside a longer name, and a
     privacy.local.txt line that starts or ends with a digit not inside a longer number;
  3. a full scan: exactly the expected lines flagged, in tracked files and in an untracked file that is not
     ignored; an ignored file, the configs themselves and a deleted tracked file not read; exit status 1;
  4. the output: every match cut to three characters and "...", and no invented value in the output;
  5. --files on clean files: exit status 0; --summary: patterns per source;
  6. refusals (exit status 2): no pattern source, a regex that does not compile, a folder that is not a repo, a
     copy of the tool without tools/host_text.sh beside it (its address rules);
  7. hosts match in any case (ssh prints them in lower case), users and paths only in their own case;
  8. an address (IPv4, IPv6) on a message line of ssh, rsync, scp or sftp is flagged ("an address in an ssh or
     rsync message"); an address on another line, and times, ratios, "::" scopes and versions on any line, are
     not.

Exit status: 0 every check passed; 1 a check failed (each failure is printed); 2 git is missing.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "privacy_check.py"
sys.path.insert(0, str(TOOL.parent))
import privacy_check as pc  # noqa: E402  (after the path)

CONFIG = """# invented values for the test; nothing here is a real host
REMOTE_RSYNC_SSH="ssh -p 47123 -o BatchMode=yes"
REMOTE_HOST="alice-example@gpu.example.invalid"   # a trailing comment
REMOTE_WORK=/srv/scratchzone/int-finetune.q7Zk
PY_ENV="PYTHONPATH=/opt/envkitq/torch:/opt/envkitq/transformers"
LOCK=/tmp/shared-bench.lock
MODEL_TINYLLAMA=/data/hoardbox/TinyLlama-1.1B-Chat-v1.0
RELEASE_MGWI=/data/hoardbox/tinyllama.mgwi
"""
D4, D6 = "192.0.2", "2001:db8"
v6 = (D6 + "::{}").format          # v6(77) is 2001:db8::77 ("::77" written out would itself read as an address)
CPU_CONFIG = """CPU_RSYNC_SSH="ssh -p 2201 -l carolx -J bob-example@Jump.Example.invalid"
CPU_HOST="carol@192.0.2.40"
CPU_WORK=/home/carol/benchwork
CPU_PY=/home/carol/benchwork/venv/bin/python
CPU_LOCK=/tmp/shared-bench.lock
CPU_THREADS=8
"""
EXAMPLE = """REMOTE_HOST="user@gpu-host"
MODEL_TINYLLAMA=/path/to/TinyLlama-1.1B-Chat-v1.0
RELEASE_MGWI=/path/to/tinyllama.mgwi
LOCK=/tmp/shared-bench.lock
"""
PATTERNS = """# invented patterns for the test
zebra-[0-9]+

31337
"""
CLEAN = """TinyLlama-1.1B-Chat-v1.0 and /path/to/tinyllama.mgwi under /tmp/shared-bench.lock
PYTHONPATH with 8 threads; BatchMode=yes; ssh -p 22 user@gpu-host
step 147123 and 22010 and 131337 and 192.0.2.401 and 313370
carolyn and alice-examples and zebra-x
""" + f"""relay {D4}.41 and mirror {v6(41)} answer; ids [{D4.replace(".", ", ")}, 41]
at 12:34:56.789 and 01:02:03, ratio 1:2:3 and 16:9, torch::autograd and std::vector and c10::Error
torch 2.8.0, driver 570.124.06, OpenSSH_9.6p1
ssh: connect to host gpu-host port 22: Connection refused
debug1: Local version string SSH-2.0-OpenSSH_9.6 at 12:34:56
"""
LEAK = [  # (line, flagged)
    ('rsync -e "ssh -p 47123" a b', True),
    ("ssh alice-example@gpu.example.invalid", True),
    ("cd /srv/scratchzone/int-finetune.q7Zk/repo", True),
    ("model at /data/hoardbox/TinyLlama-1.1B-Chat-v1.0", True),
    ("jump via jump.example.invalid as bob-example", True),
    ("login carolx", True),
    ("port 2201, then", True),
    ("see zebra-42", True),
    ("listen on 31337.", True),
    ("PYTHONPATH=/opt/envkitq/torch", True),
    ("nothing private here", False),
    ("the home of /home/carol/benchwork", True),
    ("ssh: Could not resolve hostname jump.example.invalid: nodename nor servname provided", True),
    (f"Connection closed by {D4}.77 port 22", True),
    (f"debug1: Connecting to h.invalid [{v6(77)}] port 22.", True),
    (f"step 12 at 12:34:56 from {D4}.77", False),
]
INVENTED = ["47123", "alice-example", "gpu.example.invalid", "scratchzone", "q7Zk", "envkitq", "hoardbox",
            "2201", "carolx", "bob-example", "jump.example.invalid", "192.0.2.40", "benchwork", "zebra-42", "31337",
            f"{D4}.77", v6(77)]

failures = []


def expect(ok, what):
    if not ok:
        failures.append(what)
        print(f"FAIL: {what}")


def run(*args):
    p = subprocess.run([sys.executable, "-B", str(TOOL), *args], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def check_parts():
    kinds = lambda value: sorted({w for w, _ in pc.value_parts(value)})  # noqa: E731
    expect(kinds("alice-example@gpu.example.invalid") == ["host", "user", "value"], "user@host parts")
    expect(kinds("ssh -p 2201 -l carolx -J bob-example@jump.example.invalid") ==
           ["host", "port", "user", "value"], "ssh command parts")
    parts = pc.value_parts("PYTHONPATH=/opt/envkitq/torch:/opt/envkitq/transformers")
    expect(any(re.fullmatch(rx, "envkitq") for w, rx in parts if w == "path component"),
           "a PATH-like list gives its path components")
    expect(not any(re.search(rx, "BatchMode=yes") for w, rx in pc.value_parts("ssh -o BatchMode=yes")
                   if w != "value"), "an ssh option value (yes) is not a pattern")
    port = pc.literal("4712")
    expect(re.search(port, "port 4712.") and not re.search(port, "147123") and not re.search(port, "47120"),
           "a port matches only at digit boundaries")
    name = pc.literal("carol", name=True)
    expect(re.search(name, "carol@x") and not re.search(name, "carolyn"), "a user name matches only as a word")
    rx = pc.regex_line("31337")
    expect(re.search(rx, "on 31337.") and not re.search(rx, "131337") and not re.search(rx, "313370"),
           "a privacy.local.txt line of digits matches only at digit boundaries")
    expect(pc.regex_line(r"(a)\1") == r"(a)\1" and pc.regex_line("a{2}") == "a{2}",
           "a back reference or a repeat count at the end is left as written")
    expect(pc.value_parts("ssh -o BatchMode=yes -q") == [], "a value of generic words and options is not private")
    expect(len(pc.value_parts("/srv/scratchzone")) > 1, "a one-word value stays a pattern")
    host = [rx for w, rx in pc.value_parts("alice-example@Gpu.Example.invalid") if w == "host"]
    user = [rx for w, rx in pc.value_parts("alice-example@Gpu.Example.invalid") if w == "user"]
    expect(len(host) == 1 and all(re.search(host[0], t) for t in ("gpu.example.invalid:", "GPU.EXAMPLE.INVALID"))
           and not re.search(host[0], "xgpu.example.invalid"), "a host matches in any case, only as a name")
    expect(len(user) == 1 and re.search(user[0], "alice-example@") and not re.search(user[0], "Alice-Example@"),
           "a user matches only in its own case")
    jump = [rx for w, rx in pc.value_parts("ssh -J Jump.Example.invalid") if w == "host"]
    expect(len(jump) == 1 and re.search(jump[0], "jump.example.invalid"), "a -J host matches in any case")
    for var in ("$HOMEDIR", "${HOME}", "\\$HOME", "\\${HOME}"):
        got = [w for w, rx in pc.value_parts(var + "/venvs/envkitq/bin/python3") if w == "path component"]
        expect(len(got) == 1 and re.fullmatch(dict(pc.path_parts(var + "/envkitq"))["path component"], "envkitq"),
               f"the shell variable {var} is not a path component; envkitq is")


def make_repo(d):
    git(d, "-c", "init.defaultBranch=main", "init", "-q")
    (d / ".gitignore").write_text("*.local.*\nignored/\n")
    (d / "config.example.sh").write_text(EXAMPLE)
    (d / "config.local.sh").write_text(CONFIG)
    (d / "config.cpu.local.sh").write_text(CPU_CONFIG)
    (d / "privacy.local.txt").write_text(PATTERNS)
    (d / "clean.txt").write_text(CLEAN)
    (d / "leak.txt").write_text("".join(f"{t}\n" for t, _ in LEAK))
    (d / "gone.txt").write_text("gpu.example.invalid\n")
    (d / "ignored").mkdir()
    (d / "ignored" / "secret.txt").write_text("alice-example@gpu.example.invalid\n")
    git(d, "add", ".gitignore", "config.example.sh", "clean.txt", "leak.txt", "gone.txt")
    (d / "gone.txt").unlink()                        # tracked, deleted in the working tree
    (d / "notes.md").write_text("host 192.0.2.40 ok\nnothing\n")   # untracked, not ignored


def check_scan(d):
    code, out, err = run("--root", str(d), "--list-files")
    files = set(out.split())
    expect(files == {".gitignore", "config.example.sh", "clean.txt", "leak.txt", "notes.md"},
           f"--list-files: {sorted(files)}")
    code, out, err = run("--root", str(d))
    expect(code == 1, f"full scan: exit {code}, want 1 ({err.strip()})")
    lines = out.splitlines()
    hits = [ln for ln in lines[:-1]]
    flagged = {(ln.split(":")[0], int(ln.split(":")[1])) for ln in hits}
    want = {("leak.txt", i) for i, (_, f) in enumerate(LEAK, 1) if f} | {("notes.md", 1)}
    expect(flagged == want, f"flagged lines: extra {sorted(flagged - want)}, missing {sorted(want - flagged)}")
    expect(all(re.search(r": .{1,3}\.\.\.$", ln) for ln in hits), "every match is cut to three characters")
    leaked = [v for v in INVENTED if v in out or v in err]
    expect(not leaked, f"invented values printed in full: {leaked}")
    expect(bool(lines) and re.fullmatch(r"privacy_check: \d+ matches in 2 of 5 files; \d+ patterns from "
                                        r"privacy\.local\.txt, config\.local\.sh, config\.cpu\.local\.sh",
                                        lines[-1]), f"last line: {lines[-1] if lines else ''}")
    code, out, _ = run("--root", str(d), "--files", "clean.txt", "config.example.sh", ".gitignore")
    expect(code == 0 and out.startswith("privacy_check: 0 matches"), f"clean files: exit {code}, {out.strip()}")
    code, out, _ = run("--root", str(d), "--summary")
    expect(code == 0 and re.search(r"^privacy\.local\.txt: 2 patterns$", out, re.M) is not None,
           f"--summary: exit {code}, {out.strip()}")


def check_refusals(d):
    empty = d / "empty"
    empty.mkdir()
    git(empty, "-c", "init.defaultBranch=main", "init", "-q")
    code, _, err = run("--root", str(empty))
    expect(code == 2 and "no pattern source" in err, f"no pattern source: exit {code}, {err.strip()}")
    bad = d / "bad-patterns.txt"
    bad.write_text("fine\n(unclosed\n")
    code, _, err = run("--root", str(d), "--patterns", str(bad))
    expect(code == 2 and "line 2" in err, f"a bad regex: exit {code}, {err.strip()}")
    with tempfile.TemporaryDirectory(prefix="privacy-check-plain-") as plain:   # outside the sandbox repo
        code, _, err = run("--root", plain)
        expect(code == 2 and "cannot list" in err, f"not a repo: exit {code}, {err.strip()}")
    code, out, _ = run("--root", str(d / "ignored"), "--list-files")
    expect("leak.txt" in out.split(), "--root of a subfolder scans the whole repo")
    with tempfile.TemporaryDirectory(prefix="privacy-check-alone-") as alone:   # the tool without host_text.sh
        shutil.copy(TOOL, alone)
        p = subprocess.run([sys.executable, "-B", str(Path(alone) / TOOL.name), "--root", str(d)],
                           capture_output=True, text=True)
        expect(p.returncode == 2 and "host_text.sh" in p.stderr,
               f"no tools/host_text.sh: exit {p.returncode}, {p.stderr.strip()}")


def main():
    if shutil.which("git") is None:
        print("check_privacy: git is missing", file=sys.stderr)
        return 2
    check_parts()
    with tempfile.TemporaryDirectory(prefix="privacy-check-") as tmp:
        d = Path(tmp)
        make_repo(d)
        check_scan(d)
        check_refusals(d)
    print(f"check_privacy: {len(failures)} failed" if failures else "check_privacy: all passed")
    return 1 if failures else 0


if __name__ == "__main__":
    os.environ.pop("GIT_DIR", None)          # the sandbox repo, not a repo named by the caller's environment
    sys.exit(main())
