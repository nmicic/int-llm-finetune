#!/usr/bin/env python3
"""End-to-end checks of the host tools in a sandbox: tools/sync.sh, tools/check_pull.sh, tools/host_status.sh,
tools/clean_hosts.sh, tools/second_machine.sh, tools/remote.sh and tools/setup_cpu_env.sh.

    python3 tests/tools/hosts/check_hosts.py [--rev REV] [--shell SH] [-k TEXT]... [--keep] [--list]

Every case gets a fresh sandbox under $TMPDIR: a git repo standing in for the workstation's (the tools under test,
a determinism.py stand-in, a few committed results), two hosts (gpu-box.invalid and cpu-box.invalid, folders with a
home, checkpoints and lock files) reached through standin/ssh and standin/rsync, and the hosts' commands of remote/
(flock, nvidia-smi, the determinism.py stand-in, and python3, which runs the real one and can make a folder named
other-fs stand for another file system). No real host is contacted: standin/ssh refuses any host name that
does not end in .invalid. Nothing outside the sandbox is written; the system paths a refusal case names do not
exist and are refused before any listing.
  --rev REV   take the tools from git revision REV (a tool missing there stays missing) instead of the working
              tree; the stand-ins always come from the working tree. With --rev core-revision-7 the cases show the
              defects that the current tools fix.
  --shell SH  the shell that runs each tool (default sh; e.g. dash).
  -k TEXT     run only the cases whose name contains TEXT (repeatable).
  --keep      keep the sandbox and print where it is (default: removed, files first, then folders).
  --list      print the case names and exit.
Prints one line per case ("ok NAME" or "FAIL NAME" with what failed and the last command's output) and, last,
"check_hosts: all N passed" or "check_hosts: K of N failed".
Exit status: 0 every case passed; 1 a case failed; 2 usage error or a sandbox that could not be built.
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TOOLS = ["tools/sync.sh", "tools/remote.sh", "tools/second_machine.sh", "tools/setup_cpu_env.sh",
         "tools/check_pull.sh", "tools/host_status.sh", "tools/clean_hosts.sh", "tools/host_text.sh"]
RESULTS = {"results/a/summary.md": "summary of run a\n",
           "results/a/run.log": "wrote <REMOTE_WORK>/runs/a/state.pt\nstep 1 loss 0.5\n",
           "results/determinism/gpu-host.tiny.json": json.dumps({"tool": "tools/determinism.py",
                                                                 "settings": ["legacy", "f24-g32"]}) + "\n"}
EXPECT = "results/determinism/gpu-host.tiny.json"
SM_OUT = "results/determinism/second-machine.tiny.json"
# the documentation ranges (192.0.2.0/24, 2001:db8::/32), joined to an address only at run time: no file of the repo
# holds an ssh message with an address, which tools/privacy_check.py would flag; v6(7) is 2001:db8::7 ("::7" written
# out would itself read as an address)
D4, D6 = "192.0.2", "2001:db8"
v6 = (D6 + "::{}").format
REAL_PATH = os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
CASES = {}


def case(fn):
    CASES[fn.__name__] = fn
    return fn


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snap(top):
    """Every entry under top: type, permissions, content hash or link target, modification time."""
    out = {}
    top = str(top)
    if not os.path.lexists(top):
        return out
    for dp, dns, fns in os.walk(top):
        for n in dns + fns:
            p = os.path.join(dp, n)
            st = os.lstat(p)
            rel = os.path.relpath(p, top)
            if stat.S_ISLNK(st.st_mode):
                out[rel] = ("link", os.readlink(p))
            elif stat.S_ISDIR(st.st_mode):
                out[rel] = ("dir", stat.S_IMODE(st.st_mode), st.st_mtime_ns)
            else:
                out[rel] = ("file", stat.S_IMODE(st.st_mode), sha(p), st.st_mtime_ns)
    return out


def diff(a, b):
    keys = sorted(set(a) | set(b))
    return [k for k in keys if a.get(k) != b.get(k)][:6]


def remove_tree(top):
    """Files (and links) first, then the folders bottom-up; folders made read-only by a case are opened first."""
    if not os.path.lexists(top):
        return
    for dp, dns, fns in os.walk(top):
        os.chmod(dp, 0o755)
    for dp, dns, fns in os.walk(top, topdown=False):
        for n in fns:
            os.unlink(os.path.join(dp, n))
        for n in dns:
            p = os.path.join(dp, n)
            if os.path.islink(p):
                os.unlink(p)
            else:
                os.rmdir(p)
    os.rmdir(top)


@contextlib.contextmanager
def held(lock):
    """Hold lock (flock(2), exclusive) as a running job would."""
    fd = os.open(lock, os.O_RDONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


class Case:
    def __init__(self, sandbox, name, shell):
        self.name, self.shell = name, shell
        self.dir = sandbox / "cases" / name
        self.ws = self.dir / "ws"
        self.root = self.dir / "root"
        self.gpu = self.root / "hosts" / "gpu-box.invalid"
        self.cpu = self.root / "hosts" / "cpu-box.invalid"
        self.tmp = self.dir / "tmp"
        self.home = self.dir / "wshome"
        self.fails, self.trace, self.runs, self.bg = [], [], 0, []
        shutil.copytree(sandbox / "template", self.ws, symlinks=True)
        for d in (self.tmp, self.home, self.root / "log", self.gpu / "home", self.gpu / "locks", self.cpu / "home",
                  self.cpu / "locks", self.gpu / "models" / "smol" / "sub", self.gpu / "models" / "empty"):
            d.mkdir(parents=True, exist_ok=True)
        (self.gpu / "models/smol/config.json").write_text('{"hidden_size": 8}\n')
        (self.gpu / "models/smol/model.safetensors").write_bytes(bytes(range(256)) * 4)
        (self.gpu / "models/smol/sub/tok.json").write_text('{"vocab": 3}\n')
        (self.gpu / "locks/gpu.lock").write_text("")
        (self.cpu / "locks/bench.lock").write_text("")
        self.leak_res = [re.escape(s) for s in {str(sandbox), os.path.realpath(sandbox), str(Path.home())}]
        self.leak_res += [r"(?i)gpu-box", r"(?i)cpu-box", r"\balice\b", r"\bbob\b", r"\b2200\b", r"\b2222\b",
                          r"/srv/", r"(?<![\w.-])/root(?![\w.-])", r"/home/", r"/usr/lib", r"/opt/pkgs", r"bench\.lock",
                          r"gpu\.lock", r"192\.0\.2\.", r"(?i)2001:db8"]
        self.gpu_cfg()
        self.cpu_cfg()

    # configs -------------------------------------------------------------------------------------------------
    def _write(self, name, values, extra=""):
        lines = [f"{k}='{v}'\n" for k, v in values.items() if v is not None]
        (self.ws / name).write_text("".join(lines) + extra)

    def gpu_cfg(self, extra="", **over):
        v = dict(REMOTE_RSYNC_SSH=f"{HERE}/standin/ssh -p 2200", REMOTE_HOST="bob@gpu-box.invalid",
                 REMOTE_WORK=f"{self.gpu}/work", PY_ENV="", LOCK=f"{self.gpu}/locks/gpu.lock",
                 MODEL_TINYLLAMA=f"{self.gpu}/models/smol", MODELS_DIR=f"{self.gpu}/models")
        v.update(over)
        self._write("config.local.sh", v, extra)

    def cpu_cfg(self, off=False, **over):
        if off:
            (self.ws / "config.cpu.local.sh").unlink(missing_ok=True)
            return
        v = dict(CPU_RSYNC_SSH=f"{HERE}/standin/ssh -p 2222", CPU_HOST="alice@cpu-box.invalid",
                 CPU_WORK=f"{self.cpu}/work", CPU_PY=f"{HERE}/remote/fakepy", CPU_LOCK=f"{self.cpu}/locks/bench.lock",
                 CPU_THREADS="4")
        v.update(over)
        self._write("config.cpu.local.sh", v)

    # running -------------------------------------------------------------------------------------------------
    def _env(self, env, path=None):
        self.runs += 1
        self.rid = f"{self.name}-{self.runs}"
        e = {"PATH": path or f"{HERE}/standin:{REAL_PATH}", "HOME": str(self.home), "TMPDIR": f"{self.tmp}/",
             "LC_ALL": "C", "GIT_CONFIG_NOSYSTEM": "1", "SBX_ROOT": str(self.root), "SBX_REAL_PATH": REAL_PATH,
             "SBX_REMOTE_BIN": str(HERE / "remote"), "SBX_RUNID": self.rid}
        e.update(env or {})
        return e

    def run(self, tool, *args, env=None, path=None):
        e = self._env(env, path)
        if not (self.ws / tool).is_file():
            self.fails.append(f"{tool} does not exist")
            p = subprocess.CompletedProcess([tool, *args], 127, f"{tool}: missing\n")
        else:
            p = subprocess.run([self.shell, str(self.ws / tool), *args], cwd=self.ws, env=e, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
        shown = " ".join([tool, *args])
        envs = " ".join(f"{k}={v}" for k, v in (env or {}).items())
        self.trace.append((f"{envs} {shown}".strip(), p.returncode, p.stdout))
        return p

    def start(self, tool, *args, env=None):
        """tool in the background, in a session of its own (a signal to its process group reaches the tool and the
        stand-ins it started); returns (process, its SBX_RUNID). Collect it with done()."""
        e = self._env(env)
        p = subprocess.Popen([self.shell, str(self.ws / tool), *args], cwd=self.ws, env=e, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        p.shown = " ".join(f"{k}={v}" for k, v in (env or {}).items()) + " " + " ".join([tool, *args]) + " &"
        self.bg.append(p)
        return p, self.rid

    def done(self, p, timeout=60):
        """Wait for a process of start() (killed with its group after timeout seconds); returns its status."""
        try:
            out = p.communicate(timeout=timeout)[0]
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out = p.communicate()[0]
            self.fails.append(f"{p.shown.strip()}: still running after {timeout} s, killed")
        if p in self.bg:
            self.bg.remove(p)
            self.trace.append((p.shown.strip(), p.returncode, out))
        return p.returncode

    @staticmethod
    def waitfor(cond, secs=30):
        """Poll cond() every 0.05 s for at most secs seconds; True when it held."""
        end = time.monotonic() + secs
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.05)
        return cond()

    def expect(self, cond, msg):
        if not cond:
            self.fails.append(msg)
        return cond

    def status(self, p, want, what):
        return self.expect(p.returncode == want, f"{what}: status {p.returncode}, wanted {want}")

    def ok(self, tool, *args, env=None):
        p = self.run(tool, *args, env=env)
        self.status(p, 0, " ".join([tool, *args]))
        return p

    def log(self, name):
        p = self.root / "log" / name
        return p.read_text() if p.exists() else ""

    def leaks(self, text, what):
        found = [r for r in self.leak_res if re.search(r, text)]
        self.expect(not found, f"{what} names host details or sandbox paths: {found}")

    def no_abs_paths(self, text, what):
        m = re.search(r"(?:^|[\s(='\"])(/[A-Za-z][^\s]*)", text, re.M)
        self.expect(not m, f"{what} prints an absolute path: {m.group(1) if m else ''}")

    def refused(self, tool, *args, env=None, contact=False, what=None):
        """tool must exit 2 and change nothing on the hosts or in the workstation's results/; contact=False: and
        must not reach a host at all."""
        hosts, results = snap(self.root / "hosts"), snap(self.ws / "results")
        logs = self.log("ssh.log") + self.log("rsync.log")
        p = self.run(tool, *args, env=env)
        what = what or " ".join(f"{k}={v}" for k, v in (env or {}).items()) + " " + " ".join([tool, *args])
        self.status(p, 2, what.strip())
        self.expect(snap(self.root / "hosts") == hosts, f"{what.strip()}: the hosts changed: "
                    f"{diff(hosts, snap(self.root / 'hosts'))}")
        self.expect(snap(self.ws / "results") == results, f"{what.strip()}: results/ changed")
        if not contact:
            self.expect(self.log("ssh.log") + self.log("rsync.log") == logs, f"{what.strip()}: a host was contacted")
        return p

    # common setups -------------------------------------------------------------------------------------------
    def populate(self, model=True):
        """The GPU host after a push and HEAD's results; the second machine after a run (with MODEL=smol)."""
        self.ok("tools/sync.sh", "push")
        self.ok("tools/sync.sh", "push-results", *RESULTS)
        (self.gpu / "work/repo/runs/a").mkdir(parents=True, exist_ok=True)
        (self.gpu / "work/repo/runs/a/state.pt").write_bytes(b"\0" * 5000)
        self.ok("tools/second_machine.sh", env={"MODEL": "smol"} if model else {"EXPECT": EXPECT})

    def finish(self):
        (self.root / "go").touch()      # releases a stand-in left waiting (py_wait, or a remote command) by a failure
        for p in list(self.bg):
            self.done(p)
        left = sorted(os.listdir(self.tmp)) if self.tmp.exists() else []
        self.expect(not left, f"temporary files left in TMPDIR: {left}")
        pyc = [str(p.relative_to(self.ws)) for p in self.ws.rglob("__pycache__")]
        self.expect(not pyc, f"__pycache__ written: {pyc}")


# sync.sh -----------------------------------------------------------------------------------------------------
@case
def sync_push_marker(c):
    """push creates the work directory with the marker, once; never marks a folder it did not create"""
    c.ok("tools/sync.sh", "push")
    m = c.gpu / "work/.intft-work"
    if c.expect(m.is_file() and m.read_text().startswith("intft work directory:"), "push wrote no marker"):
        before = (m.read_text(), m.stat().st_mtime_ns)
        c.ok("tools/sync.sh", "push")
        c.expect((m.read_text(), m.stat().st_mtime_ns) == before, "a second push rewrote the marker")
    c.expect((c.gpu / "work/repo/tools/sync.sh").is_file(), "push did not copy the repo")
    c.expect((c.gpu / "work/repo/config.local.sh").is_file(), "push did not copy config.local.sh")
    c.expect(not (c.gpu / "work/repo/config.cpu.local.sh").exists(), "push copied config.cpu.local.sh")
    c.expect(not (c.gpu / "work/repo/results").exists(), "push copied results/")
    (c.gpu / "other").mkdir()
    c.gpu_cfg(REMOTE_WORK=f"{c.gpu}/other")
    c.ok("tools/sync.sh", "push")
    c.expect(not (c.gpu / "other/.intft-work").exists(), "push marked a folder that existed before")


@case
def sync_push_refusals(c):
    """push refuses a config.local.sh that sets CPU_ values, and work paths unfit for a remote command line"""
    for line in ("CPU_HOST='alice@cpu-box.invalid'\n", "  export CPU_WORK=/x/y\n"):
        c.gpu_cfg(extra=line)
        p = c.refused("tools/sync.sh", "push", what=f"push with {line.strip()!r} in config.local.sh")
        c.leaks(p.stdout, "the refusal")
    for w in ("work", "", "/x/../y", "/x/a b", "/x/$(id)", "/"):
        c.gpu_cfg(REMOTE_WORK=w)
        c.refused("tools/sync.sh", "push", what=f"push with REMOTE_WORK={w!r}")
    c.gpu_cfg()
    c.refused("tools/sync.sh", "push", "extra", what="push with an argument")
    (c.ws / "config.local.sh").unlink()
    c.refused("tools/sync.sh", "push", what="push without config.local.sh")


@case
def sync_push_results(c):
    """push-results copies HEAD's versions of the files named, byte for byte, creating the marked work dir"""
    files = ["results/a/summary.md", EXPECT]
    p = c.ok("tools/sync.sh", "push-results", *files)
    for f in files:
        h = c.gpu / "work/repo" / f
        c.expect(h.is_file() and h.read_bytes() == (c.ws / f).read_bytes(), f"{f} not copied as committed")
    c.expect(not (c.gpu / "work/repo/results/a/run.log").exists(), "a file not named was copied")
    c.expect((c.gpu / "work/.intft-work").is_file(), "push-results made the work dir without the marker")
    c.leaks(p.stdout, "push-results' output")


@case
def sync_push_results_refusals(c):
    """push-results copies nothing when a file is outside results/, missing, untracked, changed or a link"""
    (c.ws / "results/a/summary.md").write_text("changed on the workstation\n")
    (c.ws / "results/new.txt").write_text("not committed\n")
    os.symlink("run.log", c.ws / "results/a/link.log")
    for args in (["tools/sync.sh"], ["results/a/summary.md"], ["results/none.md"], ["results/new.txt"],
                 ["results/../tools/sync.sh"], ["results/./a/run.log"], ["results//a/run.log"], ["results/"],
                 ["results/a/link.log"], [f"{c.ws}/results/a/run.log"], ["results/a/run.log", "results/a/summary.md"],
                 []):
        c.refused("tools/sync.sh", "push-results", *args)


def nothing_to_pull(c, p, sub, what):
    """p, a pull of results/SUB the host does not have: status 0, one line saying there is nothing to pull, no host
    details, no folder made."""
    c.status(p, 0, what)
    lines = p.stdout.splitlines()
    c.expect(len([ln for ln in lines if "sync.sh: pull" in ln]) == 1
             and f"sync.sh: pull: the GPU host has no results/{sub}: nothing to pull" in lines,
             f"{what}: no single line saying nothing to pull: {p.stdout!r}")
    c.leaks(p.stdout, what)
    c.expect(not sub or not (c.ws / "results" / sub).exists(), f"{what}: results/{sub} was made")


@case
def sync_pull_statuses(c):
    """a results/ (or results/SUB/) the host does not have is nothing to pull (status 0, one line, no folder made,
    found by one read-only look: rsync does not run); any other failed pull exits 1 (not rsync's status), shows
    rsync's messages without host details and leaves no empty folder; a bad SUB is refused"""
    n = c.log("rsync.log").count("repo/results/")
    nothing_to_pull(c, c.run("tools/sync.sh", "pull"), "", "pull with no work directory on the host")
    c.ok("tools/sync.sh")                                       # the repo copy, still without results/
    nothing_to_pull(c, c.run("tools/sync.sh", "pull"), "", "pull with no results/ on the host")
    c.expect(c.log("rsync.log").count("repo/results/") == n, "rsync ran for a results/ the host does not have")
    c.ok("tools/sync.sh", "push-results", *RESULTS)
    p = c.run("tools/sync.sh", "pull", env={"SBX_RSYNC_FAIL": "results"})
    c.status(p, 1, "pull with a failing rsync")
    c.expect("rsync error: some files could not be transferred" in p.stdout, "rsync's message is not shown")
    nothing_to_pull(c, c.run("tools/sync.sh", "pull", "nothere"), "nothere/", "pull of a folder the host lacks")
    nothing_to_pull(c, c.run("tools/sync.sh", "pull", "a/nothere"), "a/nothere/", "pull of a subfolder it lacks")
    (c.gpu / "work/repo/results/plain").write_text("a file, not a folder\n")
    p = c.run("tools/sync.sh", "pull", "plain")
    c.status(p, 1, "pull of a results/SUB that is a file on the host")
    c.expect(not (c.ws / "results/plain").exists(), "the failed pull left results/plain")
    c.leaks(p.stdout, "pull of a file")
    secret = c.gpu / "work/repo/results/a/unreadable"
    secret.mkdir()
    (secret / "x.txt").write_text("no permission to read\n")
    secret.chmod(0)
    p = c.run("tools/sync.sh", "pull", "a")
    secret.chmod(0o755)
    c.status(p, 1, "pull of a folder with an unreadable folder")
    c.expect("unreadable" in p.stdout, f"rsync's message naming the folder is not shown: {p.stdout!r}")
    c.leaks(p.stdout, f"rsync's message of a failed pull {p.stdout!r}")
    for sub in ("../x", "/x", "a b", "a;b"):
        c.refused("tools/sync.sh", "pull", sub)
    c.refused("tools/sync.sh", "pull", "a", "b")
    c.ok("tools/sync.sh", "pull")


def pull_fails(c, sub, what):
    """A pull of results/SUB that must exit 1 without saying there is nothing to pull, without running rsync,
    making nothing locally and naming no host detail or absolute path."""
    n = c.log("rsync.log").count("repo/results/")
    top = c.ws / "results" / sub.split("/")[0]
    had = top.exists()
    p = c.run("tools/sync.sh", "pull", sub)
    c.status(p, 1, what)
    c.expect("nothing to pull" not in p.stdout, f"{what}: says there is nothing to pull: {p.stdout!r}")
    c.expect(c.log("rsync.log").count("repo/results/") == n, f"{what}: rsync ran")
    c.expect(had or not top.exists(), f"{what}: results/{sub.split('/')[0]} was made")
    c.leaks(p.stdout, what)
    c.no_abs_paths(p.stdout, what)


@case
def sync_pull_look(c):
    """pull's look says "nothing to pull" only when the nearest existing part of results/SUB's path on the host is a
    folder that can be listed and lacks the next part: a SUB under a folder that cannot be read, under a file or
    under a dangling link exits 1, with a message naming no host path, rsync not run and nothing made locally"""
    nothing_to_pull(c, c.run("tools/sync.sh", "pull", "x/y"), "x/y/", "pull of results/x/y, no work directory")
    c.ok("tools/sync.sh")                                       # a fresh work directory, without results/
    nothing_to_pull(c, c.run("tools/sync.sh", "pull", "x/y"), "x/y/", "pull of results/x/y, no results/")
    c.ok("tools/sync.sh", "push-results", *RESULTS)
    nothing_to_pull(c, c.run("tools/sync.sh", "pull", "a/nothere/deeper"), "a/nothere/deeper/",
                    "pull of results/a/nothere/deeper, missing from results/a/ on")
    host = c.gpu / "work/repo/results"
    (host / "a/locked/x").mkdir(parents=True)
    (host / "a/locked/x/f.txt").write_text("behind a folder that cannot be read\n")
    (host / "a/locked").chmod(0)
    try:
        for sub in ("a/locked/x", "a/locked/x/y", "a/locked/none"):
            pull_fails(c, sub, f"pull of results/{sub}, under a folder that cannot be read")
    finally:
        (host / "a/locked").chmod(0o755)
    (host / "plain").write_text("a file, not a folder\n")
    for sub in ("plain/x", "plain/x/y"):
        pull_fails(c, sub, f"pull of results/{sub}, under a file")
    os.symlink("gone", host / "dangling")
    pull_fails(c, "dangling/x", "pull of results/dangling/x, under a dangling link")
    pull_fails(c, "dangling", "pull of results/dangling, a dangling link")


@case
def sync_pull_partial(c):
    """a pull whose rsync fails after copying some files exits 1, shows rsync's messages without host details,
    replaces the host's paths in the files it copied (which stay) and removes the empty folders it made, up to
    results/SUB when it made that; the folders that were there stay. A pull keeps a local file the host lacks and
    replaces one the host has in another version."""
    c.ok("tools/sync.sh", "push-results", *RESULTS)
    host = c.gpu / "work/repo/results"
    unreadable = [host / "n1/s/bad.log", host / "n2/s/bad.log", host / "n2/s/d/bad.txt", host / "a/e/bad.txt"]
    for f in unreadable:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("no permission to read\n")
        f.chmod(0)
    (host / "n2/s/ok.log").write_text(f"saved {c.gpu}/work/repo/runs/n2/state.pt\nfrom {c.gpu}/models/smol\n")
    # openrsync, the host's rsync in the sandbox, names its current folder, the host's home: on a real host that is
    # /home/USER or /root, which the messages show as <home>; here it is a folder of the sandbox (with the host's
    # name already replaced by <host>), mapped to <home> the same way
    home = f"{c.gpu.parent}/<host>/home"
    try:
        p = c.run("tools/sync.sh", "pull", "n1")
        c.status(p, 1, "pull of results/n1, whose only file cannot be read")
        c.expect(not (c.ws / "results/n1").exists(), "the failed pull left results/n1 (empty folders) behind")
        out = p.stdout.replace(home, "<home>")
        c.leaks(out, f"the failed pull of results/n1: {out!r}")
        p = c.run("tools/sync.sh", "pull", "n2")
        c.status(p, 1, "pull of results/n2, with files that cannot be read")
        out = p.stdout.replace(home, "<home>")
        c.leaks(out, f"the failed pull of results/n2: {out!r}")
        ok = c.ws / "results/n2/s/ok.log"
        if c.expect(ok.is_file(), "the failed pull did not keep results/n2/s/ok.log, which it copied"):
            text = ok.read_text()
            c.leaks(text, "results/n2/s/ok.log after a failed pull")
            c.expect("saved runs/n2/state.pt" in text, f"the host's paths not replaced as pull replaces them: {text!r}")
        c.expect(not (c.ws / "results/n2/s/d").exists(), "the failed pull left the empty folder results/n2/s/d")
        c.expect(not (c.ws / "results/n2/s/bad.log").exists(), "a file that could not be read was made")
        (c.ws / "results/a/local.txt").write_text("written on the workstation only\n")
        (c.ws / "results/a/kept").mkdir()
        p = c.run("tools/sync.sh", "pull", "a")
        c.status(p, 1, "pull of results/a, with a new folder whose only file cannot be read")
        c.expect((c.ws / "results/a/summary.md").is_file(), "the failed pull removed results/a/summary.md")
        c.expect((c.ws / "results/a/kept").is_dir(), "the failed pull removed the empty folder results/a/kept, "
                 "which was there before")
        c.expect(not (c.ws / "results/a/e").exists(), "the failed pull left the empty folder results/a/e")
    finally:
        for f in unreadable:
            f.chmod(0o644)
    for f in unreadable:
        f.unlink()
    (host / "a/summary.md").write_text("summary of run a, written again on the host\n")
    c.ok("tools/sync.sh", "pull", "a")
    c.expect((c.ws / "results/a/local.txt").is_file(), "pull removed a local file the host lacks")
    c.expect((c.ws / "results/a/summary.md").read_text() == "summary of run a, written again on the host\n",
             "pull did not replace a local file with the host's other version")


@case
def sync_push_messages(c):
    """a failed push or push-results exits 1 and shows ssh's, rsync's and tar's messages with the host's name, port,
    work directory and home folders replaced: no value of config.local.sh reaches the terminal (or, through
    tools/precision_round.sh, a step log under results/)"""
    down = {"SBX_DOWN": "gpu-box.invalid"}
    for args in (["push"], ["push-results", "results/a/summary.md"]):
        p = c.run("tools/sync.sh", *args, env=down)
        c.status(p, 1, f"{args[0]} to a host that refuses the connection")
        c.expect("Connection refused" in p.stdout, f"{args[0]}: ssh's message is not shown: {p.stdout!r}")
        c.leaks(p.stdout, f"{args[0]} to a host that refuses the connection: {p.stdout!r}")
    c.ok("tools/sync.sh")
    shutil.rmtree(c.gpu / "work/repo")
    (c.gpu / "work/repo").write_text("a file where the repo copy goes\n")
    for args in (["push"], ["push-results", "results/a/summary.md"]):
        p = c.run("tools/sync.sh", *args)
        c.status(p, 1, f"{args[0]} onto a file where the repo copy goes")
        c.expect(len(p.stdout.splitlines()) > 1, f"{args[0]}: the host's message is not shown: {p.stdout!r}")
        c.leaks(p.stdout, f"{args[0]} onto a file where the repo copy goes: {p.stdout!r}")


def fetch_host(c):
    """The GPU host's work directory with job chains and logs as they were left there; returns (files, expected):
    the PATHs relative to it and each file's text once the host's paths are replaced as pull replaces them."""
    w, md = f"{c.gpu}/work", f"{c.gpu}/models"
    host = {"repo/runs/chain7.sh": (f"#!/bin/sh\ncd {w}/repo && python3 finetune.py --model {md}/smol "
                                    f"--out {w}/repo/runs/x 2>&1 | tail\nls {md}/other\n"),
            "repo/runs/chain7.log": ('  File "/srv/envs/int/lib/python3.12/site-packages/torch/nn/x.py", line 1, in f\n'
                                     f"saved {w}/repo/runs/x/state.pt\n"
                                     "cache /home/bob/.cache/hf and /root/.cache, device /dev/root\n"),
            "phase5.sh": f"cd {w}/repo && sh runs/chain7.sh\n",
            "env_check.json": json.dumps({"python": "/home/bob/venv/bin/python", "cwd": f"{w}/repo"}) + "\n",
            "notes.txt": "no host path here\n"}
    expected = {"repo/runs/chain7.sh": ("#!/bin/sh\ncd <REMOTE_WORK>/repo && python3 finetune.py --model "
                                        "<MODEL_TINYLLAMA> --out runs/x 2>&1 | tail\nls <MODELS_DIR>/other\n"),
                "repo/runs/chain7.log": ('  File "<site>/torch/nn/x.py", line 1, in f\nsaved runs/x/state.pt\n'
                                         "cache <home>/.cache/hf and <home>/.cache, device /dev/root\n"),
                "phase5.sh": "cd <REMOTE_WORK>/repo && sh runs/chain7.sh\n",
                "env_check.json": json.dumps({"python": "<home>/venv/bin/python", "cwd": "<REMOTE_WORK>/repo"}) + "\n",
                "notes.txt": "no host path here\n"}
    for rel, text in host.items():
        (c.gpu / "work" / rel).parent.mkdir(parents=True, exist_ok=True)
        (c.gpu / "work" / rel).write_text(text)
    os.chmod(c.gpu / "work/repo/runs/chain7.sh", 0o755)
    return list(host), expected


@case
def sync_fetch(c):
    """fetch copies named files of the work directory to DEST/PATH, the host's paths replaced as pull does"""
    files, expected = fetch_host(c)
    before = snap(c.root / "hosts")
    results = snap(c.ws / "results")
    p = c.ok("tools/sync.sh", "fetch", *files, "docs/as-run/day")
    for f in files:
        got = c.ws / "docs/as-run/day" / f
        if c.expect(got.is_file(), f"{f} was not fetched to docs/as-run/day/{f}"):
            c.expect(got.read_text() == expected[f], f"{f}: the host's paths are not replaced as pull does: "
                     f"{got.read_text()!r}")
            c.leaks(got.read_text(), f"the fetched {f}")
    c.expect(os.access(c.ws / "docs/as-run/day/repo/runs/chain7.sh", os.X_OK), "the mode of a script was not kept")
    c.expect(snap(c.root / "hosts") == before, f"fetch changed the host: {diff(before, snap(c.root / 'hosts'))}")
    c.expect(snap(c.ws / "results") == results, "fetch changed results/")
    c.leaks(p.stdout, "fetch's output")
    out = c.dir / "outside"
    c.ok("tools/sync.sh", "fetch", "phase5.sh", f"{out}/")
    c.expect((out / "phase5.sh").is_file() and (out / "phase5.sh").read_text() == expected["phase5.sh"],
             "fetch to an absolute DEST outside the repo did not copy phase5.sh")


@case
def sync_fetch_refusals(c):
    """fetch refuses absolute paths, '.', '..', '//', unsafe characters and a DEST in results/ (also through a link)
    before any contact, and a PATH that is not a regular file in the work directory after a read-only look"""
    fetch_host(c)
    w = c.gpu / "work"
    os.symlink("chain7.sh", w / "repo/runs/link.sh")
    os.symlink(c.gpu / "models", w / "mlink")
    dest = "docs/as-run/r"
    for args in ([f"{w}/phase5.sh", dest], ["../work/phase5.sh", dest], ["repo/../phase5.sh", dest],
                 ["./phase5.sh", dest], ["repo//runs/chain7.sh", dest], ["repo/runs/", dest], ["a b.sh", dest],
                 ["x;touch INJECTED", dest], ["", dest], ["phase5.sh"], []):
        c.refused("tools/sync.sh", "fetch", *args)
    os.symlink(c.ws / "results", c.ws / "reslink")
    (c.ws / "afile").write_text("a file\n")
    dests = ["results", "results/", "results/new", "./results/a", "results/a/new", f"{c.ws}/results/new",
             "reslink/new", "docs/../results/new", "afile", "afile/x", ""]
    if (c.ws / "RESULTS").exists():                     # a file system that ignores case (the Mac's)
        dests.append("RESULTS/new")
    for d in dests:
        c.refused("tools/sync.sh", "fetch", "phase5.sh", d, what=f"fetch phase5.sh {d!r}")
    (c.ws / "inner").mkdir()                            # a link inside DEST that leads a PATH's folder into results/
    os.symlink(c.ws / "results", c.ws / "inner/repo")
    c.refused("tools/sync.sh", "fetch", "repo/runs/chain7.sh", "inner", what="a link inside DEST into results/")
    (c.ws / "inner/phase5.sh").mkdir()                  # DEST/PATH is a folder: mv would move the file into it
    c.refused("tools/sync.sh", "fetch", "phase5.sh", "inner", what="DEST/PATH a folder")
    for bad in ("repo/runs/none.sh", "repo/runs", "repo/runs/link.sh", "mlink/smol/config.json"):
        p = c.refused("tools/sync.sh", "fetch", "phase5.sh", bad, dest, contact=True)
        c.expect(bad in p.stdout, f"the refusal does not name {bad}")
        c.leaks(p.stdout, "the refusal")
    c.gpu_cfg(REMOTE_WORK=f"{c.gpu}/nowork")
    c.refused("tools/sync.sh", "fetch", "phase5.sh", dest, contact=True, what="fetch without a work directory")
    c.expect(not (c.ws / "docs").exists(), "a refused fetch created DEST")
    c.expect("INJECTED" not in c.log("ssh.log") + c.log("rsync.log"), "an injected command reached a host")


@case
def sync_fetch_failures(c):
    """a copy that fails, or an unreachable host, is 1, and DEST stays as it was: no file with the host's paths"""
    files, _ = fetch_host(c)
    p = c.run("tools/sync.sh", "fetch", "phase5.sh", "repo/runs/chain7.sh", "docs/x", env={"SBX_RSYNC_FAIL": "chain7"})
    c.status(p, 1, "fetch with the second file's copy failing")
    c.expect(not (c.ws / "docs").exists(), "a failed fetch left files or folders in DEST")
    c.leaks(p.stdout, "the failure")
    p = c.run("tools/sync.sh", "fetch", *files, "docs/x", env={"SBX_DOWN": "gpu-box.invalid"})
    c.status(p, 1, "fetch with the GPU host down")
    c.expect(not (c.ws / "docs").exists(), "fetch with the host down created DEST")
    c.leaks(p.stdout, "the failure")


def scrub_setup(c):
    """The configs of the scrub cases, with every value privacy_check.py derives a pattern from a host detail: ssh by
    its plain name (scrub reads only the port from it and contacts no host), CPU_PY in the CPU host's folder, and a
    checkpoint and a release folder outside MODELS_DIR. Returns the two config files."""
    c.gpu_cfg(REMOTE_RSYNC_SSH="ssh -p 2200", MODEL_TINYLLAMA=f"{c.gpu}/checkpoints-tl/tinyllama",
              RELEASE_DIR=f"{c.gpu}/release")
    c.cpu_cfg(CPU_RSYNC_SSH="ssh -p 2222", CPU_PY=f"{c.cpu}/venv/bin/python3")
    return [c.ws / "config.local.sh", c.ws / "config.cpu.local.sh"]


def scrub_lines(c):
    """[(a line as the tools print it, the line after scrub)]: every kind of value of scrub_setup's configs."""
    g, gw, cw, cpu = c.gpu, f"{c.gpu}/work", f"{c.cpu}/work", c.cpu
    return [
        ("== a.1: python3 finetune.py --steps 2 (exit 0)", None),
        (f"rsync -a -e 'ssh -p 2200' bob@gpu-box.invalid:{gw}/repo/results/a/ results/a/",
         "rsync -a -e 'ssh -p <port>' <REMOTE_HOST>:results/a/ results/a/"),
        ("ssh: connect to host gpu-box.invalid port 2200: Connection refused",
         "ssh: connect to host <REMOTE_HOST> port <port>: Connection refused"),
        ("Warning: Permanently added '[gpu-box.invalid]:2200' (ED25519) to the list of known hosts.",
         "Warning: Permanently added '[<REMOTE_HOST>]:<port>' (ED25519) to the list of known hosts."),
        ("bob@gpu-box.invalid: Permission denied (publickey).", "<REMOTE_HOST>: Permission denied (publickey)."),
        ("step 1 loss 0.5000 lr 0.001", None),
        (f'  File "{gw}/repo/intft/core.py", line 12, in step', '  File "intft/core.py", line 12, in step'),
        (f"wrote {gw}/runs/a/state.pt", "wrote <REMOTE_WORK>/runs/a/state.pt"),
        (f"python3 finetune.py --model {g}/checkpoints-tl/tinyllama --cache {g}/models --tools {g}/release/bin",
         "python3 finetune.py --model <MODEL_TINYLLAMA> --cache <MODELS_DIR> --tools <RELEASE_DIR>/bin"),
        ("Connection to gpu-box.invalid closed by remote host.", "Connection to <REMOTE_HOST> closed by remote host."),
        (f"cd {cw}/repo && flock -E 75 -w 7200 {cpu}/locks/bench.lock env OMP_NUM_THREADS=4 "
         f"{cpu}/venv/bin/python3 tools/determinism.py --pairs cpu:ref",
         "cd <CPU_WORK>/repo && flock -E 75 -w 7200 <CPU_LOCK> env OMP_NUM_THREADS=4 <CPU_PY>/python3 "
         "tools/determinism.py --pairs cpu:ref"),
        (f"rsync -a -e 'ssh -p 2222' alice@cpu-box.invalid:{cw}/repo/results/determinism/x.json x.json",
         "rsync -a -e 'ssh -p <port>' <CPU_HOST>:results/determinism/x.json x.json"),
        ("ssh: connect to host cpu-box.invalid port 2222: Connection timed out",
         "ssh: connect to host <CPU_HOST> port <port>: Connection timed out"),
        ("alice@cpu-box.invalid: Permission denied (publickey).", "<CPU_HOST>: Permission denied (publickey)."),
        (f'  File "{cw}/repo/tools/determinism.py", line 40, in main',
         '  File "tools/determinism.py", line 40, in main'),
        ("", None),
        ("\tdone in 12.5 s", None),
    ]


@case
def sync_scrub(c):
    """scrub replaces, in place, every value privacy_check.py derives from the two configs in a log of the tools'
    kinds of lines (privacy_check --files then finds none); all other text stays byte-identical, a file without
    such values is not touched, and a second scrub changes nothing"""
    cfgs = scrub_setup(c)
    sys.path.insert(0, str(REPO / "tools"))
    import privacy_check                                 # noqa: E402  (the tool's own derivation of the patterns)
    pats, _ = privacy_check.load_patterns(c.ws, None, cfgs, example=REPO / "config.example.sh")
    lines = scrub_lines(c)
    before = "\n".join(b for b, _ in lines) + "\n"
    after = "\n".join(b if a is None else a for b, a in lines) + "\n"
    c.expect(len(pats) > 10, f"privacy_check derives only {len(pats)} patterns from the sandbox's configs")
    missing = [f"{src} {what}" for src, what, rx in pats if not rx.search(before)]
    c.expect(not missing, f"the log does not hold these values of the configs: {missing}")
    d = c.ws / "results/round-x"
    d.mkdir()
    log, other = d / "a.1.log", d / "notes.txt"
    log.write_text(before)
    plain = "batch 2200 of 2222, port 22000, -p 22001, report 2200, x]:22000\nno newline at the end"
    other.write_text(plain)
    keep = snap(d)
    p = c.ok("tools/sync.sh", "scrub", "results/round-x/a.1.log", "results/round-x/notes.txt")
    c.expect(p.stdout == "scrub: 1 of 2 file(s) changed\n", f"scrub's output: {p.stdout!r}")
    got = log.read_text()
    c.expect(got == after, "the scrubbed log differs from the expected text: " + "; ".join(
        f"{g!r} != {w!r}" for g, w in zip(got.splitlines(), after.splitlines()) if g != w)[:600])
    c.expect(snap(d)["notes.txt"] == keep["notes.txt"], "scrub touched a file without host details")
    q = subprocess.run([sys.executable, "-B", str(REPO / "tools/privacy_check.py"), "--root", str(c.ws), "--files",
                        "results/round-x/a.1.log", "--config", str(cfgs[0]), "--config", str(cfgs[1]),
                        "--example", str(REPO / "config.example.sh")], capture_output=True, text=True)
    c.expect(q.returncode == 0 and " 0 matches in 0 of 1 files" in q.stdout,
             f"privacy_check after scrub: status {q.returncode}: {q.stdout.strip()[-300:]}")
    keep = snap(d)
    p = c.ok("tools/sync.sh", "scrub", f"{log}", "results/round-x/notes.txt")
    c.expect(p.stdout == "scrub: 0 of 2 file(s) changed\n", f"the second scrub's output: {p.stdout!r}")
    c.expect(snap(d) == keep, f"a second scrub changed a file: {diff(keep, snap(d))}")
    c.cpu_cfg(off=True)                                  # no second machine: its values are not this scrub's
    log.write_text("ssh -p 2222 alice@cpu-box.invalid, port 2200\n")
    c.ok("tools/sync.sh", "scrub", "results/round-x/a.1.log")
    c.expect(log.read_text() == "ssh -p 2222 alice@cpu-box.invalid, port <port>\n",
             f"scrub without config.cpu.local.sh: {log.read_text()!r}")


@case
def sync_scrub_refusals(c):
    """scrub refuses the whole call (2, no file changed, no host contacted) unless every FILE is a regular file
    under results/ reached through no symbolic link; a file it cannot write is 1 and named, the others scrubbed"""
    scrub_setup(c)
    d = c.ws / "results/r"
    d.mkdir()
    text = f"wrote {c.gpu}/work/runs/a/state.pt\n"
    for n in ("a.log", "b.log"):
        (d / n).write_text(text)
    (c.ws / "outside.log").write_text(text)
    os.symlink("a.log", d / "link.log")
    os.symlink("r", c.ws / "results/linked")
    (c.ws / "elsewhere").mkdir()
    os.symlink(c.ws / "results", c.ws / "elsewhere/res")
    for args in ([], ["outside.log"], [f"{c.ws}/outside.log"], ["tools/sync.sh"], ["results/r/link.log"],
                 ["results/linked/a.log"], ["elsewhere/res/r/a.log"], ["results/r/none.log"], ["results/r"],
                 ["results/r/../r/a.log"], ["results/./r/a.log"], ["results//r/a.log"],
                 ["results/r/a.log", "outside.log"], ["results/r/a.log", "results/r/link.log"]):
        p = c.refused("tools/sync.sh", "scrub", *args)
        c.leaks(p.stdout, f"scrub {args}'s refusal")
    c.expect((c.ws / "outside.log").read_text() == text, "a refused scrub changed outside.log")
    (d / "a.log").chmod(0o444)
    p = c.run("tools/sync.sh", "scrub", "results/r/b.log", "results/r/a.log")
    (d / "a.log").chmod(0o644)
    c.status(p, 1, "scrub with a file it cannot write")
    c.expect("results/r/a.log" in p.stdout and "scrub: 1 of 2 file(s) changed" in p.stdout,
             f"the failure does not name the file, or the count is missing: {p.stdout!r}")
    c.expect((d / "a.log").read_text() == text, "the file scrub could not write changed")
    c.expect((d / "b.log").read_text() == "wrote <REMOTE_WORK>/runs/a/state.pt\n", "the writable file was not scrubbed")
    c.leaks(p.stdout, "scrub's failure")
    os.rename(c.ws / "results", c.ws / "results-real")
    os.symlink("results-real", c.ws / "results")
    p = c.run("tools/sync.sh", "scrub", "results/r/a.log")
    c.status(p, 2, "scrub with results/ a symbolic link")
    c.expect((d.parent.parent / "results-real/r/a.log").read_text() == text, "scrub through a linked results/ "
             "changed the file")


def address_lines():
    """[(line, the line after scrub or None when scrub leaves it, a message line of ssh, rsync, scp or sftp)]"""
    return [
        (f"Connection closed by {D4}.31 port 2200", "Connection closed by <address> port 2200", True),
        (f"Connection reset by {D6}:77::31 port 2200", "Connection reset by <address> port 2200", True),
        (f"Warning: Permanently added '[host.invalid]:2200,[{D4}.10]:2200' (ED25519) to the list of known hosts.",
         "Warning: Permanently added '[host.invalid]:2200,[<address>]:2200' (ED25519) to the list of known hosts.",
         True),
        (f"The authenticity of host '[host.invalid]:2200 ([{D4}.10]:2200)' can't be established.",
         "The authenticity of host '[host.invalid]:2200 ([<address>]:2200)' can't be established.", True),
        (f"ssh: connect to host {v6(7)} port 22: Network is unreachable",
         "ssh: connect to host <address> port 22: Network is unreachable", True),
        (f"ssh: connect to host {v6('1%en0')} port 22: Connection refused",
         "ssh: connect to host <address> port 22: Connection refused", True),
        (f"debug1: Connecting to host.invalid [{D6}:0:0:0:0:0:5] port 22.",
         "debug1: Connecting to host.invalid [<address>] port 22.", True),
        (f"debug1: Connection established at 12:34:56.789 via {D4}.31, OpenSSH_9.6p1, LibreSSL 3.3.6",
         "debug1: Connection established at 12:34:56.789 via <address>, OpenSSH_9.6p1, LibreSSL 3.3.6", True),
        (f"Connection to {D4}.31 closed by remote host.", "Connection to <address> closed by remote host.", True),
        (f"Received disconnect from {v6(31)} port 2200:11: Bye Bye",
         "Received disconnect from <address> port 2200:11: Bye Bye", True),
        (f"Disconnected from {D6}::ffff:{D4}.9 port 2200", "Disconnected from <address> port 2200", True),
        (f"Connection reset by ::ffff:{D4}.9 port 22", "Connection reset by <address> port 22", True),
        (f"packet_write_wait: Connection to {D4}.31 port 2200: Broken pipe",
         "packet_write_wait: Connection to <address> port 2200: Broken pipe", True),
        (f"rsync: connection unexpectedly closed by {D4}.31 (0 bytes received so far) [Receiver]",
         "rsync: connection unexpectedly closed by <address> (0 bytes received so far) [Receiver]", True),
        (f"Accepted publickey for x from {D4}.12 port 50122 ssh2", "Accepted publickey for x from <address> port "
         "50122 ssh2", True),
        (f"Authenticated to host.invalid ([{D4}.10]:2200) using publickey.",
         "Authenticated to host.invalid ([<address>]:2200) using publickey.", True),
        (f"Connection closed by {D4}.31 port 2200 (also {v6(31)})",
         "Connection closed by <address> port 2200 (also <address>)", True),
        (f"openrsync: error connecting to {D4}.31", "openrsync: error connecting to <address>", True),
        ("debug1: client 2.8.0 at 12:34:56, mac aa:bb:cc:dd:ee:ff, 1.2.3.4.5, v1.2.3.4, ::, torch::autograd, 16:9",
         None, True),
        ("rsync error: unexplained error (code 255) at io.c(232) [sender=3.2.7]", None, True),
        ("kex_exchange_identification: read: Connection reset by peer", None, True),
        ("ssh: Could not resolve hostname host.invalid: nodename nor servname provided, or not known", None, True),
        ("client_loop: send disconnect: Broken pipe", None, True),
        ("step 12 at 12:34:56 loss 0.5000", None, False),
        ("elapsed 01:02:03.456, eta 00:10:00", None, False),
        ("heads split 1:2:3, ratio 16:9", None, False),
        ("torch::autograd::Function, std::vector<int64_t>, c10::Error, at::Tensor, c10d::ProcessGroup", None, False),
        ("torch 2.8.0+cpu, transformers 4.57.1, CUDA 12.8, driver 570.124.06, nccl 2.21.5", None, False),
        ('{"loss": 0.1234, "lr": 1e-05, "step": 12, "ids": [192, 0, 2, 31], "t": "12:34:56", "r": "3:4"}', None,
         False),
        (f"relay {D4}.40 is up", None, False),
        (f"mirror at {v6(40)} answers", None, False),
    ]


@case
def sync_scrub_addresses(c):
    """the address rule of tools/host_text.sh: scrub replaces every address (IPv4, IPv6, bracketed, with a zone) on
    a message line of ssh, rsync, scp or sftp by <address> and nothing else; privacy_check.py flags exactly the lines
    scrub changes ("an address in an ssh or rsync message") and none after the scrub; host_msgs replaces every
    address; neither touches times, ratios, "::" scopes, versions or JSON numbers"""
    c.gpu_cfg(REMOTE_RSYNC_SSH="ssh -p 4400")            # ports of their own: 2200 in the lines is no configured port
    c.cpu_cfg(CPU_RSYNC_SSH="ssh -p 4422", CPU_PY=f"{c.cpu}/venv/bin/python")   # not .../remote/...: "remote host"
    cfgs = [c.ws / "config.local.sh", c.ws / "config.cpu.local.sh"]
    lines = address_lines()
    d = c.ws / "results/round-x"
    d.mkdir()
    log, orig = d / "addr.log", d / "addr.orig"
    before = "\n".join(t for t, _, _ in lines) + "\n"
    log.write_text(before)
    orig.write_text(before)
    p = c.ok("tools/sync.sh", "scrub", "results/round-x/addr.log")
    c.expect(p.stdout == "scrub: 1 of 1 file(s) changed\n", f"scrub's output: {p.stdout!r}")
    got = log.read_text().splitlines()
    c.expect(len(got) == len(lines), f"scrub gave {len(got)} lines, wanted {len(lines)}")
    for (t, want, _), g in zip(lines, got):
        c.expect(g == (t if want is None else want), f"scrub: {t!r} gave {g!r}")

    def flagged(rel):
        """privacy_check --files rel: (status, the line numbers of its address matches, one per match, all matches)"""
        q = subprocess.run([sys.executable, "-B", str(REPO / "tools/privacy_check.py"), "--root", str(c.ws), "--files",
                            rel, "--config", str(cfgs[0]), "--config", str(cfgs[1]), "--example",
                            str(REPO / "config.example.sh")], capture_output=True, text=True)
        hits = q.stdout.splitlines()[:-1]
        addr = [int(h.split(":")[1]) for h in hits if "(an address in an ssh or rsync message)" in h]
        return q.returncode, addr, hits

    st, addr, hits = flagged("results/round-x/addr.orig")
    changed = {i for i, (_, want, _) in enumerate(lines, 1) if want is not None}
    n = sum((want or "").count("<address>") for _, want, _ in lines)
    c.expect(st == 1 and set(addr) == changed and len(addr) == n, f"privacy_check flags lines {sorted(set(addr))} "
             f"({len(addr)} addresses), scrub changes {sorted(changed)} ({n} addresses); status {st}")
    st, addr, hits = flagged("results/round-x/addr.log")
    c.expect(st == 0 and not hits, f"privacy_check after scrub: status {st}, {hits[:3]}")
    h = subprocess.run([c.shell, "-c", '. tools/host_text.sh && host_msgs "$@"', "sh", "results/round-x/addr.orig",
                        "bob@gpu-box.invalid", f"{c.gpu}/work", "<REMOTE_WORK>"], cwd=c.ws, env=c._env(None),
                       capture_output=True, text=True)
    out = h.stdout.splitlines()
    c.expect(h.returncode == 0 and len(out) == len(lines), f"host_msgs: status {h.returncode}, {len(out)} lines")
    for (t, want, msg), g in zip(lines, out):
        if not msg and D4 not in t and D6 not in t:
            c.expect(g == t, f"host_msgs changed a line without an address: {t!r} gave {g!r}")
        else:
            c.expect(D4 not in g and D6 not in g and ("<address>" in g) == (D4 in t or D6 in t),
                     f"host_msgs: {t!r} gave {g!r}")


@case
def hosts_mixed_case(c):
    """a host configured in mixed case (bob@Gpu-Box.invalid, alice@Cpu-Box.invalid) is replaced in the lower case ssh
    prints, and in any other case: by scrub, in the ssh messages that push and host_status.sh show (host_msgs), and in
    second_machine.sh's JSON and log (HT_CPU); a path stays case-sensitive"""
    c.gpu_cfg(REMOTE_HOST="bob@Gpu-Box.invalid")
    c.cpu_cfg(CPU_HOST="alice@Cpu-Box.invalid")
    lines = [("ssh: connect to host gpu-box.invalid port 2200: Connection refused",
              "ssh: connect to host <REMOTE_HOST> port <port>: Connection refused"),
             ("bob@gpu-box.invalid: Permission denied (publickey).", "<REMOTE_HOST>: Permission denied (publickey)."),
             ("BOB@GPU-BOX.INVALID and Gpu-Box.Invalid", "<REMOTE_HOST> and <REMOTE_HOST>"),
             ("alice@cpu-box.invalid: Permission denied (publickey).", "<CPU_HOST>: Permission denied (publickey)."),
             ("Connection to CPU-BOX.invalid closed by remote host.",
              "Connection to <CPU_HOST> closed by remote host.")]
    d = c.ws / "results/round-x"
    d.mkdir()
    log = d / "a.1.log"
    log.write_text("".join(f"{t}\n" for t, _ in lines) + f"wrote {c.gpu}/WORK/runs/a\n")
    c.ok("tools/sync.sh", "scrub", "results/round-x/a.1.log")
    got = log.read_text().splitlines()
    for (t, want), g in zip(lines, got):
        c.expect(g == want, f"scrub: {t!r} gave {g!r}")
    c.expect(len(got) == len(lines) + 1 and got[-1].endswith("/<REMOTE_HOST>/WORK/runs/a")
             and "<REMOTE_WORK>" not in got[-1], f"scrub replaced a path in another case: {got[-1:]}")
    p = c.run("tools/sync.sh", "push", env={"SBX_DOWN": "gpu-box.invalid"})
    c.status(p, 1, "push to a host that refuses the connection")
    c.expect("Connection refused" in p.stdout, f"push: ssh's message is not shown: {p.stdout!r}")
    c.leaks(p.stdout, "push to a host that refuses the connection")
    for args in (["tools/sync.sh", "push"], ["tools/host_status.sh"]):
        p = c.run(*args, env={"SBX_SSH_NOISE": "1"})
        c.status(p, 0, f"{args[0]} with ssh's messages")
        c.expect("<host>" in p.stdout, f"{args[0]}: ssh's messages are not shown: {p.stdout[-300:]!r}")
        c.leaks(p.stdout, f"{args[0]} with ssh's messages")
    p = c.run("tools/second_machine.sh", env={"SBX_MODE": "py_rich_error"})
    c.status(p, 3, "second_machine with py_rich_error")
    log = (c.ws / SM_OUT.replace(".json", ".log"))
    c.expect(log.is_file() and "<CPU_HOST>" in log.read_text(), "the log does not name <CPU_HOST>")
    sm_clean_files(c)


@case
def sync_nested_paths(c):
    """a configured path inside another (MODEL_TINYLLAMA inside MODELS_DIR, a CPU_WORK that starts with REMOTE_WORK)
    is replaced as a whole, the longer value first, over both configs: by scrub, and by pull"""
    g = c.gpu
    c.gpu_cfg(MODEL_TINYLLAMA=f"{g}/models/tiny-chat")
    c.cpu_cfg(CPU_WORK=f"{g}/work-cpu")
    lines = [(f"python3 finetune.py --model {g}/models/tiny-chat --cache {g}/models",
              "python3 finetune.py --model <MODEL_TINYLLAMA> --cache <MODELS_DIR>"),
             (f"saved {g}/models/tiny-chat/config.json, not {g}/models/other",
              "saved <MODEL_TINYLLAMA>/config.json, not <MODELS_DIR>/other"),
             (f"cd {g}/work-cpu/repo && ls {g}/work-cpu/runs {g}/work/runs",
              "cd <CPU_WORK>/repo && ls <CPU_WORK>/runs <REMOTE_WORK>/runs"),
             (f'  File "{g}/work-cpu/repo/tools/determinism.py", line 3, in f',
              '  File "tools/determinism.py", line 3, in f'),
             (f'  File "{g}/work/repo/intft/core.py", line 3, in f', '  File "intft/core.py", line 3, in f')]
    d = c.ws / "results/round-x"
    d.mkdir()
    log = d / "a.1.log"
    log.write_text("".join(f"{t}\n" for t, _ in lines))
    c.ok("tools/sync.sh", "scrub", "results/round-x/a.1.log")
    for (t, want), got in zip(lines, log.read_text().splitlines()):
        c.expect(got == want, f"scrub: {t!r} gave {got!r}")
    c.ok("tools/sync.sh", "push-results", *RESULTS)
    (g / "work/repo/results/a/paths.log").write_text(lines[0][0] + "\n" + lines[1][0] + "\n")
    c.ok("tools/sync.sh", "pull", "a")
    got = (c.ws / "results/a/paths.log").read_text() if (c.ws / "results/a/paths.log").is_file() else ""
    c.expect(got == lines[0][1] + "\n" + lines[1][1] + "\n", f"pull: {got!r}")


@case
def sync_scrub_cpu_py_home(c):
    """a CPU_PY under the home folder ($HOME/..., ${HOME}/..., ~/...) is replaced as <CPU_PY> under any home folder
    (/home/USER, /Users/USER, /root) and as written; privacy_check.py then finds none of its folder's names"""
    cfgs = scrub_setup(c)
    lines = [("/home/carol/envs-int/bin/python tools/determinism.py --pairs cpu:ref",
              "<CPU_PY>/python tools/determinism.py --pairs cpu:ref"),
             ('{"python": "/Users/carol/envs-int/bin/python3"}', '{"python": "<CPU_PY>/python3"}'),
             ("exec /root/envs-int/bin/python -V", "exec <CPU_PY>/python -V"),
             ("cache /home/carol/.cache/hf", "cache <home>/.cache/hf")]
    d = c.ws / "results/round-x"
    d.mkdir()
    log = d / "py.log"
    for py in ("$HOME/envs-int/bin/python", "${HOME}/envs-int/bin/python", "~/envs-int/bin/python"):
        c.cpu_cfg(CPU_RSYNC_SSH="ssh -p 2222", CPU_PY=py)
        now = lines + [(f"exec {py} -V", "exec <CPU_PY>/python -V")]     # the config's own text
        log.write_text("".join(f"{t}\n" for t, _ in now))
        c.ok("tools/sync.sh", "scrub", "results/round-x/py.log")
        for (t, want), got in zip(now, log.read_text().splitlines()):
            c.expect(got == want, f"CPU_PY={py}: scrub: {t!r} gave {got!r}")
        q = subprocess.run([sys.executable, "-B", str(REPO / "tools/privacy_check.py"), "--root", str(c.ws),
                            "--files", "results/round-x/py.log", "--config", str(cfgs[0]), "--config", str(cfgs[1]),
                            "--example", str(REPO / "config.example.sh")], capture_output=True, text=True)
        c.expect(q.returncode == 0 and " 0 matches in 0 of 1 files" in q.stdout,
                 f"CPU_PY={py}: privacy_check after scrub: status {q.returncode}: {q.stdout.strip()[-300:]}")


@case
def ssh_messages_filtered(c):
    """ssh's own messages that name the host in brackets with its port and its resolved address are shown by push,
    push-results, pull, pull SUB, fetch and host_status.sh with "]:<port>" and <address> in their place"""
    noise = {"SBX_SSH_NOISE": "1"}
    for args in (["tools/sync.sh", "push"], ["tools/sync.sh", "push-results", *RESULTS], ["tools/sync.sh", "pull"],
                 ["tools/sync.sh", "pull", "a"], ["tools/sync.sh", "fetch", "repo/results/a/run.log", "fetched"],
                 ["tools/host_status.sh"]):
        p = c.run(*args, env=noise)
        shown = " ".join(args[:3])
        c.status(p, 0, shown)
        c.expect("]:<port>" in p.stdout and "<address>" in p.stdout, f"{shown}: ssh's messages are not shown "
                 f"with the port and address replaced: {p.stdout[-300:]!r}")
        c.leaks(p.stdout, f"{shown} with ssh's messages")


@case
def sync_rsync_stdout(c):
    """rsync's messages on stdout (openrsync prints the host's there) are shown as its stderr is, without host
    details: push, pull and fetch"""
    say = {"SBX_RSYNC_STDOUT": f"openrsync: bob@gpu-box.invalid:{c.gpu}/work/repo/x port 2200"}
    c.ok("tools/sync.sh", "push-results", *RESULTS)
    for args in (["push"], ["pull"], ["pull", "a"], ["fetch", "repo/results/a/run.log", "fetched"]):
        p = c.run("tools/sync.sh", *args, env=say)
        c.status(p, 0, " ".join(args))
        c.expect("openrsync: <host>:" in p.stdout, f"{args[0]}: rsync's stdout is not shown: {p.stdout!r}")
        c.leaks(p.stdout, f"{' '.join(args)} with rsync's stdout")


@case
def sync_pull_interrupted(c):
    """a pull interrupted (SIGINT to its process group) after rsync copied files exits 1 with the host's paths
    replaced in what was copied"""
    c.ok("tools/sync.sh", "push-results", *RESULTS)
    (c.gpu / "work/repo/results/a/host.log").write_text(f'wrote {c.gpu}/work/runs/a/state.pt\n  File '
                                                        f'"{c.gpu}/work/repo/intft/core.py", line 3, in f\n')
    for args in (["pull", "a"], ["pull"]):
        f = c.ws / "results/a/host.log"
        f.unlink(missing_ok=True)
        p, _ = c.start("tools/sync.sh", *args, env={"SBX_RSYNC_INT": "repo/results"})
        st = c.done(p)
        c.expect(st == 1, f"{' '.join(args)} interrupted: status {st}, wanted 1")
        if c.expect(f.is_file(), f"{' '.join(args)}: rsync copied nothing before the interrupt"):
            c.expect(f.read_text() == 'wrote <REMOTE_WORK>/runs/a/state.pt\n  File "intft/core.py", line 3, in f\n',
                     f"{' '.join(args)} interrupted: the host's paths are not replaced: {f.read_text()!r}")


# check_pull.sh -----------------------------------------------------------------------------------------------
@case
def check_pull_unchanged(c):
    """the host holds HEAD's results: status 0, the repo untouched, the clone removed"""
    c.ok("tools/sync.sh", "push-results", *RESULTS)
    before = snap(c.ws)
    p = c.run("tools/check_pull.sh")
    c.status(p, 0, "check_pull")
    c.expect(p.stdout.strip().endswith("check_pull: the pull returns HEAD's results/ unchanged"), "wrong last line")
    c.expect(snap(c.ws) == before, f"check_pull changed the repo: {diff(before, snap(c.ws))}")
    p = c.run("tools/check_pull.sh", "a")
    c.status(p, 0, "check_pull a")


@case
def check_pull_changes(c):
    """the host's results differ: each changed and added file is listed, status 1, the repo untouched"""
    c.ok("tools/sync.sh", "push-results", *RESULTS)
    (c.gpu / "work/repo/results/a/summary.md").write_text("summary of run a, written again on the host\n")
    (c.gpu / "work/repo/results/a/new.txt").write_text("new\n")
    (c.gpu / "work/repo/results/b").mkdir()
    (c.gpu / "work/repo/results/b/run.log").write_text(f"wrote {c.gpu}/work/repo/runs/b/x.pt\n")
    before = snap(c.ws)
    p = c.run("tools/check_pull.sh")
    c.status(p, 1, "check_pull")
    for line in ("changed: results/a/summary.md (+1 -1 lines)", "added:   results/a/new.txt",
                 "added:   results/b/run.log",
                 "check_pull: the pull would change 1 and add 2 file(s) under results/"):
        c.expect(line in p.stdout, f"check_pull does not print {line!r}")
    c.leaks(p.stdout, "check_pull's output")
    c.expect(snap(c.ws) == before, f"check_pull changed the repo: {diff(before, snap(c.ws))}")
    p = c.run("tools/check_pull.sh", "a")
    c.status(p, 1, "check_pull a")
    c.expect("change 1 and add 1 file(s) under results/a/" in p.stdout, "check_pull a: wrong count")


@case
def check_pull_failures(c):
    """no results on the host: nothing to pull, status 0; a failing rsync: 1; refusals: 2; the clone is removed in
    every case"""
    before = snap(c.ws)
    p = c.run("tools/check_pull.sh")
    c.status(p, 0, "check_pull with nothing on the host")
    c.expect("nothing to pull" in p.stdout and p.stdout.strip().endswith("unchanged"),
             f"check_pull does not say that there was nothing to pull: {p.stdout!r}")
    c.ok("tools/sync.sh", "push-results", *RESULTS)
    p = c.run("tools/check_pull.sh", env={"SBX_RSYNC_FAIL": "results"})
    c.status(p, 1, "check_pull with a failing rsync")
    c.expect("the pull failed" in p.stdout, "check_pull does not say that the pull failed")
    c.leaks(p.stdout, "check_pull with a failing rsync")
    for sub in ("../x", "/x", "a b"):
        c.refused("tools/check_pull.sh", sub)
    c.refused("tools/check_pull.sh", "a", "b")
    c.expect(snap(c.ws) == before, "check_pull changed the repo")
    (c.ws / "config.local.sh").unlink()
    c.refused("tools/check_pull.sh", what="check_pull without config.local.sh")


# host_status.sh ----------------------------------------------------------------------------------------------
@case
def host_status_listing(c):
    """both hosts listed, read-only, relative paths and no host details"""
    p = c.run("tools/host_status.sh")
    c.status(p, 0, "host_status before any push")
    c.expect(p.stdout.count("work directory: none") == 2, "a missing work directory is not reported as none")
    c.populate()
    (c.gpu / "work/notes.txt").write_text("someone's notes\n")
    (c.cpu / "locks/bench.lock").unlink()
    before = snap(c.root / "hosts")
    p = c.run("tools/host_status.sh")
    c.status(p, 0, "host_status")
    for s in ("GPU host:", "second machine:", "disk:", "GPU 0: Sandbox GPU, 1234 MiB of 24564 MiB used",
              "shared lock: free", "shared lock: no lock file", "marked as made by the tools", "repo/runs/a/",
              "repo/results/a/", "repo/results/determinism/", "models/smol/", "notes.txt",
              "<- not made by these tools"):
        c.expect(s in p.stdout, f"host_status does not print {s!r}")
    c.expect(p.stdout.count("<- not made by these tools") == 1, "known entries are flagged as foreign")
    c.expect(snap(c.root / "hosts") == before, f"host_status changed a host: {diff(before, snap(c.root / 'hosts'))}")
    c.leaks(p.stdout, "host_status' output")
    c.no_abs_paths(p.stdout, "host_status")


@case
def host_status_lock_and_down(c):
    """a held lock is reported; an unreachable host gives status 1, the other is still listed, no host details"""
    c.ok("tools/sync.sh", "push")
    with held(c.gpu / "locks/gpu.lock"):
        p = c.run("tools/host_status.sh")
    c.status(p, 0, "host_status with the GPU lock held")
    c.expect("shared lock: held (a job is running)" in p.stdout, "a held lock is not reported")
    p = c.run("tools/host_status.sh", env={"SBX_DOWN": "cpu-box.invalid"})
    c.status(p, 1, "host_status with the second machine down")
    c.expect("marked as made by the tools" in p.stdout, "the GPU host is not listed when the other is down")
    c.expect("could not list it" in p.stdout, "an unreachable host is not reported")
    c.leaks(p.stdout, "host_status' output")
    c.cpu_cfg(off=True)
    n = c.log("ssh.log").count("cpu-box.invalid ::")
    p = c.run("tools/host_status.sh")
    c.status(p, 0, "host_status without config.cpu.local.sh")
    c.expect("second machine: not configured" in p.stdout, "a missing config.cpu.local.sh is not reported")
    c.expect(c.log("ssh.log").count("cpu-box.invalid ::") == n, "the unconfigured second machine was contacted")


@case
def host_status_refusals(c):
    """values unfit for a remote command line are refused before any host is contacted"""
    for over in ({"REMOTE_WORK": "work"}, {"REMOTE_WORK": "/x/../y"}, {"LOCK": "/x/a b"}, {"REMOTE_HOST": "a;b"}):
        c.gpu_cfg(**over)
        c.refused("tools/host_status.sh", what=f"host_status with {over}")
    c.gpu_cfg()
    c.cpu_cfg(CPU_WORK="/x/$(id)")
    c.refused("tools/host_status.sh", what="host_status with CPU_WORK='/x/$(id)'")
    c.cpu_cfg()
    c.refused("tools/host_status.sh", "gpu", what="host_status with an argument")
    (c.ws / "config.local.sh").unlink()
    c.refused("tools/host_status.sh", what="host_status without config.local.sh")


# clean_hosts.sh ----------------------------------------------------------------------------------------------
@case
def clean_plan_then_remove(c):
    """the plan removes nothing; --yes removes the work dirs and nothing outside them (links not followed)"""
    c.populate()
    keep = c.gpu / "keep"
    keep.mkdir()
    (keep / "keep.txt").write_text("outside the work directory\n")
    os.symlink(keep, c.gpu / "work/repo/runs/linkdir")
    os.symlink(keep / "keep.txt", c.gpu / "work/repo/linkfile")
    models, locks = snap(c.gpu / "models"), (snap(c.gpu / "locks"), snap(c.cpu / "locks"))
    before = snap(c.root / "hosts")
    p = c.run("tools/clean_hosts.sh")
    c.status(p, 0, "clean_hosts (plan)")
    c.expect(snap(c.root / "hosts") == before, f"the plan changed a host: {diff(before, snap(c.root / 'hosts'))}")
    c.expect(p.stdout.strip().endswith("run again with --yes to remove the entries listed"), "wrong last line")
    for s in ("GPU host:", "second machine:", "repo/", "models/smol/", ".intft-work"):
        c.expect(s in p.stdout, f"the plan does not list {s!r}")
    c.leaks(p.stdout, "the plan")
    c.no_abs_paths(p.stdout, "the plan")
    p = c.run("tools/clean_hosts.sh", "--yes")
    c.status(p, 0, "clean_hosts --yes")
    c.expect(not (c.gpu / "work").exists(), "the GPU host's work directory is left")
    c.expect(not (c.cpu / "work").exists(), "the second machine's work directory is left")
    c.expect((keep / "keep.txt").is_file(), "a file outside the work directory was removed through a link")
    c.expect(snap(c.gpu / "models") == models, "the GPU host's checkpoints changed")
    c.expect((snap(c.gpu / "locks"), snap(c.cpu / "locks")) == locks, "a lock file changed")
    c.expect(p.stdout.count("removed the work directory: nothing is left") == 2, "the removal is not reported")
    c.leaks(p.stdout, "clean_hosts --yes")
    c.no_abs_paths(p.stdout, "clean_hosts --yes")
    p = c.run("tools/clean_hosts.sh", "--yes")
    c.status(p, 0, "clean_hosts --yes again")
    c.expect(p.stdout.count("nothing to do") == 2, "a missing work directory is not nothing to do")


@case
def clean_refuses_paths(c):
    """work directories that are not a folder of their own are refused before anything is listed or removed"""
    c.populate(model=False)
    os.symlink(c.gpu / "work", c.gpu / "worklink")
    for w in ("/intft-sandbox-x", "/etc/intft-sandbox-x", "/usr/local/intft-sandbox-x", "/var/lib/intft-sandbox-x",
              "/home/intft-sandbox-x", "/Users/intft-sandbox-x", "/System/intft-sandbox-x", f"{c.gpu}/home",
              str(c.gpu), f"{c.gpu}/worklink"):
        c.gpu_cfg(REMOTE_WORK=w)
        shown = w.replace(str(c.gpu), "<gpu>")
        for mode in ([], ["--yes"], ["--adopt"]):
            p = c.refused("tools/clean_hosts.sh", *mode, "gpu", contact=True,
                          what=f"clean_hosts {' '.join(mode)} with REMOTE_WORK={shown}")
            c.leaks(p.stdout, f"the refusal of {shown}")
    for w in ("work", "/x/../y", "/x/a b", "/x/$(id)"):
        c.gpu_cfg(REMOTE_WORK=w)
        c.refused("tools/clean_hosts.sh", "--yes", "gpu", what=f"clean_hosts --yes with REMOTE_WORK={w!r}")
    c.gpu_cfg()
    c.cpu_cfg(CPU_WORK=f"{c.cpu}/home")
    c.refused("tools/clean_hosts.sh", "--yes", "cpu", contact=True, what="clean_hosts --yes with CPU_WORK=its home")


@case
def clean_refuses_unmarked(c):
    """no marker: refused; --adopt lists and writes the marker, removing nothing; then --yes removes"""
    (c.gpu / "work/repo/runs").mkdir(parents=True)
    (c.gpu / "work/repo/runs/old.log").write_text("old\n")
    c.refused("tools/clean_hosts.sh", "gpu", contact=True, what="the plan without a marker")
    c.refused("tools/clean_hosts.sh", "--yes", "gpu", contact=True, what="--yes without a marker")
    before = snap(c.gpu / "work/repo")
    p = c.run("tools/clean_hosts.sh", "--adopt", "gpu")
    c.status(p, 0, "clean_hosts --adopt")
    m = c.gpu / "work/.intft-work"
    c.expect(m.is_file() and "adopted by tools/clean_hosts.sh --adopt" in m.read_text(), "--adopt wrote no marker")
    c.expect(snap(c.gpu / "work/repo") == before, "--adopt changed the work directory's entries")
    c.expect("repo/" in p.stdout, "--adopt does not list the entries")
    c.refused("tools/clean_hosts.sh", "--adopt", "--yes", what="--adopt --yes")
    c.refused("tools/clean_hosts.sh", "--force", what="an unknown option")
    c.refused("tools/clean_hosts.sh", "gpu", "cpu", what="two host arguments")
    c.ok("tools/clean_hosts.sh", "--yes", "gpu")
    c.expect(not (c.gpu / "work").exists(), "the adopted work directory is left")
    (c.cpu / "work").mkdir()
    (c.cpu / "work/.intft-work").mkdir()
    c.refused("tools/clean_hosts.sh", "--adopt", "cpu", contact=True, what="--adopt over a foreign .intft-work")


@case
def clean_refuses_held_lock(c):
    """a held lock on either host refuses the whole run: nothing is removed on the other host either"""
    c.populate(model=False)
    with held(c.gpu / "locks/gpu.lock"):
        c.refused("tools/clean_hosts.sh", "--yes", contact=True, what="--yes with the GPU lock held")
    with held(c.cpu / "locks/bench.lock"):
        p = c.refused("tools/clean_hosts.sh", "--yes", contact=True, what="--yes with the CPU lock held")
        c.expect("the shared lock is held" in p.stdout, "the held lock is not named")
    locks = [c.gpu / "locks/gpu.lock", c.cpu / "locks/bench.lock"]
    for lock in locks:
        lock.unlink()
    c.ok("tools/clean_hosts.sh")
    c.expect(all(not lock.exists() for lock in locks), "the plan created a missing lock file")
    c.ok("tools/clean_hosts.sh", "--yes")
    c.expect(all(lock.is_file() for lock in locks), "cleanup skipped a host's missing lock file")


@case
def clean_refuses_unpulled_results(c):
    """the GPU host's results differ from HEAD: refused until they are HEAD's again (push-results)"""
    c.populate(model=False)
    (c.gpu / "work/repo/results/a/summary.md").write_text("written again on the host, never pulled\n")
    p = c.refused("tools/clean_hosts.sh", "--yes", contact=True, what="--yes with unpulled results")
    c.expect("changed: results/a/summary.md" in p.stdout, "the differing result is not listed")
    results = c.gpu / "work/repo/results"
    saved = results.with_name("saved-results")
    results.rename(saved)
    results.write_text("a result mistakenly written as a single file\n")
    p = c.run("tools/clean_hosts.sh", "--yes", "gpu")
    c.expect(p.returncode != 0 and results.is_file(), "cleanup treated a results file as absent and removed it")
    results.unlink()
    saved.rename(results)
    c.ok("tools/sync.sh", "push-results", "results/a/summary.md")
    c.ok("tools/clean_hosts.sh", "--yes")
    c.expect(not (c.gpu / "work").exists(), "the work directory is left after push-results")


@case
def clean_refuses_unknown_entries(c):
    """entries the tools do not make are listed and refused unless EXTRA names them; EXTRA is one name each"""
    c.populate(model=False)
    (c.gpu / "work/notes.txt").write_text("notes\n")
    (c.gpu / "work/old-run").mkdir()
    (c.gpu / "work/old-run/f.bin").write_bytes(b"x" * 100)
    p = c.refused("tools/clean_hosts.sh", "--yes", "gpu", contact=True, what="--yes with unknown entries")
    c.expect("notes.txt" in p.stdout and "old-run" in p.stdout, "the unknown entries are not listed")
    for bad in ("../x", ".intft-work", "*", "a/b", ".", "..", "x;y"):
        c.refused("tools/clean_hosts.sh", "--yes", "gpu", env={"EXTRA": bad})
    c.refused("tools/clean_hosts.sh", "--yes", "gpu", env={"EXTRA": "notes.txt"}, contact=True)
    p = c.run("tools/clean_hosts.sh", "gpu", env={"EXTRA": "notes.txt old-run missing-one"})
    c.status(p, 0, "the plan with EXTRA")
    c.expect("missing-one is not in this work directory" in p.stdout, "an absent EXTRA name is not reported")
    c.ok("tools/clean_hosts.sh", "--yes", "gpu", env={"EXTRA": "notes.txt old-run"})
    c.expect(not (c.gpu / "work").exists(), "the EXTRA entries or the work directory are left")


@case
def clean_refuses_protected(c):
    """an entry holding the lock, a checkpoint of the config or CPU_PY is refused"""
    c.populate(model=False)
    (c.gpu / "work/repo/ckpt").mkdir()
    (c.gpu / "work/repo/ckpt/w.bin").write_bytes(b"w")
    c.gpu_cfg(MODEL_TINYLLAMA=f"{c.gpu}/work/repo/ckpt")
    c.refused("tools/clean_hosts.sh", "--yes", "gpu", contact=True, what="--yes with MODEL_TINYLLAMA in repo/")
    (c.gpu / "work/locks").mkdir()
    (c.gpu / "work/locks/gpu.lock").write_text("")
    c.gpu_cfg(LOCK=f"{c.gpu}/work/locks/gpu.lock")
    c.refused("tools/clean_hosts.sh", "--yes", "gpu", env={"EXTRA": "locks"}, contact=True,
              what="--yes with the lock in an EXTRA entry")
    c.gpu_cfg()
    venv = c.cpu / "home/work/models/venv/bin"
    venv.mkdir(parents=True)
    (venv / "python").write_text("")
    (c.cpu / "home/work/.intft-work").write_text("intft work directory: made by the sandbox\n")
    c.cpu_cfg(CPU_WORK=f"{c.cpu}/home/work", CPU_PY="$HOME/work/models/venv/bin/python")
    c.refused("tools/clean_hosts.sh", "--yes", "cpu", contact=True, what="--yes with CPU_PY ($HOME/...) in models/")


@case
def clean_removal_failure(c):
    """an entry that cannot be removed: status 1, it is listed, the marker stays; a rerun finishes"""
    c.populate(model=False)
    stuck = c.gpu / "work/repo/runs/stuck"
    stuck.mkdir()
    (stuck / "f.txt").write_text("f\n")
    os.chmod(stuck, 0o555)
    try:
        p = c.run("tools/clean_hosts.sh", "--yes", "gpu")
        c.status(p, 1, "--yes with a read-only folder")
        c.expect("LEFT" in p.stdout and "left (the marker stays" in p.stdout, "the entry left is not reported")
        c.expect((c.gpu / "work/.intft-work").is_file(), "the marker was removed although an entry is left")
        c.expect((stuck / "f.txt").is_file(), "the file in the read-only folder is gone")
        c.leaks(p.stdout, "the failed removal")
    finally:
        os.chmod(stuck, 0o755)
    c.ok("tools/clean_hosts.sh", "--yes", "gpu")
    c.expect(not (c.gpu / "work").exists(), "the rerun did not finish the removal")


@case
def clean_refuses_results_changed(c):
    """a result written on the GPU host after tools/check_pull.sh compared them is refused under the lock: nothing is
    removed on either host; unchanged results are removed as before"""
    c.populate(model=False)
    hook, real = c.ws / "tools/check_pull.sh", c.ws / "tools/check_pull.real.sh"
    hook.rename(real)
    late = c.gpu / "work/repo/results/a/late.json"
    # the sandbox's hook: compare as tools/check_pull.sh does, then a job on the host writes one more result
    hook.write_text("#!/bin/sh\nst=0; sh \"$(dirname \"$0\")/check_pull.real.sh\" \"$@\" || st=$?\n"
                    f"printf '{{\"late\": 1}}\\n' > '{late}'\nexit $st\n")
    before = snap(c.root / "hosts")
    p = c.run("tools/clean_hosts.sh", "--yes")
    c.status(p, 2, "--yes with a result written after the comparison")
    c.expect("changed since they were compared" in p.stdout, "the refusal does not say the results changed")
    after = snap(c.root / "hosts")
    moved = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    c.expect(moved == {"gpu-box.invalid/work/repo/results/a", "gpu-box.invalid/work/repo/results/a/late.json"},
             f"the hosts changed beyond the late result: {sorted(moved)[:6]}")
    c.leaks(p.stdout, "the refusal of changed results")
    c.no_abs_paths(p.stdout, "the refusal of changed results")
    late.unlink(missing_ok=True)
    # Git records a link's target and a file's executable bit too; neither changes any regular file's contents.
    hook.write_text(f"#!/bin/sh\nsh \"$(dirname \"$0\")/check_pull.real.sh\" \"$@\" && ln -s summary.md '{late}'\n")
    p = c.run("tools/clean_hosts.sh", "--yes")
    c.status(p, 2, "--yes with a new result symlink after comparison")
    c.expect(late.is_symlink(), "the new result symlink was removed")
    late.unlink(missing_ok=True)
    summary = late.with_name("summary.md")
    old_mode = summary.stat().st_mode
    hook.write_text(f"#!/bin/sh\nsh \"$(dirname \"$0\")/check_pull.real.sh\" \"$@\" && chmod u+x '{summary}'\n")
    p = c.run("tools/clean_hosts.sh", "--yes")
    c.status(p, 2, "--yes with a result made executable after comparison")
    summary.chmod(old_mode)
    real.rename(hook)
    c.ok("tools/clean_hosts.sh", "--yes")
    c.expect(not (c.gpu / "work").exists() and not (c.cpu / "work").exists(), "unchanged results were not removed")


@case
def clean_other_file_system(c):
    """a folder on another file system inside an entry (SBX_MODE other_fs) is entered by neither pass: its files and
    its empty folders stay, the entry is left (1) and the marker stays"""
    c.populate(model=False)
    mnt = c.gpu / "work/repo/runs/other-fs"
    (mnt / "empty").mkdir(parents=True)
    (mnt / "data.bin").write_bytes(b"d" * 10)
    bind = mnt.with_name("bind dir")
    (bind / "empty").mkdir(parents=True)
    (bind / "data.bin").write_bytes(b"same-device bind mount")
    p = c.run("tools/clean_hosts.sh", "--yes", "gpu", env={"SBX_MODE": "other_fs"})
    c.status(p, 1, "--yes with another file system inside repo/")
    c.expect((mnt / "data.bin").is_file(), "a file on the other file system was removed")
    c.expect((mnt / "empty").is_dir(), "an empty folder on the other file system was removed")
    c.expect((bind / "data.bin").is_file() and (bind / "empty").is_dir(), "the same-device bind mount was entered")
    c.expect("LEFT" in p.stdout and (c.gpu / "work/.intft-work").is_file(), "the entry left is not reported")
    c.expect(not (c.gpu / "work/repo/runs/a").exists(), "a folder on the work directory's file system stays")
    c.leaks(p.stdout, "the removal around another file system")
    remove_tree(mnt)                                         # the operator unmounts it; then a rerun finishes
    remove_tree(bind)
    c.ok("tools/clean_hosts.sh", "--yes", "gpu")
    c.expect(not (c.gpu / "work").exists(), "the rerun did not finish the removal")


@case
def clean_hosts_selection(c):
    """default hosts, cpu without its config, an unreachable host, missing work directories"""
    p = c.ok("tools/clean_hosts.sh", "--yes")
    c.expect(p.stdout.count("nothing to do") == 2, "missing work directories are not nothing to do")
    c.populate(model=False)
    before = snap(c.cpu)
    p = c.run("tools/clean_hosts.sh", "--yes", env={"SBX_DOWN": "gpu-box.invalid"})
    c.status(p, 1, "--yes with the GPU host down")
    c.expect(snap(c.cpu) == before, "the second machine was cleaned while the GPU host was down")
    c.leaks(p.stdout, "the unreachable host's message")
    c.cpu_cfg(off=True)
    c.refused("tools/clean_hosts.sh", "cpu", what="cpu without config.cpu.local.sh")
    n = c.log("ssh.log").count("cpu-box.invalid ::")
    c.ok("tools/clean_hosts.sh", "--yes")
    c.expect(c.log("ssh.log").count("cpu-box.invalid ::") == n, "the default reached the unconfigured second machine")
    c.expect(not (c.gpu / "work").exists() and (c.cpu / "work").exists(), "the default cleaned the wrong hosts")


# second_machine.sh -------------------------------------------------------------------------------------------
def sm_result(c, out=SM_OUT):
    o = c.ws / out
    if not o.exists():
        return None
    try:
        return json.loads(o.read_text())
    except json.JSONDecodeError:
        c.fails.append(f"{out} does not parse")
        return {}


def ws_state(c):
    """The workstation's checkout as the cases compare it: every entry (snap) but .git and the folder runs/ itself,
    whose own time changes when a lock folder in it comes and goes; whatever is left inside runs/ counts."""
    return {k: v for k, v in snap(c.ws).items() if k not in ("runs", ".git") and not k.startswith(".git/")}


def sm_clean_files(c, out=SM_OUT):
    for f in (c.ws / out, c.ws / out.replace(".json", ".log")):
        if f.exists():
            c.leaks(f.read_text(), f.name)


@case
def sm_runs(c):
    """a run with EXPECT: status 0, this run's JSON, the settings' names passed through, the work dir marked"""
    p = c.run("tools/second_machine.sh", env={"EXPECT": EXPECT})
    c.status(p, 0, "second_machine")
    j = sm_result(c)
    if c.expect(j is not None, "no JSON came back"):
        c.expect(j.get("run_id") == c.rid, "the JSON is not this run's")
        c.expect(j.get("settings") == ["legacy", "f24-g32"], "the settings' names changed")
    args = c.log("py.log").strip().splitlines()[-1:]
    for s in (f"--expect {EXPECT}", "--pairs cpu:ref,cpu:f64", "--threads 4", f"--out {SM_OUT}"):
        c.expect(args and s in args[0], f"determinism.py did not get {s!r}")
    m = c.cpu / "work/.intft-work"
    if c.expect(m.is_file() and m.read_text().startswith("intft work directory:"), "the work dir has no marker"):
        before = m.stat().st_mtime_ns
        c.ok("tools/second_machine.sh", "--steps", "2")
        c.expect(m.stat().st_mtime_ns == before, "a second run rewrote the marker")
    sm_clean_files(c)


@case
def sm_config_from_cpu_file(c):
    """the second machine's values come from config.cpu.local.sh only; config.local.sh only for MODEL"""
    (c.ws / "config.local.sh").unlink()
    c.ok("tools/second_machine.sh")
    c.expect(sm_result(c) is not None, "no JSON without config.local.sh")
    c.gpu_cfg(extra=f"CPU_WORK='{c.cpu}/elsewhere'\nCPU_THREADS='1'\n")
    c.ok("tools/second_machine.sh", env={"MODEL": "smol"})
    c.expect(not (c.cpu / "elsewhere").exists(), "a CPU_ value of config.local.sh was used")
    c.expect((c.cpu / "work/models/smol/config.json").is_file(), "the checkpoint was not copied to CPU_WORK")
    c.expect("--threads 4" in c.log("py.log").strip().splitlines()[-1], "CPU_THREADS of config.local.sh was used")
    c.cpu_cfg(off=True)
    c.refused("tools/second_machine.sh", what="second_machine without config.cpu.local.sh")
    c.cpu_cfg()
    (c.ws / "config.local.sh").unlink()
    c.refused("tools/second_machine.sh", env={"MODEL": "smol"}, what="MODEL without config.local.sh")


@case
def sm_cpu_py_forms(c):
    """CPU_PY: an absolute path, $HOME/..., or a command name; anything else is refused"""
    venv = c.cpu / "home/venv/bin"
    venv.mkdir(parents=True)
    shutil.copy(HERE / "remote/fakepy", venv / "python")
    os.chmod(venv / "python", 0o755)
    for py, label in (("$HOME/venv/bin/python", "home"), ("python3", "command")):
        c.cpu_cfg(CPU_PY=py)
        out = f"results/determinism/sm-{label}.json"
        c.ok("tools/second_machine.sh", env={"OUT": out})
        j = sm_result(c, out)
        c.expect(j is not None and j.get("run_id") == c.rid, f"CPU_PY={py}: no JSON of this run")
    for py in ("$HOME/../x/python", "py thon", "rel/python", "/x/$(id)", "$HOMEx/python"):
        c.cpu_cfg(CPU_PY=py)
        c.refused("tools/second_machine.sh", what=f"CPU_PY={py!r}")


@case
def sm_input_refusals(c):
    """every input unfit for a remote command line is refused before any host is contacted"""
    for over in ({"CPU_WORK": ""}, {"CPU_WORK": "work"}, {"CPU_WORK": "/x/../y"}, {"CPU_LOCK": "lock"},
                 {"CPU_HOST": "alice@cpu box.invalid"}, {"CPU_THREADS": "4;echo INJECTED"}, {"CPU_THREADS": ""}):
        c.cpu_cfg(**over)
        c.refused("tools/second_machine.sh", what=f"second_machine with {over}")
    c.cpu_cfg()
    for env in ({"MODEL": "x;echo INJECTED"}, {"MODEL": ".."}, {"OUT": "results/determinism/a;echo INJECTED.json"},
                {"OUT": "results/determinism/x.txt"}, {"PAIRS": "cpu:ref;x"}, {"EXPECT": "results/none.json"},
                {"EXPECT": EXPECT, "OUT": EXPECT}):
        c.refused("tools/second_machine.sh", env=env)
    for args in (["--out", "x.json"], ["--o=x.json"], ["--steps", "2;echo INJECTED"], ["--train", "mlp@23 x"], [""]):
        c.refused("tools/second_machine.sh", *args)
    c.expect("INJECTED" not in c.log("ssh.log"), "an injected command reached a host")
    c.expect(not (c.ws / SM_OUT).exists(), "a refused run wrote a result")


@case
def sm_checkpoint_refusals(c):
    """a missing or empty checkpoint, or a copy with folders and no files, is refused with nothing written"""
    for model in ("nothere", "empty"):
        c.refused("tools/second_machine.sh", env={"MODEL": model}, contact=True, what=f"MODEL={model}")
        c.expect(not (c.cpu / "work").exists(), f"MODEL={model}: the second machine's work dir was created")
    (c.cpu / "work/models/smol/sub").mkdir(parents=True)
    (c.cpu / "work/.intft-work").write_text("intft work directory: made by the sandbox\n")
    c.refused("tools/second_machine.sh", env={"MODEL": "smol"}, contact=True, what="a copy with no files")


@case
def sm_checkpoint_copy(c):
    """the checkpoint is copied once, file by file equal; a copy that differs later is a failure (1)"""
    c.ok("tools/second_machine.sh", env={"MODEL": "smol"})
    src, dst = c.gpu / "models/smol", c.cpu / "work/models/smol"
    for f in ("config.json", "model.safetensors", "sub/tok.json"):
        c.expect((dst / f).is_file() and sha(dst / f) == sha(src / f), f"the copy of {f} differs or is missing")
    n = c.log("ssh.log").count("tar ")
    c.ok("tools/second_machine.sh", env={"MODEL": "smol"})
    c.expect(c.log("ssh.log").count("tar ") == n, "a second run copied the checkpoint again")
    (dst / "config.json").write_text("{}\n")
    p = c.run("tools/second_machine.sh", env={"MODEL": "smol"})
    c.status(p, 1, "a copy that differs from the GPU host's")
    c.expect((dst / "config.json").is_file(), "the differing copy was deleted")


@case
def sm_locks(c):
    """a busy lock: 75 with the workstation exactly as it was (the local OUT and its log kept, byte for byte);
    nothing written on the hosts when it is the GPU's"""
    c.ok("tools/second_machine.sh")
    kept = {f: (c.ws / f).read_bytes() for f in (SM_OUT, SM_OUT.replace(".json", ".log"))}
    before = ws_state(c)
    p = c.run("tools/second_machine.sh", env={"SBX_BUSY": "bench.lock"})
    c.status(p, 75, "the CPU lock busy")
    c.expect(all((c.ws / f).is_file() and (c.ws / f).read_bytes() == b for f, b in kept.items()),
             "a busy CPU lock removed or changed the local OUT or its log")
    c.expect(ws_state(c) == before, f"a busy CPU lock changed the workstation: {diff(before, ws_state(c))}")
    before = snap(c.root / "hosts")
    p = c.run("tools/second_machine.sh", env={"MODEL": "smol", "SBX_BUSY": "gpu.lock"})
    c.status(p, 75, "the GPU lock busy")
    c.expect(snap(c.root / "hosts") == before, "a busy GPU lock still wrote on a host")
    ws = ws_state(c)
    p = c.run("tools/second_machine.sh", env={"MODEL": "smol", "SBX_BUSY_CMD": "gpu.lock tar"})
    c.status(p, 75, "the GPU lock busy at the copy")
    c.expect(ws_state(c) == ws, f"a busy GPU lock at the copy changed the workstation: {diff(ws, ws_state(c))}")
    c.expect((c.cpu / "work/models/smol.part").is_dir() and not (c.cpu / "work/models/smol").exists(),
             "the interrupted copy is not kept as smol.part")
    c.ok("tools/second_machine.sh", env={"MODEL": "smol"})
    c.expect((c.cpu / "work/models/smol/config.json").is_file() and not (c.cpu / "work/models/smol.part").exists(),
             "the rerun did not finish the copy")


@case
def sm_one_at_a_time(c):
    """one invocation at a time per checkout (replay2 defect 7): a second one while the first's determinism.py runs
    gets 75 before it contacts a host, so it neither copies the repo over the running job nor removes the result
    the first is about to bring back; the first ends with its own JSON"""
    c.ok("tools/second_machine.sh")
    first, rid = c.start("tools/second_machine.sh", env={"SBX_MODE": "py_wait"})
    if not c.expect(c.waitfor(lambda: (c.root / "py.waiting").exists()), "the first run did not reach determinism.py"):
        return
    hosts, ws, logs = snap(c.root / "hosts"), ws_state(c), c.log("ssh.log") + c.log("rsync.log")
    p = c.run("tools/second_machine.sh")
    c.status(p, 75, "a second second_machine.sh while one runs")
    c.expect(c.log("ssh.log") + c.log("rsync.log") == logs, "the second invocation contacted a host")
    c.expect(snap(c.root / "hosts") == hosts, f"the second invocation changed a host: "
             f"{diff(hosts, snap(c.root / 'hosts'))}")
    c.expect(ws_state(c) == ws, f"the second invocation changed the workstation: {diff(ws, ws_state(c))}")
    c.expect("another tools/second_machine.sh" in p.stdout, "the refusal does not say what holds the lock")
    (c.root / "go").touch()
    c.expect(c.done(first) == 0, f"the first run ended with status {first.returncode}, wanted 0")
    j = sm_result(c)
    c.expect(j is not None and j.get("run_id") == rid, "the first run did not bring back its own JSON")
    c.ok("tools/second_machine.sh")
    c.expect(not (c.ws / "runs").exists() or not any((c.ws / "runs").iterdir()), "a lock is left in runs/")


@case
def sm_failures(c):
    """failures after the copy exit 1 (a run that raised 3), never with an earlier run's JSON or host details"""
    for mode, want, back in (("py_import_error", 1, False), ("py_rich_error", 3, True), ("py_difference", 1, True),
                             ("py_expect_raised", 1, True), ("py_error_outside", 1, True),
                             ("ssh_connect_fail", 1, False), ("ssh_denied", 1, False), ("ssh_dropped", 1, True),
                             ("lock_error", 1, False)):
        c.ok("tools/second_machine.sh")
        p = c.run("tools/second_machine.sh", env={"SBX_MODE": mode})
        c.status(p, want, mode)
        j = sm_result(c)
        if back:
            c.expect(j is not None and j.get("run_id") == c.rid, f"{mode}: no JSON of this run")
        else:
            c.expect(j is None, f"{mode}: a JSON is left (an earlier run's)")
        sm_clean_files(c)
        if mode == "py_rich_error":
            log = (c.ws / SM_OUT.replace(".json", ".log")).read_text()
            c.expect("Warning:" not in log and "import pynvml" not in log, "warning lines are left in the log")
            c.expect("/dev/root" in log, "/dev/root was replaced")


@case
def sm_determinism_statuses(c):
    """determinism.py's statuses (docs/conventions.md): its refusal (2, no JSON) is 2 with the local OUT and log
    kept; 1 and 3 with its JSON pass through and are explained; 2 with a JSON is not its contract (1)"""
    log = SM_OUT.replace(".json", ".log")
    c.ok("tools/second_machine.sh")
    before = {f: (c.ws / f).read_bytes() for f in (SM_OUT, log)}
    p = c.run("tools/second_machine.sh", "--bogus", env={"SBX_MODE": "py_argparse_error"})
    c.status(p, 2, "determinism.py refusing its arguments")
    c.expect(all((c.ws / f).exists() and (c.ws / f).read_bytes() == b for f, b in before.items()),
             "a run that determinism.py refused changed or removed the local OUT or its log")
    c.expect("unrecognized arguments: --bogus" in p.stdout, "determinism.py's own message is not shown")
    c.leaks(p.stdout, "the refusal")
    one = "ended with status 1"
    for mode, want, says in (("py_expect_raised", 1, one), ("py_difference", 1, one), ("py_error_outside", 1, one),
                             ("py_rich_error", 3, "some runs raised"), ("py_refused_json", 1, "ended with status 2")):
        p = c.run("tools/second_machine.sh", env={"SBX_MODE": mode, "EXPECT": EXPECT})
        c.status(p, want, mode)
        j = sm_result(c)
        c.expect(j is not None and j.get("run_id") == c.rid, f"{mode}: no JSON of this run")
        c.expect(says in p.stdout, f"{mode}: the terminal does not say {says!r}")
        c.leaks(p.stdout, f"{mode}: the terminal")
        sm_clean_files(c)


@case
def sm_copy_failures(c):
    """a failed copy or an unreachable host: 1"""
    p = c.run("tools/second_machine.sh", env={"SBX_RSYNC_FAIL": "repo/"})
    c.status(p, 1, "the repo copy failing")
    p = c.run("tools/second_machine.sh", env={"SBX_DOWN": "cpu-box.invalid"})
    c.status(p, 1, "the second machine down")
    p = c.run("tools/second_machine.sh", env={"EXPECT": EXPECT, "SBX_RSYNC_FAIL": "gpu-host.tiny.json"})
    c.status(p, 1, "the EXPECT copy failing")


# remote.sh, setup_cpu_env.sh ---------------------------------------------------------------------------------
@case
def remote_relay(c):
    """remote.sh: the remote status, 2 for a refused push (nothing runs), 2 without config"""
    c.ok("tools/sync.sh", "push-results", *RESULTS)
    c.ok("tools/remote.sh", "true")
    p = c.run("tools/remote.sh", "exit 3")
    c.status(p, 3, "remote.sh 'exit 3'")
    c.gpu_cfg(extra="CPU_HOST='alice@cpu-box.invalid'\n")
    n = c.log("ssh.log").count(":: cd ")
    p = c.run("tools/remote.sh", "touch", "ran")
    c.status(p, 2, "remote.sh with a refused push")
    c.expect(c.log("ssh.log").count(":: cd ") == n and not (c.gpu / "work/repo/ran").exists(),
             "the command ran after a refused push")
    (c.ws / "config.local.sh").unlink()
    c.refused("tools/remote.sh", "true", what="remote.sh without config.local.sh")


@case
def remote_nothing_to_pull(c):
    """remote.sh: a command that left no results/ (or no results/PULL/) on the host ends with the command's status
    (0 for one that succeeded), one line saying there was nothing to pull and no host details; a failing pull
    stays 1"""
    nothing_to_pull(c, c.run("tools/remote.sh", "true"), "", "remote.sh 'true' in a fresh work directory")
    p = c.run("tools/remote.sh", "exit 3")
    c.status(p, 3, "remote.sh 'exit 3' with nothing to pull")
    c.leaks(p.stdout, "remote.sh 'exit 3' with nothing to pull")
    c.ok("tools/sync.sh", "push-results", *RESULTS)
    nothing_to_pull(c, c.run("tools/remote.sh", "true", env={"PULL": "nothere"}), "nothere/",
                    "remote.sh with PULL of a folder the command did not write")
    p = c.run("tools/remote.sh", "true", env={"SBX_RSYNC_FAIL": "repo/results/"})
    c.status(p, 1, "remote.sh with a failing pull")
    c.expect("the pull failed" in p.stdout, "remote.sh does not say that the pull failed")
    c.leaks(p.stdout, "remote.sh with a failing pull")


REMOTE_WAIT = 'while [ ! -e "$SBX_ROOT/go" ]; do sleep 0.1; done'


@case
def remote_one_at_a_time(c):
    """remote.sh: one invocation at a time per checkout: a second one while the first runs gets 75 before it
    contacts the host; the lock is released at the end, also on TERM (143) and INT (130)"""
    c.ok("tools/sync.sh", "push-results", *RESULTS)
    first, _ = c.start("tools/remote.sh", REMOTE_WAIT)
    if not c.expect(c.waitfor(lambda: "SBX_ROOT/go" in c.log("ssh.log")), "the first remote.sh did not reach the host"):
        return
    hosts, ws, logs = snap(c.root / "hosts"), ws_state(c), c.log("ssh.log") + c.log("rsync.log")
    p = c.run("tools/remote.sh", "touch", "ran")
    c.status(p, 75, "a second remote.sh while one runs")
    c.expect(c.log("ssh.log") + c.log("rsync.log") == logs, "the second remote.sh contacted the host")
    c.expect(snap(c.root / "hosts") == hosts, f"the second remote.sh changed the host: "
             f"{diff(hosts, snap(c.root / 'hosts'))}")
    c.expect(ws_state(c) == ws, f"the second remote.sh changed the workstation: {diff(ws, ws_state(c))}")
    c.expect("another tools/remote.sh" in p.stdout, "the refusal does not say what holds the lock")
    (c.root / "go").touch()
    c.expect(c.done(first) == 0, f"the first remote.sh ended with status {first.returncode}, wanted 0")
    c.ok("tools/remote.sh", "true")
    for sig, want in ((signal.SIGTERM, 143), (signal.SIGINT, 130)):
        (c.root / "go").unlink(missing_ok=True)
        n = c.log("ssh.log").count("SBX_ROOT/go")
        p, _ = c.start("tools/remote.sh", REMOTE_WAIT)
        if c.expect(c.waitfor(lambda: c.log("ssh.log").count("SBX_ROOT/go") > n), f"{sig.name}: no remote command"):
            os.killpg(p.pid, sig)
        c.expect(c.done(p) == want, f"remote.sh stopped by {sig.name}: status {p.returncode}, wanted {want}")
        c.expect(not (c.ws / "runs").exists() or not any((c.ws / "runs").iterdir()),
                 f"remote.sh stopped by {sig.name} left its lock in runs/")
        c.ok("tools/remote.sh", "true")


@case
def remote_host_busy(c):
    """remote.sh: the host's 75 (its shared lock busy) skips the pull, so no unfinished result of the lock's holder
    reaches the workstation, which stays as it was; the status is 75"""
    c.ok("tools/sync.sh", "push-results", *RESULTS)
    other = c.gpu / "work/repo/results/other"
    other.mkdir(parents=True)
    (other / "half.json").write_text('{"partial": true}\n')
    ws, n = ws_state(c), c.log("rsync.log").count("repo/results/")
    p = c.run("tools/remote.sh", "exit 75")
    c.status(p, 75, "remote.sh 'exit 75'")
    c.expect(c.log("rsync.log").count("repo/results/") == n, "remote.sh pulled after the host's 75")
    c.expect(ws_state(c) == ws, f"the host's 75 changed the workstation: {diff(ws, ws_state(c))}")
    c.expect(not (c.ws / "results/other").exists(), "the lock holder's unfinished result was pulled")
    p = c.run("tools/remote.sh", "exit 3")
    c.status(p, 3, "remote.sh 'exit 3'")
    c.expect((c.ws / "results/other/half.json").is_file(), "a status other than 75 did not pull")


@case
def setup_cpu_env_usage(c):
    """setup_cpu_env.sh: a usage error is 2, a failed step 1; neither fetches anything (no python3, curl on PATH)"""
    # PATH holds only what the script needs before its first download: python3 and curl are missing on purpose,
    # so no case can reach the network, also on a host whose /bin is /usr/bin
    bin_ = c.dir / "bin"
    bin_.mkdir()
    for cmd in ("mkdir", "df", "tail", c.shell):
        real = shutil.which(cmd, path=REAL_PATH)
        if not c.expect(real is not None, f"{cmd} is not on PATH"):
            return
        os.symlink(real, bin_ / os.path.basename(cmd))
    work = c.dir / "setup"
    work.mkdir()
    for args, want in (([], 2), ([""], 2), (["a", "b"], 2), (["env"], 1)):
        p = subprocess.run([str(bin_ / os.path.basename(c.shell)), str(c.ws / "tools/setup_cpu_env.sh"), *args],
                           cwd=work, env={"PATH": str(bin_), "HOME": str(c.home)}, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        c.trace.append((f"setup_cpu_env.sh {' '.join(args)} (PATH without python3 and curl)", p.returncode, p.stdout))
        c.status(p, want, f"setup_cpu_env.sh {args}")
        left = sorted(os.listdir(work))
        c.expect(left == ([] if want == 2 else ["env"]), f"setup_cpu_env.sh {args} left {left}")
    c.expect("step failed (status 127): python3" in p.stdout, "the failed step is not named")


# driver ------------------------------------------------------------------------------------------------------
def build_template(sandbox, rev):
    t = sandbox / "template"
    for rel in TOOLS:
        if rev:
            p = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:{rel}"], capture_output=True)
            if p.returncode:
                continue
            data = p.stdout
        elif (REPO / rel).is_file():
            data = (REPO / rel).read_bytes()
        else:
            continue
        (t / rel).parent.mkdir(parents=True, exist_ok=True)
        (t / rel).write_bytes(data)
        os.chmod(t / rel, 0o755)
    (t / "tools").mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / "remote/fakepy", t / "tools/determinism.py")
    (t / "intft").mkdir()
    (t / "intft/core.py").write_text("# the sandbox's integer core\n")
    for rel, text in RESULTS.items():
        (t / rel).parent.mkdir(parents=True, exist_ok=True)
        (t / rel).write_text(text)
    (t / ".gitignore").write_text("config.local.sh\n*.local.*\n__pycache__/\n/runs/\n")
    env = {"PATH": REAL_PATH, "HOME": str(sandbox), "GIT_CONFIG_NOSYSTEM": "1", "LC_ALL": "C"}
    git = ["git", "-C", str(t), "-c", "user.name=sandbox", "-c", "user.email=sandbox@invalid", "-c",
           "commit.gpgsign=false", "-c", "init.defaultBranch=main"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "sandbox"]):
        subprocess.run(git + args, env=env, check=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rev")
    ap.add_argument("--shell", default="sh")
    ap.add_argument("-k", action="append", default=[])
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    names = [n for n in CASES if not a.k or any(k in n for k in a.k)]
    if a.list:
        for n in names:
            print(f"{n:34} {CASES[n].__doc__}")
        return 0
    if not names:
        print("check_hosts: no case matches", file=sys.stderr)
        return 2
    sandbox = Path(tempfile.mkdtemp(prefix="check_hosts.")).resolve()
    try:
        try:
            build_template(sandbox, a.rev)
        except (OSError, subprocess.CalledProcessError) as e:
            print(f"check_hosts: building the sandbox failed: {e}", file=sys.stderr)
            return 2
        failed = 0
        for n in names:
            c = Case(sandbox, n, a.shell)
            for step in (lambda: CASES[n](c), c.finish):   # finish also after a crash: no process is left behind
                try:
                    step()
                except Exception as e:  # a crash of a case is that case's failure, the others still run
                    c.fails.append(f"{type(e).__name__}: {e}")
            if c.fails:
                failed += 1
                print(f"FAIL {n}")
                for f in c.fails[:8]:
                    print(f"     - {f}")
                if c.trace:
                    cmd, st, out = c.trace[-1]
                    print(f"     last command: {cmd} -> {st}")
                    for line in out.strip().splitlines()[-6:]:
                        print(f"       | {line[:150]}")
            else:
                print(f"ok   {n}")
        total = len(names)
        print(f"check_hosts: all {total} passed" if not failed else f"check_hosts: {failed} of {total} failed")
        return 1 if failed else 0
    finally:
        if a.keep:
            print(f"check_hosts: the sandbox is kept in {sandbox}")
        else:
            remove_tree(sandbox)


if __name__ == "__main__":
    sys.exit(main())
