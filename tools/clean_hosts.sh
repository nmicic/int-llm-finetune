#!/bin/sh
# Remove what the tools made on the hosts, and nothing else. Run on the workstation:
#   [EXTRA='NAME ...'] tools/clean_hosts.sh [--yes | --adopt] [gpu | cpu | both]
# Hosts: gpu is the GPU host of config.local.sh (REMOTE_RSYNC_SSH, REMOTE_HOST, REMOTE_WORK, LOCK), cpu the second
# machine of config.cpu.local.sh (CPU_RSYNC_SSH, CPU_HOST, CPU_WORK, CPU_LOCK, CPU_PY). Default: the GPU host, and
# the second machine when config.cpu.local.sh exists.
# What it removes: on the GPU host $REMOTE_WORK/repo; on the second machine $CPU_WORK/repo and every
# $CPU_WORK/models/NAME (copied checkpoints) with the models folder; any other entry of a work directory only when
# EXTRA names it (each a single name in that directory, of [A-Za-z0-9._+-]; EXTRA applies to every host cleaned,
# so pass gpu or cpu to name entries on one host only). Then the marker .intft-work, and the work directory when
# it is empty. Files go first, then the emptied folders (rmdir), only those the file pass walked, deepest first:
# there is no recursive forced delete, symbolic links are removed and never followed, and nothing on another file
# system is entered. Linux bind mounts inside the work directory are skipped too.
# Without --yes it only prints the plan: every entry with its size, file count and newest time, paths relative to
# the work directory. With --yes it then takes, on the GPU host and under its shared lock (flock(2) shared, not
# waiting), a digest of repo/results covering paths, file contents, executable bits and symbolic link targets.
# The digest reads each link's target name and stays on the work file system. An absent repo/results skips
# the comparison with HEAD; an existing results directory is compared by tools/check_pull.sh. On each host it checks
# everything again while holding that host's shared lock exclusively (not waiting), on the GPU host takes the
# digest again, removes, and prints what is left. --adopt lists a work directory and then writes the
# marker into it (the tools write it only into a work directory they create: tools/sync.sh push and
# tools/second_machine.sh), so that a later run may clean it; it removes nothing.
# If the configured lock file is missing, --yes creates it just as the first job would. It stays for later jobs.
# Refused (status 2, nothing removed on any host), checked on every host before anything is removed:
#   - a work directory path that is empty, relative, a single component (/tmp, /data), contains '.', '..' or '//'
#     or other characters than [A-Za-z0-9._/+-], is a symbolic link, a home directory or a folder that holds one
#     ($HOME, /home/USER, /Users/USER, /root), or a system directory or a folder inside one (/usr, /etc, /var/lib,
#     ...), checked on the path as written and as resolved on the host;
#   - no marker in the work directory (adopt it with --adopt after reading the listing);
#   - the shared lock is held (a job is running);
#   - the GPU host's repo/results differs from HEAD's: tools/check_pull.sh fails (commit the results, or copy
#     HEAD's versions there with tools/sync.sh push-results);
#   - the GPU host's results changed since they were compared: the digest under the exclusive lock differs from
#     the one taken before tools/check_pull.sh (a job wrote, changed or removed a result in between; run again);
#   - an entry other than those above is present and not in EXTRA (they are listed), an EXTRA name that is not a
#     single name, or names the marker;
#   - an entry to remove holds the lock file, the checkpoints of config.local.sh (MODELS_DIR, MODEL_TINYLLAMA,
#     RELEASE_DIR, RELEASE_MGWI, TEXT_FINETUNE) or CPU_PY, or is on another file system;
#   - --yes together with --adopt, or an unknown argument.
# A missing work directory is nothing to do. Hosts, users and absolute paths are not printed.
# Exit status: 0 the plan, the adoption, or the removal of everything listed is done (or nothing to do); 1 a host
#   could not be reached, the GPU host's results could not be read for the digest (nothing removed), or something
#   listed is left after --yes (it is printed); 2 refused as above. A lock that turns busy between the plan and the
#   removal is a refusal on that host (2 when nothing was removed elsewhere). The GPU host is cleaned first, so a
#   refusal there (changed results among them) leaves the second machine untouched.
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
usage="usage: [EXTRA='NAME ...'] $0 [--yes | --adopt] [gpu | cpu | both]"
refuse() { echo "clean_hosts.sh: $*" >&2; exit 2; }
mode=plan; which=""
for a in "$@"; do
  case "$a" in
    --yes|--adopt) [ "$mode" = plan ] || refuse "--yes and --adopt do not go together"
                   if [ "$a" = --yes ]; then mode=remove; else mode=adopt; fi ;;
    gpu|cpu|both) [ -z "$which" ] || refuse "$usage"; which=$a ;;
    *) refuse "$usage" ;;
  esac
done
set -f                                           # EXTRA='*' must not expand to the workstation's files
extra=""
for n in ${EXTRA:-}; do
  case "$n" in
    .|..|.intft-work|*[!A-Za-z0-9._+-]*)
      refuse "EXTRA: '$n' is not one entry name of a work directory ([A-Za-z0-9._+-], not . .. or the marker)" ;;
  esac
  extra="$extra $n"
done
set +f

# path NAME VALUE: refuse a path that cannot go into a remote command line ($HOME/... is expanded there)
path() {
  case "$2" in
    /*|'$HOME/'*) ;;
    *) refuse "$1 must be an absolute path" ;;
  esac
  case "${2#\$HOME/}" in *[!A-Za-z0-9._/+-]*|*..*) refuse "$1: only [A-Za-z0-9._/+-], and no '..'" ;; esac
}
host() { case "$2" in ''|*[!A-Za-z0-9._@-]*) refuse "$1 must be [user@]host of [A-Za-z0-9._@-]" ;; esac; }

[ -n "$which" ] || { which=gpu; [ ! -f "$here/config.cpu.local.sh" ] || which=both; }
kinds=""
if [ "$which" != cpu ]; then
  [ -f "$here/config.local.sh" ] || refuse "config.local.sh is missing (copy config.example.sh and fill it in)"
  . "$here/config.local.sh"
  host REMOTE_HOST "${REMOTE_HOST:-}"
  case "${REMOTE_WORK:-}" in /*) ;; *) refuse "REMOTE_WORK must be an absolute path" ;; esac
  path REMOTE_WORK "$REMOTE_WORK"; path LOCK "${LOCK:-}"
  gprot=""
  for v in MODELS_DIR MODEL_TINYLLAMA RELEASE_DIR RELEASE_MGWI TEXT_FINETUNE; do
    eval "x=\${$v:-}"
    [ -z "$x" ] || { path "$v" "$x"; gprot="$gprot $x"; }
  done
  kinds=gpu
fi
if [ "$which" != gpu ]; then
  [ -f "$here/config.cpu.local.sh" ] || refuse "config.cpu.local.sh is missing (see config.example.sh)"
  unset CPU_RSYNC_SSH CPU_HOST CPU_WORK CPU_PY CPU_LOCK
  . "$here/config.cpu.local.sh"
  host CPU_HOST "${CPU_HOST:-}"
  case "${CPU_WORK:-}" in /*) ;; *) refuse "CPU_WORK must be an absolute path" ;; esac
  path CPU_WORK "$CPU_WORK"; path CPU_LOCK "${CPU_LOCK:-}"
  cprot=""
  case "${CPU_PY:-}" in */*) path CPU_PY "$CPU_PY"; cprot=$CPU_PY ;; esac
  kinds="$kinds cpu"
fi

# The program run on each host:
#   python3 -I - MODE KIND WORK LOCK [--protect PATH...] [--extra NAME...] [--expect-results DIGEST]
# MODE plan (list, check), adopt (list, write the marker), digest (under the shared lock, taken shared: print
# "@digest DIGEST" of repo/results, "none" when absent) or remove (take the lock exclusively, check
# again, on the GPU host refuse unless the digest is still DIGEST, remove).
# Exit status: 0 done; 1 something listed is left, or the results cannot be read (digest); 2 refused; 3 no work
# directory; 75 the lock is held (digest, remove).
program() {
  cat <<'PY'
import errno, fcntl, hashlib, os, pwd, re, stat, sys, tempfile, time

MARKER, PREFIX = ".intft-work", "intft work directory:"
mode, kind, work, lock = sys.argv[1:5]
lists, dest = {"--protect": [lock], "--extra": [], "--expect-results": []}, None
for a in sys.argv[5:]:
    if a in lists:
        dest = lists[a]
    else:
        dest.append(a)
protect, extra, expected = lists["--protect"], lists["--extra"], lists["--expect-results"]
if mode == "remove" and kind == "gpu" and not (len(expected) == 1 and re.fullmatch("none|[0-9a-f]{64}", expected[0])):
    print("  refused: no digest of the results to check them against (--expect-results); nothing was removed")
    sys.exit(2)
KNOWN = {"gpu": ["repo"], "cpu": ["repo", "models"]}[kind]
SYSTEM_TREES = ["/bin", "/boot", "/dev", "/etc", "/lib", "/lib32", "/lib64", "/libx32", "/proc", "/run", "/sbin",
                "/sys", "/usr", "/snap", "/System", "/Library", "/Applications", "/Volumes", "/private/etc",
                "/var/lib", "/var/log", "/var/cache", "/var/spool", "/var/mail", "/var/run", "/var/db",
                "/private/var/db", "/private/var/log", "/opt/homebrew"]
SYSTEM_EXACT = ["/var/tmp", "/var/folders", "/var/opt", "/var/local", "/private/tmp", "/private/var",
                "/private/var/tmp", "/private/var/folders", "/Users/Shared", "/opt/local", "/srv/www", "/mnt/data"]


def out(s=""):
    print(s, flush=True)


def human(n):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def safe(name):
    return "".join(c if c.isprintable() and c != "\t" else "?" for c in name)


def nested_mounts():
    # Linux bind mounts may share the parent's st_dev. Mountinfo field 5 is the escaped absolute mount path.
    prefix = os.fsencode(os.path.realpath(work)) + b"/"
    try:
        f = open("/proc/self/mountinfo", "rb")
    except FileNotFoundError:
        if sys.platform.startswith("linux"):
            raise
        return set()
    paths = set()
    with f:
        for line in f:
            mount = re.sub(rb"\\([0-7]{3})", lambda m: bytes([int(m[1], 8)]), line.split()[4])
            if mount.startswith(prefix):
                paths.add(os.path.join(work, os.fsdecode(mount[len(prefix):])))
    return paths


def mounted(p, st):
    return st.st_dev != dev or p in mounts


def tree(top):  # size of the disk blocks (hard links once), files, folders, newest mtime
    size = files = dirs = 0
    newest, seen, todo = 0.0, set(), [top]
    while todo:
        p = todo.pop()
        try:
            st = os.lstat(p)
        except OSError:
            continue
        if (st.st_dev, st.st_ino) not in seen:
            seen.add((st.st_dev, st.st_ino))
            size += getattr(st, "st_blocks", 0) * 512
        newest = max(newest, st.st_mtime)
        if stat.S_ISDIR(st.st_mode):
            dirs += 1
            if mounted(p, st):
                continue
            try:
                todo.extend(os.path.join(p, n) for n in os.listdir(p))
            except OSError:
                pass
        else:
            files += 1
    return size, files, dirs, newest


def describe(rel, note=""):
    p = os.path.join(work, rel)
    size, files, dirs, newest = tree(p)
    when = time.strftime("%Y-%m-%d %H:%MZ", time.gmtime(newest)) if newest else "-"
    isdir = os.path.isdir(p) and not os.path.islink(p)
    count = f"{files} files, {dirs - 1} folders" if isdir else ("link" if os.path.islink(p) else "file")
    out(f"    {safe(rel) + ('/' if isdir else ''):<44} {human(size):>10}  {count}, newest {when}{note}")


def homes():
    h = set()
    for x in (os.environ.get("HOME"), pwd.getpwuid(os.getuid()).pw_dir):
        if x:
            h.update({os.path.normpath(x), os.path.realpath(x)})
    return h


def problem(p):  # why p may not be a work directory to clean, or None
    if not p:
        return "it is empty"
    if not p.startswith("/"):
        return "it is not an absolute path"
    parts = p.split("/")[1:]
    if any(x in ("", ".", "..") for x in parts):
        return "it contains '.', '..' or '//'"
    if len(parts) < 2:
        return "it is a single path component"
    if any(h == p or h.startswith(p + "/") for h in homes()):
        return "it is a home directory or a folder that holds one"
    if len(parts) == 2 and parts[0] in ("home", "Users"):
        return "it is a home directory"
    if p in SYSTEM_EXACT or any(p == t or p.startswith(t + "/") for t in SYSTEM_TREES):
        return "it is a system directory or inside one"
    tmp = tempfile.gettempdir()
    if p in (os.path.normpath(tmp), os.path.realpath(tmp)):
        return "it is the temporary directory itself"
    return None


def holds(entry, p):  # would removing the entry remove p?
    e = os.path.join(work, entry)
    targets = {os.path.normpath(e)} | (set() if os.path.islink(e) else {os.path.realpath(e)})
    cands = {os.path.normpath(p)} | ({os.path.realpath(p)} if os.path.lexists(p) else set())
    return any(c == t or c.startswith(t + "/") for c in cands for t in targets)


def results_digest():  # (files, digest) of repo/results; links are not followed, no other file system is entered
    top = os.path.join(work, "repo", "results")
    try:
        st = os.lstat(top)
    except FileNotFoundError:
        return 0, "none"
    if not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError(errno.ENOTDIR, "repo/results is not a directory")
    if mounted(top, st):
        raise OSError(errno.EXDEV, "repo/results is a mount point")
    entries, todo = [], [top]
    while todo:
        d = todo.pop()
        for name in os.listdir(d):
            p = os.path.join(d, name)
            st = os.lstat(p)
            if mounted(p, st):
                continue
            if stat.S_ISDIR(st.st_mode):
                todo.append(p)
            elif stat.S_ISREG(st.st_mode):
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for block in iter(lambda: f.read(1 << 20), b""):
                        h.update(block)
                mode = b"x" if st.st_mode & stat.S_IXUSR else b"f"
                entries.append((os.fsencode(os.path.relpath(p, top)), mode, h.digest()))
            elif stat.S_ISLNK(st.st_mode):
                target = os.fsencode(os.readlink(p))
                entries.append((os.fsencode(os.path.relpath(p, top)), b"l", hashlib.sha256(target).digest()))
    h = hashlib.sha256()
    for rel, mode, content in sorted(entries):
        h.update(rel + b"\0" + mode + content)
    return len(entries), h.hexdigest()


for p, what in ((work, "as written"), (os.path.realpath(work), "as resolved on the host")):
    why = problem(p)
    if why:
        out(f"  refused: the work directory {what}: {why}")
        sys.exit(2)
if not os.path.lexists(work):
    out("  no work directory: nothing to do")
    sys.exit(3)
if os.path.islink(work) or not os.path.isdir(work):
    out("  refused: the work directory is a symbolic link or not a folder")
    sys.exit(2)

refusals, notes = [], []
lock_fd = None
lock_missing = not os.path.lexists(lock)
if lock_missing and mode not in ("digest", "remove"):
    notes.append("shared lock: no lock file, so no job holds it")
else:
    try:
        flags = os.O_RDONLY | os.O_NOCTTY
        # A first job can create the lock between planning and removal. Open or create the same inode as that job.
        lock_fd = os.open(lock, flags | (os.O_CREAT if lock_missing else 0), 0o666)
        kind_ = fcntl.LOCK_EX if mode == "remove" else fcntl.LOCK_SH
        fcntl.flock(lock_fd, kind_ | fcntl.LOCK_NB)
        if mode not in ("remove", "digest"):
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        notes.append("shared lock: " + ("taken for the removal" if mode == "remove" else "free"))
    except BlockingIOError:
        if mode in ("remove", "digest"):
            out("  refused: the shared lock is held (a job is running); nothing was removed")
            sys.exit(75)
        refusals.append("the shared lock is held (a job is running)")
    except OSError as e:
        refusals.append(f"the shared lock cannot be opened to take it ({e.strerror})")

dev = os.lstat(work).st_dev
try:
    mounts = nested_mounts()
except OSError as e:
    out(f"  refused: the host's mount table cannot be read ({e.strerror}); nothing was removed")
    sys.exit(2)
if mode == "digest":  # holding the lock shared: the results as they are now
    if refusals:
        out(f"  refused: {refusals[0]}; nothing was removed")
        sys.exit(2)
    try:
        nres, digest = results_digest()
    except OSError as e:
        out(f"  the results cannot be read to take their digest ({e.strerror}); nothing was removed")
        sys.exit(1)
    out(f"  results: {nres} files, digest taken under the shared lock" if digest != "none" else
        "  results: no repo/results folder")
    out(f"@digest {digest}")
    sys.exit(0)

m = os.path.join(work, MARKER)
marked = False
if os.path.isfile(m) and not os.path.islink(m):
    with open(m, errors="replace") as f:
        marked = f.readline().startswith(PREFIX)
names = sorted(os.listdir(work))
plan, unknown = [], []
for n in names:
    if n == MARKER:
        continue
    if n in KNOWN or n in extra:
        plan.append(n)
    else:
        unknown.append(n)
for n in extra:
    if n not in names:
        notes.append(f"EXTRA: {safe(n)} is not in this work directory")
for n in plan:
    e = os.path.join(work, n)
    if not os.path.islink(e) and mounted(e, os.lstat(e)):
        refusals.append(f"{safe(n)} is a mount point")
    for p in protect:
        if holds(n, p):
            refusals.append(f"{safe(n)} holds a path of the config that must stay (the lock, a checkpoint, CPU_PY)")

if mode != "remove":
    out("  work directory: " + ("marked as made by the tools" if marked else "no marker (.intft-work)"))
    for s in notes:
        out("  " + s)
    out("  would remove (files first, then the emptied folders):" if plan else "  would remove: no entries")
    for n in plan:
        describe(n)
        sub = os.path.join(work, n)
        if (n == "models" and kind == "cpu" and os.path.isdir(sub)
                and not os.path.islink(sub) and not mounted(sub, os.lstat(sub))):
            for s in sorted(os.listdir(sub)):
                describe(f"models/{s}")
    if marked:
        out(f"    {MARKER:<44} {'':>10}  the marker, once the entries above are gone")
    out("  then the work directory itself, if it is empty")
    if unknown:
        out("  entries not made by the tools (name them in EXTRA to remove them):")
        for n in unknown:
            describe(n)
    if kind == "gpu" and os.path.isdir(os.path.join(work, "repo", "results")):
        out("@results")
if mode == "adopt":
    if marked:
        out("  adopt: the marker is already there")
    elif os.path.lexists(m):
        out(f"  refused: {MARKER} exists but is not a marker file of the tools; nothing was written")
        sys.exit(2)
    else:
        when = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
        with open(m, "x") as f:
            f.write(f"{PREFIX} adopted by tools/clean_hosts.sh --adopt on {when};"
                    " tools/clean_hosts.sh removes what the tools made here\n")
        out("  adopt: marker written; tools/clean_hosts.sh may now remove the entries listed above")
    sys.exit(0)
if not marked:
    refusals.append("the work directory has no marker: it was not made by the tools (see --adopt)")
if unknown:
    refusals.append("entries not made by the tools and not in EXTRA: " + ", ".join(safe(n) for n in unknown))
if refusals:
    for r in refusals:
        out(f"  refused: {r}")
    sys.exit(2)
if mode == "plan":
    sys.exit(0)
if kind == "gpu":  # the results must be those the digest before tools/check_pull.sh saw
    try:
        digest = results_digest()[1]
    except OSError as e:
        out(f"  refused: the results cannot be read to check their digest ({e.strerror}); nothing was removed")
        sys.exit(2)
    if digest != expected[0]:
        out("  refused: the host's results changed since they were compared (tools/check_pull.sh);"
            " nothing was removed")
        sys.exit(2)

# remove, holding the lock: files (and links, never followed) first, then the emptied folders
counts = {n: [0, 0, None] for n in plan}   # files removed, folders removed, first error
folders = {n: [] for n in plan}   # the folders the file pass walks into (device checked), each before those below


def failed(n, e):
    if counts[n][2] is None:
        counts[n][2] = e.strerror


for n in plan:
    top = os.path.join(work, n)
    if os.path.islink(top) or not os.path.isdir(top):
        try:
            os.unlink(top)
            counts[n][0] += 1
        except OSError as e:
            failed(n, e)
        continue
    folders[n].append(top)
    for root, dirs, files in os.walk(top, onerror=lambda e, n=n: failed(n, e)):
        keep = []
        for d in dirs:
            try:
                st = os.lstat(os.path.join(root, d))
            except OSError as e:
                failed(n, e)
                continue
            if stat.S_ISLNK(st.st_mode):
                files.append(d)
            elif not mounted(os.path.join(root, d), st):
                keep.append(d)
        dirs[:] = keep
        folders[n].extend(os.path.join(root, d) for d in keep)
        for f in files:
            if os.path.join(root, f) in mounts:
                continue
            try:
                os.unlink(os.path.join(root, f))
                counts[n][0] += 1
            except OSError as e:
                failed(n, e)
for n in plan:  # only the folders of the pass above (never one on another file system), deepest first
    for d in reversed(folders[n]):
        try:
            os.rmdir(d)
            counts[n][1] += 1
        except OSError as e:
            failed(n, e)
left =[n for n in plan if os.path.lexists(os.path.join(work, n))]
for n in plan:
    f, d, err = counts[n]
    out(f"  removed {safe(n)}: {f} files, {d} folders" + (f"; LEFT, first error: {err}" if n in left else ""))
if left:
    out("  left (the marker stays, so a rerun may finish):")
    for n in left:
        describe(n)
    sys.exit(1)
try:
    os.unlink(m)
except OSError as e:
    out(f"  left: the marker ({e.strerror})")
    sys.exit(1)
out("  removed the marker")
try:
    os.rmdir(work)
    out("  removed the work directory: nothing is left")
except OSError:
    rest = sorted(os.listdir(work))
    out("  the work directory stays; it holds: " + (", ".join(safe(n) for n in rest) or "nothing"))
sys.exit(0)
PY
}

# run KIND MODE [DIGEST]: run the program on that host (DIGEST: the GPU host's --expect-results); its output
# (without @ lines) is printed, the @ lines are kept in $tags; returns the program's status (255 and others: ssh
# failed)
run() {
  if [ "$1" = gpu ]; then
    lab="GPU host"; ssh=$REMOTE_RSYNC_SSH; h=$REMOTE_HOST; w=$REMOTE_WORK; l=$LOCK; prot=$gprot
    xarg=${3:+" --expect-results $3"}
  else
    lab="second machine"; ssh=$CPU_RSYNC_SSH; h=$CPU_HOST; w=$CPU_WORK; l=$CPU_LOCK; prot=$cprot; xarg=""
  fi
  echo "$lab:"
  { o=$(mktemp) && e=$(mktemp); } || { echo "clean_hosts.sh: mktemp failed" >&2; return 1; }
  rs=0
  # shellcheck disable=SC2086  # the ssh command and the lists are words on purpose
  program | $ssh "$h" "python3 -I - $2 $1 $w $l --protect $prot --extra $extra$xarg" > "$o" 2> "$e" || rs=$?
  grep -v '^@' "$o" || :
  tags=$(grep '^@' "$o" || :)
  if [ -s "$e" ]; then
    S_UHOST=$h S_HOST=${h#*@} S_WORK=$w S_LOCK=$l perl -pe 's#\Q$ENV{S_WORK}\E#<work>#g; s#\Q$ENV{S_LOCK}\E#<lock>#g;
      s#\Q$ENV{S_UHOST}\E#<host>#g; s#(?<![\w.-])\Q$ENV{S_HOST}\E(?![\w-])#<host>#g; s#\bport \d+#port <port>#g;
      s#/(?:home|Users)/[^/\s"\x27:\\]+#<home>#g; s#^#  #' "$e" >&2 || :
  fi
  rm -f "$o" "$e"; o=""; e=""
  case "$rs" in 0|1|2|3|75) ;; *) echo "  could not reach it, or the program failed (status $rs)" >&2 ;; esac
  return "$rs"
}

o=""; e=""
# the two temporary files of run() go also when the script stops in between (a refusal, Ctrl-C)
trap 'rm -f ${o:+"$o"} ${e:+"$e"}' EXIT
trap 'exit 1' HUP INT TERM
worst=0; results=0; todo=""
pmode=plan; [ "$mode" != adopt ] || pmode=adopt
for k in $kinds; do
  st=0; run "$k" "$pmode" || st=$?
  case "$st" in
    0) todo="$todo $k"; case "$tags" in *@results*) results=1 ;; esac ;;
    3) ;;
    2) [ "$worst" = 1 ] || worst=2 ;;
    *) worst=1 ;;
  esac
done
[ "$worst" = 0 ] || { echo "clean_hosts.sh: nothing was removed" >&2; exit "$worst"; }
[ "$mode" != adopt ] || exit 0
# --yes: the GPU host's results as they are before the comparison, as a digest taken under its shared lock; the
# removal takes it again under the lock held exclusively and refuses when it differs (a job wrote results since)
xr=""
if [ "$mode" = remove ]; then
  for k in $todo; do
    [ "$k" = gpu ] || continue
    st=0; run gpu digest || st=$?
    case "$st" in
      0) xr=$(printf '%s\n' "$tags" | sed -n 's/^@digest //p') ;;
      3) xr=none ;;                                # no work directory now: the removal finds nothing (or refuses)
      2|75) echo "clean_hosts.sh: nothing was removed" >&2; exit 2 ;;
      *) echo "clean_hosts.sh: nothing was removed" >&2; exit 1 ;;
    esac
    case "$xr" in
      none) results=0 ;;                           # no repo/results: nothing to compare
      *[!0-9a-f]*|'') echo "clean_hosts.sh: the GPU host gave no digest of its results; nothing was removed" >&2
                      exit 1 ;;
      *) [ "${#xr}" = 64 ] || { echo "clean_hosts.sh: the GPU host gave no digest of its results;" \
                                  "nothing was removed" >&2; exit 1; }
         results=1 ;;
    esac
  done
fi
if [ "$results" = 1 ]; then
  echo "GPU host: comparing its repo/results with HEAD (tools/check_pull.sh)"
  cs=0; sh "$here/tools/check_pull.sh" || cs=$?
  [ "$cs" = 0 ] || refuse "refused: the GPU host's results differ from HEAD or could not be compared (above);" \
    "commit them, or copy HEAD's versions there with tools/sync.sh push-results; nothing was removed"
fi
if [ "$mode" = plan ]; then
  echo "plan only: nothing was removed; run again with --yes to remove the entries listed"
  exit 0
fi
removed=0; status=0
for k in $todo; do
  st=0; run "$k" remove "$xr" || st=$?
  case "$st" in
    0) removed=1 ;;
    3) ;;
    2|75) # the check under the lock refused: stop before any other host
          if [ "$removed" = 0 ]; then echo "clean_hosts.sh: nothing was removed" >&2; exit 2; fi
          echo "clean_hosts.sh: stopped; the hosts above were cleaned" >&2; exit 1 ;;
    *) status=1; removed=1 ;;
  esac
done
exit $status
