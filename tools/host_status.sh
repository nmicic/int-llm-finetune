#!/bin/sh
# What the tools have left on the hosts, read-only: run on the workstation, it lists for the GPU host
# (config.local.sh: REMOTE_RSYNC_SSH, REMOTE_HOST, REMOTE_WORK, LOCK) and, when config.cpu.local.sh exists, for the
# second machine (CPU_RSYNC_SSH, CPU_HOST, CPU_WORK, CPU_LOCK):
#   - the free disk space of the file system holding the work directory;
#   - the GPU's memory use (GPU host only, from nvidia-smi: name, used and total memory; no process list);
#   - whether the shared lock is held (flock(2) tried without waiting, shared, and released at once; a missing lock
#     file is reported as such and not created);
#   - whether the work directory has the marker .intft-work (made by tools/sync.sh push or tools/second_machine.sh,
#     or adopted with tools/clean_hosts.sh --adopt);
#   - every entry of the work directory with its size (disk blocks, hard links counted once), number of files and
#     folders, and newest modification time (UTC), and the same one level into repo/runs, repo/results and models;
#     an entry the tools do not make is flagged, since tools/clean_hosts.sh refuses until it is named in EXTRA.
# Paths are printed relative to the work directory; host names, users, ports and absolute paths are not printed
# (the ssh client's own error messages are filtered for them). On each host it runs `python3 -I -` (the program
# below, read from stdin) and opens files only for reading.
#   tools/host_status.sh
# Exit status: 0 every configured host answered; 1 a host could not be reached or its listing failed (the others
#   are still listed); 2 refused (config.local.sh missing, or a host, work directory or lock not as config.example.sh
#   requires: values without spaces or quotes, absolute paths).
# bash 3.2 as sh (macOS) exits 0 when "set -u" stops a script that has an EXIT trap: where dash exists, run under it.
# A script fed on standard input ($0 is then the shell, not a *.sh file) is left to the shell that reads it.
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
refuse() { echo "host_status.sh: $*" >&2; exit 2; }
[ $# = 0 ] || refuse "usage: $0 (no arguments; the hosts come from config.local.sh and config.cpu.local.sh)"
[ -f "$here/config.local.sh" ] || refuse "config.local.sh is missing (copy config.example.sh and fill it in)"

# check FILE HOSTVAR WORKVAR LOCKVAR: refuse values that cannot go into a remote command line as they are
check() {
  eval "h=\${$2:-} w=\${$3:-} l=\${$4:-}"
  case "$h" in ''|*[!A-Za-z0-9._@-]*) refuse "$1: $2 must be [user@]host of [A-Za-z0-9._@-]" ;; esac
  for v in "$3:$w" "$4:$l"; do
    case "${v#*:}" in
      /*[!/]*) ;;
      *) refuse "$1: ${v%%:*} must be an absolute path" ;;
    esac
    case "${v#*:}" in *[!A-Za-z0-9._/+-]*|*..*) refuse "$1: ${v%%:*}: only [A-Za-z0-9._/+-], and no '..'" ;; esac
  done
}

# The program run on each host: python3 -I - WORK LOCK KIND (KIND gpu or cpu). Standard library only.
program() {
  cat <<'PY'
import fcntl, os, shutil, stat, subprocess, sys, time

work, lock, kind = sys.argv[1:4]
MARKER = ".intft-work"
KNOWN = {"gpu": {"repo", MARKER}, "cpu": {"repo", "models", MARKER}}[kind]
DEEPER = ["repo/runs", "repo/results", "models"]


def human(n):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def safe(name):  # an entry's name, printable on one line
    return "".join(c if c.isprintable() and c != "\t" else "?" for c in name)


def tree(top):  # size of the disk blocks (hard links once), files, folders, newest mtime, unreadable entries
    size = files = dirs = errs = 0
    newest, seen, todo = 0.0, set(), [top]
    while todo:
        p = todo.pop()
        try:
            st = os.lstat(p)
        except OSError:
            errs += 1
            continue
        if (st.st_dev, st.st_ino) not in seen:
            seen.add((st.st_dev, st.st_ino))
            size += getattr(st, "st_blocks", 0) * 512
        newest = max(newest, st.st_mtime)
        if stat.S_ISDIR(st.st_mode):
            dirs += 1
            try:
                todo.extend(os.path.join(p, n) for n in os.listdir(p))
            except OSError:
                errs += 1
        else:
            files += 1
    return size, files, dirs, newest, errs


def line(rel, indent, note=""):
    p = os.path.join(work, rel)
    size, files, dirs, newest, errs = tree(p)
    when = time.strftime("%Y-%m-%d %H:%MZ", time.gmtime(newest)) if newest else "-"
    kind_ = "/" if os.path.isdir(p) and not os.path.islink(p) else ""
    count = f"{files} files, {max(dirs - 1, 0)} folders" if kind_ else ("link" if os.path.islink(p) else "file")
    extra = f", {errs} unreadable" if errs else ""
    print(f"{indent}{safe(rel) + kind_:<44} {human(size):>10}  {count}{extra}, newest {when}{note}")


probe = work
while not os.path.exists(probe) and probe != "/":
    probe = os.path.dirname(probe)
try:
    v = os.statvfs(probe)
    where = "the work directory's file system" if probe == work else "no work directory: the file system for it"
    print(f"  disk: {human(v.f_bavail * v.f_frsize)} free of {human(v.f_blocks * v.f_frsize)} ({where})")
except OSError as e:
    print(f"  disk: cannot read ({e.strerror})")
if kind == "gpu":
    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=30)
            for i, g in enumerate(r.stdout.strip().splitlines() or ["no answer"]):
                f = [x.strip() for x in g.split(",")]
                g = f"{f[0]}, {f[1]} of {f[2]} used" if len(f) == 3 else g.strip()
                print(f"  GPU {i}: {g}")
        except (OSError, subprocess.SubprocessError) as e:
            print(f"  GPU: nvidia-smi failed ({type(e).__name__})")
    else:
        print("  GPU: no nvidia-smi on the PATH")
if not os.path.lexists(lock):
    print("  shared lock: no lock file (no job holds it; the next job creates it)")
else:
    try:
        fd = os.open(lock, os.O_RDONLY | os.O_NOCTTY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            print("  shared lock: free")
        except BlockingIOError:
            print("  shared lock: held (a job is running)")
        finally:
            os.close(fd)
    except OSError as e:
        print(f"  shared lock: cannot check ({e.strerror})")
if not os.path.isdir(work):
    print("  work directory: none" + (" (the path is not a folder)" if os.path.lexists(work) else ""))
    sys.exit(0)
m = os.path.join(work, MARKER)
marked = os.path.isfile(m) and not os.path.islink(m)
if marked:
    with open(m, errors="replace") as f:
        marked = f.readline().startswith("intft work directory:")
print("  work directory: " + ("marked as made by the tools (.intft-work)" if marked else
                              "no marker: tools/clean_hosts.sh refuses until --adopt"))
try:
    names = sorted(os.listdir(work))
except OSError as e:
    print(f"  entries: cannot list ({e.strerror})")
    sys.exit(1)
print(f"  entries ({len(names)}):" if names else "  entries: none")
for n in names:
    line(n, "    ", "" if n in KNOWN else "  <- not made by these tools")
    for d in DEEPER:
        p = os.path.join(work, d)
        if d.split("/")[0] == n and os.path.isdir(p) and not os.path.islink(p):
            for s in sorted(os.listdir(p)):
                line(f"{d}/{s}", "      ")
PY
}

# report KIND LABEL SSH HOST WORK LOCK: print LABEL's listing; status 1 when it failed
report() {
  echo "$2:"
  err=$(mktemp) || return 1
  rs=0
  # shellcheck disable=SC2086  # the ssh command is words on purpose (as for rsync -e)
  program | $3 "$4" "python3 -I - $5 $6 $1" 2>"$err" || rs=$?
  if [ -s "$err" ]; then
    S_UHOST=$4 S_HOST=${4#*@} S_WORK=$5 S_LOCK=$6 perl -pe 's#\Q$ENV{S_WORK}\E#<work>#g; s#\Q$ENV{S_LOCK}\E#<lock>#g;
      s#\Q$ENV{S_UHOST}\E#<host>#g; s#(?<![\w.-])\Q$ENV{S_HOST}\E(?![\w-])#<host>#g; s#\bport \d+#port <port>#g;
      s#/(?:home|Users)/[^/\s"\x27:\\]+#<home>#g; s#^#  #' "$err" >&2 || :
  fi
  rm -f "$err"; err=""
  [ "$rs" = 0 ] || echo "  could not list it (status $rs)" >&2
  return "$rs"
}

err=""
# report()'s temporary file goes also when the script stops in between (Ctrl-C)
trap 'rm -f ${err:+"$err"}' EXIT
trap 'exit 1' HUP INT TERM
. "$here/config.local.sh"
check config.local.sh REMOTE_HOST REMOTE_WORK LOCK
cpu=0
if [ -f "$here/config.cpu.local.sh" ]; then
  unset CPU_RSYNC_SSH CPU_HOST CPU_WORK CPU_LOCK
  . "$here/config.cpu.local.sh"
  check config.cpu.local.sh CPU_HOST CPU_WORK CPU_LOCK
  cpu=1
fi
status=0
report gpu "GPU host" "$REMOTE_RSYNC_SSH" "$REMOTE_HOST" "$REMOTE_WORK" "$LOCK" || status=1
if [ "$cpu" = 1 ]; then
  report cpu "second machine" "$CPU_RSYNC_SSH" "$CPU_HOST" "$CPU_WORK" "$CPU_LOCK" || status=1
else
  echo "second machine: not configured (no config.cpu.local.sh)"
fi
exit $status
