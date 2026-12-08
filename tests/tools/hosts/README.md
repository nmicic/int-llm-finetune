# tests/tools/hosts: the host tools in a sandbox

End-to-end checks of the tools that reach the GPU host and the second machine: `tools/sync.sh` (push, pull,
push-results, fetch, and scrub, which reaches no host), `tools/check_pull.sh`, `tools/host_status.sh`,
`tools/clean_hosts.sh`, `tools/second_machine.sh`, `tools/remote.sh` and `tools/setup_cpu_env.sh`, with
`tools/host_text.sh`, which three of them source. Python 3 and the standard library; no host is contacted.

```sh
python3 tests/tools/hosts/check_hosts.py                       # last line: check_hosts: all 53 passed
python3 tests/tools/hosts/check_hosts.py --shell dash          # the same under dash
python3 tests/tools/hosts/check_hosts.py --rev core-revision-7 # the tools before these fixes: the defects show
python3 tests/tools/hosts/check_hosts.py -k clean --keep       # some cases; keep the sandbox to look at it
python3 tests/tools/hosts/check_hosts.py --list                # the cases, one line each
```

Exit status: 0 every case passed; 1 a case failed (each failure is printed, with the last command's status and
output); 2 usage error, or the sandbox could not be built.

## What the sandbox is

`check_hosts.py` makes a folder under `$TMPDIR` and removes it afterwards (files first, then the folders), unless
`--keep`. Each case gets its own copy of:

- `ws/`: a git repo standing in for the workstation's, with the tools under test (from the working tree, or from
  `--rev REV`; a tool missing there stays missing and its cases fail), `remote/fakepy` as
  `tools/determinism.py`, an `intft/core.py`, three committed files under `results/`, and `config.local.sh` and
  `config.cpu.local.sh` pointing at the two sandbox hosts;
- `root/hosts/gpu-box.invalid/` and `root/hosts/cpu-box.invalid/`: the hosts. `home/` is the remote `HOME` and
  current folder; the GPU host has checkpoints under `models/` (`smol` with files in a subfolder, `empty`), each
  host a lock file under `locks/`. The work directories go next to `home/`, so the refusals of a home directory
  can be tried on the sandbox's own;
- `root/log/`: what the stand-ins saw (`ssh.log`, `rsync.log`, `flock.log`, `py.log`), which the cases read to
  check that a refusal reached no host, which arguments determinism.py got, or that a checkpoint was not copied
  twice;
- `tmp/` (`TMPDIR` of the tools, empty after every case) and `wshome/` (`HOME`).

The tools run with a fixed environment (`PATH` = `standin/` then the caller's `PATH`, `HOME`, `TMPDIR`,
`LC_ALL=C`), not the caller's.

## Stand-ins

- `standin/ssh`: runs the remote command with `sh -c` in the host's `home/`, in a clean environment whose `PATH`
  starts with `remote/`. A host name not ending in `.invalid` is refused, so no real host can be reached. Faults:
  `SBX_DOWN=HOST` (unreachable), `SBX_MODE` words `ssh_connect_fail`, `ssh_denied`, `ssh_dropped` (around the
  command that runs determinism.py), and `SBX_SSH_NOISE=1`: four messages of the ssh client on stderr before
  the command, naming the host (in lower case, as ssh prints it) in brackets with its port and an IPv4 and an
  IPv6 address of the documentation ranges.
- `standin/rsync`: logs and runs the real rsync (`openrsync` on the Mac works); `SBX_RSYNC_FAIL=TEXT` fails a call
  whose arguments contain TEXT with status 23; `SBX_RSYNC_STDOUT=TEXT` prints TEXT on stdout first (openrsync
  prints the host's messages there); `SBX_RSYNC_INT=TEXT` makes a call whose arguments contain TEXT copy, then
  send SIGINT to its process group and exit 130.
- `remote/flock`: util-linux `flock` for the hosts (the Mac has none): a real `flock(2)`, so a lock the driver
  holds is seen as busy. It never waits; `SBX_BUSY=TEXT` and `SBX_BUSY_CMD=TEXT` make a lock busy by path or by
  path and command, `SBX_MODE` words `lock_busy`, `lock_error`.
- `remote/nvidia-smi`: one fixed GPU line.
- `remote/python3`: runs the real python3 (the first on `PATH` outside `remote/`) with the same arguments. Seam:
  with the `SBX_MODE` word `other_fs`, a program read from standard input (`python3 -I - ...`, as
  `tools/clean_hosts.sh` runs its program) first gets `os.lstat` wrapped so that every path with a component
  named `other-fs` reports another `st_dev`: such a folder stands for a mount of another file system.
- `remote/fakepy`: determinism.py, as `CPU_PY` or as the repo's `tools/determinism.py`. It writes a small JSON
  with `run_id` `$SBX_RUNID` (unique per tool call, so a case can tell this run's result from an earlier one)
  and the settings' names `legacy`, `f24-g32`. `SBX_MODE` words `py_import_error`, `py_argparse_error` (2, no
  JSON), `py_rich_error` (3; host paths, user and host names in its traceback and warnings), `py_difference`,
  `py_expect_raised` and `py_error_outside` (1 with a JSON), `py_refused_json` (2 with a JSON, which
  determinism.py never does), and `py_wait` (a long run: after writing its JSON it makes `root/py.waiting` and
  waits, at most 60 s, until the case makes `root/go`).

## The cases

`--list` prints them with a line each. By tool:

- sync.sh: `push` makes the work directory with the marker `.intft-work` once and never marks an existing folder;
  it refuses a `config.local.sh` with `CPU_` lines and unsafe `REMOTE_WORK` values; `push-results` copies HEAD's
  versions byte for byte and refuses every other kind of path; a failed `push` or `push-results` (a host that
  refuses the connection, a file where the repo copy goes) shows ssh's, rsync's and tar's messages without host
  details; ssh's own messages that name the host in brackets with its port and its resolved address are shown
  by push, push-results, pull, pull SUB and fetch (and by host_status.sh) with `<host>`, `]:<port>` and
  `<address>` in their place; rsync's messages on stdout are shown as its stderr is; a `pull` of a `results/`
  (or `results/SUB/`) the host does not have is nothing to pull (0, one line, no folder made, rsync not started)
  only when the nearest existing part of its path there is a folder that can
  be listed (no work directory, no `results/`, a missing subfolder); under a folder that cannot be listed, under
  a file or a dangling link it is 1, with no host path, rsync not started and nothing made; any other failed
  `pull` exits 1 and shows rsync's messages without host details; when rsync fails after copying some files,
  these stay with the host's paths replaced, the empty folders the pull made are removed and the folders that
  were there stay; a pull interrupted (SIGINT) after rsync copied files exits 1 with the host's paths replaced in
  them; a pull keeps a local file the host lacks and replaces one the host has in another version;
  `fetch` copies files of the GPU host's work directory to `DEST/PATH` with the host's paths replaced (the
  folder of `$REMOTE_WORK`, the checkpoint folders, site-packages, homes and `/root`, `/dev/root` kept) and the
  file mode kept, leaving the hosts and `results/` unchanged; it refuses absolute paths, `.`, `..`, `//`, unsafe
  characters, too few arguments and a `DEST` in `results/` (also through a symbolic link, inside `DEST` too, or
  in another case of letters) without contacting the host, and a `PATH` that is missing, a folder, a symbolic
  link or under a linked folder after one look; a failed copy or an unreachable host is 1 with `DEST` untouched
  and no host details printed. `scrub FILE...` replaces in place every value `tools/privacy_check.py` derives
  from the two configs in a log of the tools (the GPU host's paths, user@host, the host, its port as "port N",
  "]:N" and "-p N", and the second machine's details), leaves the rest of the text byte for byte and a bare
  number equal to the port untouched, and a second scrub changes nothing; it refuses the whole call (2, no file
  changed, no host contacted) unless every FILE is a regular file under `results/` reached through no symbolic
  link; a file it cannot write is 1 and named, the others scrubbed. The address rule of `tools/host_text.sh`
  (`sync_scrub_addresses`, one list of lines for both tools): scrub replaces every address (IPv4, IPv6,
  bracketed, with a zone) on a message line of ssh, rsync, scp or sftp by `<address>` and nothing else,
  `tools/privacy_check.py` flags exactly the lines scrub changes and none after it, `host_msgs` replaces every
  address, and none of them touches times, ratios, `::` scopes, versions or JSON numbers. A host configured in
  mixed case is replaced in any case by scrub, by the messages push and host_status.sh show and by
  second_machine.sh, while a path stays case-sensitive (`hosts_mixed_case`); a configured path that starts with
  another (a checkpoint inside `MODELS_DIR`, a `CPU_WORK` that starts with `REMOTE_WORK`'s text) keeps its own
  name in scrub and in pull (`sync_nested_paths`); a `CPU_PY` under `$HOME/`, `${HOME}/` or `~/` becomes
  `<CPU_PY>` under any home folder and as written (`sync_scrub_cpu_py_home`).
- check_pull.sh: unchanged (0, also when the host has no results/), changed and added files listed with the
  count (1), a failed pull (1), refusals
  (2); the repo is never changed.
- host_status.sh: the listing of both hosts (disk, GPU, lock, marker, entries, the entries the tools do not
  make), read-only (the hosts' snapshot is unchanged and a missing lock file is not created), with relative paths
  and no host details; a held lock; an unreachable host (1, the other still listed); refusals before any contact.
- clean_hosts.sh: the plan removes nothing; `--yes` removes the work directories and nothing outside them
  (symbolic links are not followed; checkpoints and lock files stay); refusals of system, home and temporary
  folders, of a work directory without the marker until `--adopt`, of a held lock on either host, of results on
  the GPU host that differ from HEAD, of entries the tools do not make unless `EXTRA` names them, of entries that
  hold the lock, a configured checkpoint or `CPU_PY`; results written on the GPU host after `tools/check_pull.sh`
  compared them (a hook in place of `tools/check_pull.sh` runs it, then writes a result on the host): the digest
  of `repo/results` taken again under the exclusive lock differs, so it is refused (2) with nothing removed on
  either host, and once the results are as compared again they are removed as before; a folder on another file
  system inside an entry (`remote/python3`'s `other_fs`) is entered by neither the file pass nor the folder pass,
  so its files and its empty folders stay (1, the marker stays); an entry that cannot be removed (1, the marker
  stays, a rerun finishes); which hosts are cleaned by default.
- second_machine.sh: a run with `EXPECT`; values only from `config.cpu.local.sh`; the forms of `CPU_PY`; every
  refused input, before any contact; checkpoints missing, empty, or a copy with folders and no files (2); the
  copy (once, equal, a later difference is 1); busy locks (75 with the workstation exactly as it was: the local
  `OUT` and its log kept byte for byte; an interrupted copy kept as `NAME.part`); one invocation at a time per
  checkout (a second one while the first's determinism.py runs is 75 before it contacts a host, and the first
  brings back its own JSON: replay2's defect 7); failures (1, a raised run 3), never with an earlier run's JSON,
  and the result and log free of host details; determinism.py's statuses (docs/conventions.md): its refusal (2,
  no JSON) is 2 with the local `OUT` and its log unchanged, its 1 (a difference, a comparison with `EXPECT` that
  raised, an error outside the runs) and 3 come back with their JSON and a line that says what they mean, and a 2
  with a JSON is 1.
- remote.sh: the remote status; a refused push runs nothing (2); one invocation at a time per checkout (a second
  one while the first's command runs is 75 before it contacts the host, the lock is released at the end and on
  TERM, 143, and INT, 130); the host's 75 skips the pull, so the workstation stays as it was; a command that
  left no results/ (or no results/PULL/) is the command's status with one line saying there was nothing to
  pull, and a failing pull is 1, without host details.
- setup_cpu_env.sh: usage errors are 2, a failed step 1; it runs with a `PATH` that has neither python3 nor curl,
  so nothing can be fetched.

No case touches anything outside the sandbox: the system paths that the refusal cases name
(`/etc/intft-sandbox-x` and the like) do not exist, and are refused before anything is listed.
