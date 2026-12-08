# Conventions for the tools of this repo

These rules exist because each was broken once and cost a wrong-looking result, a lost file or a
rerun. A new tool follows them; a change to an old tool brings it in line.

## Every script that was run is in the repo

No helper lives only in a scratch folder, in `runs/`, or on a host. Whatever a result, a table, a
check or a clean-up needed, for whatever reason, becomes a tool under `tools/` or a check under
`tests/` first: parameterised (no host names, no fixed paths), with a header that says what it
does, its variables or arguments and its exit statuses. One-off needs count too: copying files to
a host, checking a pull, building a table for [RESULTS.md](../RESULTS.md), removing a work directory.

## Hosts, paths and privacy

- Hosts and paths live only in the untracked `config.local.sh` (GPU host) and
  `config.cpu.local.sh` (second machine); `config.example.sh` documents the variables.
- The rules that replace the hosts' details in text are written once, in `tools/host_text.sh`, and
  every tool that replaces or looks for them takes them from there. A host name matches in any
  case (ssh prints it in lower case); a path only in its own case, the longest configured path
  first, so a path inside another keeps its own name.
- `tools/sync.sh pull` replaces the hosts' paths in pulled results. A pull replaces a local file
  with the host's copy when they differ, so a summary is written again on the host, not only on
  the workstation.
- `tools/sync.sh scrub FILE...` replaces the hosts' details in local files under `results/`: the
  configured paths, hosts and ports, and every address on a message line of ssh, rsync, scp or
  sftp (`HT_MSG` and `HT_ADDR`). `tools/precision_round.sh` runs it on each step's log, also when
  the step is interrupted. Each log has an empty marker `LOG.unscrubbed` from before its step runs
  until a scrub of it succeeds; a round scrubs every marked log before its first step, and a step
  whose log is marked is not done.
- `tools/privacy_check.py` passes before every commit. Besides the values of the configs, it flags
  an address on a message line of ssh, rsync, scp or sftp by the same two rules, so it flags
  exactly what scrub would replace.
- Through `tools/remote.sh`, a value with spaces is quoted inside the word
  (`"RUNS='fp32 f24-g32'"`): the host's shell has to see one assignment.

## Exit status and logs

A tool returns non-zero when anything it was asked to do failed, after writing what it has.

| status | meaning |
|---|---|
| 0 | everything asked for was done |
| 1 | a step failed, or a check of the input could not run (a crash is not a refusal) |
| 2 | refused input: nothing was written or deleted |
| 3 | finished, but some of the requested rows or settings failed; the partial results are written and name them |
| 75 | the shared lock stayed busy for two hours; nothing ran and nothing was written, so the same command can be given again |

Output is logged with `run_logged` of `tools/lib.sh`. A plain `command | tee log` returns `tee`'s
status and hides a failed run.

A shell script here sets `set -eu`. A `*.sh` file with a `set` that turns on `e` or `u` carries
these two lines before the first such `set`, under a two-line comment that says why:

```sh
[ -z "${BASH_VERSION:-}" ] || [ "${0%.sh}" = "$0" ] || ! command -v dash >/dev/null || \
  { unset BASH_VERSION; exec dash "$0" "$@"; }
```

The reason is one shell: bash 3.2, which is `sh` on macOS, exits with status 0 when `set -u`
stops a script that has an EXIT trap, so a crash would read as success. Under bash, where `dash`
exists, the script therefore runs again under `dash`. `BASH_VERSION` is unset first, so an
exported one cannot make `dash` run it again and again. A script fed on standard input
(`sh -s -- ARG < script.sh`) is left to the shell that reads it, because `$0` is then that shell,
not a `*.sh` file. A shell script not named `*.sh` is left to its shell the same way: the
stand-ins of the checks under `tests/tools/` (`flock`, `python3`, `nvidia-smi`, `ssh`, `rsync`).
Such a script sets no EXIT trap.

The rule, exactly:

- A `set` turns on `e` or `u` when, anywhere on a line that is not a comment (after the line's
  start, a blank or one of `; & | ( ) { }`), its options include a group of short options with
  `e` or `u` (`set -e`, `set -u`, `set -Eeu`, `set -x -u`, `set -eo pipefail`) or `-o errexit` or
  `-o nounset` (`set -o pipefail -o nounset`). `set +e` and `set -- -e` do not count.
- A shell script not named `*.sh` is a file whose first line is `#!` naming `sh`, with or without a
  folder, options, blanks or `env` (`#!/bin/sh`, `#!/bin/sh -e`, `#! /bin/sh`, `#!/usr/bin/sh`,
  `#!/usr/bin/env sh`, `#!/usr/bin/env -S sh -e`).

`tests/tools/lib/check_lib.sh`, case `shell_rerun`, checks four things:

- the two lines in every `*.sh` file with a `set` that turns on `e` or `u`, before the first such
  `set` (found by content; the private `*.local.sh` are not opened);
- that no shell script without the `.sh` name sets an EXIT trap;
- the rule itself, on scripts it makes in its sandbox, one for each form above;
- the effect of the lines on a script that stops under its EXIT trap: run as a file, run with
  `BASH_VERSION` exported, and fed on standard input.

For the same shell, the scripts do not use `command exec`: it hangs there when a `-c` script
exits.

## Locks and work directories

- A tool takes the host's shared lock once, for its whole run (`hold_lock` in `tools/lib.sh`), after
  it has checked its input and before it writes anything. Two invocations therefore never run side
  by side on a host, a check made at the start still holds at the end, and status 75 can only mean
  that nothing happened. A check of what is on disk is made after the lock is held, or made again
  then. A tool started by a tool that holds the lock does not take it again: the holder passes its
  process ID in `INTFT_LOCK_HELD`, which counts only in the holder's own descendants. Rewriting a
  summary from records (`PHASES=render` of the ladder) runs nothing on the GPU and takes no lock.
- Trained tensors and other large intermediates go under the folder `work_dir TOOL OUT` gives
  (`runs/TOOL/<OUT made safe>.<checksum>`), claimed with `claim_work`: one folder per output, never
  shared between two outputs. They are removed only after the comparison that needs them has
  succeeded, a tool removes only files it made itself, and a tool that reads another tool's
  tensors checks them against the hashes their training recorded.
- `results/` is written by tools only. A committed folder is never overwritten: a rerun goes to a
  new folder.
- A work directory on a host carries the marker file `.intft-work`, written by the tool that
  creates the directory (`tools/sync.sh push`, `tools/second_machine.sh`). `tools/clean_hosts.sh`
  removes only marked directories, only what the tools make, and only after `tools/check_pull.sh`
  shows that every result on the host is in the repo; a digest of the host's results taken before
  that comparison must still hold under the lock when it removes, so a result written since is
  never removed unseen.

## Records identify what they are

- A results folder records its commands, their exit statuses, the SHA-256 of the sources it ran,
  the core options as explicit values, and the hash of every set of trained codes. The files:
  `commands.txt` (`NAME: command line`, a configured path written as `<VARIABLE>`), `exit_codes.txt`
  (`NAME STATUS`) and `source_sha256.txt` (a block per step, and another when a source changed
  during the run).
- A GPU result is made from a committed tree: commit, then run, so that the recorded source hashes
  name a commit.
- A tool that reuses stored numbers (a re-rendered summary, a rerun from a recorded folder) checks
  those hashes first and says what it could not carry over.

## Core options

- The defaults are `--frac 24 --res-frac 32 --grad-bits 32` (core revision 8). `--legacy` is the
  arithmetic of the first results (`--frac 16 --res-frac 16 --grad-bits 0`) and reproduces their
  hashes.
- The flags are defined once, in `intft/flags.py`. A record without recorded core options was made
  by code older than the options: it is rerun with `--legacy`.
- A tool that reproduces a recorded folder passes that folder's options explicitly. It never
  relies on a default.

## One rule for one thing

- Rounding a master weight to its release code: the exporter's rule, everywhere a release code is
  counted, compared or hashed.
- The exact float64 reference: built by `intft/floatref.py` only. A tool that cannot build it for
  a model records the reference as skipped, with the reason.

## Tests

One command runs them all: `PYTHON_NUMPY=<a python with numpy> sh tests/tools/run_all.sh`.

- `tests/standin`: the integer core on a numpy stand-in for torch, no PyTorch needed.
- `tests/review`: checks written by reviewers, among them recomputations of recorded tables from
  the result files.
- `tests/tools`: the tools in sandboxes with stand-ins for ssh, rsync, flock, python and torch
  (`tests/tools/README.md` lists the folders): exit statuses, the lock, work directories, clean-up,
  refused inputs, the flags, the round's manifest. A check there fails on the tools of the tag
  `core-revision-7` and passes on today's.

## Records of how older results were run

`docs/as-run/` holds job chains exactly as they were typed on the day, for result folders made
before the tools could reproduce them with one command (fetched from the host with
`tools/sync.sh fetch`). They are records, not tools: they are not maintained and are not meant to
be run again. Every folder under `results/` is named either in the header of the tool that made
it, with the command that reproduces it with today's code, or in the README of its as-run folder,
with the closest command of today's tools and what differs, or, for a folder that a check of the
tools writes on the GPU host, in the command block of that check's README under `tests/tools/`
(`tests/tools/runners/check_results_named.py` holds every folder to this, untracked ones too).

## Git

Work is committed on a branch. Nothing is pushed by a tool or an agent.
