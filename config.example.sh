# Copy to config.local.sh (untracked) and fill in.
# Used on the workstation by tools/sync.sh and tools/remote.sh:
REMOTE_RSYNC_SSH="ssh -p PORT"           # ssh command for rsync
REMOTE_HOST="user@gpu-host"
REMOTE_WORK=/tmp/int-finetune.XXXXXX     # work directory on the GPU host (the repo goes to $REMOTE_WORK/repo)
# A work directory (REMOTE_WORK, CPU_WORK) is an absolute path of [A-Za-z0-9._/+-] without '..', a folder of its
# own (not a home or system directory: tools/clean_hosts.sh refuses those). The tool that creates it writes the
# marker .intft-work into it (tools/sync.sh push, tools/second_machine.sh); tools/clean_hosts.sh cleans only a
# marked one (an older one: tools/clean_hosts.sh --adopt), and tools/host_status.sh lists it.
# Used on the GPU host by run.sh and tools/run_models.sh:
PY_ENV="PYTHONPATH=/path/to/torch:/path/to/transformers"   # environment for python3 (torch, transformers, safetensors)
LOCK=/tmp/shared-bench.lock              # every GPU job runs under flock on this file
MODEL_TINYLLAMA=/path/to/TinyLlama-1.1B-Chat-v1.0          # config.json, model.safetensors, tokenizer.json
MODELS_DIR=/path/to/models               # other checkpoints, one directory per model (tools/run_models.sh)
# Used on the GPU host by tools/release_check.sh (optional):
RELEASE_DIR=/path/to/int-llm-exact-inference   # built release tree: build/width-gpu, tools/generate.py
RELEASE_MGWI=/path/to/tinyllama.mgwi           # the packed release checkpoint of MODEL_TINYLLAMA
RELEASE_LD_LIBRARY_PATH=/path/to/cuda/lib       # optional: where the release binary finds libcublas
# Used on the GPU host by tools/text_finetune.sh (optional): plain UTF-8 text, or a .parquet with a "text" column
TEXT_FINETUNE=/path/to/text.txt
# The second machine, a CPU host for tools/determinism.py (optional), used on the workstation by
# tools/second_machine.sh, tools/host_status.sh and tools/clean_hosts.sh. These six lines go, without the
# leading '# ', in config.cpu.local.sh (untracked), never in config.local.sh: tools/sync.sh push copies
# config.local.sh to the GPU host and refuses one that sets a CPU_ variable, and tools/second_machine.sh reads CPU_
# values only from config.cpu.local.sh (so a copy of this whole file as config.local.sh sets none). Every value
# must be non-empty, and all but CPU_RSYNC_SSH free of spaces and quotes (they go into remote command lines).
# CPU_RSYNC_SSH="ssh -p PORT"              # ssh command for rsync to the CPU host
# CPU_HOST="user@cpu-host"
# CPU_WORK=/path/to/work                   # work directory on the CPU host ($CPU_WORK/repo, $CPU_WORK/models/NAME)
# CPU_PY='$HOME/path/to/venv/bin/python'   # absolute, or $HOME/... (single quotes: the CPU host's shell expands
#                                          # it); a python with torch and transformers (tools/setup_cpu_env.sh)
# CPU_LOCK=/tmp/shared-bench.lock          # every job on the CPU host runs under flock on this file
# CPU_THREADS=8                            # OMP_NUM_THREADS and --threads of determinism.py
# tools/clean_hosts.sh removes only what the tools made in a work directory (repo, models/NAME on the CPU host).
# Another entry there is removed only when named in the environment, one name per word:
#   EXTRA='old-run notes.txt' tools/clean_hosts.sh gpu
