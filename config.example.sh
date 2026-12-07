# Copy to config.local.sh (untracked) and fill in.
# Used on the workstation by tools/sync.sh and tools/remote.sh:
REMOTE_RSYNC_SSH="ssh -p PORT"           # ssh command for rsync
REMOTE_HOST="user@gpu-host"
REMOTE_WORK=/tmp/int-finetune.XXXXXX     # work directory on the GPU host (the repo goes to $REMOTE_WORK/repo)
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
# Used on the workstation by tools/second_machine.sh (optional: the second machine, a CPU host for
# tools/determinism.py). Put these six lines in config.cpu.local.sh (untracked): tools/sync.sh push copies
# config.local.sh to the GPU host and leaves config.cpu.local.sh on the workstation. Every value must be
# non-empty, and all but CPU_RSYNC_SSH free of spaces and quotes (they go into remote command lines).
CPU_RSYNC_SSH="ssh -p PORT"              # ssh command for rsync to the CPU host
CPU_HOST="user@cpu-host"
CPU_WORK=/path/to/work                   # work directory on the CPU host ($CPU_WORK/repo, $CPU_WORK/models/NAME)
CPU_PY=/path/to/venv/bin/python          # absolute; a python with torch and transformers (tools/setup_cpu_env.sh)
CPU_LOCK=/tmp/shared-bench.lock          # every job on the CPU host runs under flock on this file
CPU_THREADS=8                            # OMP_NUM_THREADS and --threads of determinism.py
