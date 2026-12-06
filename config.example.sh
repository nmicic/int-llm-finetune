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
