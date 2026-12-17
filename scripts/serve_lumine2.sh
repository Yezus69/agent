#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
LUMINE_SERVER_DIR="$REPO_ROOT/extern/Lumine2/server"
VENV_DIR="${LUMINE_VENV_DIR:-$HOME/venvs/lumine2}"
GPU_ID="${LUMINE_GPU:-1}"
PORT="${LUMINE_PORT:-8793}"
HOST="${LUMINE_HOST:-127.0.0.1}"
MODEL_REPO="${LUMINE_MODEL_REPO:-LumineResearch/Lumine2-EN}"

if [[ -z "${MODEL_PATH:-}" ]]; then
    MODEL_PATH=$("$VENV_DIR/bin/python" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('${MODEL_REPO}', local_files_only=True))
")
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export ATTENTION_BACKEND="${ATTENTION_BACKEND:-portable}"
export MODEL_PATH="$MODEL_PATH"
export MAX_LEN="${MAX_LEN:-65536}"
export REASONING_HISTORY_ROUNDS="${REASONING_HISTORY_ROUNDS:-15}"
export FORCE_THINKING_STEPS="${FORCE_THINKING_STEPS:-120}"
export ACTION_WINDOW_FRAMES="${ACTION_WINDOW_FRAMES:-120}"
export PYTHONPATH="$LUMINE_SERVER_DIR${PYTHONPATH:+:$PYTHONPATH}"

cd "$LUMINE_SERVER_DIR"
exec "$VENV_DIR/bin/python" -m sash.server \
    --host "$HOST" \
    --port "$PORT" \
    --idle-reset-secs 3600 \
    "$@"
