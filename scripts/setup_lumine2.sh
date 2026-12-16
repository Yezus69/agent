#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
LUMINE_DIR="$REPO_ROOT/extern/Lumine2"
VENV_DIR="${LUMINE_VENV_DIR:-$HOME/venvs/lumine2}"
GPU_ID="${LUMINE_GPU:-1}"
PORT="${LUMINE_PORT:-8793}"
MODEL_REPO="${LUMINE_MODEL_REPO:-LumineResearch/Lumine2-EN}"

if [[ ! -d "$LUMINE_DIR/server" ]]; then
    git clone --depth 1 https://github.com/LumineResearch/Lumine2.git "$LUMINE_DIR"
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    if ! command -v uv >/dev/null && [[ ! -x "$HOME/.local/bin/uv" ]]; then
        curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
    fi
    UV_BIN=$(command -v uv || echo "$HOME/.local/bin/uv")
    "$UV_BIN" venv --python 3.13 --seed "$VENV_DIR"
fi

UV_BIN=$(command -v uv || echo "$HOME/.local/bin/uv")
"$UV_BIN" pip install --python "$VENV_DIR/bin/python" \
    --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.12.0 torchvision==0.27.0

"$UV_BIN" pip install --python "$VENV_DIR/bin/python" \
    triton==3.7.0 \
    transformers==5.14.1 \
    tokenizers==0.22.2 \
    flash-linear-attention==0.5.0 \
    fla-core==0.5.0 \
    nvidia-cutlass-dsl==4.8.1 \
    apache-tvm-ffi==0.1.15.post2 \
    cuda-bindings==13.3.1 \
    packaging==26.2 \
    safetensors==0.8.0 \
    Pillow==12.2.0 \
    numpy==2.4.6 \
    fastapi==0.136.3 \
    uvicorn==0.49.0 \
    huggingface-hub==1.24.0 \
    einops==0.8.2 \
    orjson==3.11.9 \
    requests

"$UV_BIN" pip install --python "$VENV_DIR/bin/python" --no-deps -e "$LUMINE_DIR/server"

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" \
    ATTENTION_BACKEND=portable \
    "$VENV_DIR/bin/python" -m sash.check_install --smoke

echo "Lumine 2 portable SASH setup verified on GPU $GPU_ID (model=$MODEL_REPO, port=$PORT)."
