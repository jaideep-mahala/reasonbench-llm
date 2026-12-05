#!/usr/bin/env bash
# Deploy the FINE-TUNED model: serve the frozen base model and hot-load the
# LoRA adapter produced by train.py.
#
# The adapter is a few hundred MB instead of the full model, so deployment is
# fast and the base weights stay untouched. Point clients at the adapter name
# ("strawberry-lora") as if it were a model id.
#
# Usage (on the GPU VM, from the project directory):
#   bash deploy.sh

set -euo pipefail

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
ADAPTER_DIR="${ADAPTER_DIR:-output/lora-adapter}"
ADAPTER_NAME="${ADAPTER_NAME:-strawberry-lora}"
PORT="${PORT:-8000}"

docker run --rm --gpus all \
  -p "${PORT}:8000" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v "$(pwd)/${ADAPTER_DIR}:/adapters" \
  vllm/vllm-openai:latest \
    --model "${BASE_MODEL}" \
    --max-model-len 4096 \
    --enable-lora \
    --lora-modules "${ADAPTER_NAME}=/adapters" \
    --reasoning-parser qwen3
