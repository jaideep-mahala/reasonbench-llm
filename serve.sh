#!/usr/bin/env bash
# Serve the BASE open source model with vLLM in Docker.
#
# Run this on the GPU VM (e.g. an on-demand H100 on Crusoe). vLLM exposes an
# OpenAI-compatible API on port 8000, so every client from here on is the
# plain OpenAI SDK pointed at http://<vm-ip>:8000/v1.
#
# Remember to open TCP/8000 in the VM firewall so you can call the API from
# your laptop (on Crusoe: the VM's network security settings, add ingress rule).
#
# Usage:
#   bash serve.sh                      # default model
#   BASE_MODEL=Qwen/Qwen2.5-0.5B-Instruct bash serve.sh

set -euo pipefail

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
PORT="${PORT:-8000}"

docker run --rm --gpus all \
  -p "${PORT}:8000" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:latest \
    --model "${BASE_MODEL}" \
    --max-model-len 4096 \
    --reasoning-parser qwen3
