#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
VLLM_BIN="${PROJECT_DIR}/.vllm-venv/bin/vllm"

export HF_XET_HIGH_PERFORMANCE=1
export VLLM_NVFP4_GEMM_BACKEND=marlin

# Serve Gemma 4 26B-A4B-NVFP4 (~16.5 GB weights, 3.8B active params per token!)
# Tuned for NVIDIA DGX Spark (GB10, 128 GB unified memory) with FP8 KV cache,
# automatic prefix caching for snappy multi-dialog memory, and native gemma4 reasoning parser.
exec "$VLLM_BIN" serve nvidia/Gemma-4-26B-A4B-NVFP4 \
  --served-model-name yuki-gemma4 \
  --host 127.0.0.1 \
  --port 8042 \
  --quantization modelopt \
  --moe-backend marlin \
  --dtype auto \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.42 \
  --max-model-len 16384 \
  --max-num-seqs 4 \
  --reasoning-parser gemma4 \
  --enable-prefix-caching \
  --language-model-only \
  --trust-remote-code
