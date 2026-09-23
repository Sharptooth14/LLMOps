#!/usr/bin/env bash
# lab5b_llamacpp_validate.sh
# Week 5 Lab 5B: Validate llama-server (llama.cpp) on WSL2
# Checks: device recognition, server startup, OpenAI API, /metrics endpoint

set -euo pipefail

LLAMA_SERVER="${HOME}/.local/bin/llama-server"
PORT=8081
SERVER_PID=""

# WSL2: ensure libcuda.so is resolvable
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"

# Find the qwen3:1.7b Q4_K_M GGUF blob via Ollama manifest
MODEL_DIGEST=$(ollama show qwen3:1.7b --verbose 2>/dev/null \
  | grep "model:" \
  | awk '{print $2}' \
  | head -1)

BLOB_PATH="${HOME}/.ollama/models/blobs/sha256-${MODEL_DIGEST#sha256:}"

if [[ ! -f "$BLOB_PATH" ]]; then
  # Fallback: find the largest blob (likely the GGUF model)
  BLOB_PATH=$(find "${HOME}/.ollama/models/blobs/" -type f -name "sha256-*" \
    -not -name "*.part" | xargs ls -S 2>/dev/null | head -1)
fi

echo "================================================"
echo " Lab 5B: llama.cpp / llama-server Validation"
echo "================================================"
echo ""
echo "[1] Binary check"
if ! command -v llama-server &>/dev/null; then
  echo "  ERROR: llama-server not found on PATH"
  echo "  Expected: ${LLAMA_SERVER}"
  exit 1
fi
llama-server --version 2>&1 | head -3
echo ""

echo "[2] GPU / device recognition"
llama-server --list-devices 2>&1 | head -20
echo ""

echo "[3] Model blob path"
echo "  Using: ${BLOB_PATH}"
if [[ ! -f "$BLOB_PATH" ]]; then
  echo "  WARNING: model file not found, server start will fail"
fi
echo ""

echo "[4] Starting llama-server (conservative settings)"
echo "  ctx=4096  ngl=999  flash-attn  kv=q8_0  port=${PORT}"
llama-server \
  --model "${BLOB_PATH}" \
  --ctx-size 4096 \
  --n-gpu-layers 999 \
  --flash-attn \
  --cache-type-k q8_0 \
  --port "${PORT}" \
  --log-disable \
  &
SERVER_PID=$!
echo "  PID: ${SERVER_PID}"
echo ""

# Wait for server to be ready (up to 30s)
echo "[5] Waiting for server to be ready..."
for i in $(seq 1 30); do
  if curl -sf "http://localhost:${PORT}/health" &>/dev/null; then
    echo "  Ready after ${i}s"
    break
  fi
  sleep 1
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "  ERROR: server process died"
    exit 1
  fi
done
echo ""

echo "[6] VRAM after server load"
nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader
echo ""

echo "[7] OpenAI-compatible API — /v1/models"
curl -sf "http://localhost:${PORT}/v1/models" | python3 -m json.tool
echo ""

echo "[8] OpenAI-compatible API — /v1/chat/completions"
curl -sf "http://localhost:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"local","messages":[{"role":"user","content":"Reply with only: OK"}],"max_tokens":10,"temperature":0}' \
  | python3 -m json.tool
echo ""

echo "[9] /metrics endpoint (Prometheus)"
curl -sf "http://localhost:${PORT}/metrics" | grep -E "^(llamacpp|# HELP)" | head -20
echo ""

echo "[10] Stopping server"
kill "${SERVER_PID}" 2>/dev/null && wait "${SERVER_PID}" 2>/dev/null || true
echo "  Done"
echo ""
echo "================================================"
echo " Lab 5B COMPLETE"
echo "================================================"
