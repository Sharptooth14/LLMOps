#!/usr/bin/env bash
# lab8a_vllm_validate.sh
# Week 8 Lab 8A: Validate vLLM on 6 GB VRAM (RTX 3060) with conservative settings.
# Records installed version, resolved startup configuration, VRAM footprint,
# OpenAI API responses, and Prometheus /metrics definitions.

set -euo pipefail

VENV_BIN="${HOME}/venvs/vllm/bin"
VLLM="${VENV_BIN}/vllm"
PYTHON="${VENV_BIN}/python"
MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct-AWQ}"
PORT="${2:-8000}"
LOG_DIR="logs"
STARTUP_LOG="${LOG_DIR}/vllm_startup.log"
SERVER_PID=""

mkdir -p "${LOG_DIR}"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"

cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo ""
    echo "[Cleanup] Stopping vLLM server (PID ${SERVER_PID})..."
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "================================================"
echo " Lab 8A: vLLM Conservative Validation (6 GB)"
echo "================================================"
echo ""
echo "[1] Version & Python Check"
"${PYTHON}" --version
"${VLLM}" --version
echo ""

echo "[2] Baseline GPU VRAM before launch"
nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader
echo ""

echo "[3] Starting vLLM (${MODEL}) on port ${PORT}"
echo "  flags: --dtype half --max-model-len 2048 --gpu-memory-utilization 0.75 --max-num-seqs 2 --max-num-batched-tokens 1024 --enforce-eager"
"${VLLM}" serve "${MODEL}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --dtype half \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.75 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 1024 \
  --enforce-eager \
  > "${STARTUP_LOG}" 2>&1 &
SERVER_PID=$!

echo "[4] Waiting for vLLM /health (up to 180s for model download + startup)..."
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "  Ready after ${i}s"
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "  ERROR: vLLM exited prematurely. Tail of ${STARTUP_LOG}:"
    tail -n 40 "${STARTUP_LOG}"
    exit 1
  fi
  sleep 1
done

if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "  ERROR: Timed out waiting for vLLM"
  tail -n 40 "${STARTUP_LOG}"
  exit 1
fi
echo ""

echo "[5] VRAM after vLLM engine load"
nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader
echo ""

echo "[6] /v1/models"
curl -sf "http://127.0.0.1:${PORT}/v1/models" | "${PYTHON}" -m json.tool
echo ""

echo "[7] /v1/chat/completions smoke test"
curl -sf "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with only: OK\"}],\"max_tokens\":10,\"temperature\":0}" \
  | "${PYTHON}" -m json.tool
echo ""

echo "[8] Prometheus /metrics definitions (first 40)"
curl -sf "http://127.0.0.1:${PORT}/metrics" | grep -E "^# (HELP|TYPE)" | head -40
echo ""

echo "[9] Startup log saved to ${STARTUP_LOG}"
