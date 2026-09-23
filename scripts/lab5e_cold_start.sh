#!/usr/bin/env bash
# lab5e_cold_start.sh  (v2 — WSL2-safe timestamps via python3)
# Week 5 Lab 5E: Cold Start Decomposition
#
# Scenarios:
#   A. Warm-PageCache   — weights already in OS page cache
#   B. No-Mmap          — --no-mmap forces full RAM copy before first token
#   C. Warm-Repeat      — repeat warm run, confirms repeatability
#
# Note: True cold-disk (drop_caches) requires sudo; we skip it on WSL2
#       and note it in the CSV as a limitation.

set -euo pipefail

BINARY_DIR="${HOME}/.local/llama.cpp/llama-b11074"
CUDART_DIR="${HOME}/.local/llama.cpp/llama-b11074-cudart/cudart-llama-b11074-bin-ubuntu-cuda-12.8-x64"
export LD_LIBRARY_PATH="${BINARY_DIR}:${CUDART_DIR}:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"

MODEL="/usr/share/ollama/.ollama/models/blobs/sha256-3d0b790534fe4b79525fc3692950408dca41171676ed7e21db57af5c65ef6ab6"
OUT_CSV="benchmarks/cold_start.csv"
PORT=8088
PROMPT="Say hello in one word."

# WSL2-safe millisecond timestamp via Python
now_ms() { python3 -c "import time; print(int(time.time()*1000))"; }

mkdir -p benchmarks
echo "scenario,load_time_ms,ttft_ms_first,ttft_ms_steady,vram_mb" > "$OUT_CSV"

echo "================================================"
echo " Lab 5E: Cold Start Decomposition"
echo " Model: qwen3:1.7b Q4_K_M (~1.3GB)"
echo "================================================"
echo ""

run_scenario() {
    local name="$1"
    local extra_args="${2:-}"
    local timeout_s="${3:-30}"  # allow longer for --no-mmap

    echo "--- Scenario: ${name} ---"

    pkill -f "llama-server.*${PORT}" 2>/dev/null || true
    sleep 1

    local t_start t_loaded load_ms
    t_start=$(now_ms)

    "${BINARY_DIR}/llama-server" \
        --model "$MODEL" \
        --ctx-size 4096 \
        --n-gpu-layers 999 \
        --flash-attn on \
        --cache-type-k q8_0 \
        --port "$PORT" \
        $extra_args \
        > /tmp/lab5e_server.log 2>&1 &
    SERVER_PID=$!

    # Wait for "model loaded" in log
    local deadline=$(( $(python3 -c "import time; print(int(time.time()))") + timeout_s ))
    while ! grep -q "model loaded" /tmp/lab5e_server.log 2>/dev/null; do
        sleep 0.2
        local now_s=$(python3 -c "import time; print(int(time.time()))")
        if [[ $now_s -gt $deadline ]]; then
            echo "  ERROR: timed out after ${timeout_s}s waiting for model load"
            echo "  Last log:"
            tail -5 /tmp/lab5e_server.log
            kill $SERVER_PID 2>/dev/null || true
            wait $SERVER_PID 2>/dev/null || true
            echo "${name},TIMEOUT,TIMEOUT,TIMEOUT,N/A" >> "$OUT_CSV"
            echo ""
            return
        fi
    done

    t_loaded=$(now_ms)
    load_ms=$(( t_loaded - t_start ))
    echo "  Load time: ${load_ms} ms"

    # Wait for /health
    for i in $(seq 1 20); do
        if curl -sf "http://127.0.0.1:${PORT}/health" &>/dev/null; then break; fi
        sleep 0.5
    done

    local vram
    vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    echo "  VRAM: ${vram} MB"

    # TTFT — first request (cold KV slot)
    local t0 t1 ttft_first ttft_steady
    t0=$(now_ms)
    curl -sf "http://127.0.0.1:${PORT}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"local\",\"messages\":[{\"role\":\"user\",\"content\":\"${PROMPT}\"}],\"max_tokens\":5,\"temperature\":0}" \
        > /dev/null 2>&1
    t1=$(now_ms)
    ttft_first=$(( t1 - t0 ))
    echo "  TTFT (first request):  ${ttft_first} ms"

    # TTFT — steady state (warm prompt cache)
    t0=$(now_ms)
    curl -sf "http://127.0.0.1:${PORT}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"local\",\"messages\":[{\"role\":\"user\",\"content\":\"${PROMPT}\"}],\"max_tokens\":5,\"temperature\":0}" \
        > /dev/null 2>&1
    t1=$(now_ms)
    ttft_steady=$(( t1 - t0 ))
    echo "  TTFT (steady state):   ${ttft_steady} ms"

    echo "${name},${load_ms},${ttft_first},${ttft_steady},${vram}" >> "$OUT_CSV"

    kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    sleep 2
    echo ""
}

run_scenario "Warm-PageCache"  ""                           30
run_scenario "Load-Mode-None"  "--load-mode none"           90
run_scenario "Load-Mode-Mlock" "--load-mode mlock"          60
run_scenario "Warm-Repeat"     ""                           30

echo "================================================"
echo " Lab 5E COMPLETE — Results:"
echo "================================================"
cat "$OUT_CSV"
