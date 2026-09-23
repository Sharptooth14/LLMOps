#!/usr/bin/env bash
# lab5c_gpu_offload.sh

set -euo pipefail

BINARY_DIR="${HOME}/.local/llama.cpp/llama-b11074"
CUDART_DIR="${HOME}/.local/llama.cpp/llama-b11074-cudart/cudart-llama-b11074-bin-ubuntu-cuda-12.8-x64"
export LD_LIBRARY_PATH="${BINARY_DIR}:${CUDART_DIR}:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"

MODEL="/usr/share/ollama/.ollama/models/blobs/sha256-ff1d1fc78170d787ee1201778e2dd65ea211654ca5fb7d69b5a2e7b123a50373"
OUT_CSV="benchmarks/gpu_offload.csv"

mkdir -p benchmarks
echo "gpu_layers,vram_mb,ram_gb,ttft_ms,decode_tps" > "$OUT_CSV"

LAYERS_TO_TEST=(12 16 20 22)

for ngl in "${LAYERS_TO_TEST[@]}"; do
    echo "Testing with -ngl ${ngl}..."
    LOG_FILE=$(mktemp)
    
    # Run llama-bench
    "${BINARY_DIR}/llama-bench" -m "$MODEL" -ngl "$ngl" -p 64 -n 128 -t 4 > "$LOG_FILE" 2>&1
    
    # Parse llama-bench
    # pp64 gives prompt eval t/s. TTFT (ms) = 1000 * (64 / (t/s))
    # tg128 gives decode t/s.
    
    PP_TS=$(grep "pp64" "$LOG_FILE" | grep -oP "\d+\.\d+(?= ±)" || echo "0")
    TG_TS=$(grep "tg128" "$LOG_FILE" | grep -oP "\d+\.\d+(?= ±)" || echo "0")
    
    if (( $(echo "$PP_TS > 0" | bc -l) )); then
        TTFT=$(echo "scale=2; 64 / $PP_TS * 1000" | bc)
    else
        TTFT="0"
    fi
    TPS=$TG_TS
    
    # VRAM check with server
    "${BINARY_DIR}/llama-server" -m "$MODEL" -ngl "$ngl" -c 1024 --port 8085 >/dev/null 2>&1 &
    SERVER_PID=$!
    sleep 6 
    
    VRAM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    RAM=$(free -h | awk '/^Mem:/ {print $3}')
    
    kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    sleep 2
    
    echo "  -> VRAM: ${VRAM} MB, RAM: ${RAM}, TTFT: ${TTFT} ms, TPS: ${TPS}"
    echo "${ngl},${VRAM},${RAM},${TTFT},${TPS}" >> "$OUT_CSV"
    
    rm -f "$LOG_FILE"
done

echo "Done! Results saved to $OUT_CSV"
