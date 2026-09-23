#!/usr/bin/env bash
# lab5d_moe_offload.sh
# Week 5 Lab 5D: MoE Expert Offload
# Demonstrates MoE-aware offload strategy vs standard layer-split offload

set -euo pipefail

BINARY_DIR="${HOME}/.local/llama.cpp/llama-b11074"
CUDART_DIR="${HOME}/.local/llama.cpp/llama-b11074-cudart/cudart-llama-b11074-bin-ubuntu-cuda-12.8-x64"
export LD_LIBRARY_PATH="${BINARY_DIR}:${CUDART_DIR}:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"

MODEL="models/Qwen1.5-MoE-A2.7B-Chat.Q4_0.gguf"
OUT_CSV="benchmarks/moe_offload.csv"

mkdir -p benchmarks
echo "strategy,vram_mb,ram_gb,ttft_ms,decode_tps" > "$OUT_CSV"

echo "================================================"
echo " Lab 5D: MoE Expert Offload Benchmark"
echo " Model: Qwen1.5-MoE-A2.7B-Chat (Q4_0, ~8.15GB)"
echo "================================================"

# We will test two scenarios:
# 1. Baseline: Layer-wise offload (e.g. 14 layers to GPU, rest to CPU)
# 2. MoE-Aware: All layers to GPU (-ngl 999) but all experts to CPU (--n-cpu-moe 999)
# Note: The Qwen1.5-MoE model has 24 layers.

declare -A STRATEGIES
# Format: "StrategyName"="-ngl X --n-cpu-moe Y"
STRATEGIES["Baseline-LayerOffload"]="-ngl 14"
STRATEGIES["MoEAware-ExpertOffload"]="-ngl 999 --n-cpu-moe 999"

for strat in "Baseline-LayerOffload" "MoEAware-ExpertOffload"; do
    args=${STRATEGIES[$strat]}
    echo "Testing Strategy: ${strat} [Args: ${args}]..."
    LOG_FILE=$(mktemp)
    
    # Run llama-bench
    # -p 64 (prompt size) -n 128 (generation)
    "${BINARY_DIR}/llama-bench" -m "$MODEL" ${args} -p 64 -n 128 -t 4 > "$LOG_FILE" 2>&1
    
    # Parse TTFT and TPS
    PP_TS=$(grep "pp64" "$LOG_FILE" | grep -oP "\d+\.\d+(?= ±)" || echo "0")
    TG_TS=$(grep "tg128" "$LOG_FILE" | grep -oP "\d+\.\d+(?= ±)" || echo "0")
    
    if (( $(echo "$PP_TS > 0" | bc -l) )); then
        TTFT=$(echo "scale=2; 64 / $PP_TS * 1000" | bc)
    else
        TTFT="0"
    fi
    TPS=$TG_TS
    
    # Measure VRAM by starting the server quickly
    "${BINARY_DIR}/llama-server" -m "$MODEL" ${args} -c 1024 --port 8086 >/dev/null 2>&1 &
    SERVER_PID=$!
    sleep 6
    
    VRAM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    RAM=$(free -h | awk '/^Mem:/ {print $3}')
    
    kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    sleep 2
    
    echo "  -> VRAM: ${VRAM} MB, RAM: ${RAM}, TTFT: ${TTFT} ms, TPS: ${TPS}"
    echo "${strat},${VRAM},${RAM},${TTFT},${TPS}" >> "$OUT_CSV"
    
    rm -f "$LOG_FILE"
done

echo ""
echo "Done! Results saved to $OUT_CSV"
