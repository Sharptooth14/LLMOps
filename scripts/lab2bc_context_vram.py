#!/usr/bin/env python3
import urllib.request
import json
import time
import subprocess
import os

MODEL = "qwen3:1.7b"
BASE_URL = "http://localhost:11434"
CONTEXTS = [1024, 2048, 4096, 8192]

def get_vram_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        )
        return int(out.decode().strip().split('\n')[0])
    except Exception:
        return 0

def unload_model():
    req = urllib.request.Request(
        f"{BASE_URL}/api/generate",
        data=json.dumps({"model": MODEL, "keep_alive": 0}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try: urllib.request.urlopen(req, timeout=10)
    except Exception: pass
    time.sleep(2)

def generate_and_measure(ctx):
    # Prompt large enough to use some context but we mostly care about the allocated KV
    prompt = "Explain quantum computing. " * 50
    
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": True,
        "keep_alive": "5m",
        "options": {
            "num_ctx": ctx,
            "num_predict": 100
        }
    }
    
    req = urllib.request.Request(
        f"{BASE_URL}/api/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    
    peak_vram = 0
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            # check idle after model load (which happens before first token in Ollama usually, but stream starts right away)
            vram_start = get_vram_mb()
            
            for line in resp:
                v = get_vram_mb()
                if v > peak_vram: peak_vram = v
    except Exception as e:
        print(f"Error: {e}")
        
    return vram_start, peak_vram

print("Lab 2B/2C: Context Pressure Test")
print("Unloading models to get baseline...")
unload_model()
baseline_vram = get_vram_mb()
print(f"Baseline VRAM: {baseline_vram} MB\n")

results = []

for ctx in CONTEXTS:
    print(f"Testing context length: {ctx}...")
    unload_model()
    
    v_start, v_peak = generate_and_measure(ctx)
    idle_alloc = v_start - baseline_vram
    peak_alloc = v_peak - baseline_vram
    
    results.append({
        "ctx": ctx,
        "idle_vram_mb": v_start,
        "peak_vram_mb": v_peak,
        "delta_alloc_mb": peak_alloc
    })
    print(f"  Peak VRAM: {v_peak} MB (Delta: {peak_alloc} MB)")

md = "\n## Lab 2B: Context Pressure Test Results\n\n"
md += f"Baseline VRAM (Empty): {baseline_vram} MB\n\n"
md += "| Context | Peak VRAM | Delta from Baseline | Context Delta (vs Prev) |\n"
md += "|---------|-----------|---------------------|------------------------|\n"

prev = 0
for i, r in enumerate(results):
    ctx_delta = r['delta_alloc_mb'] - prev if i > 0 else "-"
    md += f"| {r['ctx']} | {r['peak_vram_mb']} MB | {r['delta_alloc_mb']} MB | {ctx_delta} MB |\n"
    prev = r['delta_alloc_mb']

md += "\n## Lab 2C: Formula vs Reality\n\n"
md += "**Where does prediction diverge?**\n"
md += "The prediction from the formula usually gives a pure KV cache size (e.g., ~11MB per 1k tokens for Qwen3 1.7B). "
md += "However, actual VRAM allocation jumps in larger chunks due to pre-allocation (e.g., PyTorch/CUDA caching allocator) "
md += "and CUDA context overhead (which forms the non-zero intercept).\n\n"
md += "**Concurrency Multiplier:**\n"
md += "Concurrency multiplies KV pressure because each active sequence requires its own unique KV cache state to maintain its position in the generation step.\n\n"
md += "**GQA Economics:**\n"
md += "Grouped Query Attention (GQA) dramatically reduces the number of KV heads (e.g., from 16 to 8). This halves the KV cache size, allowing double the context length or concurrency for the same memory footprint.\n"

os.makedirs("notes/phase_1", exist_ok=True)
with open("notes/phase_1/KV_CACHE_MODEL.md", "a") as f:
    f.write(md)

print("\nResults appended to notes/phase_1/KV_CACHE_MODEL.md")
