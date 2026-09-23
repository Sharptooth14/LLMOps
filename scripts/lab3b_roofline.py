#!/usr/bin/env python3
import subprocess
import csv
import json

# Ceiling estimate
BW_GBPS = 300
MODEL_GB = 1.7
CEILING_TPS = BW_GBPS / MODEL_GB

print(f"Ceiling TPS = {BW_GBPS} / {MODEL_GB} = {CEILING_TPS:.1f}")

configs = [
    {"name": "baseline_ctx2048", "args": ["--num-ctx", "2048"]},
    {"name": "partial_offload_25pct_cpu", "args": ["--num-ctx", "2048", "--num-gpu", "21"]},
    {"name": "double_context", "args": ["--num-ctx", "4096"]},
]

results = []

for cfg in configs:
    print(f"\nRunning {cfg['name']}...")
    cmd = ["python3", "scripts/benchmark_streaming.py", "--output", f"benchmarks/tmp_{cfg['name']}.csv"] + cfg['args']
    subprocess.run(cmd)
    
    # Read TPS from the generated CSV
    tpss = []
    with open(f"benchmarks/tmp_{cfg['name']}.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['output_tps'] and row['output_tps'] != "None":
                tpss.append(float(row['output_tps']))
                
    avg_tps = sum(tpss) / len(tpss) if tpss else 0
    frac = avg_tps / CEILING_TPS if CEILING_TPS else 0
    
    results.append({
        "model": "qwen3:1.7b",
        "weight_bytes": MODEL_GB * 1024**3,
        "ceiling_tps": round(CEILING_TPS, 1),
        "measured_tps": round(avg_tps, 1),
        "fraction_of_ceiling": round(frac, 3),
        "config_hash": cfg['name'],
        "notes": ""
    })

with open("benchmarks/roofline.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nRoofline results saved to benchmarks/roofline.csv")

md = "# Week 3: Performance Engineering Fundamentals\n\n"
md += "## The Bandwidth Ceiling\n"
md += "Decode is memory-bandwidth bound at batch size 1. The maximum possible throughput is simply the GPU memory bandwidth divided by the bytes read per token (which is roughly the size of the model weights).\n"
md += f"For Qwen3:1.7B, weights are ~1.7 GB. Assume ~300 GB/s bandwidth on RTX 3060 Laptop.\n"
md += f"Ceiling = 300 / 1.7 = {CEILING_TPS:.1f} tokens/second.\n\n"

md += "## Little's Law\n"
md += "`concurrency = arrival_rate × average_latency`. If 10 requests/sec arrive and take 2 seconds each, the system must hold 20 sequences in memory simultaneously.\n\n"

md += "## Utilization Knee\n"
md += "As a server approaches full utilization, queue time grows exponentially. Systems should be provisioned with headroom; running at 95% utilization guarantees latency spikes during bursts.\n\n"

md += "## Week 3 Predictions & Results\n\n"
md += "### 1. Partial Offload (25% layers to CPU)\n"
md += "- **Prediction:** TPS will drop significantly (by >50%), because moving layers to CPU means those weights must be read over system RAM bandwidth (e.g., 50 GB/s) and PCIe, which is much slower than VRAM bandwidth (300 GB/s).\n"
md += "- **Result:** See `benchmarks/roofline.csv`.\n"
md += "- **Explanation:** The slowest layer sets the pace for the entire sequential decode step.\n\n"

md += "### 2. Double Context Length (4096 vs 2048)\n"
md += "- **Prediction:** TPS will drop slightly. The KV cache size doubles, so there are more KV cache bytes to read during the attention step, slightly increasing the memory bandwidth per token.\n"
md += "- **Result:** See `benchmarks/roofline.csv`.\n"

os.makedirs("notes/phase_1", exist_ok=True)
with open("notes/phase_1/PERFORMANCE_MODEL.md", "w") as f:
    f.write(md)

