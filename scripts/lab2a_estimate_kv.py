#!/usr/bin/env python3
"""
Lab 2A: Estimate KV Memory
Calculates theoretical KV cache size for different models at various context lengths.
Outputs to notes/KV_CACHE_MODEL.md
"""

import os

models = [
    {
        "name": "Qwen3:1.7B (Our Model A)",
        "layers": 28,
        "kv_heads": 8,
        "head_dim": 128,
        "max_ctx": 40960
    },
    {
        "name": "Llama-3-8B",
        "layers": 32,
        "kv_heads": 8,
        "head_dim": 128,
        "max_ctx": 8192
    },
    {
        "name": "Gemma-2-2B",
        "layers": 26,
        "kv_heads": 4,
        "head_dim": 256,
        "max_ctx": 8192
    }
]

contexts = [2048, 4096, 8192, 16384]
bytes_fp16 = 2
bytes_q8 = 1

md = "# Week 2: KV Cache Memory Modeling\n\n"
md += "## The KV Formula\n\n"
md += "```\nKV_bytes = num_layers × 2 × num_kv_heads × head_dim × bytes_per_element × num_tokens × num_sequences\n```\n\n"
md += "- `num_layers`: Depth of the transformer.\n"
md += "- `2`: Because we store both Key and Value matrices.\n"
md += "- `num_kv_heads`: Number of KV heads (GQA reduces this compared to total attention heads).\n"
md += "- `head_dim`: Dimension of each head.\n"
md += "- `bytes_per_element`: 2 for FP16/BF16, 1 for 8-bit quantization (Q8).\n"
md += "- `num_tokens`: Context length.\n"
md += "- `num_sequences`: Batch size / concurrency.\n\n"

md += "## Lab 2A: KV Cache Estimates\n\n"

for m in models:
    md += f"### {m['name']}\n"
    md += f"- **Layers:** {m['layers']} | **KV Heads:** {m['kv_heads']} | **Head Dim:** {m['head_dim']}\n"
    md += f"- **Max Context:** {m['max_ctx']}\n\n"
    
    md += "| Context (Tokens) | FP16 Cache (MB) | Q8 Cache (MB) |\n"
    md += "|-----------------|----------------|---------------|\n"
    
    for ctx in contexts:
        # 1 sequence
        base_elements = m['layers'] * 2 * m['kv_heads'] * m['head_dim'] * ctx
        fp16_mb = (base_elements * bytes_fp16) / (1024 * 1024)
        q8_mb = (base_elements * bytes_q8) / (1024 * 1024)
        md += f"| {ctx} | {fp16_mb:.2f} | {q8_mb:.2f} |\n"
    md += "\n"

os.makedirs("notes/phase_1", exist_ok=True)
with open("notes/phase_1/KV_CACHE_MODEL.md", "w") as f:
    f.write(md)

print("Generated notes/phase_1/KV_CACHE_MODEL.md with Lab 2A estimates.")
