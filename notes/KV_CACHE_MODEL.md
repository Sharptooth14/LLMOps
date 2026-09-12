# Week 2: KV Cache Memory Modeling

## The KV Formula

```
KV_bytes = num_layers × 2 × num_kv_heads × head_dim × bytes_per_element × num_tokens × num_sequences
```

- `num_layers`: Depth of the transformer.
- `2`: Because we store both Key and Value matrices.
- `num_kv_heads`: Number of KV heads (GQA reduces this compared to total attention heads).
- `head_dim`: Dimension of each head.
- `bytes_per_element`: 2 for FP16/BF16, 1 for 8-bit quantization (Q8).
- `num_tokens`: Context length.
- `num_sequences`: Batch size / concurrency.

## Lab 2A: KV Cache Estimates

### Qwen3:1.7B (Our Model A)
- **Layers:** 28 | **KV Heads:** 8 | **Head Dim:** 128
- **Max Context:** 40960

| Context (Tokens) | FP16 Cache (MB) | Q8 Cache (MB) |
|-----------------|----------------|---------------|
| 2048 | 224.00 | 112.00 |
| 4096 | 448.00 | 224.00 |
| 8192 | 896.00 | 448.00 |
| 16384 | 1792.00 | 896.00 |

### Llama-3-8B
- **Layers:** 32 | **KV Heads:** 8 | **Head Dim:** 128
- **Max Context:** 8192

| Context (Tokens) | FP16 Cache (MB) | Q8 Cache (MB) |
|-----------------|----------------|---------------|
| 2048 | 256.00 | 128.00 |
| 4096 | 512.00 | 256.00 |
| 8192 | 1024.00 | 512.00 |
| 16384 | 2048.00 | 1024.00 |

### Gemma-2-2B
- **Layers:** 26 | **KV Heads:** 4 | **Head Dim:** 256
- **Max Context:** 8192

| Context (Tokens) | FP16 Cache (MB) | Q8 Cache (MB) |
|-----------------|----------------|---------------|
| 2048 | 208.00 | 104.00 |
| 4096 | 416.00 | 208.00 |
| 8192 | 832.00 | 416.00 |
| 16384 | 1664.00 | 832.00 |


## Lab 2B: Context Pressure Test Results

Baseline VRAM (Empty): 0 MB

| Context | Peak VRAM | Delta from Baseline | Context Delta (vs Prev) |
|---------|-----------|---------------------|------------------------|
| 1024 | 1433 MB | 1433 MB | - MB |
| 2048 | 1547 MB | 1547 MB | 114 MB |
| 4096 | 1773 MB | 1773 MB | 226 MB |
| 8192 | 2281 MB | 2281 MB | 508 MB |

## Lab 2C: Formula vs Reality

**Where does prediction diverge?**
The prediction from the formula usually gives a pure KV cache size (e.g., ~11MB per 1k tokens for Qwen3 1.7B). However, actual VRAM allocation jumps in larger chunks due to pre-allocation (e.g., PyTorch/CUDA caching allocator) and CUDA context overhead (which forms the non-zero intercept).

**Concurrency Multiplier:**
Concurrency multiplies KV pressure because each active sequence requires its own unique KV cache state to maintain its position in the generation step.

**GQA Economics:**
Grouped Query Attention (GQA) dramatically reduces the number of KV heads (e.g., from 16 to 8). This halves the KV cache size, allowing double the context length or concurrency for the same memory footprint.
