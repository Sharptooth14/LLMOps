# Phase 1, Week 3 — Checkpoint Question Answers

## Week 3: Performance Engineering Fundamentals

---

**Q1. Estimate the decode ceiling for a 7B Q4 model on your GPU. Show your working.**

```
RTX 3060 Laptop GPU usable VRAM bandwidth: ~300 GB/s

7B parameters at Q4 (4-bit quantization):
  raw weight bytes = 7,000,000,000 × 4 / 8 = 3.5 GB
  
  Actual GGUF Q4_K_M effective bits ≈ 4.5 bits (includes non-quantized tensors)
  effective weight bytes = 7,000,000,000 × 4.5 / 8 ≈ 3.9 GB

Decode ceiling = memory_bandwidth / weight_bytes
              = 300 GB/s / 3.9 GB
              ≈ 77 tokens/sec (theoretical maximum)

Expected real throughput (40–60% of ceiling): 31–46 tokens/sec
```

This also assumes the 7B model fits fully in VRAM. On 6 GB VRAM, with CUDA context (~0.4 GB) and KV cache (~0.2 GB at 2K context), ~3.9 GB for weights is extremely tight. The model would likely require partial CPU offload, which would bring real throughput down further.

---

**Q2. Your measured throughput is 8% of the ceiling. List five candidate causes in the order you would check them.**

1. **Partial CPU offload active** — check `nvidia-smi` for memory usage and confirm all layers are on GPU. Even one layer on CPU routes that token's computation over PCIe, collapsing throughput.
2. **Context length is very large** — a huge KV cache means the attention step reads proportionally more data per token. Check `num_ctx` and KV cache size vs weight size.
3. **Model not warmed up / CUDA graph not captured** — first requests after load can be 5–10× slower than steady-state. Confirm a warmup was done before measurement.
4. **Other processes consuming VRAM** — browser or desktop compositor can consume hundreds of MB, forcing the model into a tight VRAM situation that causes reallocation or swapping. Run `nvidia-smi` and close unnecessary apps.
5. **Sampling overhead or Python/framework overhead** — excessive logging, tokenizer decode in Python, or serial request handling in the benchmark client can add latency that appears as low TPS. Profile where time is spent.

---

**Q3. 12 requests/second arrive and average latency is 6 seconds. How many concurrent sequences must the engine support?**

Using Little's Law:
```
concurrency = arrival_rate × average_latency
concurrency = 12 requests/sec × 6 seconds
concurrency = 72 sequences
```

The engine's scheduler must be able to hold 72 active sequences simultaneously. On 6 GB VRAM, at 2K context per sequence with Q8 KV, each sequence needs ~25 MB of KV cache. 72 sequences × 25 MB = 1.8 GB just for KV cache. Combined with ~1.7 GB of model weights and CUDA overhead, this would exceed 6 GB — the server would need to queue requests and reject excess load.

---

**Q4. Why does moving 10% of layers to CPU often cost far more than 10% of throughput?**

Decode is a *serial* pipeline: every token must pass through every layer in sequence. The throughput is bounded by the slowest stage, not the average. If 10% of layers (e.g., 3 of 28 for Qwen3:1.7B) live in CPU RAM, those 3 layers must be computed over the PCIe bus for every single token. The GPU cannot proceed until each offloaded layer finishes.

PCIe bandwidth (~32 GB/s) is ~10× slower than VRAM bandwidth (~300 GB/s). Reading weights for even one offloaded layer over PCIe can take as long as reading all remaining GPU layers. In our Lab 3B experiment, moving ~25% of layers to CPU dropped TPS from 133 to 54 — a 59% reduction from a 25% offload — confirming this non-linear cost.

---

**Q5. Why is a server at 95% GPU utilization a reliability problem?**

From queueing theory, as utilization approaches 100%, queue time grows non-linearly (approaching infinity at 100%). A server at 95% utilization has almost no capacity to absorb traffic bursts. Even a small spike — a few extra requests, a slightly longer prompt — will cause queue times to spike sharply. This means:

- **Latency becomes unpredictable**: p99 latency can be 10–100× the mean.
- **No burst absorption**: Any load spike immediately produces failures or severe timeouts.
- **Cascading failures**: High queue times cause upstream timeouts, which trigger retries, which increase load further.
- **No headroom for maintenance**: Restarting one instance with zero spare capacity takes down the service.

Production systems should target ~60–70% steady-state GPU utilization to maintain predictable latency SLOs and absorb normal traffic variance.

