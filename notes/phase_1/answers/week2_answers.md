# Phase 1, Week 2 — Checkpoint Question Answers

## Week 2: KV Cache, Attention Variants and Memory Modeling

---

**Q1. Write the KV formula from memory and define each term.**

```
KV_bytes = num_layers × 2 × num_kv_heads × head_dim × bytes_per_element × num_tokens × num_sequences
```

- **num_layers**: Number of transformer blocks. Each block has its own K and V matrices.
- **2**: One tensor for Keys, one for Values — both must be stored.
- **num_kv_heads**: Number of KV heads (GQA/MQA reduces this vs total attention heads).
- **head_dim**: The dimensionality of each attention head (key/value vectors per head).
- **bytes_per_element**: 2 for FP16/BF16, 1 for Q8, 0.5 for Q4.
- **num_tokens**: The current context length (grows with each output token during decode).
- **num_sequences**: Number of active concurrent sequences (batch size).

For our Qwen3:1.7B at 4096 context, FP16:
```
28 × 2 × 8 × 128 × 2 × 4096 × 1 = 469,762,048 bytes ≈ 448 MB
```

---

**Q2. Why does doubling concurrency cost as much memory as doubling context?**

Both `num_tokens` and `num_sequences` appear as direct linear multipliers in the KV formula. If you double context from 2048 to 4096 tokens (1 sequence), KV memory doubles. If you keep context at 2048 but add a second concurrent sequence, KV memory also doubles — because each sequence needs its own complete, independent KV cache (each is at a different position in generation). There is no sharing between sequences unless they share a common prefix (prefix caching, Week 7).

---

**Q3. Why does a sliding-window model break the linear KV assumption?**

In a sliding-window attention model (e.g., Mistral), each layer only attends to the last W tokens (the window), not the entire context. This means the KV cache for each layer only needs to store W tokens' worth of K/V tensors, regardless of how long the total sequence is. The KV size is bounded by W, not by total context length. Past the window, old KV entries are evicted. This breaks the linear KV growth assumption — KV memory plateaus at `layers × 2 × kv_heads × head_dim × bytes × W × sequences` once sequence length exceeds W.

---

**Q4. Why can enabling a quantized KV cache fail to reduce memory in practice?**

Several reasons:
1. **No kernel support**: The attention kernel must explicitly support quantized KV layout. If the runtime falls back to FP16 attention silently (accepting the flag but ignoring it), no memory is saved.
2. **Pre-allocated VRAM**: Some runtimes (including Ollama) pre-allocate a fixed VRAM block for the KV cache at startup based on `num_ctx`. If the block is pre-allocated at FP16 size, quantizing the stored values doesn't shrink the reservation.
3. **Metadata overhead**: Low-bit quantization stores scale factors and zero points alongside the quantized values. At very short sequences, metadata overhead can outweigh savings.
4. **Dequantization cost**: Reading quantized KV during attention requires dequantization, which adds compute. On small context lengths, the memory saving doesn't offset the throughput cost.

---

**Q5. Which is cheaper: recomputing a prefix, or transferring its KV cache back from system RAM? What determines the answer?**

It depends on two variables: **prefill compute speed** and **PCIe bandwidth**.

- **Recompute is cheaper when**: The prefix is short (low prefill compute cost) OR PCIe bandwidth is heavily contended OR the prefix was evicted long ago (cold in system RAM, must also fetch from disk/swap).
- **Transfer is cheaper when**: The prefix is long (high recompute cost, especially TTFT impact) AND the KV tensors are still warm in system RAM (fast to read) AND PCIe is not saturated by other traffic.

The break-even point: if `prefill_time(prefix_tokens) > kv_size_bytes / pcie_bandwidth`, transferring wins. For a 600-token prefix on our setup: prefill takes ~0.15s, KV size at FP16 ≈ 600 × (28 × 2 × 8 × 128 × 2) ≈ 86 MB. At 32 GB/s PCIe: 86MB / 32GB/s ≈ 2.7ms. Transfer is dramatically cheaper here — unless PCIe is already saturated.

