# Week 4: Quantization Deep Dive - Theory Notes

## Date: 2026-09-15

## 1. Floating Point Representations

### FP32 (Full Precision)

- **32 bits total:** 1 sign bit + 8 exponent bits + 23 mantissa bits
- **Range:** ~±3.4 × 10³⁸
- **Precision:** ~7 decimal digits
- **Use case:** Training (baseline), rarely inference due to size/speed
- **Memory:** 4 bytes per parameter

### FP16 (Half Precision)

- **16 bits total:** 1 sign bit + 5 exponent bits + 10 mantissa bits
- **Range:** ~±65,504 (narrower than FP32)
- **Precision:** ~3-4 decimal digits
- **Use case:** Common inference format, hardware accelerated on modern GPUs
- **Memory:** 2 bytes per parameter
- **Issue:** Can underflow/overflow more easily than FP32

### BF16 (Brain Float 16)

- **16 bits total:** 1 sign bit + 8 exponent bits + 7 mantissa bits
- **Range:** Same as FP32 (~±3.4 × 10³⁸)
- **Precision:** Lower than FP16 but wider range
- **Use case:** Training and inference, popular in modern hardware (TPU, newer NVIDIA GPUs)
- **Memory:** 2 bytes per parameter
- **Advantage:** Drop-in replacement for FP32 (same exponent range), less overflow/underflow

### FP8 (8-bit Float)

- **8 bits total:** Multiple variants (E4M3, E5M2)
- **E4M3:** 1 sign + 4 exponent + 3 mantissa (better precision)
- **E5M2:** 1 sign + 5 exponent + 2 mantissa (better range)
- **Use case:** Hopper-class GPUs (H100), weight-and-activation quantization
- **Memory:** 1 byte per parameter
- **Note:** Requires hardware support for fast inference

### Comparison Table

| Format | Bits | Sign | Exp | Mantissa | Range | Precision | Bytes/param | HW Support |
| ------ | ---- | ---- | --- | -------- | ----- | --------- | ----------- | ---------- |
| FP32   | 32   | 1    | 8   | 23       | High  | High      | 4           | Universal  |
| FP16   | 16   | 1    | 5   | 10       | Med   | Medium    | 2           | Modern GPU |
| BF16   | 16   | 1    | 8   | 7        | High  | Medium    | 2           | Modern GPU |
| FP8    | 8    | 1    | 4-5 | 2-3      | Low   | Low       | 1           | H100+      |

## 2. Integer Quantization Fundamentals

### Basic Concept

Represent floating point weights as integers with a scaling factor:

```
quantized_value = round(float_value / scale) + zero_point
float_value = (quantized_value - zero_point) * scale
```

### Symmetric Quantization

- **Zero point = 0**
- **Formula:** `q = round(f / scale)`
- **Scale calculation:** `scale = max(abs(weights)) / (2^(bits-1) - 1)`
- **Range:** Symmetric around zero (e.g., INT8: -127 to 127)
- **Pros:** Simpler, no zero-point offset
- **Cons:** Wastes capacity if distribution is asymmetric

### Asymmetric Quantization

- **Zero point ≠ 0**
- **Formula:** `q = round(f / scale) + zero_point`
- **Range:** Can use full integer range (e.g., INT8: -128 to 127)
- **Pros:** Better for asymmetric distributions (e.g., activations post-ReLU)
- **Cons:** More complex dequantization

### Granularity Levels

#### Per-Tensor Quantization

- **One scale/zero-point for entire tensor**
- **Pros:** Minimal overhead, fastest
- **Cons:** Poor accuracy if tensor has outliers or wide distribution

#### Per-Channel Quantization

- **One scale/zero-point per output channel**
- **Pros:** Much better accuracy, still relatively fast
- **Cons:** More metadata
- **Use case:** Standard for weight quantization in convolution/linear layers

#### Per-Group Quantization

- **Weights divided into groups (e.g., 32, 64, 128 elements)**
- **One scale/zero-point per group**
- **Pros:** Best accuracy vs overhead trade-off
- **Cons:** More metadata than per-channel
- **Use case:** GGUF quantization (group size typically 32 or 128)

### Group Size Trade-off

```
Smaller group size (e.g., 32):
  + Better accuracy (adapts to local distribution)
  - More metadata overhead
  - Slightly slower

Larger group size (e.g., 128):
  - Lower accuracy
  + Less metadata
  + Slightly faster
```

## 3. GGUF Format and llama.cpp Quantization Families

### What is GGUF?

- **GGUF = GPT-Generated Unified Format**
- Container format for LLM models (successor to GGML)
- Designed for llama.cpp ecosystem
- Supports multiple quantization methods in one format
- Includes metadata, tokenizer, architecture info

### Common GGUF Quantization Types

#### Q4_0 (4-bit, simple)

- **4 bits per weight**
- **Block size:** 32
- **Per-block scale (FP16)**
- **No zero point**
- **~4.5 bits/weight effective** (including overhead)
- **Use case:** Aggressive compression, legacy

#### Q4_K_S (4-bit K-quant, Small)

- **4-bit quantization with K-means-style optimization**
- **Mixed precision:** Different parts of model get different treatment
- **Attention tensors:** Higher precision
- **Feed-forward tensors:** Lower precision
- **~4.5-4.8 bits/weight effective**

#### Q4_K_M (4-bit K-quant, Medium) ← YOUR CURRENT MODEL

- **Better balance than Q4_K_S**
- **More layers use higher precision**
- **~5.0-5.5 bits/weight effective**
- **Use case:** Best general-purpose 4-bit quant (sweet spot)

#### Q5_K_M (5-bit K-quant, Medium)

- **5 bits per weight for most tensors**
- **~5.5-6.0 bits/weight effective**
- **Notable quality improvement over Q4**
- **Use case:** When VRAM allows, better quality needed**

#### Q6_K (6-bit K-quant)

- **6 bits per weight**
- **~6.5 bits/weight effective**
- **Very close to FP16 quality**
- **Use case:** High-quality inference with moderate compression**

#### Q8_0 (8-bit, simple)

- **8 bits per weight**
- **Per-block scale**
- **~8.5 bits/weight effective**
- **Minimal quality loss vs FP16**
- **Use case:** Reference quantization, quality baseline**

#### IQ Variants (Importance Quantization)

- **IQ2_XXS, IQ2_XS, IQ2_S, IQ2_M, IQ3_XXS, etc.**
- **Ultra-low bit (2-3 bits effective)**
- **Uses importance weighting**
- **Experimental, model-dependent quality**

### Effective Bits/Weight

The "effective" bits per weight includes:

- Quantized weight bits
- Scale factors
- Zero points (if any)
- Block metadata
- Non-quantized tensors (some layers stay FP16)

**Important:** File size ≠ quality metric!

## 4. AWQ (Activation-Aware Weight Quantization)

### Key Concept

Not all weights are equally important. Weights with larger activation magnitudes have more impact on output.

### How AWQ Works

1. **Run calibration data through model**
2. **Measure activation magnitudes per channel**
3. **Protect important channels** (keep higher precision or don't quantize)
4. **Aggressively quantize less important channels**

### Characteristics

- **Typically W4A16** (4-bit weights, FP16 activations)
- **Requires calibration dataset** (usually ~128-512 samples)
- **Better quality than naive INT4** at same bit count
- **Supported by:** vLLM, TGI, TensorRT-LLM
- **Format:** Usually stored as Hugging Face .safetensors

### When to Use AWQ

- Production GPU serving (A100, H100, etc.)
- When you have representative calibration data
- vLLM / SGLang deployment
- Need 4-bit compression with minimal quality loss

## 5. GPTQ (Generalized Post-Training Quantization)

### Key Concept

Layer-by-layer quantization that minimizes reconstruction error using second-order information (Hessian approximation).

### How GPTQ Works

1. **For each layer:**
   - Quantize one column of weights at a time
   - Use Hessian (second-order gradient info) to minimize error
   - Adjust remaining weights to compensate for quantization error
2. **Propagate through layer by layer**
3. **No fine-tuning needed** (post-training quantization)

### Characteristics

- **Typically W4 or W3**
- **Requires calibration dataset**
- **Computationally intensive to create** (~hours for large models)
- **Supported by:** AutoGPTQ, Optimum, TGI, vLLM
- **Group size matters:** 128 is common

### When to Use GPTQ

- Production GPU serving
- You have time/compute for quantization process
- Need high accuracy at low bits
- Legacy projects (AWQ often preferred now for new work)

## 6. Quantization Evaluation Methods

### The Problem

**File size is not a quality metric!** A 2GB quantized model can be unusable.

### Evaluation Layers

#### Layer 1: Logit-Level Divergence (Cheap & Sensitive)

- **Compare output distributions** vs reference (FP16 or Q8)
- **Metrics:**
  - KL divergence
  - Top-1 token agreement rate
  - Top-5 token overlap
- **Pros:** Fast, no task dataset needed, catches obvious damage
- **Cons:** Doesn't directly measure task performance

#### Layer 2: Contract Tests (Fast & Deterministic)

- **Structured output validity:**
  - Does JSON parse?
  - Does it match schema?
  - Tool call format correct?
- **Instruction following:**
  - Format compliance (lists, tables, etc.)
  - Special token handling
- **Pros:** Fast, deterministic, catches practical failures
- **Cons:** Doesn't measure free-text quality

#### Layer 3: Task Quality (Ground Truth)

- **Run actual evaluation tasks:**
  - Question answering
  - Summarization
  - Code generation
  - Reasoning
- **Use confidence intervals** (not point estimates!)
- **Pros:** Directly measures what you care about
- **Cons:** Slow, requires good eval set, needs statistical rigor

#### Layer 4: Long-Context Behavior

- **Test with longer contexts (8K+)**
- **Quantization damage often worse late in context**
- **"Needle in haystack" style tests**

### Known Sensitivities

Quantization typically hurts **in this order:**

1. **Structured output / tool calling** (breaks first)
2. **Multilingual** (especially low-resource languages)
3. **Long context** (degrades faster than short)
4. **Complex reasoning** (subtle degradation)
5. **Casual chat** (most robust)

**MoE models** are often more sensitive than dense models of same effective size.

## 7. W8A8 vs Weight-Only Quantization

### Weight-Only (e.g., W4A16, W8A16)

- **Quantize weights only, activations stay FP16**
- **Benefits:**
  - Reduces model size (storage & VRAM for weights)
  - Helps **bandwidth-bound decode** (fetch less weight data)
- **Limitations:**
  - Activations still FP16 (memory during computation)
  - Compute still in FP16 (doesn't help compute-bound workloads)
- **Use case:** Memory-constrained scenarios, bandwidth-bound decode

### Weight-and-Activation (W8A8, FP8)

- **Quantize both weights AND activations**
- **Benefits:**
  - Faster compute (INT8 or FP8 ops faster than FP16)
  - Helps **compute-bound prefill**
  - Smaller activation memory
- **Requirements:**
  - Hardware support (Tensor Cores on A100/H100)
  - Careful calibration for activations
- **Use case:** Hopper GPUs (H100), maximize throughput

### When Each Matters

| Scenario                                 | Weight-Only     | W8A8                   |
| ---------------------------------------- | --------------- | ---------------------- |
| Decode-heavy (chat, low batch)           | ✓ Helps        | ~ Minor benefit        |
| Prefill-heavy (long prompts, high batch) | ~ Minor benefit | ✓✓ Major benefit     |
| Memory-constrained (6GB)                 | ✓✓ Essential  | N/A (no HW support)    |
| H100 production                          | ✓ Good         | ✓✓ Better throughput |

**For your RTX 3060 6GB:** Weight-only quantization (Q4, Q5, Q6) is what matters.

## 8. Format Support vs Kernel Support

### The Trap

**An engine accepting a format ≠ fast inference**

### What Can Happen

1. **Format loads successfully**
2. **Engine silently falls back to slow path:**
   - Dequantizes to FP16 on load
   - Uses generic unoptimized kernels
   - Missing architecture-specific fast kernel

### How to Verify

```bash
# Check startup log for kernel selection:
llama-server ... 2>&1 | grep -i "kernel\|backend\|CUDA"

# Example good output:
# "using CUDA backend"
# "CUDA compute capability 8.6"
# "using Flash Attention 2"

# Example warning signs:
# "fallback to CPU"
# "slow path"
# "Q4_K not optimized for this device"
```

### What to Check

- **Hardware compute capability** matches kernel requirements
- **Flash attention enabled** (for attention speed)
- **Quantization format listed as optimized** for your GPU arch
- **Kernel compilation flags** used at build time

### Practical Example (Your System)

- **RTX 3060:** Compute capability 8.6 (Ampere)
- **GGUF Q4_K_M:** Well supported on Ampere
- **FP8:** No hardware support (need Hopper)
- **llama.cpp:** Built with CUDA support (verify with `--version`)

## 9. Calibration Data and Leakage

### Why Calibration Exists

- **AWQ:** Needs data to measure activation magnitudes
- **GPTQ:** Needs data to compute Hessian approximation
- **Quantization-aware training:** Simulates quantization during training

### The Calibration Set

- **Typically 128-1024 samples**
- **Should be representative of deployment distribution**
- **Part of the artifact** (must be recorded!)

### Leakage Concerns

#### Eval Contamination

If you calibrate on data similar to your eval set, you inflate quality scores.

#### Domain Shift

If you calibrate on general web text but deploy for medical/legal, quantization may hurt more than benchmarks suggest.

### Best Practices

1. **Record calibration data** in your model card / VERSIONS.md
2. **Use different data** for calibration vs evaluation
3. **Test on actual deployment distribution** not just benchmarks
4. **Consider multiple calibration sets** if workload is diverse

## 10. Key Takeaways for Week 4

### For 6GB VRAM (Your Scenario)

1. **GGUF Q4_K_M is the sweet spot** for daily work
2. **Q5_K_M when quality matters** and context is modest
3. **Q6_K if model is small enough** (3B or less at longer context)
4. **Q8_0 as reference** (if it fits)

### Decision Framework

```
Choose quantization based on:
1. Does it fit in VRAM? (with headroom for KV cache)
2. Quality acceptable on YOUR tasks? (not just perplexity)
3. Decode speed acceptable?
4. Format supported by your serving engine?
```

### Measurement Discipline

- **Always use confidence intervals** for quality scores
- **Always measure structured output validity** not just chat
- **Always test on long context** if you'll use long context
- **Never judge by file size alone**

### Production Checklist

- [ ] Quantization format recorded in VERSIONS.md
- [ ] Calibration data recorded (if used)
- [ ] Quality evaluated on actual workload
- [ ] Structured output / tool calling validated
- [ ] Kernel fast path verified in logs
- [ ] Fallback behavior tested (what if it doesn't fit?)

---

## References

- llama.cpp quantization docs: https://github.com/ggerganov/llama.cpp/blob/master/examples/quantize/README.md
- AWQ paper: "Activation-aware Weight Quantization for LLM Compression and Acceleration"
- GPTQ paper: "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"
- GGUF spec: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md

---

**Last Updated:** 2026-09-15
**Status:** Theory complete, ready for labs
