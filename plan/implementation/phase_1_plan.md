# Phase 1: Core Inference Mechanics

## Timeline: Weeks 1–3

## Status: 🔄 In Progress

---

## Overview

This phase builds the mental model that everything else rests on. Before tuning a server, you must understand exactly what happens between "prompt received" and "token streamed back." The three weeks here go deeper than most tutorials: tokenization as an infrastructure variable, KV cache as the central memory constraint, and benchmarking as an engineering discipline with hygiene rules.

**Goal:** After Phase 1 you should be able to estimate, from first principles, how fast a model will decode and how much memory it will consume at a given context length — before you run a single command.

---

## Week 1 — Transformer Inference From First Principles

### Learning Objective
Explain exactly what happens from a user prompt to the first generated token and then to every subsequent one.

### Theory Topics

| Topic | Key Concept to Internalize |
|-------|---------------------------|
| **Tokenization** | Capacity is measured in tokens, not characters or requests. A 10K-token request is not the same as a 200-token request, even if both are one HTTP call. |
| **Decoder-only forward pass** | Which tensors must exist during inference (embeddings, Q/K/V projections, KV cache, logits). Don't re-derive training — focus on inference memory. |
| **Autoregressive generation** | Every output token requires a full forward pass. KV cache exists specifically to avoid recomputing earlier K/V tensors. |
| **Prefill vs Decode** | Prefill is compute-heavy (parallelizable across input tokens). Decode is memory-bandwidth-bound (one token per step, weights read repeatedly). These scale differently. |
| **Sampling** | Temperature, top-k, top-p, repetition penalties. Sampling params are part of reproducibility and must be versioned. |
| **Chat templates** | The #1 source of silent quality regression. The template is part of the deployed artifact. Wrong template = wrong output with no error. |
| **Multimodal token accounting** | Images/audio become tokens. High-res image can cost more prefill than a long document. |

### Labs

#### Lab 1A — Token Counting Experiment
**Goal:** Understand why character length is a misleading capacity metric.

```bash
# Install tokenizer tooling
pip install transformers tiktoken

# Script location
scripts/lab1a_token_count.py
```

Run five prompt types through your model's tokenizer:
- 50-word plain text
- 200-word plain text
- 1,000-word plain text
- JSON payload (nested, typical API response)
- Code-heavy prompt (Python function with docstring)

**Record in:** `benchmarks/week1_token_counts.csv`

```
prompt_type, char_count, word_count, token_count, tokens_per_word, tokens_per_char
```

**Write in notes:** Why character count is a poor capacity metric (3-5 sentences, your own words).

#### Lab 1B — Prefill vs Generation Timing
**Goal:** Observe and measure the prefill/decode split in real inference.

Prerequisites: Ollama installed with a 3-4B GGUF Q4_K_M model.

```bash
# Three test cases
# 1. Short prompt, long output:  100-token prompt → 200-token output
# 2. Long prompt, short output: 2000-token prompt → 50-token output
# 3. Long prompt, long output:  2000-token prompt → 200-token output
```

Measure for each:
- **TTFT** (time to first token) — use streaming response, timestamp arrival of first chunk
- **Total latency** (start → last token)
- **Decode tokens/sec** (output tokens / decode time)

**Record in:** `benchmarks/week1_prefill_decode.csv`

```
model, quantization, prompt_tokens, output_tokens, ttft_seconds, e2e_seconds, decode_tokens_per_second
```

**Prediction exercise (do this before running):**
```text
Hypothesis: which case will have highest TTFT?
Reasoning:  why?
Result:     measured
Explanation: what matched / didn't match
```
Save predictions in `notes/week1_predictions.md`.

#### Lab 1C — Chat Template Drift
**Goal:** Understand the silent failure mode of wrong chat templates.

Send the same conversation three ways:
1. Via the server's `/v1/chat/completions` endpoint (server applies template)
2. Via `/v1/completions` with template applied manually using the tokenizer's own `apply_chat_template()`
3. Via `/v1/completions` with raw text only (no template)

Record for each:
- First 10 token IDs of what was sent
- Full response text
- `finish_reason`

Then **deliberately break** the template:
- Omit the generation prompt (missing the final trigger)
- Duplicate the BOS token
- Use a different model family's template (e.g., Llama template on a Qwen model)

Document: **what breaks loudly** (error / crash / obviously wrong) vs **what breaks silently** (plausible output but wrong behavior). The silent ones reach production.

### Deliverable

`benchmarks/week1_prefill_decode.csv` — committed and reproducible from `scripts/lab1b_prefill_decode.py`

### Checkpoint Questions (Answer Without Notes)
1. Why is TTFT affected strongly by prompt length?
2. Why can decode be bandwidth-bound at batch size 1?
3. Why does increasing GPU FLOPS not guarantee a proportional decode-speed increase?
4. What exactly is sent to the model when you call a chat endpoint?
5. How would you detect a chat-template regression automatically in CI?
6. Why does a doubled BOS token often degrade quality without producing an error?

---

## Week 2 — KV Cache, Attention Variants and Memory Modeling

### Learning Objective
Model KV memory from first principles. Predict VRAM consumption at different context lengths before measuring.

### Theory Topics

| Topic | Key Concept to Internalize |
|-------|---------------------------|
| **KV formula** | `num_layers × 2 × num_kv_heads × head_dim × bytes_per_element × cached_tokens × active_sequences` — memorize this |
| **MHA vs MQA vs GQA** | Fewer KV heads = smaller KV cache = more context/concurrency for same memory budget. GQA is the dominant production choice. |
| **KV precision** | Q8/Q4 KV cache halves/quarters the memory cost. Requires kernel support — not free. |
| **Context windows** | A 128K context model ≠ you should configure 128K. Long context costs KV RAM, prefill compute, TTFT, and scheduling fairness. |
| **Attention kernels** | FlashAttention reduces memory traffic (not FLOPs). Paged KV needs matching kernel. Accepting a flag ≠ fast path was taken. Verify with measurements. |
| **Attention variants** | Sliding-window, hybrid/interleaved, MLA-style latent KV, SSM/Mamba — each changes the KV formula. Know which your model uses. |
| **KV offload and reuse** | KV can be offloaded to system RAM or reused across requests (prefix caching, Week 7). PCIe bandwidth governs the cost. |

### Labs

#### Lab 2A — Estimate KV Memory
**Goal:** Build intuition for the KV formula by computing it for real models.

For at least 3 model architectures (e.g., Qwen3.5-3B, Gemma-4-2B, Phi-4-mini):
- Look up: layers, num attention heads, num KV heads, head dimension, max context
- Calculate KV size at context lengths: 2K, 4K, 8K, 16K
- For both FP16 and Q8 precision assumptions

**Record in:** `notes/KV_CACHE_MODEL.md`

Formula to use:
```
KV_bytes = num_layers × 2 × num_kv_heads × head_dim × bytes_per_element × num_tokens × num_sequences
```

#### Lab 2B — Context Pressure Test
**Goal:** Measure VRAM consumption as context grows; observe the linear relationship.

```bash
# Run at each context length: 1024, 2048, 4096
# Record idle VRAM after model load + peak VRAM under generation
# Do NOT jump to 8K if 4K already leaves <500MB headroom
```

| ctx | idle VRAM | peak VRAM | delta |
|-----|-----------|-----------|-------|
| 1024 | ? | ? | — |
| 2048 | ? | ? | +? |
| 4096 | ? | ? | +? |

#### Lab 2C — Formula vs Reality
**Goal:** Discover where your mental model is wrong (it will be — that's the point).

1. Load model at 1024 ctx → record VRAM
2. Reload at 2048, 4096, (8192 if safe) → record VRAM each time
3. Plot: predicted KV growth (from Lab 2A formula) vs measured VRAM growth

Answer in writing (`notes/KV_CACHE_MODEL.md`):
- What is the non-zero intercept made of?
- Where does your prediction diverge and does the divergence grow or stay constant?
- If your model uses sliding-window attention, does the slope flatten past the window size?

### Deliverable

`notes/KV_CACHE_MODEL.md` containing:
- The KV formula, written from memory
- Computed tables from Lab 2A
- Measured vs predicted comparison from 2C
- Explanation of why concurrency multiplies KV pressure
- Explanation of why GQA improves serving economics

### Checkpoint Questions (Answer Without Notes)
1. Write the KV formula from memory and define each term.
2. Why does doubling concurrency cost as much memory as doubling context?
3. Why does a sliding-window model break the linear KV assumption?
4. Why can enabling a quantized KV cache fail to reduce memory in practice?
5. Which is cheaper: recomputing a prefix, or transferring its KV cache back from system RAM? What determines the answer?

---

## Week 3 — Performance Engineering Fundamentals

### Learning Objective
Build a reusable benchmark harness. Estimate decode speed from first principles. Apply queueing theory to understand serving capacity limits.

### Theory Topics

| Topic | Key Concept to Internalize |
|-------|---------------------------|
| **Arithmetic intensity** | Compute-bound vs memory-bandwidth-bound kernels. Roofline thinking: which resource is the bottleneck? |
| **Batch size** | Larger batch → higher throughput, higher per-request latency, more KV memory. These three move together. |
| **Latency metrics** | TTFT, TPOT, ITL, E2E latency, queue time, prefill time, decode time, prompt/generation throughput, aggregate TPS. Never say "TPS" without specifying what it counts. |
| **Warm vs cold behavior** | Cold start includes container startup, model download, deserialization, GPU load, kernel init, CUDA graph capture. Always warm up before benchmarking. |
| **Bandwidth ceiling** | `max_decode_tps ≈ memory_bandwidth / bytes_per_token`. Achieving 40–60% of ceiling is normal. 10% = misconfigured. |
| **Little's Law** | `concurrency = arrival_rate × average_latency`. Determines how many concurrent sequences the engine must support. |
| **Utilization knee** | Past ~70–80% utilization, latency grows non-linearly. Headroom is a feature, not waste. |
| **Benchmark hygiene** | Close browser, confirm clocks not throttled, run warmup, fix random seed, report spread not just mean, record everything. |

### Decode Ceiling Calculation (Do This Before Every Benchmark)

```text
RTX 3060 Laptop GPU usable bandwidth: ~240–336 GB/s

Example: 3B model at Q4_K_M (~4.5 effective bits)
  weight_bytes = 3B × 4.5/8 = ~1.7 GB
  max_decode_tps = 300 GB/s / 1.7 GB ≈ 176 tokens/sec (theoretical)
  Expected real: 70–100 tokens/sec (40–60% of ceiling)
```

### Labs

#### Lab 3A — Build the Benchmark Harness
**Goal:** Create `scripts/benchmark_streaming.py` — reused for the rest of the course.

Script must capture per-request:
```text
request_id, prompt_token_estimate, max_new_tokens, start_time,
first_token_time, finish_time, status_code, ttft, e2e_latency,
output_tokens, output_tps
```

Requirements:
- Use **streaming responses** to measure TTFT correctly (timestamp the first chunk, not the HTTP response)
- Accept `--model`, `--endpoint`, `--num-requests`, `--prompt-file`, `--seed` as CLI args
- Write results to CSV
- Print p50/p95/p99 summary at exit

#### Lab 3B — Roofline vs Measured
**Goal:** Validate your decode-ceiling formula against reality. Understand what costs what.

For each of your 3 models:
1. Compute theoretical decode ceiling (write the arithmetic)
2. Measure actual decode TPS at batch size 1, warm, 128 output tokens, 3 reps
3. Record `fraction_of_ceiling = measured / ceiling`

Then change **one variable at a time** (predict before running):
- Move 25% of layers to CPU (`--n-gpu-layers` in Ollama/llama.cpp)
- Enable/disable flash attention
- Switch KV cache precision
- Double context size while keeping output tokens constant

**Record in:** `benchmarks/roofline.csv`

```
model, weight_bytes, ceiling_tps, measured_tps, fraction_of_ceiling, config_hash, notes
```

**Write prediction before each test:**
```text
Change: move 25% layers to CPU
Hypothesis: TPS will drop by ~X%
Reasoning: PCIe bandwidth is ~Y GB/s vs GPU bandwidth Z GB/s
Result: actual measured TPS
Explanation: gap was caused by...
```
Save in `notes/week3_predictions.md`.

### Deliverables

- [ ] `scripts/benchmark_streaming.py` — the harness, committed
- [ ] `benchmarks/roofline.csv` — with columns: `model, weight_bytes, ceiling_tps, measured_tps, fraction_of_ceiling, config_hash`
- [ ] `notes/PERFORMANCE_MODEL.md` — explain in your own words:
  - Bandwidth ceiling and the decode estimate formula
  - Little's Law applied to your lab server
  - The utilization knee and why headroom is a feature

### Checkpoint Questions (Answer Without Notes)
1. Estimate the decode ceiling for a 7B Q4 model on your GPU. Show your working.
2. Your measured throughput is 8% of the ceiling. List five candidate causes in the order you would check them.
3. 12 requests/second arrive and average latency is 6 seconds. How many concurrent sequences must the engine support?
4. Why does moving 10% of layers to CPU often cost far more than 10% of throughput?
5. Why is a server at 95% GPU utilization a reliability problem?

---

## Phase 1 Master Deliverables Checklist

| Deliverable | Week | Status |
|-------------|------|--------|
| `benchmarks/week1_token_counts.csv` | 1 | ✅ Complete |
| `benchmarks/week1_prefill_decode.csv` | 1 | ✅ Complete |
| `notes/week1_predictions.md` | 1 | ✅ Complete |
| `notes/KV_CACHE_MODEL.md` | 2 | ✅ Complete |
| `scripts/benchmark_streaming.py` | 3 | ✅ Complete |
| `benchmarks/roofline.csv` | 3 | ✅ Complete |
| `notes/PERFORMANCE_MODEL.md` | 3 | ✅ Complete |
| `notes/week3_predictions.md` | 3 | ✅ Complete |

---

## Prerequisites / Setup Needed Before Week 1

```bash
# 1. Install Ollama (if not already done)
curl -fsSL https://ollama.com/install.sh | sh

# 2. Pull a 3-4B GGUF Q4_K_M model (Model A — keep this for the whole course)
# Good options as of late 2026: qwen3.5:3b, gemma4:3b, phi4-mini
ollama pull qwen3.5:3b   # example - verify current availability

# 3. Python dependencies
pip install transformers httpx tiktoken pandas

# 4. Confirm GPU is visible to Ollama
ollama run qwen3.5:3b "ping"  # should be fast if GPU is used

# 5. Confirm Ollama API is reachable
curl http://localhost:11434/api/tags
```

> [!IMPORTANT]
> Fix your **Model A** choice now and keep it for the entire course. Changing models mid-course invalidates all comparative benchmarks. Record the exact model name, version/tag, and SHA in `VERSIONS.md`.

> [!WARNING]
> Your `cuda_runtime=` is blank in `versions.env` — `nvcc` is not installed. Ollama abstracts CUDA for Weeks 1–4. You will need the CUDA toolkit for Phase 2 Week 5 (llama.cpp CUDA build) and Phase 3 (vLLM). Plan the install before then.


> **Note:** When executing this plan, please strictly adhere to the guidelines outlined in [/home/shreyash/projects/llm-infra-lab/plan/practice.md](/home/shreyash/projects/llm-infra-lab/plan/practice.md).
