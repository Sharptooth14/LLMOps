# LLM Infra Lab Progress Tracker

## Started: 2026-09-14

## Current Week: Week 8 - vLLM, Engine Comparison & Structured Output (Phase 3)

### Status Overview
- **Phase 1 (Weeks 1-3):** ✅ Completed
- **Phase 2 (Weeks 4-5):** ✅ Completed
  - Week 4: ✅ Complete (Labs 4A & 4B done, QUANTIZATION_DECISION.md written)
  - Week 5: ✅ Complete (Labs 5A-5E done, LOCAL_ENGINE_COMPARISON.md written)
- **Phase 3 (Weeks 6-8):** 🔄 In Progress
  - Week 6: ✅ Complete (Labs 6A & 6B done, CANCELLATION.md written)
  - Week 7: ✅ Complete (Labs 7A & 7B done, KV_AND_PREFIX_CACHING.md & SECURITY.md written)
  - Week 8: ⏳ Next (vLLM, Engine Comparison, Structured Output)

### Detailed Plan Location
See `/plan/implementation/phase_3_plan.md` for full week-by-week implementation details.


## Week 4 Progress

### Theory Reading
- [x] Floating point representations (FP32/16/BF16/FP8)
- [x] Integer quantization fundamentals
- [x] GGUF format and variants
- [x] AWQ, GPTQ, EXL quantization methods
- [x] Quantization evaluation methodology
- [x] W8A8 vs weight-only quantization

### Lab 4A: Quantization Comparison
- [x] Pull Q5_K_M variant of qwen3:1.7b
- [x] Pull Q6_K variant
- [ ] Pull Q8_0 reference (skipped – 6GB VRAM limit)
- [x] Build benchmark script
- [x] Measure file size, VRAM, RAM for each
- [x] Measure TTFT and decode TPS for each
- [x] Run quality evaluation

### Lab 4B: Damage Measurement
- [x] Create 50-prompt evaluation set
- [x] Capture greedy outputs for all quantizations
- [x] Compute token agreement rates
- [x] Measure structured output validity
- [x] Calculate quality scores with confidence intervals
- [x] Generate damage comparison report

### Deliverables Status
- [x] `benchmarks/quantization_comparison.csv`
- [x] `benchmarks/quantization_damage.csv`
- [x] `notes/QUANTIZATION_DECISION.md`
- [x] `scripts/lab4a_quantization_benchmark.py`
- [x] `scripts/lab4b_damage_measurement.py`
- [x] `configs/eval_prompts.json`

## Next Immediate Steps

1. **Write `QUANTIZATION_DECISION.md`** — document the quant selection rationale based on Lab 4A+4B results
2. **Answer Week 4 checkpoint questions** (if applicable)
3. **Begin Week 5** — Ollama/llama.cpp deployment and serving

## Notes & Observations

### From Phase 1
- Model A (qwen3:1.7b Q4_K_M) performs well on 6GB
- Benchmark harness working correctly
- KV cache formula validated in Week 2
- Roofline analysis completed in Week 3

### Week 4 Learnings

**Lab 4A (Performance):**
- Q6_K decode TPS (110.97) is slower than Q4_K_M (135.01) due to higher memory bandwidth demand
- VRAM delta: Q4=1755 MB, Q5=1825 MB, Q6=1977 MB — all fit comfortably in 6GB
- TTFT is similar across all quants (~136–193 ms), not a meaningful differentiator at batch=1

**Lab 4B (Quality/Damage):**
- **Structured output (JSON) fails first** — Q4 JSON valid rate drops to 30% vs 60% for Q5/Q6
- **Token agreement is noisy at low-bit** — Q5 agreement (19.6%) is actually lower than Q4 (24.4%) due to near-tie logit noise; this is expected
- **The Q5→Q6 quality cliff is massive** — quality jumps from 1.06 to 2.64 (+1.58 points), far larger than Q4→Q5 (+0.08)
- **For structured output tasks on 6GB VRAM: use Q6_K** — it fits, it's reliable, and the quality difference is not marginal

---

**Last Updated:** 2026-09-21 16:44

---

## Week 5 Progress

### Lab 5A: Ollama Conservative Config ✅

**Config applied (via systemd drop-in `/etc/systemd/system/ollama.service.d/week5-conservative.conf`):**
- `OLLAMA_CONTEXT_LENGTH=4096`
- `OLLAMA_NUM_PARALLEL=1`
- `OLLAMA_MAX_LOADED_MODELS=1`
- `OLLAMA_FLASH_ATTENTION=1`
- `OLLAMA_KV_CACHE_TYPE=q8_0`

**Resource snapshot:**

| State | VRAM Used | VRAM Free | RAM Used |
|-------|-----------|-----------|----------|
| Idle (Ollama running, no model) | 0 MiB | 5,994 MiB | ~1.7 GB |
| Model loaded (qwen3:1.7b Q4_K_M) | 1,561 MiB | 4,434 MiB | ~2.3 GB |

**Observations:**
- `OLLAMA_CONTEXT_LENGTH=4096` critical: without it Ollama pre-allocates KV for the model's full 40K ctx (~3 GB extra)
- `OLLAMA_KV_CACHE_TYPE=q8_0` reduces KV memory ~50% vs FP16
- `OLLAMA_FLASH_ATTENTION=1` reduces peak VRAM during long prefill
- Health check inference returned `OK` ✅

### Lab 5B: llama-server Install ✅

**Status:** Completed. WSL2 CUDA compatibility issue was resolved by using the `cudart`-bundled build.

**Binary:** `llama-b11074 (0.4.1-dev)` 

- [x] Download cudart-bundled build
- [x] Extract + symlink to PATH
- [x] Validate GPU device recognition (NVIDIA GeForce RTX 3060 recognized)
- [x] Start conservative server (with `--flash-attn on`, `--cache-type-k q8_0`)
- [x] Test OpenAI API + /metrics endpoint (Verified `/health`, `/v1/models`, and Prometheus metrics)

### Lab 5C: 8B Partial GPU Offload ✅

**Status:** Completed. Benchmarked `gemma2:9b` (Model C) with various layer offload settings.
**Results File:** `benchmarks/gpu_offload.csv`

| GPU Layers | VRAM Used | TTFT | Decode TPS |
|---|---|---|---|
| 12 | 2,253 MB | 1200 ms | 3.59 |
| 16 | 2,711 MB | 730 ms | 5.92 |
| 20 | 3,169 MB | 620 ms | 6.67 |
| 22 | 3,397 MB | 570 ms | 6.87 |

**Observations:** Performance roughly doubles as we move from 12 layers to 22 layers offloaded, proving that moving as much as possible to VRAM is strictly superior for performance.

### Lab 5D: MoE Expert Offload ✅

**Status:** Completed. Compared layer-wise vs. MoE-aware CPU offloading on `Qwen1.5-MoE-A2.7B-Chat` (Q4_0).
**Results File:** `benchmarks/moe_offload.csv`

| Strategy | VRAM | TTFT | Decode TPS |
|---|---|---|---|
| Baseline (`-ngl 14`) | 4,595 MB | 890 ms | 23.62 |
| MoE-Aware (`-ngl 999 --n-cpu-moe 999`) | 1,375 MB | 1340 ms | 20.83 |

**Observations:**
- MoE-aware offload saves **3.2 GB of VRAM** (frees budget for larger KV cache / context)
- Cost is only ~12% TPS reduction — experts are sparse (2/64 active per token), so CPU round-trips are cheap
- Layer-wise offload is faster in raw TPS but near-exhausts the 6GB budget at 4.6 GB VRAM used

### Lab 5E: Cold Start Decomposition ✅

**Status:** Completed. Measured model load time and TTFT across four load-mode scenarios.
**Results File:** `benchmarks/cold_start.csv`

| Scenario | Load Time | TTFT 1st | TTFT Steady | VRAM |
|---|---|---|---|---|
| Warm-PageCache (mmap default) | 2,870 ms | 127 ms | 69 ms | 1,647 MB |
| Load-Mode-None (no mmap) | 2,924 ms | 265 ms | 66 ms | 1,647 MB |
| Load-Mode-Mlock (mmap + pin) | 3,531 ms | 193 ms | 65 ms | 1,647 MB |
| Warm-Repeat (2nd mmap run) | 2,209 ms | 150 ms | 65 ms | 1,647 MB |

**Observations:**
- `mmap` (default) is fastest for first TTFT — OS demand-pages weights into GPU memory without full RAM copy
- `--load-mode none` doubles first TTFT (265ms) — process must allocate and copy full model before GPU can start
- `--load-mode mlock` adds 23% to load time (pinning pages) but guarantees no page-outs at runtime
- Steady-state TTFT converges to ~65ms regardless of load mode — GPU is the only thing that matters once weights are resident
- Warm repeat is 23% faster to load (2.2s vs 2.9s) — tensor headers and metadata already hot in page cache

### Week 5 Deliverables Status
- [x] `benchmarks/gpu_offload.csv`
- [x] `benchmarks/moe_offload.csv`
- [x] `benchmarks/cold_start.csv`
- [x] `notes/LOCAL_ENGINE_COMPARISON.md`
- [x] Model C selected and recorded in VERSIONS.md

---

## Week 6 Progress (Phase 3)

### Current Status: ✅ Completed

### Lab 6A: llama.cpp Concurrency Test ✅
- **Harness:** `scripts/lab6a_concurrency_test.py`
- **Model:** `qwen3:1.7b` (`models/qwen3-1.7b-base.gguf`, Q4_K_M, 4 slots, 8192 context, Q8_0 KV cache)
- **Results File:** `benchmarks/concurrency_curve.csv`

| Concurrency ($C$) | Reqs | Duration (s) | Aggregate TPS (tok/s) | Avg TTFT (ms) | p95 TTFT (ms) | Avg E2E (ms) | Avg Decode TPS | Avg Queue Depth | Peak VRAM (MB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 4 | 3.19 | **123.0** | 97.4 | 187.8 | 785.1 | 142.6 | 0.0 | 2,003.0 |
| **2** | 6 | 2.72 | **215.8** | 83.9 | 94.8 | 901.0 | 119.9 | 0.0 | 2,003.0 |
| **4** | 8 | 2.93 | **268.0** | 218.9 | 292.9 | 1,449.3 | 79.7 | 0.0 | 2,005.0 |
| **8** | 16 | 5.67 | **276.6** | **1,231.5** | **1,659.7** | **2,482.3** | 78.4 | **2.6** (max 4) | 2,005.0 |

**Observations:**
- **Linear Scaling (C=1 to C=2):** Aggregate throughput increased +75.4% (123 to 216 tok/s) with no TTFT penalty, amortizing weight read bandwidth.
- **Engine Saturation (C=4):** Reached 268 tok/s (+117.9% over baseline) at 100% slot utilization.
- **Over-Saturation & Queue Latency Spike (C=8):** Throughput plateaued at 276.6 tok/s (+3%); TTFT degraded 5.6x to 1,231 ms (p95: 1,660 ms) as queued requests waited an average of 1.2s for active slots to complete.
- **VRAM Stability:** Remained pinned at 2,003–2,005 MB, verifying that static slot partitioning guarantees OOM immunity under high burst loads.

---

### Lab 6B: Cancellation Behavior ✅
- **Harness:** `scripts/lab6b_cancellation_test.py`
- **Runbook Deliverable:** `notes/CANCELLATION.md`

| Scenario | Interaction Flow | Client Received | Generated | Wasted | Slot Latency | Early Abort? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Direct Streaming** | Client drops SSE stream | 15 tok | 19 tok | 4 tok | 375 ms | **YES** |
| **Direct Non-Streaming** | Client drops TCP after 150ms | 0 tok | 300 tok | 300 tok | 2,081 ms | **NO (100% Wasted)** |
| **Propagating Proxy** | Client drops -> Proxy drops upstream | 15 tok | 19 tok | 4 tok | 347 ms | **YES** |
| **Buffering Proxy** | Client drops -> Proxy keeps reading | 15 tok | 300 tok | 285 tok | 2,059 ms | **NO (95% Wasted)** |

**Observations:**
- **Streaming Socket Detection:** `llama-server` catches `EPIPE`/`SIGPIPE` on chunk write and cancels task immediately.
- **Non-Streaming Blind Spot:** Server does not write until completion and does not poll socket descriptors during inference, causing 100% compute waste (300 tokens generated for a dead client).
- **Proxy Decoupling:** Reverse proxies buffering responses or ignoring client disconnects isolate the engine from client state, leaking GPU capacity.

---

### Week 6 Deliverables Status
- [x] `benchmarks/concurrency_curve.csv`
- [x] `notes/CANCELLATION.md`
- [x] `notes/phase_3/week6.md`
- [x] `notes/phase_3/answers/week6_answers.md`
- [x] `scripts/lab6a_concurrency_test.py`
- [x] `scripts/lab6b_cancellation_test.py`

---

## Week 7 Progress (Phase 3)

### Current Status: ✅ Completed

### Lab 7A: Shared-Prefix Benchmark ✅
- **Harness:** `scripts/lab7a_prefix_cache_test.py`
- **Model:** `qwen3:1.7b` (`models/qwen3-1.7b-base.gguf`, Q4_K_M, `-np 1`, `--ctx-size 4096`, Q8_0 KV cache)
- **Results File:** `benchmarks/prefix_cache.csv`

| Mode | Workload | Subset | Avg Cached | Avg Eval | Avg TTFT (ms) | Avg Prompt Eval (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `cache_disabled` | `unrelated_prompts` | Warm (`1–4`) | 0.0 | 1,415.5 | 386.0 | 225.9 |
| `cache_disabled` | `shared_prefix` | Warm (`1–4`) | 0.0 | 1,431.5 | 393.3 | 231.1 |
| `cache_enabled` | `unrelated_prompts` | Warm (`1–4`) | 8.0 (0.6%) | 1,407.5 | 383.3 | 228.0 |
| `cache_enabled` | `shared_prefix` | **Warm (`1–4`)** | **1,414.0 (98.8%)** | **17.5** | **70.9** | **29.7** |

**Observations:**
- **Prefix Reuse Impact:** On shared ~1,430-token prompts, warm requests reused `1,414` tokens (`98.8%` hit rate), cutting prompt eval latency by **87.1%** (`231.1 → 29.7 ms`) and TTFT by **82.0%** (`393.3 → 70.9 ms`).
- **Timing Side Channel:** That `393.3 ms` vs. `70.9 ms` TTFT gap is an exploitable timing side channel if prefix caches are shared across tenants without tenant-scoped keys (documented in `notes/SECURITY.md`).

### Lab 7B: Speculative Decoding ✅
- **Harness:** `scripts/lab7b_speculative_decoding.py`
- **Models:** Target `models/qwen3-1.7b-base.gguf` (1.3 GB, standalone ~138 tok/s) + Draft `models/qwen3-0.6b-base.gguf` (499 MB, standalone 222.18 tok/s)
- **Results File:** `benchmarks/speculative_decoding.csv`

| Config | Method | Task / Batch | Avg TPS (tok/s) | Avg TTFT (ms) | Acceptance Rate | VRAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_c1` | None | `summarisation` / `code` / `extractive` ($C=1$) | **140.30 / 136.50 / 136.25** | 69.2 / 71.3 / 98.9 | — | 1,663 |
| `draft_n2_c1` | `draft-simple` ($K=2$) | `summarisation` / `code` / `extractive` ($C=1$) | 64.14 / 68.20 / 63.74 | 120.2 / 118.7 / 170.8 | 69.7% / 62.4% / 64.5% | 2,465 |
| `draft_n4_c1` | `draft-simple` ($K=4$) | `summarisation` / `code` / `extractive` ($C=1$) | 65.86 / 61.84 / 58.28 | 132.5 / 147.6 / 184.4 | 60.0% / 52.5% / 47.5% | 2,465 |
| `draft_n8_c1` | `draft-simple` ($K=8$) | `summarisation` / `code` / `extractive` ($C=1$) | 52.66 / 50.37 / 47.68 | 166.4 / 159.6 / 198.1 | 34.9% / 32.0% / 28.6% | 2,465 |
| `ngram_simple_c1` | `ngram-simple` | `summarisation` / `code` / `extractive` ($C=1$) | 129.63 / 130.45 / **139.71** | 73.9 / 77.3 / 109.1 | 2.1% / 4.2% / **62.5%** | 1,663 |
| `baseline_c4` | None | `code_completion` ($C=4$) | **289.98 agg** (75.72/req) | 153.2 | — | 2,003 |
| `draft_n4_c4` | `draft-simple` ($K=4$) | `code_completion` ($C=4$) | 147.77 agg (39.76/req) | 325.7 | 51.6% | 3,151 |

**Observations:**
- **Draft-to-Target Ratio Matters:** `Qwen3-0.6B` (`4.50 ms/tok`) is only 1.6x faster than `Qwen3-1.7B` (`7.25 ms/tok`, ratio $c \approx 0.621$), pushing break-even acceptance above **72.6%** ($K=2$) and **85.3%** ($K=4$). Observed acceptance (`48%–70%`) produced a ~50–65% slowdown plus `+802 MB` VRAM overhead.
- **Zero-VRAM N-gram Lookup Wins on Extractive Tasks:** `ngram-simple` hit **62.5%** acceptance on `extractive_repetitive`, beating baseline (`139.71` vs `136.25 tok/s`) with `0 MB` extra VRAM.
- **High-Batch Penalty ($C=4$):** `draft_n4_c4` cut aggregate throughput by **49.0%** (`147.77` vs `289.98 tok/s`), doubled TTFT (`325.7` vs `153.2 ms`), and used `+1,148 MB` extra VRAM.

### Week 7 Deliverables Status
- [x] `notes/KV_AND_PREFIX_CACHING.md`
- [x] `benchmarks/prefix_cache.csv`
- [x] `benchmarks/speculative_decoding.csv`
- [x] `notes/SECURITY.md`
- [x] `notes/phase_3/week7.md`
- [x] `notes/phase_3/answers/week7_answers.md`
- [x] `scripts/lab7a_prefix_cache_test.py`
- [x] `scripts/lab7b_speculative_decoding.py`

---

> **Note:** When executing this plan, please strictly adhere to the guidelines outlined in [/home/shreyash/projects/llm-infra-lab/plan/practice.md](/home/shreyash/projects/llm-infra-lab/plan/practice.md).

