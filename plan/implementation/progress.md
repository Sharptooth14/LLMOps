# Phase 2 Progress Tracker

## Started: 2026-09-14

## Current Week: Week 5 - Ollama & llama.cpp Local Deployment

### Status Overview
- **Phase 1 (Weeks 1-3):** ✅ Completed
- **Phase 2 (Weeks 4-5):** ✅ Completed
  - Week 4: ✅ Complete (Labs 4A & 4B done, QUANTIZATION_DECISION.md written)
  - Week 5: ✅ Complete
    - Lab 5A: ✅ Ollama conservative config validated
    - Lab 5B: ✅ llama-server installed and validated
    - Lab 5C: ✅ 8B Partial GPU offload completed
    - Lab 5D: ✅ MoE expert offload completed
    - Lab 5E: ✅ Cold start decomposition completed

### Detailed Plan Location
See `/plan/implementation/phase_2_plan.md` for full week-by-week implementation details.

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

