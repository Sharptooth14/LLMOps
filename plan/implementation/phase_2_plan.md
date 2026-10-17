# Phase 2: Quantization and Local Deployment

## Timeline: Weeks 4-5

## Status

**In Progress** - Started: 2026-09-14

## Focus & Details

- **Week 4:** Quantization Deep Dive (FP16/BF16, FP8, INT8, INT4, Mixed-bit).
- **Week 5:** Ollama and llama.cpp Local Deployment.

---

## Week 4: Quantization Deep Dive

### Learning Objectives

- Understand quantization as a numerical representation and deployment decision
- Compare different quantization formats (GGUF Q4/Q5/Q6, INT8, INT4, FP8)
- Measure quantization damage properly using multiple methods
- Make informed quantization deployment decisions for 6GB VRAM

### Theory Checklist

- [ ] FP32/FP16/BF16/FP8 floating point representations
- [ ] Integer quantization: symmetric vs asymmetric, per-tensor vs per-channel vs per-group
- [ ] GGUF format and llama.cpp quant families (Q4_0, Q4_K_M, Q5_K_M, Q6_K, IQ variants)
- [ ] AWQ (Activation-Aware Weight Quantization)
- [ ] GPTQ (layer-wise error minimization)
- [ ] EXL-style mixed-bit quantization
- [ ] Quantization evaluation methods
- [ ] FP8 W8A8 vs weight-only quantization
- [ ] Format support vs kernel support
- [ ] Calibration data and leakage concerns

### Lab 4A: Quantization Comparison

**Goal:** Compare different GGUF quantizations of the same model

**Models to test (using your Model A base):**

1. qwen3:1.7b (Q4_K_M) - your current model ✓
2. qwen3:1.7b with Q5_K_M quantization
3. qwen3:1.7b with Q6_K quantization (if available)
4. qwen3:1.7b with Q8_0 as reference (if it fits)

**Measurements:**

- Model file size
- VRAM usage
- RAM usage
- TTFT (time to first token)
- Decode tokens/sec
- Quality on 20-question evaluation set

### Lab 4B: Quantization Damage Measurement

**Goal:** Properly measure quality degradation across quantizations

**Method:**

1. Create 50 test prompts covering:

   - Chat/conversation (10 prompts)
   - JSON extraction (10 prompts)
   - Structured output (10 prompts)
   - Simple reasoning (10 prompts)
   - Code generation (10 prompts)
2. For each quantization:

   - Capture greedy outputs (fixed seed, temp=0)
   - Compute top-1 token agreement vs reference
   - Compute structured output validity rate
   - Score task quality with confidence intervals

**Metrics to collect:**

- top1_agreement_rate
- json_valid_rate
- structured_output_valid_rate
- task_quality_score
- quality_ci_low / quality_ci_high

### Week 4 Deliverables

- [X] `benchmarks/quantization_comparison.csv`
- [X] `benchmarks/quantization_damage.csv`
- [X] `notes/QUANTIZATION_DECISION.md`
- [X] `scripts/lab4_quantization_benchmark.py`
- [X] `scripts/lab4_damage_measurement.py`
- [X] 50-prompt evaluation set in `configs/eval_prompts.json`

### Week 4 Checkpoint Questions

Answer these before moving to Week 5:

1. Why is file size not a quality metric?
2. Why does quantization often hurt structured output before casual chat?
3. What is the difference between weight-only and weight-and-activation quantization?
4. Why must calibration data be recorded as part of the artifact?
5. Why can an engine accept a quantization format but still run it slowly?
6. How do you measure quantization damage without a large task dataset?

---

## Week 5: Ollama and llama.cpp Local Deployment

### Learning Objectives

- Understand the difference between model format, inference runtime, model manager, and API server
- Master llama.cpp configuration and memory management
- Perform partial GPU offload experiments
- Measure MoE expert offload performance
- Characterize cold start behavior

### Theory Checklist

- [ ] llama.cpp vs Ollama architecture and use cases
- [ ] Memory mapping, locking and load behavior
- [ ] Prompt/slot caching
- [ ] CLI compatibility (unified `llama` vs legacy binaries)
- [ ] Conservative model ladder for 6GB
- [ ] Default OOM-safe settings
- [ ] Thermal and power throttling

### Lab 5A: Install/Validate Ollama

**Goal:** Validate Ollama with conservative settings

**Configuration:**

```bash
OLLAMA_CONTEXT_LENGTH=4096
OLLAMA_NUM_PARALLEL=1
OLLAMA_MAX_LOADED_MODELS=1
OLLAMA_FLASH_ATTENTION=1
OLLAMA_KV_CACHE_TYPE=q8_0
```

**Deliverable:** Validated Ollama setup with resource monitoring

### Lab 5B: llama.cpp Server

**Goal:** Install and validate llama.cpp with OpenAI-compatible API

**Tasks:**

- Install current llama.cpp build
- Validate device recognition
- Start conservative server
- Test OpenAI-compatible API
- Monitor metrics endpoint

### Lab 5C: 8B Partial Offload Experiment

**Goal:** Understand partial GPU/CPU offload behavior

**Model:** Use Model C (7-9B GGUF Q4)

**GPU layer values to test:**

- 12 layers
- 16 layers
- 20 layers
- 22 layers

**Record for each:**

- GPU layers
- VRAM usage
- RAM usage
- TTFT
- Decode tokens/sec
- Explanation of performance changes

### Lab 5D: MoE Expert Offload

**Goal:** Demonstrate MoE-aware offload strategy

**Method:**

1. Baseline: `-ngl` layer-split offload only
2. MoE-aware: full `-ngl` with `--n-cpu-moe`

**Questions to answer:**

- Why does MoE-aware offload beat layer-wise offload?
- What to spend freed VRAM on?
- Which strategy degrades more gracefully with context growth?

### Lab 5E: Cold Start Measurement

**Goal:** Decompose cold start phases

**Phases to measure:**

1. Process start
2. Model file read
3. Weights on device
4. First token of first request
5. Steady state

**Compare:**

- First load (file not in page cache)
- Warm load (file in cache)
- Load with `--no-mmap`
- Load after dropping caches

### Week 5 Deliverables

- [X] `benchmarks/gpu_offload.csv`
- [X] `benchmarks/moe_offload.csv`
- [X] `benchmarks/cold_start.csv`
- [X] `notes/LOCAL_ENGINE_COMPARISON.md`
- [X] Model C selected and recorded in VERSIONS.md

### Week 5 Checkpoint Questions

Answer these before moving to Phase 3:

1. Why does memory-mapped GGUF make RSS misleading?
2. What happens to performance when 25% of layers move to CPU?
3. Why is MoE expert offload fundamentally better than layer-wise offload for MoE models?
4. What are the components of cold start time?
5. When would you use Ollama vs llama.cpp in production?

---

## Phase 2 Summary

### Key Concepts Mastered

- Quantization formats and trade-offs
- Quality vs performance measurement
- Local inference engine configuration
- Memory management and offload strategies
- Cold start optimization

### Artifacts Produced

- Quantization comparison benchmarks
- Damage measurement methodology
- GPU offload characterization
- Engine comparison document
- Decision framework for local deployment

### Ready for Phase 3

- [X] All Week 4 deliverables complete
- [X] All Week 5 deliverables complete
- [X] Checkpoint questions answered
- [X] Model B (vLLM) and Model C (stress) selected
- [X] VERSIONS.md updated

> **Note:** When executing this plan, please strictly adhere to the guidelines outlined in [/home/shreyash/projects/llm-infra-lab/plan/practice.md](/home/shreyash/projects/llm-infra-lab/plan/practice.md).
