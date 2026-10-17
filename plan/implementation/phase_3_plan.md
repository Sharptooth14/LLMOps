# Phase 3 Plan: Multi-User Serving and Production Inference Engines (Weeks 6-8)

## Overview
This phase focuses on transitioning from single-user to multi-user LLM serving, managing inference engine constraints, and understanding the core mechanics of production inference systems like vLLM. It emphasizes the behavior of continuous batching, memory management (PagedAttention/KV cache), and engine evaluation.

## Week 6: Continuous Batching and Scheduling
### Theory Topics
- **Static vs. Continuous Batching**: Understanding why static batching fails for generative workloads and how in-flight batching improves aggregate utilization.
- **Scheduler Fairness**: Addressing short request starvation, prefill blocking, and tenant fairness.
- **Chunked Prefill**: Splitting large prefills to prevent monopolization of decode work.
- **Context and Slots**: How context is divided across parallel sequences (e.g., in llama.cpp) and what happens when budgets are exceeded.
- **Cancellation and Wasted Work**: Handling mid-stream client disconnects and proxy behaviors to prevent abandoned requests from consuming GPU capacity.
- **Admission Control**: Engine behaviors under saturation (queues, rejection, preemption).

### Labs
- **Lab 6A: llama.cpp Concurrency Test**: Run load generation (concurrencies 1, 2, 4, 8) against llama.cpp. Measure TTFT, E2E latency, TPS, queue depth, and VRAM.
- **Lab 6B: Cancellation Behavior**: Test if GPU work continues after client disconnects (directly and via proxy).

### Deliverables
- `benchmarks/concurrency_curve.csv` (Raw data for future Grafana dashboards)
- `notes/CANCELLATION.md` (Runbook entry based on cancellation behavior findings)

---

## Week 7: PagedAttention, Prefix Caching and KV Management
### Theory Topics
- **The Fragmentation Problem**: Naive KV allocation vs. Paged KV cache (PagedAttention).
- **Prefix Caching**: Reusing KV state for shared prefixes (e.g., system prompts, RAG context) to reduce TTFT.
- **Speculative Decoding**: Using a small draft model to propose tokens for a large target model to verify, trading bandwidth for compute.
- **Prefix Cache Measurement and Security**: Understanding hit rates, memory trade-offs, cache keys, tenant isolation, and timing side channels.

### Labs
- **Lab 7A: Shared-Prefix Benchmark**: Compare TTFT and prompt processing costs between requests with unrelated prompts vs. shared long prefixes.
- **Lab 7B: Speculative Decoding**: Measure decode TPS, acceptance rate, VRAM, and TTFT varying the number of drafted tokens. Analyze task dependency and compute constraints.

### Deliverables
- `notes/KV_AND_PREFIX_CACHING.md`
- `benchmarks/speculative_decoding.csv`
- One paragraph in `notes/SECURITY.md` on prefix-cache tenant isolation

---

## Week 8: vLLM, SGLang, TensorRT-LLM and TGI Decision-Making
### Theory Topics
- **Engine Profiles**: vLLM (primary production), SGLang, TensorRT-LLM (NVIDIA-optimized), and TGI (legacy).
- **Evaluating Engines**: Checklist for scheduling models, KV management, admission control, quantization support, metrics, and parallelism.
- **Offline vs. Online Serving**: Contrasting library-based offline batch inference (throughput focus) with online serving (latency focus).
- **Verifying Defaults**: The importance of querying running processes for actual configurations vs. documentation.

### Labs
- **Lab 8A: vLLM on 6 GB**: Set up vLLM with a conservative configuration (`max-model-len`, `max-num-seqs`, `gpu-memory-utilization`) to avoid OOM on limited hardware.
- **Lab 8B: Engine Comparison**: Run a 20-request workload against both llama.cpp and vLLM to compare behavior and performance.
- **Lab 8C: Structured Output Cost**: Measure validity rate, TTFT, and decode TPS for unconstrained vs. constrained (JSON schema) generation.

### Deliverables
- `notes/INFERENCE_ENGINE_DECISION_RECORD.md` (ADR format: Context, Decision, Alternatives, Trade-offs, Local/Production choices, Migration path)
- `notes/ENGINE_CAPABILITY_MATRIX.md` (Completed checklist for llama.cpp and vLLM)
- `benchmarks/structured_output.csv`


> **Note:** When executing this plan, please strictly adhere to the guidelines outlined in [/home/shreyash/projects/llm-infra-lab/plan/practice.md](/home/shreyash/projects/llm-infra-lab/plan/practice.md).
