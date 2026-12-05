# KV Cache Management, PagedAttention & Prefix Caching

**Phase:** Phase 3 — Week 7  
**Deliverables Covered:** Lab 7A (`scripts/lab7a_prefix_cache_test.py`, `benchmarks/prefix_cache.csv`) & Production Measurement Design Note

---

## 1. The KV Cache Fragmentation Problem & PagedAttention

### 1.1 Why Contiguous Pre-Allocation Fails
In naive inference engines (and in `llama-server` static slot mode without `--kv-unified`), KV cache memory is reserved **contiguously per sequence slot** up to the configured maximum context length:
$$\text{Slot Context} = \frac{\text{Total Context}}{\text{Parallel Slots } (N)}$$

For **Qwen3-1.7B** (28 layers, 8 KV heads, `head_dim=128`, verified in [KV_CACHE_MODEL.md](file:///home/shreyash/projects/llm-infra-lab/notes/phase_1/KV_CACHE_MODEL.md)):
* **FP16 KV:** $28 \times 2 \times 8 \times 128 \times 2 = 114,688\text{ bytes/token}$ ($\approx 112\text{ KB/tok}$, or $224\text{ MB}$ per 2,048-token slot)
* **Q8_0 KV:** $\approx 56\text{ KB/tok}$ ($112\text{ MB}$ per 2,048-token slot)

If a server reserves 2,048 tokens per slot (`-np 4 --ctx-size 8192`) for requests whose average length is 200 tokens, **~90% of allocated KV VRAM sits unused** (internal fragmentation). Conversely, a single 3,000-token request fails or truncates even when the other 3 slots are mostly empty (external fragmentation).

### 1.2 PagedAttention / Paged KV Cache
PagedAttention (introduced by vLLM) virtualizes KV cache memory identically to OS virtual memory paging:
* Physical KV VRAM is partitioned into fixed-size **KV blocks** (e.g., 16 tokens per block).
* Each request maintains a **block table** mapping logical token positions to non-contiguous physical blocks:
  ```text
  Physical KV Block Pool: [0][1][2][3][4][5][6][7]
  Request A (40 tokens) -> Blocks [1, 4, 7]  (only last block partially filled)
  Request B (25 tokens) -> Blocks [2, 5]
  Request C (12 tokens) -> Blocks [3]
  ```
* **Key Benefits:**
  1. **Near-zero internal fragmentation:** Waste is bounded to $< 1$ block per sequence ($< 16$ tokens).
  2. **Zero external fragmentation & dynamic growth:** Blocks are allocated on demand per decode step and freed immediately upon sequence completion or cancellation.
  3. **Higher concurrency:** More sequences fit in the same 6 GB VRAM budget.
  4. **Preemption & Copy-on-Write:** Under memory pressure, low-priority sequences can have blocks swapped to host RAM or recomputed; shared prefixes can point multiple block tables to the **same physical read-only KV blocks**.

---

## 2. Prefix Caching Mechanics & Trade-Offs

Production LLM workloads frequently share long immutable prefixes—system instructions, compliance policies, few-shot examples, tool schemas, or shared RAG context—followed by short unique user queries.

### 2.1 How Prefix Caching Works
Instead of re-running the compute-bound prefill GEMM over identical leading tokens on every request, the engine hashes prefix blocks (or matches token arrays in a radix tree / slot buffer) and reuses the already-computed Key/Value tensors.

### 2.2 When Prefix Caching Helps (and When It Hurts)
Before enabling prefix caching in production, characterize the workload along four axes:
1. **Shared Prefix Length Distribution:** If most requests share only a 20-token wrapper, caching overhead buys nothing. Value scales with long shared prefixes ($\ge 500$–$4,000+$ tokens).
2. **Block-Level Hit Rate:** Needs high temporal locality relative to the cache eviction window.
3. **Prefill Share of TTFT:** If prompt prefill is only 10% of TTFT (e.g., 90% is network/queue wait), even a 100% prefix hit yields at most a 10% TTFT improvement.
4. **KV Memory vs. Concurrency Trade-Off:** Retaining cached KV blocks for idle prefixes reduces the free KV pool available for active concurrent requests. **Failure mode:** hoarding stale prefix blocks forces queuing or preemption, degrading tail latency worse than re-running prefill.

### 2.3 Cache Key Correctness & Invalidation
A prefix cache key must include **all state** that determines the KV tensors and subsequent logits:
* Exact token IDs of the prefix (and parent block hash chain in paged engines)
* Model ID, weights revision, and quantization (`Q4_K_M`, `Q6_K`, etc.)
* Chat template / special-token formatting
* RoPE / context scaling parameters and KV cache dtype (`FP16` vs `Q8_0`)
* **Tenant / namespace ID** whenever prompts contain confidential or tenant-scoped data (see [SECURITY.md](file:///home/shreyash/projects/llm-infra-lab/notes/SECURITY.md))

---

## 3. Lab 7A: Shared-Prefix Benchmark (`llama-server`)

### 3.1 Experimental Setup
* **Engine:** `llama-server` (`llama-b11074`), `models/qwen3-1.7b-base.gguf` (`Q4_K_M`), `-ngl 999`, `--ctx-size 4096`, `-np 1`, `--flash-attn on`, `--cache-type-k q8_0`.
* **Harness:** [lab7a_prefix_cache_test.py](file:///home/shreyash/projects/llm-infra-lab/scripts/lab7a_prefix_cache_test.py) | **Raw Data:** [prefix_cache.csv](file:///home/shreyash/projects/llm-infra-lab/benchmarks/prefix_cache.csv)
* **Modes Tested:**
  * `cache_disabled`: `--no-cache-prompt -sps 0.0 --cache-reuse 0`
  * `cache_enabled`: `--cache-prompt -sps 0.10 --cache-reuse 256`
* **Workloads (5 requests each, `max_tokens=64`, `temperature=0.0`, matched ~1,400-token prompts):**
  1. `unrelated_prompts`: 5 distinct ~1,400-token technical documents across unrelated domains.
  2. `shared_prefix`: 1 shared ~1,414-token system specification + 5 distinct user questions.

### 3.2 Measured Results

| Mode | Workload | Request Subset | Avg Cached Tokens | Avg Prompt Eval Tokens | Prefix Hit Rate | Avg Prompt Eval (ms) | Avg TTFT (ms) | Avg E2E (ms) | VRAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cache_disabled` | `unrelated_prompts` | Cold (`req=0`) | 0.0 | 1,404.0 | 0.0% | 221.8 | 261.0 | 729.7 | 1,667 |
| `cache_disabled` | `unrelated_prompts` | Warm (`req=1–4`) | 0.0 | 1,415.5 | 0.0% | 225.9 | 386.0 | 860.8 | 1,667 |
| `cache_disabled` | `shared_prefix` | Cold (`req=0`) | 0.0 | 1,433.0 | 0.0% | 229.3 | 265.9 | 745.4 | 1,667 |
| `cache_disabled` | `shared_prefix` | Warm (`req=1–4`) | 0.0 | 1,431.5 | 0.0% | 231.1 | 393.3 | 872.8 | 1,667 |
| `cache_enabled` | `unrelated_prompts` | Cold (`req=0`) | 3.0 | 1,401.0 | 0.2% | 223.2 | 261.0 | 742.0 | 1,667 |
| `cache_enabled` | `unrelated_prompts` | Warm (`req=1–4`) | 8.0 | 1,407.5 | 0.6% | 228.0 | 383.3 | 863.4 | 1,667 |
| `cache_enabled` | `shared_prefix` | Cold (`req=0`) | 3.0 | 1,430.0 | 0.2% | 233.5 | 267.0 | 746.4 | 1,667 |
| `cache_enabled` | `shared_prefix` | **Warm (`req=1–4`)** | **1,414.0** | **17.5** | **98.8%** | **29.7** | **70.9** | **555.8** | 1,669 |

### 3.3 Key Takeaways from Lab 7A
1. **Massive Prefill & TTFT Reduction on Shared Prefixes:** On warm requests (`req=1–4`), `llama-server` reused all **1,414 shared prefix tokens** (`98.7%–98.9%` hit rate), evaluating only the **16–19 new user tokens**.
   * **Prompt evaluation time** dropped from `231.1 ms` to `29.7 ms` (**-87.1% / 7.78x faster**).
   * **Client TTFT** dropped from `393.3 ms` to `70.9 ms` (**-82.0% / 5.55x faster**).
   * **End-to-end latency** fell from `872.8 ms` to `555.8 ms` (**-36.3%**), with decode TPS remaining steady (`~123–126 tok/s`).
2. **Zero False Gains on Unrelated Traffic:** With `unrelated_prompts`, only the `8`-token ChatML header (`<|im_start|>system\n`) matched (`0.6%` hit rate). TTFT (`383.3 ms` vs `386.0 ms`) and prompt eval (`228.0 ms` vs `225.9 ms`) were statistically identical to `cache_disabled`, confirming negligible lookup overhead when misses occur.
3. **Cold Request Penalty:** Request `0` of `shared_prefix` paid full prefill (`233.5 ms` prompt eval, `267.0 ms` TTFT) to populate the KV cache; only subsequent requests (`req=1–4`) reaped the speedup.

---

## 4. Production Design Note: Measuring Prefix Caching on vLLM, SGLang & TensorRT-LLM

While `llama-server` exposes slot-level prompt caching (`cache_n` in `timings` and `llamacpp:prompt_tokens_cached_total` in `/metrics`), production multi-tenant engines implement paged or radix-tree prefix caches with different mechanics and observability hooks:

### 4.1 Engine Implementations
| Engine | Mechanism | Key Flags | Primary Prometheus / Telemetry Metrics |
| :--- | :--- | :--- | :--- |
| **vLLM** | **Automatic Prefix Caching (APC):** Hashes fixed-size KV blocks (e.g., 16 tokens) by `(parent_hash, block_tokens, optional cache_salt)`. Evicts unreferenced blocks via LRU. | `--enable-prefix-caching` | `vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total`, `vllm:gpu_cache_usage_perc`, `vllm:time_to_first_token_seconds`, `vllm:num_preemptions_total` |
| **SGLang** | **RadixAttention:** Maintains a radix tree (trie) of token sequences pointing to paged KV pools, natively handling multi-turn trees, branching agents, and shared few-shot examples. | Enabled by default (`--disable-radix-cache` to turn off) | `sglang:cache_hit_rate`, `sglang:num_used_tokens`, `sglang:time_to_first_token_seconds` |
| **TensorRT-LLM** | **Paged KV Block Reuse:** Matches contiguous token blocks across paged context FMHA pools, optionally tiered to host CPU memory (`kv_cache_config.host_cache_size`). | `enable_block_reuse=True` in `KvCacheConfig` | `kv_cache_reuse_blocks`, `kv_cache_hit_rate`, `num_reused_tokens`, TTFT percentiles |

### 4.2 Production Evaluation Plan
To validate prefix caching on a vLLM / SGLang / TensorRT-LLM deployment before rolling it out broadly:
1. **Traffic Replay A/B:** Replay a representative 15–30 minute production trace (preserving inter-arrival timestamps and multi-tenant request distribution) twice: once with prefix caching disabled and once enabled.
2. **Stratify Metrics by Prefix Overlap:**
   * Compute **Token-Level Hit Rate** ($\frac{\text{cached\_tokens}}{\text{total\_prompt\_tokens}}$) and **Block-Level Hit Rate**.
   * Measure **p50 / p95 / p99 TTFT** and **Prefill Compute Savings** (GPU SM utilization during prefill).
   * Isolate cold-start misses from warm hits (since first-turn requests populate the cache).
3. **Sweep Memory Pressure (`gpu_memory_utilization` / KV Pool Size):**
   * Plot **Effective Throughput & p95 TTFT** against concurrency while varying cache retention.
   * Monitor `num_preemptions_total` and `requests_waiting`. If retaining cached prefix blocks reduces free KV blocks enough to trigger sequence preemptions or queueing, lower the active concurrency target or shorten cache TTL / offload to host RAM.
4. **Verify Tenant Salt Isolation:** In multi-tenant vLLM deployments, inject a per-tenant `cache_salt` (or separate prefix-cache namespaces) and verify in integration tests that identical prompts from `tenant_a` and `tenant_b` produce `0%` cross-tenant `prefix_cache_hits`.
