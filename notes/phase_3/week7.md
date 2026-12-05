# Week 7: PagedAttention, Prefix Caching, and Speculative Decoding

**Phase:** Phase 3 (Multi-User Serving and Production Inference Engines)  
**Deliverables:**
- [KV_AND_PREFIX_CACHING.md](file:///home/shreyash/projects/llm-infra-lab/notes/KV_AND_PREFIX_CACHING.md)
- [prefix_cache.csv](file:///home/shreyash/projects/llm-infra-lab/benchmarks/prefix_cache.csv) (Lab 7A raw data)
- [speculative_decoding.csv](file:///home/shreyash/projects/llm-infra-lab/benchmarks/speculative_decoding.csv) (Lab 7B raw data)
- [SECURITY.md](file:///home/shreyash/projects/llm-infra-lab/notes/SECURITY.md) (Prefix-cache tenant isolation boundary)
- [week7_answers.md](file:///home/shreyash/projects/llm-infra-lab/notes/phase_3/answers/week7_answers.md)
- Harnesses: [lab7a_prefix_cache_test.py](file:///home/shreyash/projects/llm-infra-lab/scripts/lab7a_prefix_cache_test.py), [lab7b_speculative_decoding.py](file:///home/shreyash/projects/llm-infra-lab/scripts/lab7b_speculative_decoding.py)

---

## 1. PagedAttention & Prefix Caching (Lab 7A Summary)

See [KV_AND_PREFIX_CACHING.md](file:///home/shreyash/projects/llm-infra-lab/notes/KV_AND_PREFIX_CACHING.md) for the full theoretical breakdown (contiguous fragmentation vs. paged KV block tables, cache key correctness, KV vs. concurrency trade-offs, and the vLLM/SGLang/TensorRT-LLM production measurement design note).

### Lab 7A Empirical Highlights (`llama-server`, Qwen3-1.7B Q4_K_M, ~1,400-tok Prompts)
* **Shared-Prefix Hit (`cache_enabled`, warm `req=1–4`):** Reused **1,414.0 / 1,431.5** prompt tokens (**98.8% hit rate**), evaluating only **17.5** new tokens per request.
  * **Prompt Eval Latency:** `231.1 ms → 29.7 ms` (**-87.1% / 7.78x faster**)
  * **Client TTFT:** `393.3 ms → 70.9 ms` (**-82.0% / 5.55x faster**)
  * **E2E Latency:** `872.8 ms → 555.8 ms` (**-36.3%**)
* **Unrelated Prompts (`cache_enabled`, warm `req=1–4`):** Only the 8-token ChatML header matched (**0.6% hit rate**); TTFT remained `383.3 ms` vs. `386.0 ms` with caching disabled.
* **Security Implication ([SECURITY.md](file:///home/shreyash/projects/llm-infra-lab/notes/SECURITY.md)):** The `393.3 ms` vs. `70.9 ms` latency gap constitutes an observable **timing side channel** if prefix caches are shared across tenants without tenant-scoped cache keys.

---

## 2. Speculative Decoding (Lab 7B)

### 2.1 Mechanics: Trading Compute for Memory Bandwidth
At batch size 1, autoregressive decode is **memory-bandwidth bound**: each generated token requires streaming the full target model weights from VRAM (~`7.2 ms/tok` on RTX 3060 for `Qwen3-1.7B` Q4_K_M). Speculative decoding attempts to amortize that weight read by:
1. Generating $K$ candidate tokens cheaply using a **draft** method (a much smaller draft model or a zero-VRAM n-gram lookup).
2. Running **one batched verification forward pass** of the target model over all $K$ draft tokens in parallel (turning $K+1$ sequential memory-bound steps into 1 parallel compute-heavier step).
3. Accepting the longest matching prefix of draft tokens (plus 1 corrected/bonus token from the target distribution), preserving **exact target output quality**.

### 2.2 Lab 7B Experimental Setup
* **Target Model (Model A):** `models/qwen3-1.7b-base.gguf` (1.3 GB, Q4_K_M, standalone speed `136.3–140.3 tok/s`, `~7.2 ms/tok`)
* **Draft Model (Model D):** `models/qwen3-0.6b-base.gguf` (499 MB, Q4_K_M, same Qwen3 tokenizer, standalone speed `222.18 tok/s` = `4.50 ms/tok`)
* **Server:** `llama-server` (`llama-b11074`), `-ngl 999`, `-ngld 999`, `--ctx-size 4096` (`8192` at $C=4$), `--flash-attn on`, `--cache-type-k q8_0`, `--cache-type-k-draft q8_0`, `--no-cache-prompt`, `max_tokens=160`, `temperature=0.0`, 2 trials per $C=1$ task after warmup.
* **Workloads:** `summarisation`, `code_completion`, `extractive_repetitive`.

### 2.3 Measured Results (`benchmarks/speculative_decoding.csv`)

| Config | Spec Type | Draft $K$ | $C$ | Task | Avg Decode TPS | Avg TTFT (ms) | Acceptance Rate | VRAM (MB) |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `baseline_c1` | `none` | 0 | 1 | `summarisation` | **140.30** | 69.2 | — | 1,663 |
| `baseline_c1` | `none` | 0 | 1 | `code_completion` | **136.50** | 71.3 | — | 1,663 |
| `baseline_c1` | `none` | 0 | 1 | `extractive_repetitive` | 136.25 | 98.9 | — | 1,663 |
| `draft_n2_c1` | `draft-simple` | 2 | 1 | `summarisation` | 64.14 | 120.2 | 69.7% (`92/132`) | 2,465 |
| `draft_n2_c1` | `draft-simple` | 2 | 1 | `code_completion` | 68.20 | 118.7 | 62.4% (`88/141`) | 2,465 |
| `draft_n2_c1` | `draft-simple` | 2 | 1 | `extractive_repetitive` | 63.74 | 170.8 | 64.5% (`89/138`) | 2,465 |
| `draft_n4_c1` | `draft-simple` | 4 | 1 | `summarisation` | 65.86 | 132.5 | 60.0% (`111/185`) | 2,465 |
| `draft_n4_c1` | `draft-simple` | 4 | 1 | `code_completion` | 61.84 | 147.6 | 52.5% (`107/204`) | 2,465 |
| `draft_n4_c1` | `draft-simple` | 4 | 1 | `extractive_repetitive` | 58.28 | 184.4 | 47.5% (`103/217`) | 2,465 |
| `draft_n8_c1` | `draft-simple` | 8 | 1 | `summarisation` | 52.66 | 166.4 | 34.9% (`116/332`) | 2,465 |
| `draft_n8_c1` | `draft-simple` | 8 | 1 | `code_completion` | 50.37 | 159.6 | 32.0% (`113/353`) | 2,465 |
| `draft_n8_c1` | `draft-simple` | 8 | 1 | `extractive_repetitive` | 47.68 | 198.1 | 28.6% (`110/384`) | 2,465 |
| `ngram_simple_c1` | `ngram-simple` | 0 | 1 | `summarisation` | 129.63 | 73.9 | 2.1% (`1/48`) | 1,663 |
| `ngram_simple_c1` | `ngram-simple` | 0 | 1 | `code_completion` | 130.45 | 77.3 | 4.2% (`2/48`) | 1,663 |
| `ngram_simple_c1` | `ngram-simple` | 0 | 1 | `extractive_repetitive` | **139.71** | 109.1 | **62.5%** (`15/24`) | 1,663 |
| `baseline_c4` | `none` | 0 | 4 | `code_completion` | **289.98 agg** (`75.72/req`) | 153.2 | — | 2,003 |
| `draft_n4_c4` | `draft-simple` | 4 | 4 | `code_completion` | 147.77 agg (`39.76/req`) | 325.7 | 51.6% | 3,151 |

### 2.4 Critical Engineering Takeaways
1. **Why Draft-Model Speculative Decoding Was a Net Loss on 1.7B + 0.6B:**
   * `Qwen3-0.6B` (`4.50 ms/tok`) is only **1.6x faster** than `Qwen3-1.7B` (`7.20 ms/tok`), giving a draft-to-target step cost ratio $c \approx 0.625$ and consuming **+802 MB VRAM** (`1,663 → 2,465 MB`).
   * At $c = 0.625$, drafting $K=4$ tokens costs $4 \times 0.625 + 1 = 3.5\times$ a target step; breaking even requires $\alpha > \mathbf{85.5\%}$ acceptance (and $>72.9\%$ at $K=2$). Because observed acceptance was `47.5%–69.7%`, speculative decoding halved throughput (`~58–68 tok/s` vs `136–140 tok/s`).
   * **Lesson:** Draft-model speculation only pays off when $T_{\text{draft}} \ll T_{\text{target}}$ (e.g., a 0.5B–0.6B draft paired with a 14B–70B target, where $c < 0.10$ and break-even $\alpha$ drops below ~25%).
2. **N-gram / Prompt-Lookup (`ngram-simple`) Excels on Extractive Tasks at Zero VRAM Cost:**
   * With `0 MB` extra VRAM and near-zero lookup cost, `ngram-simple` achieved **62.5% acceptance** on `extractive_repetitive` and **+2.5% speedup** (`139.71` vs `136.25 tok/s`), while only incurring a minor `4.4%–7.6%` penalty on low-match prose/code (`2.1%–4.2%` acceptance).
3. **Prefill & High-Batch Degradation:**
   * **TTFT worsened across all `draft-simple` runs** (`118–198 ms` vs `69–99 ms` baseline) because the server must prefill **both** the target and draft models sequentially/concurrently.
   * **At $C=4$**, `draft_n4_c4` cut aggregate throughput by **-49.0%** (`147.77` vs `289.98 tok/s`), doubled TTFT (`325.7` vs `153.2 ms`), and consumed **+1,148 MB** extra VRAM (`3,151` vs `2,003 MB`)—proving why speculative decoding hurts once batching saturates GPU compute and memory.
