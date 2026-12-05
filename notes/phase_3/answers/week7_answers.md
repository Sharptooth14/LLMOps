# Week 7 Answers: PagedAttention, Prefix Caching, and Speculative Decoding

## Q: How does PagedAttention solve KV cache fragmentation, and what is the memory vs. concurrency trade-off of prefix caching?
A: In naive inference engines (and `llama-server` without `--kv-unified`), KV cache memory is pre-allocated as a single contiguous buffer sized for `max_seq_len` per slot (`--ctx-size / -np`). If a 2,048-token slot processes a 200-token request, ~90% of its reserved KV VRAM is wasted to **internal fragmentation**, while a 3,000-token request fails even if other slots are nearly empty (**external fragmentation**).

**PagedAttention** partitions physical KV memory into fixed-size blocks (e.g., 16 tokens/block) and tracks each sequence via a logical-to-physical block table:
- Internal fragmentation is bounded to less than one block (<16 tokens) per sequence.
- External fragmentation disappears completely because a sequence's KV blocks need not be contiguous in VRAM.
- Physical blocks can be dynamically allocated as tokens generate, freed immediately upon completion/cancellation, swapped/preempted under pressure, and **shared read-only across requests** for identical prefix blocks.

**Memory vs. Concurrency Trade-off in Prefix Caching:**
Caching prefix KV blocks reduces prefill compute and TTFT (in Lab 7A, reusing `1,414` shared tokens cut prompt eval by **87.1%** and TTFT by **82.0%**, from `393.3 ms` to `70.9 ms`). However, every retained prefix block occupies physical KV VRAM that cannot serve active decoding sequences. If the cache retains stale or low-hit-rate prefixes on a memory-constrained GPU (like 6 GB), active concurrency drops, forcing request queuing or sequence preemption—meaning prefix caching only pays off when shared prefix length, block hit rate, and prefill share of TTFT justify the reserved KV capacity.

---

## Q: How do you measure prefix cache effectiveness in production, and why is prefix caching a security boundary?
A: **Measurement Plan (vLLM / SGLang / TensorRT-LLM):**
1. **Characterize the workload first:** Measure the distribution of shared prefix lengths, temporal locality across requests, and what percentage of TTFT is actually spent in prompt prefill.
2. **Track engine-level cache metrics:**
   - **vLLM:** `vllm:prefix_cache_hits_total / vllm:prefix_cache_queries_total`, `vllm:gpu_cache_usage_perc`, `vllm:num_preemptions_total`, and p50/p95 `vllm:time_to_first_token_seconds`.
   - **SGLang:** `sglang:cache_hit_rate` and `sglang:num_used_tokens` across RadixAttention tree nodes.
   - **TensorRT-LLM:** `kv_cache_hit_rate` and `num_reused_tokens`.
3. **Run A/B trace replays** (`prefix_cache=off` vs `on`) while sweeping concurrency/memory pressure to ensure higher cache retention does not trigger preemptions or queue spikes.

**Security Boundary ([SECURITY.md](file:///home/shreyash/projects/llm-infra-lab/notes/SECURITY.md)):**
Cached KV tensors depend directly on prompt text. If cache keys hash only token IDs without binding `tenant_id` (plus model revision, quant, and template), Tenant B can hit Tenant A's cached KV blocks. Even without leaking decoded text, the dramatic TTFT gap between a miss and a hit (`393.3 ms` vs `70.9 ms` in Lab 7A) creates an observable **timing side channel** that reveals whether another tenant previously queried a specific document or secret prompt. Multi-tenant engines must scope prefix-cache keys by tenant salt/namespace or disable cross-tenant sharing for sensitive workloads.

---

## Q: Why does acceptance rate depend on the task? (Summarisation vs. Code Completion vs. Extractive) (Lab 7B)
A: Speculative acceptance rate $\alpha$ measures how frequently the draft method's greedy/sampled continuation matches the target model's distribution over the next $K$ tokens:
- **Neural Draft (`Qwen3-0.6B` on `Qwen3-1.7B`):**
  - At $K=2$, acceptance was **69.7%** (`92/132`) on `summarisation`, **62.4%** (`88/141`) on `code_completion`, and **64.5%** (`89/138`) on `extractive_repetitive`.
  - At $K=4$, acceptance dropped to **60.0%** (`summarisation`), **52.5%** (`code_completion`), and **47.5%** (`extractive_repetitive`), and at $K=8$ fell further to **34.9% / 32.0% / 28.6%** because prediction errors compound exponentially across longer draft horizons ($\alpha^K$).
  - On `summarisation`, the target model mostly paraphrases high-probability concepts already present in the input passage, which a small 0.6B model from the same family tracks well. On `code_completion` and `extractive_repetitive`, exact identifier choices, edge-case guards, and formatting tokens cause earlier divergence between 0.6B and 1.7B.
- **N-gram Prompt Lookup (`ngram-simple`, zero extra VRAM):**
  - Acceptance depends entirely on **literal substring repetition** from the prompt/context:
    - `summarisation`: **2.1%** (`1/48`) — abstractive prose rarely copies 6+ token n-grams verbatim (`129.63 tok/s`).
    - `code_completion`: **4.2%** (`2/48`) — mostly novel logic (`130.45 tok/s`).
    - `extractive_repetitive` (JSON-to-Markdown table): **62.5%** (`15/24`) — field names, service IDs, and URLs repeat verbatim from the prompt, boosting decode speed to **139.71 tok/s** (+2.5% over `136.25 tok/s` baseline).

---

## Q: Why does speculative decoding help at low batch size ($C=1$) but often hurt at high batch size ($C=4+$)? (Lab 7B)
A: Speculative decoding is a **memory-bandwidth-for-compute trade**.
- **At $C=1$**, decoding is severely **memory-bandwidth bound**: the GPU streams the entire model weights from VRAM just to compute matrix-vector products for 1 token, leaving Tensor Core FLOPs mostly idle. Verifying $K+1$ candidate tokens in a single batched forward pass exploits those idle FLOPs for almost the same memory-read cost as 1 token.
- **At high batch size ($C=4+$)**, batching already amortizes weight reads across $C$ sequences, pushing the GPU toward **compute saturation** (and exhausting KV VRAM). Adding speculative verification multiplies the tokens evaluated per step by up to $(K+1) \times C$ and adds draft-model execution plus extra draft KV cache.
- **Lab 7B Empirical Proof (`code_completion` at $C=4$):**
  - `baseline_c4`: **289.98 agg tok/s** (`75.72 tok/s/req`), `153.2 ms` TTFT, `2,003 MB` VRAM.
  - `draft_n4_c4`: **147.77 agg tok/s** (`39.76 tok/s/req`, **-49.0%**), `325.7 ms` TTFT (**2.13x slower**), `3,151 MB` VRAM (**+1,148 MB** extra).

---

## Q: Why does speculative decoding not improve prefill? (Lab 7B)
A: Prompt prefill is already **parallel and compute-bound**: all $N_{\text{prompt}}$ tokens are known upfront and processed simultaneously in a single GEMM matrix multiplication. There is no sequential token-by-token dependency to speculate past. Worse, neural speculative decoding **degrades TTFT** because both the target model and the draft model must prefill the prompt (plus draft-model initialization/sampling overhead). In Lab 7B on `code_completion`, TTFT rose from **71.3 ms** (`baseline_c1`) to **118.7 ms** (`draft_n2_c1`), **147.6 ms** (`draft_n4_c1`), and **159.6 ms** (`draft_n8_c1`).

---

## Q: At what acceptance rate does speculative decoding become a net loss for our setup? (Lab 7B)
A: Let $c = \frac{T_{\text{draft}}}{T_{\text{target}}}$ be the ratio of single-token draft latency to single-token target latency, $K$ be the draft length, and $\alpha$ be the per-token acceptance rate. Under the standard model where verifying $K+1$ tokens costs $\approx 1 \times T_{\text{target}}$, the expected accepted tokens per cycle is $\frac{1 - \alpha^{K+1}}{1 - \alpha}$ and cycle cost is $(K \cdot c + 1) \cdot T_{\text{target}}$, giving speedup:
$$\text{Speedup}(K, \alpha) = \frac{\frac{1 - \alpha^{K+1}}{1 - \alpha}}{K \cdot c + 1}$$

For our measured Lab 7B pair on the RTX 3060:
- Standalone `Qwen3-1.7B` ($T_{\text{target}}$): `~138 tok/s` $\approx \mathbf{7.25\text{ ms/tok}}$
- Standalone `Qwen3-0.6B` ($T_{\text{draft}}$): `222.18 tok/s` $\approx \mathbf{4.50\text{ ms/tok}}$
- Cost ratio: $c = \frac{4.50}{7.25} \approx \mathbf{0.621}$

Solving $\text{Speedup}(K, \alpha) = 1$ (ideal lower bound before verification/sampling overhead):
- **At $K=2$:** Cycle cost $= 2(0.621) + 1 = 2.242 \implies 1 + \alpha + \alpha^2 > 2.242 \implies \alpha_{\text{break-even}} \approx \mathbf{72.6\%}$.
- **At $K=4$:** Cycle cost $= 4(0.621) + 1 = 3.484 \implies \sum_{i=0}^{4}\alpha^i > 3.484 \implies \alpha_{\text{break-even}} \approx \mathbf{85.3\%}$.
- **At $K=8$:** Cycle cost $= 8(0.621) + 1 = 5.968 \implies \alpha_{\text{break-even}} > \mathbf{93\%}$.

Because our observed `Qwen3-0.6B` acceptance rates were **62–70%** ($K=2$), **48–60%** ($K=4$), and **29–35%** ($K=8$)—all well below the break-even threshold—`draft-simple` was a **net loss (~50–65% slower)** across every `1.7B + 0.6B` run. By contrast, **`ngram-simple`** has near-zero draft cost ($c \ll 0.05$), dropping its break-even threshold to single digits (~5–15%) and delivering a net win at **62.5%** acceptance on repetitive extraction (`139.71` vs `136.25 tok/s`).
