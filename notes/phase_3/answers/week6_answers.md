# Week 6 Answers: Continuous Batching, Scheduling, and Multi-User Serving

## Q: Why does static batching fail for generative LLM workloads, and how does continuous (in-flight) batching solve this problem?
A: Static batching fails for generative LLMs due to three fundamental characteristics of autoregressive generation:
1. **Variable Output Lengths:** Different prompts produce outputs with wildly differing token lengths (e.g., 5 tokens vs. 800 tokens). In static batching, all sequences in a batch must wait until the single longest sequence finishes before the next batch can be scheduled.
2. **Padding Overhead & Wasted Bandwidth:** Shorter sequences must be padded with dummy tokens to maintain rectangular tensor dimensions. These padding tokens waste matrix multiplication compute and memory bandwidth reading model weights.
3. **Pipeline Stalls & Low Hardware Utilization:** Once short sequences terminate, their batch positions sit completely idle while the GPU continues running the remaining long sequence, dropping hardware utilization to single-user levels.
4. **Severe Latency Spikes:** Incoming requests must wait in an external queue until the entire current batch completes, causing massive TTFT degradation.

**Continuous (in-flight) batching** resolves this by operating at the **iteration level** rather than the request level. At each decode step ($t \to t+1$):
- Sequences that hit an End-Of-Sequence (EOS) token or length limit are immediately evicted.
- Their memory and slot allocations are freed instantly.
- Pending requests from the admission queue are injected into the batch on the very next token iteration.
- Result: GPU tensor cores and memory bandwidth maintain near-100% sustained utilization, dramatically increasing aggregate throughput while keeping TTFT low.

---

## Q: What is the prefill-blocking problem, and how does chunked prefill achieve scheduler fairness?
A: LLM inference involves two distinct operational regimes:
- **Prefill (Prompt Processing):** Compute-bound. Operates on all prompt tokens simultaneously using General Matrix Multiply (GEMM) kernels, achieving high arithmetic intensity and high FLOPS utilization.
- **Decode (Token Generation):** Memory-bandwidth bound. Generates one token at a time using General Matrix-Vector (GEMV) kernels, constrained by how fast weights and KV cache can be read from VRAM.

**The Prefill-Blocking Problem:**  
When a user submits a long prompt (e.g., 4,000 tokens for RAG or multi-turn chat), standard inference engines schedule the entire prefill in a single massive forward pass. This execution can occupy the GPU for 200–500 ms. During this entire interval, **all active decoding streams are completely blocked**. Users experiencing streaming output observe sudden stuttering or several hundred milliseconds of inter-token latency (ITL) freeze.

**Chunked Prefill Solution:**  
Chunked prefill splits large prompts into smaller micro-chunks bounded by a physical batch budget (e.g., `-ub 512` in llama.cpp or `max_num_batched_tokens` in vLLM). In each forward execution step, the scheduler schedules:
1. One decode token for each active sequence (preserving smooth, predictable ITL).
2. One micro-chunk (e.g., 512 tokens) of prompt prefill.

By bounding the maximum prompt tokens evaluated per step, forward pass latency stays under ~20–30 ms. Active streams decode continuously with negligible jitter, while new requests make steady, incremental progress toward completing their prefill phase.

---

## Q: How does llama.cpp allocate and manage context and parallel slots, and what happens when budgets are exceeded?
A: In `llama-server`, concurrency is implemented using parallel **slots** (`-np / --parallel N`):
1. **Static Slot Partitioning:** When configured with `--ctx-size C` and `-np N` (and without `--kv-unified`), the server partitions the total context buffer evenly across slots:
   $$\text{Context Per Slot} = \frac{C}{N}$$
   For example, `--ctx-size 8192` with `-np 4` allocates exactly 2,048 tokens per slot.
2. **Context Budget Exhaustion:**
   - If a request's prompt plus `max_tokens` exceeds the slot's allocated context (e.g., 2,500 tokens in a 2,048 slot), the engine rejects the request with an error or truncates the prompt/context depending on `--n-predict` and truncation settings.
3. **Unified KV Cache (`-kvu / --kv-unified`):**
   - When unified KV is enabled, slots share a common dynamic memory pool. One slot can expand to 6,000 tokens while three others consume only 500 tokens each, provided the aggregate pool is not exhausted.
4. **Slot Assignment & Prompt Similarity (`-sps`):**
   - The engine maintains slot affinity and prompt caching. When a new request arrives, it checks if the prompt matches a previously loaded context in an idle slot (governed by `--slot-prompt-similarity`, default 0.10). If a match occurs, the cached KV state is retained, bypassing prefill computation and slashing TTFT.
   - If all slots are busy, incoming requests are deferred to an internal FIFO queue (`llamacpp:requests_deferred`) until a slot is released.

---

## Q: How does concurrency impact throughput, TTFT, and queue depth under engine saturation? (Lab 6A)
A: In our empirical benchmarks on `llama-server` (Qwen3-1.7B, 4 slots, 8192 context, Q8_0 KV cache), testing concurrencies 1, 2, 4, and 8 demonstrated three distinct operating phases:

1. **Under-Saturation ($C=1 \to C=2$): Linear Throughput Scaling**
   - **Throughput:** Rose from **123.0 tok/s** at C=1 to **215.8 tok/s** at C=2 (+75.4% increase).
   - **TTFT & E2E:** Remained nearly identical (Avg TTFT: 97.4 ms at C=1 vs. 83.9 ms at C=2).
   - **Queue Depth:** Remained 0.
   - **Reason:** Generative decode is memory-bandwidth bound. Evaluating two sequences simultaneously amortizes the memory bandwidth cost of loading the model weights from VRAM across two tokens per step instead of one.

2. **Exact Saturation ($C=4$): Optimal Hardware Utilization**
   - **Throughput:** Reached **268.0 tok/s** (+117.9% over single-user baseline).
   - **Slot Utilization:** 100% (all 4 slots busy).
   - **Decode TPS per Request:** Reduced from ~143 tok/s to ~80 tok/s, reflecting shared GPU execution resources across 4 active slots.
   - **TTFT:** Modestly increased to 218.9 ms due to simultaneous prefill contention on arrival.
   - **Queue Depth:** 0 (no queuing).

3. **Over-Saturation ($C=8$): Throughput Plateau and Queue Explosion**
   - **Throughput:** Plateaued at **276.6 tok/s** (only +3% over C=4). The engine's hardware slots and compute capacity were fully saturated.
   - **TTFT:** Skyrocketed from 218.9 ms to **1,231.5 ms (p95: 1,659.7 ms)**—a **5.6x latency degradation**.
   - **Queue Depth:** Rose to an average of **2.6** (peak of **4.0**).
   - **Reason:** With only 4 hardware slots, 4 requests executed immediately while the other 4 sat in the admission queue. The queued requests incurred an unavoidable ~1.2-second wait before ever beginning prompt evaluation.
   - **VRAM Stability:** VRAM remained pinned at 2,005 MB across all concurrencies because static slot memory was pre-allocated at boot, preventing out-of-memory errors under load bursts.

---

## Q: What happens when a client disconnects mid-generation, and why do non-streaming requests and buffering proxies leak GPU capacity? (Lab 6B)
A: When a client terminates a connection mid-generation (e.g., closing a browser or canceling a prompt):
1. **Direct Streaming Disconnect (Safe):**
   - In streaming mode (SSE), the engine writes chunked HTTP payloads back to the client socket after each generated token.
   - When the client closes its connection, the engine's next `write()` call encounters `EPIPE` / `SIGPIPE` / `ECONNRESET`.
   - In Lab 6B, `llama-server` detected this write error within **375 ms**, logged `cancel task`, freed the slot, and generated only **4 wasted tokens** out of a requested 300.
2. **Direct Non-Streaming Disconnect (Capacity Leakage Blind Spot):**
   - In non-streaming mode, the engine reads the request and enters a continuous C++ compute loop. It does not attempt to write to the socket until all tokens have finished generating.
   - Because standard engines do not poll the socket file descriptor for `POLLHUP` or `recv(MSG_PEEK)` during inference, the engine was completely oblivious to the client's disconnect.
   - In Lab 6B, the client disconnected after 150 ms, but the engine ran for **2,081 ms** and generated all **300 tokens** (100% wasted work!), keeping the GPU slot blocked for other users.
3. **The Proxy Decoupling Problem:**
   - In a production environment with reverse proxies (Nginx, Envoy, API Gateways), if the proxy buffers responses or fails to propagate socket resets upstream:
   - When the downstream client disconnects, the proxy keeps the upstream connection to `llama-server` open.
   - In our proxy benchmark, a buffering proxy caused the engine to generate all **300 tokens** (wasting **285 tokens** and **2,058 ms** of GPU slot time).
   - Conversely, a properly configured propagating proxy closed the upstream socket immediately upon client drop, allowing `llama-server` to abort within **346 ms** (wasting only 4 tokens).

---

## Q: How should admission control be designed in production inference serving to balance latency, throughput, and fairness?
A: A robust production admission controller must enforce three tiers of protection:
1. **Queue Length & Time-in-Queue Budgets:**
   - Bounding queue depth prevents unbounded memory growth and guarantees that requests exceeding a latency threshold (e.g., 2,000 ms) are rejected early with HTTP 429 (Too Many Requests) or HTTP 503 (Service Unavailable) rather than waiting in vain.
2. **Client Timeout Synchronization:**
   - Upstream client timeouts (e.g., in web applications or API SDKs) should be propagated via headers (e.g., `Request-Timeout` or gRPC deadlines). If a request has already spent 80% of its client deadline waiting in the admission queue, the engine should drop it before spending expensive GPU prefill compute on it.
3. **Tenant & Priority Quotas:**
   - In multi-tenant environments, admission control must prevent a single batch user from starving interactive conversational users. Separate priority queues with dedicated slot reservations ensure interactive users maintain low TTFT even during bulk batch runs.
4. **Fast Cancellation Propagation:**
   - All ingress gateways must have response buffering disabled (`proxy_buffering off`) and abort propagation enabled (`proxy_ignore_client_abort off`) so that abandoned requests immediately release hardware slots.
