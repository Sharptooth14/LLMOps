# Week 6: Continuous Batching, Scheduling, and Multi-User Serving

**Phase:** Phase 3 (Multi-User Serving and Production Inference Engines)  
**Deliverables:**
- `benchmarks/concurrency_curve.csv`
- `notes/CANCELLATION.md`
- `notes/phase_3/week6.md`
- `notes/phase_3/answers/week6_answers.md`
- Test Harnesses: `scripts/lab6a_concurrency_test.py`, `scripts/lab6b_cancellation_test.py`

---

## 1. Static vs. Continuous Batching

In traditional deep learning workloads (computer vision, classification, embedding generation), inputs have fixed or predictable shapes, making **static batching** effective. However, generative LLM inference fundamentally breaks static batching assumptions.

### 1.1 Why Static Batching Fails for Generative Inference
1. **Dynamic Generation Lengths:** Different prompts produce outputs varying from a single token (e.g., "Yes") to thousands of tokens. In static batching, all requests in a batch must wait until the slowest/longest sequence finishes generation before new requests can enter.
2. **Padding Waste:** Short sequences must be padded with dummy tokens to match the longest sequence in the batch. These dummy tokens consume compute and memory bandwidth without delivering useful output.
3. **Pipeline Stalls:** During the time between the shortest sequence completing and the longest sequence completing, GPU utilization plummets because most batch slots sit idle.
4. **Catastrophic Latency Under Multi-Tenancy:** New requests must wait in an external queue until the entire previous batch completes, inflating Time To First Token (TTFT).

### 1.2 Continuous (In-Flight) Batching
Continuous batching (introduced by Orca and popularized by vLLM, TensorRT-LLM, and llama.cpp's dynamic slot architecture) shifts scheduling from the **batch level** to the **iteration (token) level**:
- At every single decode step ($t \to t+1$), the scheduler evaluates the status of all active sequences.
- Completed sequences (which hit EOS or max tokens) are evicted immediately from the batch, freeing their memory and slots.
- New requests waiting in the queue can be injected into the running batch on the very next forward pass without waiting for other requests to finish.
- Result: GPU tensor cores and memory bandwidth remain saturated at high aggregate utilization.

```
Static Batching (Slot 1 blocks until Slot 3 finishes):
Slot 1: [Prompt][Gen 1][Gen 2][PAD][PAD][PAD][PAD]... WAITING IDLE
Slot 2: [Prompt][Gen 1][Gen 2][Gen 3][Gen 4][PAD]... WAITING IDLE
Slot 3: [Prompt][Gen 1][Gen 2][Gen 3][Gen 4][Gen 5][Gen 6] -> Complete!

Continuous Batching (Slot 1 finishes -> Slot 4 injected immediately):
Slot 1: [Prompt A][Gen A1][Gen A2] -> [Prompt D][Gen D1][Gen D2]
Slot 2: [Prompt B][Gen B1][Gen B2][Gen B3][Gen B4] -> Complete
Slot 3: [Prompt C][Gen C1][Gen C2][Gen C3][Gen C4][Gen C5]...
```

---

## 2. Scheduler Fairness and Chunked Prefill

### 2.1 The Prefill vs. Decode Contention Problem
LLM inference consists of two fundamentally distinct phases:
- **Prefill (Prompt Processing):** Compute-bound. Operates on $N$ prompt tokens simultaneously using GEMM (General Matrix Multiply). Maximizes arithmetic intensity and achieves high TFLOP/s.
- **Decode (Token Generation):** Memory-bandwidth bound. Generates one token at a time using GEMV (General Matrix-Vector Multiply). Arithmetic intensity is low because full model weights must be loaded from memory to compute a single token per sequence.

When a long prompt arrives (e.g., a 4,000-token RAG context or system prompt), standard non-chunked schedulers process the entire prompt in a single execution step. During this prefill, the GPU is compute-saturated for 200–500 ms. All ongoing decode streams are completely paused, resulting in severe inter-token latency (ITL) jitter and perceived user freezing.

### 2.2 Chunked Prefill Mechanics
To guarantee scheduler fairness and protect decode latency:
- The scheduler splits incoming prompt prefills into discrete micro-chunks bounded by a maximum physical batch size (e.g., `-ub / --ubatch-size 512` in llama.cpp, or `max_num_batched_tokens` in vLLM).
- In each forward pass, the scheduler combines:
  1. One token per active decoding sequence (latency-critical).
  2. One micro-chunk (e.g., 512 tokens) of prompt prefill.
- By capping the prefill chunk size, the forward pass latency remains bounded (e.g., <30 ms), preserving smooth streaming for existing clients while making steady progress on new requests.

### 2.3 Scheduler Fairness Policies
- **FCFS (First-Come, First-Served):** Simplest policy, but vulnerable to head-of-line blocking if large requests monopolize context slots.
- **Fair-Share Scheduling:** Balances token generation allocations across tenants or client IDs to prevent single-tenant starvation.
- **Short-Request Prioritization:** Prefills short prompts first to minimize mean system queue time.

---

## 3. Context and Slots in llama.cpp

### 3.1 Static Slots Architecture
In `llama-server`, multi-sequence serving is managed through parallel **slots** (`-np / --parallel N`):
- When started with `--ctx-size <C>` and `-np <N>`, `llama-server` divides the total context memory equally across slots:
  $$\text{Slot Context} = \frac{C}{N}$$
  *(e.g., `--ctx-size 8192` with `-np 4` allocates exactly 2,048 tokens per slot).*
- Each slot acts as an independent execution context with its own KV cache memory range and task state (`is_processing`, `task_id`, `n_prompt_tokens`, `n_past`).
- In static mode (`--no-kv-unified`), slot context budgets are hard limits. If a single request requires 3,000 tokens in a 2,048-token slot, the engine returns a context exhaustion error or truncates.

### 3.2 Unified KV Pool (`-kvu / --kv-unified`)
When unified KV is enabled:
- The KV buffer is treated as a shared dynamic memory pool rather than static fixed partitions.
- Slots dynamically allocate KV blocks from the pool as generation progresses.
- Enables asymmetric sequences (e.g., one 6,000-token sequence and three 500-token sequences sharing an 8,192-token pool).

### 3.3 Slot Prompt Similarity and Reuse (`-sps`)
- `llama-server` implements prompt caching at the slot level.
- When an incoming request arrives, the server checks the similarity of the incoming prompt against cached prompts in existing slots (`--slot-prompt-similarity`, default 0.10).
- If a match is found and the slot is idle, the server assigns the request to that slot and reuses cached KV tokens, eliminating prefill compute and slashing TTFT.

---

## 4. Admission Control & Engine Saturation (Lab 6A)

### 4.1 Saturation Mechanics
When concurrent request volume exceeds available engine slots ($C > N_{\text{slots}}$), the admission controller must govern excess requests:
- **Queueing (`requests_deferred`):** Excess requests are held in memory in a FIFO task queue. When an active slot finishes, the next queued request is assigned.
- **Rejection (HTTP 429 / 503):** Fast-failing requests when queue depth exceeds safety limits to prevent memory exhaustion.
- **Preemption:** Pausing low-priority sequences or offloading KV state to make room for high-priority requests.

### 4.2 Empirical Concurrency Benchmark Results (Lab 6A)
Conducted against `llama-server` with `qwen3:1.7b` (Q4_K_M, 4 slots, 8192 total context, Q8_0 KV cache) across concurrencies 1, 2, 4, 8:

| Concurrency ($C$) | Reqs | Duration (s) | Aggregate TPS (tok/s) | Avg TTFT (ms) | p95 TTFT (ms) | Avg E2E (ms) | Avg Decode TPS (tok/s/req) | Avg Queue Depth | Peak VRAM (MB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 4 | 3.19 | **123.0** | 97.4 | 187.8 | 785.1 | 142.6 | 0.0 | 2,003.0 |
| **2** | 6 | 2.72 | **215.8** | 83.9 | 94.8 | 901.0 | 119.9 | 0.0 | 2,003.0 |
| **4** | 8 | 2.93 | **268.0** | 218.9 | 292.9 | 1,449.3 | 79.7 | 0.0 | 2,005.0 |
| **8** | 16 | 5.67 | **276.6** | **1,231.5** | **1,659.7** | **2,482.3** | 78.4 | **2.6** (max 4) | 2,005.0 |

```
Aggregate Throughput (tok/s) vs. Concurrency:
 300 |                                    +-- C=8 (276.6 tok/s - Plateau)
     |                             +------+-- C=4 (268.0 tok/s - Saturated)
 200 |                      +------+
     |               +------+-- C=2 (215.8 tok/s - Linear scaling)
 100 |        +------+-- C=1 (123.0 tok/s - Baseline)
   0 +--------+------+------+------+
             C=1    C=2    C=4    C=8
```

```
Average TTFT (ms) vs. Concurrency:
1400 |                                            +-- C=8 (1231.5 ms - Queue Spike!)
1200 |                                            |
1000 |                                            |
 800 |                                            |
 600 |                                            |
 400 |                                            |
 200 |        +--------------+-------------+------+-- C=4 (218.9 ms)
   0 +--------+--------------+-------------+
             C=1 (97ms)     C=2 (84ms)    C=4
```

### 4.3 Analysis of Empirical Findings
1. **Under-Saturation Scaling ($C=1 \to C=2$):**
   - Throughput scales from 123.0 to 215.8 tok/s (+75.4%). Because decoding a single token at C=1 underutilizes memory bandwidth and compute cores, batching two sequences decodes two tokens per memory sweep with almost zero TTFT penalty (83.9 ms vs 97.4 ms).
2. **Exact Saturation ($C=4$):**
   - At $C=4$, all 4 engine slots are concurrently active. Aggregate throughput reaches 268.0 tok/s (+117.9% over single-user baseline).
   - Individual decode TPS per request drops from ~143 to ~80 tok/s, reflecting GPU compute and memory bandwidth sharing across all 4 slots.
3. **Over-Saturation & Queue Latency Explosion ($C=8$):**
   - At $C=8$, aggregate throughput plateaus at 276.6 tok/s (a mere 3% increase over C=4). The engine's hardware compute/slot capacity is fully saturated.
   - TTFT balloons from 218.9 ms to **1,231.5 ms (p95: 1,659.7 ms)**—a **5.6x degradation**.
   - Average queue depth rises to 2.6 with a peak of 4. Half the requests are forced to wait in the admission queue for active slots to complete their generation before beginning prompt prefill.
4. **VRAM Footprint Stability:**
   - VRAM remained virtually flat (2,003 MB to 2,005 MB). Static slot partitioning pre-allocates KV memory at server boot, preventing memory fragmentation and ensuring complete immunity to out-of-memory (OOM) crashes under high request bursts.

---

## 5. Cancellation Behavior and Capacity Protection (Lab 6B)

### 5.1 The Danger of Abandoned Work
Client disconnection during generation is an inevitable operational reality. If an engine fails to detect client cancellation, the slot remains locked and continues decoding unwanted tokens, robbing GPU capacity from incoming requests.

### 5.2 Empirical Cancellation Findings
Conducted against `llama-server` requesting `max_tokens=300`:

| Test Case | Interaction Flow | Client Received | Generated | Wasted | Slot Latency | Early Abort? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Direct Streaming** | Client drops SSE stream | 15 tok | 19 tok | 4 tok | 375 ms | **YES** |
| **Direct Non-Streaming** | Client drops TCP after 150ms | 0 tok | 300 tok | 300 tok | 2,081 ms | **NO** |
| **Propagating Proxy** | Client drops -> Proxy drops upstream | 15 tok | 19 tok | 4 tok | 347 ms | **YES** |
| **Buffering Proxy** | Client drops -> Proxy keeps reading | 15 tok | 300 tok | 285 tok | 2,059 ms | **NO** |

### 5.3 Diagnostic Takeaways
- **Socket Write Triggers Cancellation:** `llama-server` aborts cleanly on SSE chunk write failures (`SIGPIPE`/`EPIPE`).
- **Non-Streaming Silent Failure:** Non-streaming inference executes without socket writes, making the engine blind to TCP disconnects until the full response is ready. 100% of compute was wasted.
- **Proxy Invalidation:** Reverse proxies must have response buffering disabled and client abort propagation enabled (see `notes/CANCELLATION.md` for Nginx and Envoy runbooks).

---

## 6. Summary of Deliverables

1. **`benchmarks/concurrency_curve.csv`:** Complete per-request and per-concurrency dataset recording TTFT, E2E, Decode TPS, Aggregate TPS, Queue Depth, and VRAM utilization across concurrencies 1, 2, 4, 8.
2. **`notes/CANCELLATION.md`:** Production runbook detailing failure modes, root cause mechanics, Nginx/Envoy configurations, and incident response checklists.
3. **`scripts/lab6a_concurrency_test.py`:** Automated concurrency benchmark harness.
4. **`scripts/lab6b_cancellation_test.py`:** Automated cancellation and proxy behavior test harness.
5. **`notes/phase_3/answers/week6_answers.md`:** Comprehensive architectural Q&A.
