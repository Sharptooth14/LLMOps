# Week 8: vLLM, Engine Comparison and Structured Output

**Phase:** Phase 3 (Multi-User Serving and Production Inference Engines)
**Status:** Lab 8A ✅ done · Lab 8B ✅ core runs done (cap experiment pending) · Lab 8C ⏳ not started

**Environment:** vLLM 0.34.0 · torch 2.14.0+cu130 · Python 3.12.14 (`~/venvs/vllm`) · RTX 3060 **Laptop** 6 GB, compute capability **(8, 6)** (Ampere) · WSL2

**Logs (raw evidence):**
- [week8_lab8a_run1.log](file:///home/shreyash/projects/llm-infra-lab/logs/week8_lab8a_run1.log): first start, eager mode
- [week8_lab8a_run2.log](file:///home/shreyash/projects/llm-infra-lab/logs/week8_lab8a_run2.log): restart, eager mode (cold-start check)
- [week8_run2_vram.csv](file:///home/shreyash/projects/llm-infra-lab/logs/week8_run2_vram.csv): VRAM sampled every 500 ms during the run-2 startup
- [week8_lab8a_run3_cudagraph.log](file:///home/shreyash/projects/llm-infra-lab/logs/week8_lab8a_run3_cudagraph.log): CUDA graphs + torch.compile (no `--enforce-eager`)

**Deliverables (pending):**
- `notes/ENGINE_CAPABILITY_MATRIX.md`
- `notes/INFERENCE_ENGINE_DECISION_RECORD.md` (ADR)
- [engine_comparison.csv](file:///home/shreyash/projects/llm-infra-lab/benchmarks/engine_comparison.csv) (Lab 8B) ✅
- `benchmarks/structured_output.csv` (Lab 8C)
- `notes/phase_3/answers/week8_answers.md`

---

## 1. Concepts: how vLLM is built

### 1.1 Process architecture (separate processes, unlike llama.cpp's single one)

```text
HTTP client
   │
   ▼
APIServer process   ← FastAPI. Tokenizes/detokenizes, applies the chat template, streams output. Runs on CPU.
   │  (message queue)
   ▼
EngineCore process  ← loop of steps. Each step:
   │                   1. Scheduler picks requests and a token budget for each
   │                   2. KV cache manager hands out blocks
   │                   3. Model runner does ONE forward pass
   ▼
GPU worker          ← weights, attention kernels, KV cache
```

- **Why split it:** CPU work in Python (tokenizing, HTTP, streaming) would otherwise stall the GPU loop. In the logs this shows up as `(APIServer pid=…)` and `(EngineCore pid=…)` prefixes.
- **One step = one forward pass**, with a token budget of `--max-num-batched-tokens`. That budget is filled with 1 decode token per running request plus chunks of new prompts. **Chunked prefill is built into how vLLM schedules** (Week 6).

### 1.2 How vLLM budgets memory: it works backwards from what's left over

llama.cpp sizes its KV cache from what you ask for (`ctx-size × parallel`). vLLM does the reverse:

```text
budget = gpu_memory_utilization × TOTAL GPU memory          (0.75 × 6 GiB = 4.5 GiB)
1. load weights                          → measure
2. dummy forward pass at the max batch    → measure peak activations
3. KV cache = budget − weights − activations − CUDA graphs − overhead
4. split the KV cache into fixed-size blocks (PagedAttention, Week 7)
```

Consequences:
- `gpu-memory-utilization` is a fraction of **total** memory, not free memory. On WSL, Windows already uses some VRAM, so 0.9+ can fail at startup.
- `max-model-len` **does not size** the KV cache. It is only checked ("can one full-length request fit?"). All leftover memory becomes one shared pool of KV blocks.

---

## 2. Lab 8A predictions: KV-cache maths

### 2.1 Model configs (read from `config.json` via `hf_hub_download`)

| | Qwen2.5-1.5B-Instruct-AWQ (Model B) | Qwen3-1.7B (Model A) |
|---|---|---|
| hidden_size | 1536 | 2048 |
| attention heads | 12 | 16 |
| **KV heads** | **2** (GQA group = 6) | **8** (GQA group = 2) |
| head_dim | not set, so 1536 / 12 = **128** | **128** (explicit) |
| layers | 28 | 28 |
| max_position_embeddings | 32,768 | 40,960 |
| sliding window | `sliding_window=32768` but **`use_sliding_window=False`** → KV grows linearly with context | none |
| weights | AWQ 4-bit, group 128, zero-point (weights only) | bf16 |

**Rules learned:**
- `head_dim = hidden_size / num_attention_heads`, **unless `config.json` sets `head_dim` explicitly**. Gemma-2-9B is a counter-example: 3584 / 16 = 224, but its config says 256. Always prefer the explicit value.
- K/V heads have the same head_dim as query heads. GQA reduces the **number** of KV heads, not their size.
- A config value being present doesn't mean it's enabled (`sliding_window` is set but unused).
- AWQ `quantization_config` applies to **weights only**. The KV cache stays fp16 (2 bytes per value) unless `--kv-cache-dtype` changes it.

### 2.2 My predictions

**KV bytes per token:**
```text
KV_bytes = layers × 2 (K,V) × kv_heads × head_dim × bytes
         = 28 × 2 × 2 × 128 × 2
         = 28,672 bytes = 28 KiB per token
```

**Tokens in ~2.4 GiB of KV:**
```text
2.4 GiB = 2.4 × 1,073,741,824 = 2,576,980,378 bytes
tokens  = 2,576,980,378 ÷ 28,672 ≈ 89,878
blocks (assumed 16 tokens/block) = 2,576,980,378 ÷ 458,752 ≈ 5,617 blocks → 89,872 usable tokens
```
vLLM allocates whole blocks only, so token capacity is always a multiple of the block size.

**Max concurrency at `max-model-len 2048`:**
```text
one full request = 2,048 × 28 KiB = 56 MiB
concurrency      = 89,878 ÷ 2,048 ≈ 43.9×
```
But `--max-num-seqs 2` means the **scheduler** runs only 2 at a time. **KV memory isn't the limiting factor here; the sequence cap is.** About 95% of the KV pool sits idle under this config.

**GQA comparison (Model A vs Model B):**
```text
Qwen3-1.7B:   28 × 2 × 8 × 128 × 2 = 114,688 B = 112 KiB/token
Qwen2.5-1.5B: 28 × 2 × 2 × 128 × 2 =  28,672 B =  28 KiB/token   → 4× smaller (75% saving)
```
Layers, head_dim and dtype are identical, so the ratio is exactly the KV-head ratio (8 / 2).

| | Per token | One 2K request | Tokens in 2.4 GiB | 2K requests that fit |
|---|---|---|---|---|
| Qwen2.5-1.5B (2 KV heads) | 28 KiB | 56 MiB | ~89,900 | ~44 |
| Qwen3-1.7B (8 KV heads) | 112 KiB | 224 MiB | ~22,500 | ~11 |

**GQA's operational payoff:** roughly 4× more concurrent users from the same VRAM, at similar parameter count. The cost is possibly slightly lower quality, which was decided when the model was trained, not at deploy time.

### 2.3 Prediction vs reality (run 1 log)

| | Predicted | vLLM log | Verdict |
|---|---|---|---|
| KV bytes/token | 28,672 B | 2.41 GiB ÷ 90,112 tok ≈ 28.7 KB | ✅ formula confirmed |
| KV tokens | ~89,878 (for 2.4 GiB) | **90,112** (for 2.41 GiB) | ✅ |
| Max concurrency @2K | ~43.9× | **44.00×** | ✅ |
| Blocks | 5,617 × 16 tok | **1,408 blocks** | ❌ wrong assumption |

**Block size was 64, not 16:** `90,112 ÷ 1,408 = 64 tokens/block`. Check: `64 × 28 KiB = 1.75 MiB/block`, and `1,408 × 1.75 MiB = 2.41 GiB` ✅.
- `--help` showed `--block-size default: None`, so it's chosen at startup. The log shows `Using LBNHC KV cache layout`; the attention backend/layout is the likely reason, but this is **unverified**.
- **Why block size matters:** bigger blocks mean less bookkeeping but more waste. A partial last block wastes on average half a block per sequence (~32 tokens at 64, ~8 at 16). Prefix caching also only reuses **whole** blocks (see §5).

---

## 3. Lab 8A: vLLM on 6 GB (startup log analysis, run 1)

**Command:**
```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct-AWQ \
  --host 127.0.0.1 --port 8000 --dtype half \
  --max-model-len 2048 --gpu-memory-utilization 0.75 \
  --max-num-seqs 2 --max-num-batched-tokens 1024 --enforce-eager
```

### 3.1 Memory budget (log line 49)

```text
Free on startup:            4.95 / 6.0 GiB
Budget:                     0.75 × 6.0 = 4.50 GiB
 − weights + non-torch      1.13 GiB
 − peak activation          0.06 GiB
 − CUDA graph memory        0.00 GiB   (--enforce-eager)
 = "Available KV cache"     3.31 GiB   ✅ arithmetic checks out
Actually allocated:         1,408 blocks = 2.41 GiB   (rest kept as activation/allocator reserve)
```

**Lesson:** "Available KV cache memory" is **not** the real pool. In this version KV is committed gradually (`0.05 GiB committed … Extended KV cache to 1408 blocks`). **Read the final block-count line.**

**Weights = 1.1 GiB for a "1.5B 4-bit" model:** the naive estimate is 1.5B × 0.5 B ≈ 0.7 GiB. The difference is mostly the **unquantized embedding table**, `151,936 × 1,536 × 2 B ≈ 0.43 GiB`, plus per-group scales and zero-points.

### 3.2 Values vLLM resolved that I didn't set (line 10 vs line 24)

| Resolved value | Why it matters |
|---|---|
| `enable_prefix_caching=True` | `--help` said `None` → **resolved to ON**. Repeated benchmark prompts will hit the cache. |
| `Chunked prefill is enabled with max_num_batched_tokens=1024` | A prompt longer than 1,024 tokens is prefilled over several steps. |
| `kv_cache_dtype=auto` | = fp16, so 2 bytes/value was correct. |
| `quantization=auto_awq` | The format is AWQ; the kernel is decided separately (§3.3). |
| `revision=main` | ⚠️ **Not pinned.** An upstream repo change silently changes the weights (Week 9 supply chain). |
| `seed=0` | Only matters when sampling is random. |
| **Line 63:** `generation_config.json` overrides: `temperature 0.7, top_k 20, top_p 0.8, repetition_penalty 1.1` | ⚠️ **Benchmark trap.** Requests without explicit sampling use the *model's* defaults, not greedy decoding, and llama.cpp's defaults differ. **Always send `temperature: 0`**, or start with `--generation-config vllm`. |

### 3.3 Kernel selection: format support ≠ kernel support

```text
Using MarlinLinearKernel for AutoAWQMarlinLinearMethod
Using FLASH_ATTN attention backend … Using FlashAttention version 2
```
- **Marlin** is a fast W4A16 kernel and needs compute capability ≥ 8.0. My GPU is (8, 6), so vLLM upgraded AWQ to Marlin. An older card (e.g. 7.5) would run the same AWQ file on a slower path.
- **FlashAttention 2, not 3**: FA3 needs Hopper (9.0).
- **No FP8 hardware** on 8.6 (needs 8.9+).
- Tuning hint from the log, untested: `VLLM_MARLIN_USE_ATOMIC_ADD=1`.

### 3.4 WSL-specific observations
- `Pinned host memory is not available on this platform` → host-to-device copies use pageable memory, which is slower. This affects weight loading and any KV offload to CPU.
- `Reducing Torch threads from 3 to 1`: the EngineCore deliberately avoids competing with the APIServer for CPU.
- `nvidia-smi` under WSL reports `memory.used = 0` at idle while ~150 MiB is actually unavailable.

---

## 4. Inspecting the running server

### 4.1 VRAM

`nvidia-smi`: **3,787 MiB used** (3.70 GiB).

**Mistake I made:** adding *CUDA context (~1.05) + weights/non-torch (1.13) + KV (2.41) + activation reserve (0.37) ≈ 4.96 GiB*. That **double-counts**, because "non-torch" memory already *is* the CUDA context and library workspaces. **Log categories overlap, so work out what each one includes before adding them.** The measured breakdown is in §6.2.

### 4.2 `/v1/models`
`max_model_len: 2048`. The server enforces **my** limit, not the model's 32,768. Requests longer than that are **rejected (HTTP 400)**, not truncated.

### 4.3 `/tokenize`: the hidden system prompt (Week 1C again)

| Tokenized as | Tokens |
|---|---|
| raw `prompt` "Explain KV caching in 100 words." | **11** |
| same text as a chat `messages` entry | **40** |

`/detokenize` showed what was actually sent:
```text
<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n   ← 21 tokens, INSERTED BY TEMPLATE
<|im_start|>user\nExplain KV caching in 100 words.<|im_end|>\n                                         ← 16 tokens
<|im_start|>assistant\n                                                                                ← 3 tokens (generation prompt)
```
- Qwen2.5's template **adds a default system prompt when none is sent**. When I sent my own system message the prompt was 22 tokens, with no default added.
- Token IDs: `151644` = `<|im_start|>`, `151645` = `<|im_end|>`, `198` = `\n`.
- `"100"` → 4 tokens (space, 1, 0, 0). Qwen splits numbers into single digits, so number-heavy text costs more.
- **Lab 8B implication:** two engines can send different token sequences for the same JSON request. **Compare `prompt_tokens` across engines.**

### 4.4 Chat completion (`temperature: 0`, `max_tokens: 128`)
- `prompt_tokens: 40` ✅ matches `/tokenize`; `completion_tokens: 127`; `finish_reason: stop`.
- **Quality failure:** the model explained "KV caching" as a **key-value store / Redis-style cache**, not the transformer KV cache. HTTP 200, clean stop, good latency, and **wrong for my domain**. No serving metric catches this; it needs quality evaluation (Weeks 4, 11).

### 4.5 `/metrics`: what vLLM exposes beyond llama.cpp

| Metric | Concept (week) |
|---|---|
| `request_queue_time_seconds` | queue time measured separately from inference (3, 6) |
| `request_prefill_time_seconds` / `request_decode_time_seconds` | prefill vs decode split server-side (1) |
| `time_to_first_token_seconds`, `inter_token_latency_seconds` | TTFT and ITL as histograms → p50/p95 (3) |
| `num_requests_running` / `num_requests_waiting` | Little's Law: in service vs queued (3) |
| `kv_cache_usage_perc` | KV pressure → admission control / autoscaling signal (2, 14) |
| `num_preemptions_total` | KV ran out → request evicted and recomputed (7) |
| `prefix_cache_queries_total` / `prefix_cache_hits_total` | hit rate, **counted in tokens** (7) |
| `admission_rejections_total` | **bounded queue** with rejection reasons (6) |
| `iteration_tokens_total` | tokens per engine step = continuous batching made visible (6) |
| `estimated_flops_per_gpu` / `estimated_read_bytes_per_gpu` | live utilization against the hardware roofline (3) |

Biggest gain over llama.cpp: **queue time is separated from processing time** on the server side.

---

## 5. Experiment: prefix caching with 64-token blocks

Same request sent twice, with prefix caching on. Counters are cumulative, so the table shows differences.

| Request | prompt_tokens | queries Δ | hits Δ |
|---|---|---|---|
| short #1 | 22 | +22 | 0 |
| short #2 (identical) | 22 | +22 | **0** |
| long #1 | 217 | +217 | 0 (cold) |
| long #2 (identical) | 217 | +217 | **192** |

**Why the short prompt never hits:** the cache works on **full blocks only**. Each full block is identified by a hash of its tokens chained with the previous block's hash, which is what makes it a *prefix* match. A 22-token prompt is a single partial block, so nothing is ever stored or matched.

**Long prompt:** `217 = [64][64][64][25 partial]` → `floor(217/64) × 64 = 192` cached; the last 25 tokens are recomputed every time. Hit rate 88%.

**The general rule (stricter than "short prompts don't cache"):**
> Only the part of the shared prefix that fills complete blocks can be reused.

Example: a 50-token shared system prompt plus a different 100-token user message on each request:
```text
block 1: [50 shared + 14 user-specific]  → hash differs per user → MISS
block 2+: chained from block 1           → MISS
```
**Zero hits, ever**, even though the total prompt is long.

Fixes:
1. A smaller `--block-size` (16 → 48 of the 50 tokens reusable), at the cost of more bookkeeping and possibly slower kernels.
2. **Prompt layout for cache hits:** stable content first (system prompt, tools, policies), per-user content last.
3. Ask whether it's worth it: 50 tokens of prefill takes a few ms. Caching pays off when the shared prefix is hundreds or thousands of tokens (RAG context, tool schemas).

**Open prediction:** a prompt of exactly 192 tokens (3 full blocks) sent twice: will it get 192 hits? (The model must run at least the last prompt token to produce logits, so I expect fewer.) To test with `--block-size 16`.

---

## 6. Cold start and the VRAM timeline (run 2, same command restarted)

### 6.1 Cold start: prediction vs result

**Prediction:** `init engine` ≈ 81.64 − ~79 (cached JIT compile) ≈ **3 s**.

| Phase | Run 1 | Run 2 |
|---|---|---|
| `Loading weights took` | 2.04 s | 1.98 s |
| `Model loading took` (includes the above) | 7.22 s | 7.09 s |
| `init engine` (profile + KV + warmup; **starts after** model load) | **81.64 s** | **3.15 s** ✅ |
| process start → ready | ~120 s | **~40 s** |

**Note on how the timers nest:** `Initializing model` (1.4 s) and `Loading weights` (~2 s) are **inside** `Model loading` (7.2 s), so they must not be added together. `init engine` starts after model loading finishes.

Findings:
1. **The FlashInfer JIT cache worked.** Run 1 spent ~79 s compiling a sampling kernel (`flashinfer.jit: Building JIT module sampling`) = two-thirds of cold start. Run 2 reused it from disk.
2. **Weight loading didn't speed up.** The same model had already been loaded at 09:23, so **neither run was disk-cold** (Week 5E trap; a true cold run needs `drop_caches`). Also, 1.5 GiB in 2 s ≈ 0.75 GiB/s is far below disk-cache or PCIe speed. Likely bottleneck: safetensors parsing plus **pageable** host-to-device copies (no pinned memory on WSL). Unproven.
3. **The next bottleneck appears:** run-2 timeline:
   ```text
   12:58:17  process start
   12:58:44  EngineCore config printed   ← 27 s of Python imports + spawning the engine process
   12:58:53  model loaded                ←  9 s
   12:58:56  init engine done            ←  3 s
   ```
   Once the compile is fixed, **Python start-up and process spawning are two-thirds of cold start.** Week 14 implications: keep warm pods, build kernels into the image, restore from snapshots.

### 6.2 VRAM timeline (sampled every 500 ms)

```text
12:58:45.9      11 MiB   baseline (WSL hides ~150 MiB)
12:58:46.5     177 MiB   CUDA context created              ← real context cost ≈ 170 MiB
12:58:46.9     659 MiB   + library workspaces / allocator warm-up
12:58:47.9   1,763 MiB   model initialized (empty weight tensors)
12:58:50.9   2,883 MiB   ← PEAK during weight load + conversion
12:58:53.4   1,297 MiB   load done, temporary copies freed
12:58:56.4   1,749 MiB   profile run: activations (+~370 MiB ≈ "0.37 GiB transient")
12:58:56.9   3,783 MiB   KV blocks allocated → steady state
```

**The accounting now adds up:** `CUDA context (~0.17 GiB) + weights (1.1) + KV (2.41) ≈ 3.7 GiB` ✅ measured 3,783 MiB.
- **CUDA context ≈ 170 MiB under WSL**, much smaller than the syllabus's 0.3–0.6 GB estimate. This is a measured value.

**Load-time peak vs steady state:**
```text
steady after load:  ~1.3 GiB
peak during load:   ~2.9 GiB   (+1.6 GiB temporary)
```
This is most likely the AWQ weights and their Marlin-repacked copy existing at the same time (inferred from timing; the log doesn't say so explicitly).
**Operational consequence:** a server can **OOM during startup** even though its steady state fits. On a shared GPU or with a high `gpu-memory-utilization`, the crash happens at load time, not under traffic. → add to the R14 failure-mode list.

---

## 7. Experiment: CUDA graphs vs eager (run 3, `--enforce-eager` removed)

### 7.1 Concept
- **Eager mode:** each forward pass launches hundreds of small kernels from Python. At batch size 1, decode kernels are tiny, so **launch overhead dominates**.
- **CUDA graph:** record the launch sequence once, then replay it as one operation. Graphs are recorded per batch size, and each recording holds some memory.
- Removing `--enforce-eager` also enables **`torch.compile`** (Inductor), which fuses operations.

### 7.2 Decode speed (`/v1/completions`, 256 tokens, `ignore_eos`, `temperature 0`)

| | Run 1 | Run 2 | Run 3 | Median | Tok/s | ms/token |
|---|---|---|---|---|---|---|
| Eager | 6.46 s | 7.07 s | 6.27 s | 6.46 s | **~40** | 25.2 |
| CUDA graphs | *1.84 s* | 1.35 s | 1.36 s | 1.36 s | **~189** | 5.3 |

**4.8× faster.** About 20 ms of every token (~80% of the time) in eager mode was the CPU dispatching kernels, not the GPU computing.

**Roofline check (Week 3):**
```text
bytes/token ≈ layers 0.634 GiB + fp16 output layer 0.435 GiB = 1.069 GiB ≈ 1.148 GB
          (input-embedding lookup reads one row only → negligible; see §9.2)
laptop 3060 ≈ 336 GB/s  → ceiling ≈ 293 tok/s
eager:  40 / 293 ≈ 14%   ← "10% means something is misconfigured"
graphs: 189 / 293 ≈ 64%  ← healthy (40–60% is typical)
```
**The roofline flagged eager mode as a misconfiguration, not a hardware limit.** (TODO: confirm the bandwidth figure used in Week 3.)

**First-request spike (1.84 s):**
```text
WARNING Triton kernel JIT compilation during inference: _gumbel_sample_kernel. This causes a latency spike
```
The warmup didn't cover this sampling path, so the first real user paid for the compile. **Lesson:** send warm-up requests covering real request types *before* the readiness probe reports the server ready (Week 14).

### 7.3 Cost

| | Eager (run 2) | CUDA graphs (run 3) | Δ |
|---|---|---|---|
| CUDA graph memory | 0.00 GiB | 0.02 GiB | tiny (few batch sizes recorded with `max-num-seqs 2`) |
| Peak activation | 0.06 GiB | **0.43 GiB** | +0.37 GiB (appeared with torch.compile; cause **unverified**) |
| KV blocks / tokens | 1,408 / 90,112 | 1,376 / 88,064 | −32 blocks (−2.3%) |
| Max concurrency @2K | 44× | 43× | −1 |
| `init engine` | 3.15 s | **24.55 s** (`torch.compile` 14.84 s) | +21 s |
| Process start → ready | ~40 s | ~56 s | +16 s |

The compiled graph was cached: `saved AOT compiled function to ~/.cache/vllm/torch_compile_cache/...`.

**Verdict:** +16 s first startup (then cached), −2.3% KV, **4.8× decode speed**. Always use CUDA graphs for serving. Use `--enforce-eager` only for debugging, or when ~0.4 GiB decides whether the model fits. The graph memory cost grows with `max-num-seqs` (more batch sizes recorded).

**Lab 8B implication:** llama.cpp's CUDA backend also uses CUDA graphs (verified in its log: `graphs reused` increments at batch 1 **and** batch 2). **Eager vLLM vs llama.cpp would have been an unfair comparison by ~4×.**

---

## 8. Open questions / anomalies

- [ ] Why did vLLM 0.34 pick a **64-token** block size? Does `--block-size 16` work, and does it change speed?
- [ ] 192-token prompt sent twice: how many prefix-cache hits?
- [ ] Next restart with CUDA graphs: is `torch.compile` skipped thanks to the AOT cache? Predicted `init engine` = ?
- [ ] Why did peak activation rise from 0.06 to 0.43 GiB with torch.compile?
- [x] Checkpoint is 1.50 GiB on disk but 1.1 GiB on GPU: why? → **Answered (§9.2):** the AWQ checkpoint stores the tied embedding matrix twice (`embed_tokens` + `lm_head`, 0.435 GiB each, fp16). vLLM reads `tie_word_embeddings: true` and keeps one copy.
- [ ] Why does llama.cpp lose 12% per-sequence decode speed at batch 2 while vLLM loses ~1%? (CUDA graphs ruled out; candidates: CPU-side sampling, Q4_K matrix-vector kernel at batch 2.)
- [ ] `Loading weights` was 2.04 s, 1.98 s, then **0.79 s** in run 3, which my page-cache explanation doesn't fully cover. Needs ≥3 repetitions (R4) and a true `drop_caches` cold run.
- [ ] Confirm the RTX 3060 Laptop memory bandwidth figure for the roofline.

---

## 9. Lab 8B: engine comparison (llama.cpp vs vLLM)

**Harness:** [lab8b_engine_bench.py](file:///home/shreyash/projects/llm-infra-lab/scripts/lab8b_engine_bench.py) · **Raw data:** [engine_comparison.csv](file:///home/shreyash/projects/llm-infra-lab/benchmarks/engine_comparison.csv) (120 rows, one per request) · **llama.cpp log:** [week8_lab8b_llamacpp_startup.log](file:///home/shreyash/projects/llm-infra-lab/logs/week8_lab8b_llamacpp_startup.log)

### 9.1 Models

| | llama.cpp | vLLM |
|---|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` → `qwen2.5-1.5b-instruct-q4_k_m.gguf` | `Qwen/Qwen2.5-1.5B-Instruct-AWQ` |
| Same base weights / maintainer | ✅ Qwen official | ✅ Qwen official |
| File | 1,117,320,736 B (1.04 GiB) | 1.50 GiB checkpoint, 1.1 GiB on GPU |
| sha256 | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` | (revision `main`, **not pinned**) |
| Engine version | llama.cpp `0.4.1-dev`, build 11074, commit `26394b4e6` | vLLM 0.34.0 |

Inspected with `uvx --from gguf gguf-dump` (`uvx` runs the tool in an isolated env, so the vLLM venv stays untouched. The venv was created by `uv` and has no `pip`, so plain `pip` hits system Python 3.14 → `externally-managed-environment`).

### 9.2 Format difference: same "4-bit", different bytes per token

Tensor types in the GGUF: **169 × Q4_K, 29 × Q6_K, 141 × F32** (norms and biases).
Q6_K tensors: `output.weight` + `ffn_down` in 14 layers + `attn_v` in 14 layers. Q4_K_M upgrades half the layers' most sensitive tensors (V values pass straight into the attention output; `ffn_down` writes into the residual stream from inputs with large outliers; this is the usual reasoning, not measured).

Qwen2.5-1.5B has `tie_word_embeddings: true`: the input embedding and output layer are **one trained matrix**.

| | AWQ checkpoint (disk) | vLLM (GPU) | GGUF Q4_K_M |
|---|---|---|---|
| Input embedding | fp16 0.435 GiB | **one shared fp16 copy**, 0.435 GiB | **Q4_K** 0.122 GiB |
| Output layer | fp16 0.435 GiB (**duplicate**) | | **Q6_K** 0.178 GiB (untied, separate copy) |
| Transformer layers | 0.634 GiB | 0.634 GiB | **0.734 GiB** (+16%, ~4.85 vs ~4.25 bits/weight) |
| **Total** | **1.50 GiB** | **~1.1 GiB** | **1.04 GiB** |

- My prediction: "GGUF is smaller because it quantizes the embedding table while AWQ keeps it fp16." ✅ Correct, but incomplete: GGUF's transformer layers are actually **larger**. The whole size advantage comes from the embedding/output handling.
- GGUF **unties** the matrix on purpose: the input embedding is only *looked up* (cheap to quantize hard), while the output layer scores every token (errors change which token is chosen → Q6_K).

**Bytes read per decode token** (what the roofline needs; the input embedding reads one row and is negligible):
```text
vLLM / AWQ:        0.634 (layers) + 0.435 (fp16 output) = 1.069 GiB  → 336 GB/s ÷ 1.148 GB ≈ 293 tok/s ceiling
llama.cpp / GGUF:  0.734 (layers) + 0.178 (Q6_K output) = 0.912 GiB  → 336 GB/s ÷ 0.979 GB ≈ 343 tok/s ceiling
```
**The format alone gives llama.cpp a 17% higher ceiling.** Fair engine metric = **share of its own ceiling**.

### 9.3 Matched configuration

```bash
llama-server -m models/qwen2.5-1.5b-instruct-q4_k_m.gguf -ngl 99 --ctx-size 4096 --parallel 2 \
  --flash-attn on --alias qwen25 --metrics --host 127.0.0.1 --port 8080
vllm serve Qwen/Qwen2.5-1.5B-Instruct-AWQ --dtype half --max-model-len 2048 \
  --gpu-memory-utilization 0.75 --max-num-seqs 2 --max-num-batched-tokens 1024   # CUDA graphs ON
```

llama.cpp startup log (only verbosity 3 by default; buffer sizes need `-v`):
- `n_slots = 2, n_ctx_slot = 2048` ✅ matches `max-num-seqs 2` / `max-model-len 2048`
- `kv_unified = 'false'` → each slot has its **own fixed KV region**; vLLM uses **one shared pool**
- `graphs reused = 15` on the first request → CUDA graphs on
- `W load: control-looking token: 128247 '</s>' was not control-type; this is probably a bug in the model` → a metadata bug inside the published GGUF (the artifact can be wrong, Week 9)
- `W security: no API key is set and CORS allows all origins` → fine on `127.0.0.1`, not on `0.0.0.0` (Week 10 / SECURITY.md)

**VRAM: 1,241 MiB (llama.cpp) vs 3,783 MiB (vLLM)**, the same model. Not "llama.cpp is 3× more efficient":
```text
llama.cpp KV:  2 slots × 2,048 tok × 28 KiB = 112 MiB    vs   vLLM pre-allocated pool 2,468 MiB (~90K tokens)
llama.cpp:     weights ~934 MiB + KV 112 + CUDA ctx ~170 + buffers ≈ 1,241 MiB ✅ (estimate; confirm with -v)
```
~2.3 GiB of the 2.5 GiB gap is **vLLM pre-allocating KV for ~44 sequences** while running 2. llama.cpp allocates exactly what was configured (predictable, but more concurrency needs a restart). vLLM takes its whole budget up front (headroom, but looks memory-hungry in `nvidia-smi`).

### 9.4 Confounders: controlled vs documented

| Confounder | Status | How |
|---|---|---|
| Chat template / default system prompt | ✅ controlled, **verified** | `/apply-template` text identical; **identical 40 token IDs** on both engines |
| Sampling defaults (`generation_config`) | ✅ controlled | `temperature: 0` in every request |
| Output length | ✅ controlled, **verified** | `ignore_eos: true`, 256 tokens; all 120 requests returned exactly 256 |
| Prefix caching | ✅ controlled | unique tag at the **start** of each prompt → ≤4 shared tokens (< one 64-token block) |
| Concurrency and context limits | ✅ controlled | 2 sequences × 2,048 tokens |
| KV dtype | ✅ controlled | fp16 on both (no `q8_0` this time) |
| CUDA graphs | ✅ controlled, **verified** | both on |
| Other GPU processes | ✅ controlled | Ollama stopped, one engine at a time |
| Quantization format / bits per token | ❌ documented | llama.cpp ceiling 343 vs vLLM 293 tok/s (+17%) |
| Weight kernels (Marlin vs Q4_K) | ❌ inseparable | the result measures **engine + kernels**, not the scheduler alone |
| KV layout (per-slot vs pooled) | ❌ architectural | documented |
| Client on the same machine | ❌ documented | Python client competes for CPU |

### 9.5 Harness design

- **Closed loop:** N workers share 20 request tickets; each worker sends its next request only when the previous one finishes → exactly N in flight. (Open loop = fixed arrival rate, which shows overload; closed loop hides it, a.k.a. **coordinated omission**.)
- **Streaming, client-side timing** with `time.perf_counter()` (monotonic). TTFT = send → first chunk **with content** (the first SSE chunk is usually a role-only `{"role":"assistant"}` sent before prefill finishes; counting it would understate TTFT).
- **Token counts from the server** (`stream_options.include_usage`), not from counting chunks. Verified afterwards: both engines sent exactly **1 token per chunk** (all 120 requests: chunks = tokens), so inter-token latency (ITL) from chunk gaps is exact.
- `decode_tps = (n − 1) / (t_last − t_first)`: excludes TTFT; `n − 1` intervals between `n` tokens.
- **Aggregate throughput = total tokens ÷ level wall time** (summing per-request speeds would double-count overlapping time).
- `httpx.Limits(max_connections ≥ concurrency)`, so the client's connection pool doesn't queue requests itself.
- 2 discarded warm-up requests; new random tags per level; errors recorded as rows (status + body), never parsed as completions.

### 9.6 Results (20 requests per level, 256 output tokens, ~45 prompt tokens)

| | llama.cpp (GGUF Q4_K_M) | vLLM (AWQ + Marlin) | vLLM ÷ llama.cpp |
|---|---|---|---|
| **Conc. 1** decode tok/s (p50) | 153.3 | **191.8** | 1.25× |
| Roofline ceiling | 343 | 293 | |
| **Share of ceiling** | **45%** | **65%** | **1.46×** |
| Conc. 1 ITL mean / p95 | 6.52 / 6.97 ms | 5.21 / 5.70 ms | |
| Conc. 1 TTFT p50 | 37 ms | 36 ms | ≈ |
| **Conc. 2** aggregate tok/s | 259.3 (1.73× conc. 1) | **365.3 (1.95× conc. 1)** | 1.41× |
| Conc. 2 per-request decode tok/s | 134.1 (−12%) | 190.3 (−1%) | |
| Conc. 2 E2E p50 | 1.97 s | 1.40 s | |
| **Conc. 4** aggregate tok/s | 258.0 (no gain) | 365.6 (no gain) | |
| Conc. 4 TTFT p50 / p95 | 2.04 / 2.12 s | 1.44 / 1.48 s | |
| Conc. 4 E2E p50 | 3.96 s | 2.79 s | |

All 120 requests: HTTP 200, no errors, exactly 256 tokens. Spread within each level is tiny (p50 ≈ p95).

### 9.7 Findings

**1. vLLM wins despite a lower ceiling.** llama.cpp started with a 17% format advantage and vLLM is still 25% faster. Share of ceiling: **65% vs 45%**. Correct phrasing: *"vLLM + AWQ/Marlin decodes at 65% of its roofline vs 45% for llama.cpp + Q4_K_M on Ampere 8.6"*, not "vLLM is faster": scheduler and kernels can't be separated here.

**Reproducibility ✅:** Lab 8A's curl loop measured 189 tok/s; this harness 192 tok/s. Two independent methods agree within 2%.

**2. The second sequence is almost free, if the engine handles it well.** Decode is bandwidth-bound: at batch 2 the weights are read once for both sequences (Week 3 batching theory).
```text
vLLM:       192 → 365 aggregate = 1.95×   per-request 190 tok/s (−1%)
llama.cpp:  153 → 259 aggregate = 1.73×   per-request 134 tok/s (−12%), ITL 6.5 → 7.5 ms
```
- **My first hypothesis was wrong:** "llama.cpp turns off CUDA graphs at batch 2." The log shows `graphs reused` incrementing by ~253 per pair of 256-token requests at concurrency 2. **Ruled out by checking the log before writing it down.**
- Remaining candidates (**unverified**): CPU-side sampling (llama.cpp copies the 151,936-entry logit array per sequence to the CPU and samples there; vLLM samples on the GPU via FlashInfer; +1 ms ITL fits), or the Q4_K matrix-vector kernel at batch 2. Test: watch `top` during a concurrency-2 run.

**3. At concurrency 4 the cap is the configuration, not the GPU.** Aggregate is identical at concurrency 2 and 4: both engines run at most 2 sequences, so 2 requests always wait.
```text
Conc. 4 TTFT ≈ one full service time at conc. 2
  llama.cpp: 2.035 s  vs conc-2 E2E 1.968 s ✅
  vLLM:      1.439 s  vs conc-2 E2E 1.402 s ✅
```
Little's Law: 4 in the system, 2 in service → each waiting request sits through exactly one service time. **E2E doubled with zero throughput gain**: past saturation, extra load only buys latency (the utilization knee). vLLM had KV room for ~44 sequences, so the limit is `max-num-seqs`, not memory.

**4. TTFT is identical at concurrency 1 (~36 ms).** A 45-token prefill is trivial, so TTFT is HTTP + first decode step. **This benchmark says nothing about prefill performance**; that needs 1,000+ token prompts.

**5. prompt_tokens vary between levels** (`[44–48]` vs `[41–45]`) because each level uses a new random hex tag, which tokenizes to different lengths. Within a level, both engines saw the same range.

### 9.8 Predictions vs results

| | My prediction | Result |
|---|---|---|
| Conc. 1 decode, llama.cpp | _(fill in)_ | 153 tok/s |
| Conc. 1 decode, vLLM | _(fill in)_ | 192 tok/s |
| Conc. 2 aggregate | _(fill in)_ | 259 / 365 tok/s |
| Conc. 4 TTFT p50 | _(fill in)_ | 2.04 / 1.44 s |

### 9.9 Caveats

- **One run per engine** (R4 asks for 3). Low spread within runs suggests low noise, but it's not a substitute for repeats.
- **Order:** llama.cpp ran first (cooler laptop GPU), which favours llama.cpp, so it can't explain vLLM's lead. GPU clocks weren't logged.
- **Quality not compared:** the harness doesn't save generated text; Q4_K_M and AWQ will differ (Week 4).
- **Closed loop + 20 samples:** no overload behaviour; p95 ≈ second-worst request.
- **Short prompts only:** prefill not exercised.

### 9.10 Next experiments

- [ ] Raise the cap: vLLM `--max-num-seqs 8` vs llama.cpp `--parallel 8 --ctx-size 16384`, concurrency 1/2/4/8. Prediction: _(fill in)_.
- [ ] Long-prompt run (1,000+ tokens) to compare prefill / TTFT.
- [ ] `top` during llama.cpp concurrency 2 → test the CPU-sampling hypothesis.
- [ ] llama-server with `-v` → confirm KV buffer ≈ 112 MiB and where `token_embd` lives.
