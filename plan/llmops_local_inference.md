# LLMOps + Local LLM Inference Engineering

## A Hardware-Constrained, Production-Oriented 16-Week Syllabus

**Target learner:** AI Engineer with RAG and agentic-AI experience, basic DevOps knowledge, and a goal of becoming strong in local inference, LLM serving, ML infrastructure, and production LLMOps.

**Primary lab machine:** Windows + WSL2 Ubuntu, NVIDIA RTX 3060 with **6 GB VRAM**, 16 GB system RAM.

**Primary philosophy:** Learn production LLMOps through the behavior of the inference system itself. Every operational topic should connect to an inference constraint:

- model size -> artifact selection and deployment policy
- KV-cache pressure -> admission control and concurrency limits
- batching -> throughput/latency trade-offs
- quantization -> quality/performance validation
- GPU utilization -> capacity planning
- request queues -> autoscaling and backpressure
- model changes -> CI/CD, canaries, rollback and evaluation
- prompt/model traces -> LLM observability and debugging

The goal is not merely to run a local model. By the end, you should be able to reason about how an inference fleet behaves under load and design the LLMOps system around it.

---

**Revision:** v2 - September 2026. Tooling behaviour and version defaults change quickly; treat every flag and default in this document as something to verify against current documentation, not as a fact. Section R7 explains how to verify them yourself.

---

# 0. How to Use This Syllabus

## Prerequisites

Before Week 0 you should already be comfortable with:

- Python (async basics, virtualenvs, `pip`)
- HTTP APIs, JSON, status codes, streaming responses
- Git branching and commits
- basic shell usage (pipes, redirection, background jobs, `systemd` or process management)
- Docker basics (build, run, ports, volumes)
- calling an LLM API and building a RAG or agent pipeline

If two or more of those are shaky, spend a week closing the gap first. This course assumes you can debug an HTTP client without help.

## Explicitly out of scope

This is an **inference and operations** course. It deliberately does not teach:

- pretraining, RLHF or large-scale distributed training
- fine-tuning methodology beyond what adapter *serving* requires (see module S2)
- data engineering pipelines
- application-level prompt engineering or agent design
- frontend work

Where a topic touches training (for example quantization calibration or LoRA), the course covers only the parts an operator must understand to deploy and validate the artifact.

## Conventions used in this document

| Marker                       | Meaning                                                               |
| ---------------------------- | --------------------------------------------------------------------- |
| **Theory**             | Read/understand. No machine required.                                 |
| **Lab**                | Hands-on. Produces a committed artifact.                              |
| **Deliverable**        | The file that proves the week happened.                               |
| **Checkpoint**         | Answer without notes before moving on.                                |
| **Optional extension** | Skip on a first pass; return when consolidating.                      |
| **Cloud lab**          | Cannot be done on 6 GB. Do it on rented GPU time or as a design note. |

## Weekly rhythm and time budget

Recommended pace: **8-12 hours/week for 16 weeks**.

| Activity                       | Hours |
| ------------------------------ | ----- |
| Theory reading                 | 2-3   |
| Implementation                 | 3-4   |
| Benchmarking                   | 1-2   |
| Writing conclusions/runbooks   | 1     |
| Reading production-engine docs | 1     |

If you have less time, follow section R11 (the compressed path) rather than doing every week at half depth. Partial benchmarks produce no learning; a complete narrow experiment does.

## The one habit that makes this course work

Before every experiment, write down your prediction and the reasoning behind it. After the experiment, write down what actually happened and why your model of the system was wrong or right.

```text
Hypothesis:  doubling context from 2K to 4K will add ~X MB of VRAM
Reasoning:   KV formula, my model's layer/kv-head/head-dim values
Result:      measured Y MB
Explanation: gap caused by ...
```

An engineer who can predict system behaviour is employable. An engineer who can only run commands is not. Every deliverable in this course exists to force that distinction.

## Suggested repository conventions

Use one repository for the entire course. Every benchmark CSV must be reproducible from a committed config plus a committed script. If a result cannot be regenerated, it is an anecdote rather than data.

```text
notes/         theory write-ups and decision records
configs/       serving configs, model manifests
scripts/       benchmark and validation tooling
benchmarks/    raw CSV results (never edited by hand)
analysis/      notebooks or scripts that turn CSVs into conclusions
observability/ prometheus, grafana, otel collector
runbooks/      incident procedures
k8s/           conceptual production manifests
VERSIONS.md    every version of everything (template in R17)
```

---

# Table of Contents

**Part I - Course Design**

1. End-state competencies
2. Hardware safety envelope
3. Tooling stack
4. Course structure

**Part II - Weekly Program**

| Phase | Weeks       | Focus                                     |
| ----- | ----------- | ----------------------------------------- |
| 0     | Week 0      | Environment and systems foundations       |
| 1     | Weeks 1-3   | Core inference mechanics                  |
| 2     | Weeks 4-5   | Quantization and local deployment         |
| 3     | Weeks 6-8   | Multi-user serving and production engines |
| 4     | Weeks 9-11  | Core LLMOps engineering                   |
| 5     | Weeks 12-13 | Observability, reliability, evaluation    |
| 6     | Weeks 14-15 | Enterprise scaling and GPU platforms      |
| 7     | Week 16     | Capstone                                  |

**Part III - Supplementary Modules** (slot into the weeks indicated)

- S1 Structured output and constrained decoding (Week 8)
- S2 Multi-LoRA and adapter serving (Week 9)
- S3 Serving embeddings, rerankers and classifiers (Week 10)
- S4 Caching layers: prefix, response, semantic (Week 7/10)
- S5 MoE, multimodal and hybrid architectures on small GPUs (Week 5)
- S6 Offline and batch inference (Week 6)
- S7 Guardrails and safety in the serving path (Week 10)
- S8 Evaluation sets and statistics (Week 11)
- S9 Determinism, reproducibility and batch invariance (Week 3)
- S10 Cost modeling worked example (Week 15)

**Part IV - Reference Library**

- R1 Parallel theory track
- R2 Framework selection guide
- R3 Local 3060 vs production A100/H100 mental model
- R4 Benchmarking rules
- R5 Interview-level questions
- R6 Suggested reading order
- R7 Tooling notes and how to verify them
- R8 Weekly completion checklist
- R9 Final mastery checklist
- R10 What to study after this syllabus
- R11 Compressed path for constrained time
- R12 Formula and estimation cheat sheet
- R13 Alerting and SLO burn-rate recipes
- R14 Failure-mode and error-message decoder
- R15 Glossary
- R16 Assessment rubric
- R17 VERSIONS.md template

---

# Part I - Course Design

# 1. End-State Competencies

By completing this syllabus, you should be able to:

1. Explain autoregressive LLM inference from tokenization through prefill, KV-cache creation, iterative decoding and sampling.
2. Estimate whether a model will fit into GPU memory before trying to load it.
3. Explain why decode is frequently memory-bandwidth-bound while prefill is more compute-heavy.
4. Explain MHA, MQA and GQA from an inference-memory perspective.
5. Compare FP16/BF16, FP8, INT8, INT4 and mixed-bit quantization.
6. Explain GGUF, AWQ, GPTQ and EXL-style quantization and choose among them.
7. Operate Ollama and llama.cpp on constrained consumer hardware.
8. Use CPU/GPU layer offloading safely when a model does not fully fit in VRAM.
9. Expose a local model through an OpenAI-compatible HTTP API.
10. Load-test an inference endpoint with concurrent clients.
11. Explain continuous batching, PagedAttention, prefix caching, chunked prefill and speculative decoding.
12. Use vLLM as a production-oriented inference server and understand where SGLang and TensorRT-LLM fit.
13. Understand why Hugging Face TGI is now mainly a maintenance/migration concern rather than the first engine to learn for a new stack.
14. Measure TTFT, inter-token latency, end-to-end latency, queue time, token throughput and KV-cache pressure.
15. Build Prometheus/Grafana dashboards for local inference.
16. Trace LLM requests with OpenTelemetry and an LLM observability platform such as Langfuse.
17. Package inference and gateway services with containers.
18. Design model artifact versioning, deployment promotion, canary rollout and rollback workflows.
19. Explain GPU-aware Kubernetes deployment, scheduling, readiness, autoscaling and disruption concerns.
20. Design routing, quotas, backpressure and multi-tenant isolation for LLM services.
21. Create evaluation gates for model, quantization, prompt and serving configuration changes.
22. Perform basic inference capacity planning and cost modeling.
23. Design a production architecture for a multi-user LLM application rather than only an application-level RAG pipeline.

---

# 2. Hardware Safety Envelope

Your RTX 3060 6 GB is the most important constraint in the course.

A useful mental model is:

```text
VRAM ~= model weights
      + KV cache
      + activations
      + CUDA/runtime workspaces
      + graph/kernel buffers
      + fragmentation/headroom
```

A quantized 8B model is therefore **not** simply an "8B x 4 bits = 4 GB" workload. Quantization metadata, non-quantized tensors, KV cache and runtime allocations matter.

## A worked 6 GB budget

Numbers below are illustrative starting points for a 3B-class Q4 model at 4K context. Measure your own; the point is the *shape* of the budget, not the constants.

| Component                              | Typical              | Notes                                                     |
| -------------------------------------- | -------------------- | --------------------------------------------------------- |
| Quantized weights                      | 2.0-2.4 GB           | 3B at ~4.5-5.5 bits effective, plus non-quantized tensors |
| KV cache (4K, 1 seq, Q8)               | 0.1-0.4 GB           | Scales linearly with context x sequences                  |
| Activations / compute buffers          | 0.2-0.5 GB           | Grows with batch and micro-batch size                     |
| CUDA context + runtime                 | 0.3-0.6 GB           | Paid once per process, before any model loads             |
| CUDA graphs / kernel workspace         | 0.0-0.4 GB           | Zero if eager execution is forced                         |
| Windows/WSL2 display + other processes | 0.2-0.8 GB           | Browsers and desktop compositing take VRAM too            |
| **Safety headroom**              | **0.5-0.8 GB** | Non-negotiable. Fragmentation is real.                    |

Two consequences worth internalising:

1. **The CUDA context is charged before your model exists.** A "5.5 GB free" reading in `nvidia-smi` does not mean 5.5 GB is available to weights.
2. **Close the browser before benchmarking.** A Chromium window can move your results by hundreds of megabytes of VRAM, which is enough to change which configurations survive.

## Host-side configuration (Windows + WSL2)

With 16 GB of system RAM, host configuration is part of the hardware envelope, not an afterthought. Partial offload puts model weights in system RAM, and llama.cpp memory-maps GGUF files by default, so the page cache becomes part of your working set.

Create or edit `C:\Users\<you>\.wslconfig`:

```ini
[wsl2]
memory=12GB          # leave headroom for Windows; do not assign all 16 GB
swap=8GB             # protects against hard OOM during offload experiments
processors=8          # adjust to your CPU
pageReporting=true
```

Then `wsl --shutdown` and restart. Record the values in `SYSTEM_BASELINE.md`, because they change benchmark results.

Additional host concerns:

- **Windows page file:** keep it system-managed. Offload experiments can spill.
- **Disk budget:** GGUF models are large. Reserve 100+ GB and keep the Hugging Face cache on your fastest drive. Set `HF_HOME` explicitly so you know where it lives.
- **Filesystem performance:** keep models and repositories inside the WSL2 filesystem (`~/`), not on `/mnt/c`. Cross-boundary I/O is dramatically slower and will distort model-load timings.
- **Antivirus:** real-time scanning of multi-gigabyte model files can add minutes to cold starts. Exclude the model directory before measuring cold start.

## Thermal and power reality

A consumer GPU throttles. Benchmarks run back to back are not measuring the same machine as benchmarks run cold.

```bash
nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active \
  --format=csv -l 1
```

If clocks fall during a run, the run is invalid for comparison. Rule 11 in section R4 covers this. Laptop users on battery should assume every result is meaningless until plugged in with the power profile fixed.

## Conservative model ladder

| Purpose                  | Recommended class                       | Why                                                   |
| ------------------------ | --------------------------------------- | ----------------------------------------------------- |
| Daily local labs         | 3-4B GGUF Q4                            | Comfortable 6 GB target with controlled context       |
| vLLM experiments         | 1-2B AWQ/GPTQ/FP16 where feasible       | Leaves room for vLLM scheduler/KV/runtime allocations |
| Memory-stress experiment | 7-8B GGUF Q4                            | Use partial CPU/GPU offload, not full GPU residency   |
| Long-context experiments | 1-3B quantized                          | Context growth consumes KV memory quickly             |
| MoE offload experiment   | Small MoE GGUF Q4                       | Expert offload keeps attention on GPU (Lab 5D)        |
| Multimodal experiment    | Small VLM, low input resolution         | Image tokens dominate prefill (module S5)             |
| Production comparison    | 7B-70B on cloud A100/H100-class systems | Only after local concepts are understood              |

## Choosing lab models

Model names go stale faster than any other part of this syllabus. Choose by **criteria**, then pin the exact revision and record it in `VERSIONS.md`. Stability across the whole course matters more than picking the best model available in any given week.

Criteria for a good lab model:

1. **GQA or MQA attention** - so KV-cache maths is representative of production models.
2. **Widely mirrored GGUF quantizations** from a maintainer who publishes consistently, so Q4/Q5/Q6 of the same model exist for comparison.
3. **A published chat template** in the tokenizer config, so template-drift experiments are possible.
4. **Reasonable instruction following at 3-4B**, so a 20-question evaluation set actually discriminates between quantizations.
5. **A permissive licence** you have actually read.
6. **Also available in an AWQ/GPTQ/FP8 variant at 1-2B**, so the same family can be used for vLLM labs.

As of late 2026, the families that satisfy these criteria include the Qwen3.5/3.6 small models, the Gemma 4 small and E-series variants, Phi-4-mini, and the smaller gpt-oss models. Verify what is current when you start; do not chase a new model mid-course.

Fix three slots and keep them for 16 weeks:

| Slot                             | Requirement                        | Used for                             |
| -------------------------------- | ---------------------------------- | ------------------------------------ |
| **Model A** - daily driver | 3-4B dense, GGUF, Q4_K_M           | Weeks 1-7, most benchmarks           |
| **Model B** - vLLM model   | 1-2B, AWQ/GPTQ/FP8 or FP16         | Week 8 and the vLLM labs             |
| **Model C** - stress model | 7-9B dense GGUF Q4, or a small MoE | Partial-offload and MoE offload labs |

Optionally add:

| Slot                                | Requirement                          | Used for                          |
| ----------------------------------- | ------------------------------------ | --------------------------------- |
| **Model D** - draft model     | 0.3-0.6B, same tokenizer family as A | Speculative decoding (Week 7)     |
| **Model E** - embedding model | 100-300M embedding model             | Module S3                         |
| **Model F** - VLM             | Small vision-language model          | Module S5, image-token accounting |

A draft model must share the target model's tokenizer to be usable for speculative decoding. Choose Models A and D together.

## Default OOM-safe settings

Start with:

```text
context length:      2048-4096
parallel sequences:  1
KV dtype:            Q8 if runtime supports it
GPU layers:          conservative, then increase
batch size:          moderate
max output tokens:   128-256 during benchmarks
```

For vLLM on 6 GB:

```text
max-model-len:            1024-2048
max-num-seqs:             1-2
gpu-memory-utilization:   0.70-0.80
enforce-eager:            enabled if CUDA graphs create pressure
```

Never begin a lab by maximizing context and concurrency simultaneously.

---

# 3. Tooling Stack Used in the Course

## Local inference

- Ollama
- llama.cpp
- GGUF models
- NVIDIA CUDA through WSL2

## Production-oriented inference

- vLLM - primary engine to master
- SGLang - secondary engine worth understanding and benchmarking
- TensorRT-LLM - NVIDIA-specialized path
- TGI - study for existing deployments and migration knowledge

## Load generation

- curl
- Python `httpx` / `asyncio`
- optional `wrk`, `hey`, Locust or k6 later

## LLMOps / platform

- Git
- Docker / Docker Compose
- NGINX or Envoy concepts
- Kubernetes concepts
- NVIDIA device plugin concepts
- Helm concepts
- Prometheus
- Grafana
- OpenTelemetry
- Langfuse

## Evaluation / experiments

- Python
- pandas
- small golden datasets
- latency/quality benchmark CSVs
- optional MLflow or another experiment/model registry for comparative exercises

---

## GPU and system telemetry

- `nvidia-smi` for spot checks
- `dcgm-exporter` or an `nvidia-smi`-based Prometheus exporter for real monitoring
- `nvtop` or `btop` for interactive inspection

## Analysis

- `llama-bench` / `llama bench` for engine-level micro-benchmarks
- the engine's own benchmark tooling (for example vLLM's `bench serve`) for serving benchmarks
- `jq` for API response inspection
- DuckDB or SQLite for querying accumulated benchmark CSVs
- a notebook environment for plotting curves

## Version discipline

- `VERSIONS.md` regenerated whenever anything changes (template in R17)
- pinned model revisions by commit hash
- container image digests, not tags

Every tool in this list is replaceable. The concepts they expose are not, so learn what a tool measures before learning its flags.

# 4. Course Structure

The course is divided into seven phases.

```text
Phase 0  Environment & systems foundations
    |
Phase 1  Core inference mechanics
    |
Phase 2  Quantization & local deployment
    |
Phase 3  Multi-user serving & inference engines
    |
Phase 4  Core LLMOps engineering
    |
Phase 5  Reliability, observability & evaluation
    |
Phase 6  Enterprise scaling & GPU platforms
    |
Phase 7  Production-style capstone
```

Recommended pace: **8-12 hours/week for 16 weeks**.

A strong weekly rhythm is:

- 2-3 hours theory
- 3-4 hours implementation
- 1-2 hours benchmarking
- 1 hour writing conclusions/runbooks
- 1 hour reading production-engine documentation

---

---

# Part II - Weekly Program

# PHASE 0 - Environment and Systems Foundations

## Week 0

## Learning objectives

You should understand what Windows, WSL2, Linux, CUDA, the GPU driver and containers are each responsible for.

## Theory

Study:

### Linux process and memory basics

- virtual memory
- process address space
- RSS vs virtual size
- page cache
- swap
- OOM killer
- threads vs processes
- file descriptors
- signals

### GPU basics

- VRAM vs system RAM
- CUDA driver vs CUDA toolkit
- GPU kernels
- SMs / CUDA cores / Tensor Cores at a conceptual level
- compute vs memory bandwidth
- PCIe transfers
- host-to-device vs device-to-host copies
- pinned host memory

### WSL2 architecture

Understand the flow:

```text
Windows NVIDIA driver
        |
        v
WSL2 GPU virtualization / CUDA interface
        |
        v
Ubuntu userspace
        |
        v
CUDA-enabled inference runtime
```

Do not install a conflicting Linux display driver inside WSL2 simply because a normal Ubuntu CUDA guide tells you to do so.

### Container foundations

Understand:

- image vs container
- layer cache
- volumes
- bind mounts
- ports
- container network
- environment variables
- CPU/RAM resource limits
- GPU device passthrough concept

### Storage, caches and where models actually live

- Hugging Face cache layout and `HF_HOME`
- Ollama model directory and `OLLAMA_MODELS`
- why memory-mapped model files blur the line between "loaded" and "cached"
- page cache eviction under memory pressure, and why a second run can be much faster than the first
- disk throughput as a cold-start variable

### Observing the GPU properly

`nvidia-smi` is a snapshot tool, not a monitoring system. Understand:

- why `memory.used` includes the CUDA context, other processes and the Windows desktop
- why "GPU utilization" is the fraction of time *any* kernel was resident, not a measure of how well the GPU is being used
- what `dcgm-exporter` and the various `nvidia-smi` exporters expose that `nvidia-smi` does not
- clock throttling and power limits as measurable signals

A high utilization number with terrible throughput is the normal state of a badly configured decode workload. This is one of the most commonly misread metrics in the field.

## Lab 0A - Validate the machine

Inside WSL2:

```bash
uname -a
lsb_release -a
nvidia-smi
free -h
lscpu
```

Monitor GPU memory:

```bash
watch -n 1 nvidia-smi
```

Query concise GPU stats:

```bash
nvidia-smi \
  --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory \
  --format=csv
```

Record power, thermals and throttling state at idle:

```bash
nvidia-smi --query-gpu=temperature.gpu,power.draw,power.limit,clocks.sm,clocks_throttle_reasons.active \
  --format=csv
```

Record host memory configuration and confirm it matches your `.wslconfig`:

```bash
free -h
cat /proc/meminfo | grep -i -E 'memtotal|swaptotal'
nproc
df -h ~
```

Check whether the kernel has previously killed anything:

```bash
dmesg -T 2>/dev/null | grep -i -E 'oom|killed process' | tail -20
```

Capture versions in machine-readable form (this becomes `VERSIONS.md`, template in R17):

```bash
{
  echo "date=$(date -Is)"
  echo "kernel=$(uname -r)"
  echo "wsl=$(cat /proc/version)"
  echo "driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)"
  echo "cuda_runtime=$(nvcc --version 2>/dev/null | tail -1)"
  echo "python=$(python3 --version)"
  echo "docker=$(docker --version 2>/dev/null)"
} | tee ~/projects/llm-infra-lab/notes/versions.env
```

## Lab 0B - Establish a repository

```bash
mkdir -p ~/projects/llm-infra-lab
cd ~/projects/llm-infra-lab
git init
mkdir -p notes benchmarks scripts configs dashboards
```

Create a `SYSTEM_BASELINE.md` containing:

- GPU model
- total VRAM
- system RAM
- WSL version
- Ubuntu version
- NVIDIA driver version
- Docker version if installed

## Deliverable

`SYSTEM_BASELINE.md`

## Checkpoint questions

1. Why can a process OOM on GPU while system RAM is mostly unused?
2. What happens when layers are offloaded from VRAM to system RAM?
3. Why does PCIe bandwidth matter in partial-offload inference?
4. What is the difference between CUDA driver availability and installing a CUDA toolkit?
5. Why does `nvidia-smi` report memory in use before you load any model?
6. Why can the same model load in 4 seconds on the second attempt and 40 on the first?
7. Why is GPU utilization percentage a poor measure of decode efficiency?
8. What does your `.wslconfig` memory setting have to do with an 8B partial-offload experiment?

---

# PHASE 1 - Core Inference Mechanics

## Weeks 1-3

# Week 1 - Transformer Inference From First Principles

## Learning objectives

Explain exactly what happens from a user prompt to the first generated token and then to every subsequent token.

## Theory

### Tokenization

Study:

- text -> token IDs
- vocabulary
- BPE/SentencePiece-style concepts
- special tokens
- chat templates
- token count as an infrastructure variable

Operational implication:

**Infrastructure capacity is measured in tokens, not characters or requests.**

A request with 10,000 input tokens can be dramatically more expensive than one with 200, even if both count as one HTTP request.

### Decoder-only transformer forward pass

Review:

- embeddings
- positional encoding / RoPE concept
- RMSNorm/LayerNorm concept
- Q, K, V projections
- attention
- MLP/feed-forward blocks
- residual connections
- logits
- sampling

The goal is not to re-derive transformer training. Focus on which tensors must exist during inference.

### Autoregressive generation

Generation is sequential across output positions:

```text
prompt -> forward pass -> token 1
prompt + token 1 -> token 2
prompt + token 1 + token 2 -> token 3
...
```

KV caching avoids recomputing all earlier key/value projections.

### Prefill vs decode

**Prefill:** process prompt tokens and populate KV cache.

Characteristics:

- larger matrix operations
- parallel work across input tokens
- often compute-heavy
- major contributor to TTFT for large prompts

**Decode:** usually one new token per active sequence per decoding iteration.

Characteristics:

- small token dimension
- model weights repeatedly streamed/read
- frequently memory-bandwidth-sensitive
- directly influences tokens/sec and inter-token latency

### Sampling

Understand:

- greedy decoding
- temperature
- top-k
- top-p
- repetition penalties
- deterministic vs stochastic inference

Operational point: sampling configuration is part of reproducibility and should be versioned like other request parameters.

### Chat templates as a production failure surface

The single most common silent quality regression in LLM serving is a wrong chat template. The model still answers, the API still returns 200, and quality quietly drops.

Understand:

- where the template lives (tokenizer config, GGUF metadata, or the server's own default)
- how a server decides which template to apply, and how to override it
- what happens when a completion endpoint is used with a chat-tuned model and no template
- why special tokens must be added exactly once (double-BOS is a classic bug)
- why generation prompts and end-of-turn tokens affect stopping behaviour

Operational rule: **the chat template is part of the deployed artifact and must be versioned and tested like code.**

### Multimodal token accounting

If you will ever serve a vision or audio model, note now that images and audio become tokens, and the count depends on resolution, tiling and the model's projector. A single high-resolution image can cost more prefill than a long document. Module S5 covers this; the point in Week 1 is simply that "tokens" is the unit even for non-text input.

## Lab 1A - Token counting experiment

Take five prompts:

- 50 words
- 200 words
- 1,000 words
- JSON payload
- code-heavy prompt

Measure token counts using the tokenizer associated with your model.

Write down why character length is a poor capacity metric.

## Lab 1B - Prefill vs generation experiment

For the same model, run:

1. 100-token prompt -> 200-token output
2. 2,000-token prompt -> 50-token output
3. 2,000-token prompt -> 200-token output

Measure:

- time to first token
- total latency
- generated tokens/sec

## Lab 1C - Chat template drift

Send the same logical conversation three ways:

1. Through the server's chat endpoint, letting it apply the template.
2. Through the raw completion endpoint with the template applied manually (using the tokenizer's own template function).
3. Through the raw completion endpoint with **no** template, prompt text only.

For each, record the exact token IDs sent, the output, and the finish reason.

Then deliberately break it:

- omit the generation prompt
- duplicate the BOS token
- use a different model family's template

Document what breaks loudly and what breaks silently. The silent failures are the ones that reach production.

## Deliverable

`benchmarks/week1_prefill_decode.csv`

Columns:

```text
model
quantization
prompt_tokens
output_tokens
ttft_seconds
e2e_seconds
decode_tokens_per_second
```

## Checkpoint questions

1. Why is TTFT affected strongly by prompt length?
2. Why can decode be bandwidth-bound at batch size 1?
3. Why does increasing GPU FLOPS not guarantee a proportional decode-speed increase?
4. What exactly is sent to the model when you call a chat endpoint?
5. How would you detect a chat-template regression automatically in CI?
6. Why does a doubled BOS token often degrade quality without producing an error?

---

# Week 2 - KV Cache, Attention Variants and Memory Modeling

## Theory

### Why KV cache exists

For every transformer layer, prior K and V tensors are retained so attention for the next token can reuse them.

Approximate KV memory:

```text
KV bytes ~=
  num_layers
  * 2                 # K and V
  * num_kv_heads
  * head_dim
  * bytes_per_element
  * cached_tokens
  * active_sequences
```

This equation is one of the most important equations in inference engineering.

### MHA vs MQA vs GQA

Study:

- MHA: many K/V heads
- MQA: shared K/V head(s)
- GQA: intermediate grouped K/V heads

Why GQA/MQA matter operationally:

**fewer KV heads -> smaller KV cache -> more context/concurrency for the same memory budget.**

### KV precision

Understand FP16/BF16 vs Q8/Q4 KV caching where supported.

Trade-off:

```text
lower KV precision
       -> less VRAM
       -> potentially more concurrency/context
       -> possible quality/performance trade-offs
```

### Context windows

A model advertising 32K/128K/1M context does not mean your deployment should configure that maximum.

Long context affects:

- KV cache
- prefill compute
- TTFT
- scheduling fairness
- request timeouts
- cost

Production systems should usually enforce context policies per endpoint or tenant.

### Attention kernels

The KV formula tells you how much memory the cache needs. Kernels determine whether reading it is fast.

Understand at a conceptual level:

- why naive attention materialises an N x N score matrix and why that is fatal for long context
- what FlashAttention-style tiling/fusion avoids materialising, and why that reduces memory traffic rather than FLOPs
- why paged KV layouts need attention kernels that understand block tables
- why enabling flash attention can *change* your memory ceiling as well as your speed
- why a quantized KV cache requires kernel support, and silently falls back or errors without it

Practical implication: a flag being accepted is not evidence that a fast path was taken. Verify with measurements, not with the absence of an error.

### Attention variants beyond MHA/MQA/GQA

Modern models are not uniformly full-attention. Know that these exist and what they do to your KV budget:

| Variant                                    | KV effect                                                     |
| ------------------------------------------ | ------------------------------------------------------------- |
| **Sliding-window attention**         | KV per layer bounded by the window, not by context length     |
| **Hybrid/interleaved layers**        | Only a fraction of layers keep full-context KV                |
| **Latent/compressed KV (MLA-style)** | KV stored in a compressed latent form, much smaller per token |
| **SSM / Mamba-style layers**         | Fixed-size recurrent state instead of growing KV              |
| **Hybrid transformer + SSM**         | KV cost dominated by the attention layers only                |

This matters directly on 6 GB: a hybrid or sliding-window model can hold far more context than the naive formula predicts, and a latent-KV model changes the memory/context trade-off entirely. It also matters when you compare engines, because support for these architectures is uneven.

### KV cache offload and reuse

Beyond precision reduction, KV can be:

- offloaded to system RAM or disk when a sequence is idle
- saved and restored per conversation slot, so a returning user skips prefill
- shared across requests via prefix caching (Week 7)

Each trades PCIe bandwidth or disk I/O against prefill compute. Learn to reason about which resource you have spare.

## Lab 2A - Estimate KV memory

For at least three model architectures, record:

- layers
- number of attention heads
- number of KV heads
- head dimension
- max context

Calculate estimated KV size at:

- 2K
- 4K
- 8K
- 16K

for FP16 and Q8-like cache assumptions.

## Lab 2B - Context pressure test

Using a small local model, benchmark:

```text
ctx=1024
ctx=2048
ctx=4096
```

Record idle VRAM after loading and peak VRAM under generation.

Do not jump directly to 8K if 4K already leaves little headroom.

## Lab 2C - Formula vs reality

Take your calculated KV estimate from Lab 2A and compare it against measurement.

1. Load your model at 1024 context, record VRAM.
2. Reload at 2048, 4096, and (if safe) 8192, recording VRAM at each.
3. Plot measured VRAM growth against your predicted KV growth.

The slope should roughly match your formula. The intercept will not be zero.

Answer in writing:

- What is the intercept made of?
- Where does your prediction diverge, and does the divergence grow or stay constant?
- If your model uses sliding-window or hybrid attention, does the slope flatten past the window size?

This lab is where most learners discover their mental model was wrong by a factor of two. That discovery is the point.

## Deliverable

`notes/KV_CACHE_MODEL.md`

Explain:

- the KV formula
- why concurrency multiplies KV pressure
- why GQA improves serving economics

## Checkpoint questions

1. Write the KV formula from memory and define each term.
2. Why does doubling concurrency cost as much memory as doubling context?
3. Why does a sliding-window model break the linear KV assumption?
4. Why can enabling a quantized KV cache fail to reduce memory in practice?
5. Which is cheaper: recomputing a prefix, or transferring its KV cache back from system RAM? What determines the answer?

---

# Week 3 - Performance Engineering Fundamentals

## Theory

### Arithmetic intensity

Understand the difference between:

- compute-bound kernels
- memory-bandwidth-bound kernels

Learn why roofline-style thinking is useful even if you never build a formal roofline chart.

### Batch size

Batching can improve GPU utilization because multiple tokens/sequences can reuse model-weight residency and increase matrix-operation dimensions.

But:

```text
larger effective batch
   -> throughput often increases
   -> queueing and per-request latency may increase
   -> KV memory increases
```

### Latency metrics

Memorize:

- **TTFT** - time to first token
- **TPOT** - time per output token
- **ITL** - inter-token latency
- **E2E latency** - request arrival to completion
- **queue time** - waiting before execution
- **prefill time**
- **decode time**
- **prompt throughput**
- **generation throughput**
- **aggregate server TPS**

Do not use "TPS" without specifying what it means.

### Warm vs cold behavior

Cold starts can include:

- container startup
- model download
- model deserialization
- GPU weight load
- kernel initialization
- CUDA graph capture

Warm inference measures a different system state.

### Estimating decode speed before you measure it

Decode at batch size 1 mostly re-reads the model's weights once per token. That gives a bandwidth ceiling:

```text
max decode tokens/sec  ~=  memory_bandwidth_bytes_per_sec / bytes_read_per_token
bytes_read_per_token   ~=  active_weight_bytes + KV_bytes_touched
```

Worked example: a 3B model at roughly 4.5 effective bits is about 1.8 GB of weights. On a GPU with roughly 360 GB/s of usable bandwidth:

```text
360 GB/s / 1.8 GB  ~=  200 tokens/sec theoretical ceiling
```

Real throughput lands well below this because of kernel launch overhead, attention over the KV cache, sampling and framework overhead. Achieving 40-60% of the ceiling is normal; achieving 10% means something is misconfigured.

Do this calculation **before** every decode benchmark for the rest of the course. It converts "is 35 tokens/sec good?" from a matter of opinion into a matter of arithmetic. It also immediately explains partial offload: any layer living in system RAM is read across PCIe at a fraction of VRAM bandwidth, which is why moving a few layers off the GPU costs far more than their proportion of the model.

For prefill the binding constraint is usually compute rather than bandwidth, which is why prefill and decode scale differently and why the two must be measured separately.

### Concurrency, queueing and the utilization knee

Two results from queueing theory are enough to reason about serving capacity.

**Little's Law:**

```text
average concurrency = arrival rate x average latency
```

If 5 requests/second arrive and each takes 4 seconds, roughly 20 requests are in the system at any moment. Your engine must be configured to hold 20 sequences, or the excess forms a queue.

**The utilization knee:** as a server approaches full utilization, queue time grows non-linearly. Past roughly 70-80% utilization, small increases in load produce large increases in latency. This is why:

- capacity plans target utilization well below 100%
- autoscaling on utilization alone reacts too late
- a system that looks "efficient" at 95% utilization has no ability to absorb a burst

Understand the shape, not the formulas. The operational consequence is that headroom is a feature.

### Benchmark hygiene

Before any measurement:

- close the browser and other GPU consumers
- confirm clocks are not throttled
- run a warm-up request and discard it
- fix the random seed and sampling parameters
- run at least 3 repetitions and report spread, not just the mean
- record everything from R17 in the result file

Nondeterminism deserves special attention. Identical requests can produce different outputs depending on what else was in the batch, because floating-point reduction order changes with batch composition. Module S9 covers why, and why this matters for evaluation gates.

## Lab 3 - Create your benchmark harness

Build a Python benchmark script that records:

```text
request ID
prompt token estimate
max_new_tokens
start time
first token time
finish time
status code
TTFT
E2E latency
output tokens
output TPS
```

Use streaming responses so you can measure first-token arrival correctly.

## Lab 3B - Roofline vs measured

For each of your three models:

1. Compute the bandwidth-bound decode ceiling using the formula above.
2. Measure actual decode tokens/sec at batch size 1, warm, 128 output tokens, 3 repetitions.
3. Record the achieved fraction of the ceiling.

Then change one thing at a time and re-measure:

- move 25% of layers to CPU
- enable/disable flash attention
- switch KV cache precision
- double the context size while keeping generated tokens constant

For each, predict the direction and magnitude of the change *before* running it.

## Deliverables

- `scripts/benchmark_streaming.py` - the harness, reused for the rest of the course
- `benchmarks/roofline.csv` with columns: `model, weight_bytes, ceiling_tps, measured_tps, fraction_of_ceiling, config_hash`
- `notes/PERFORMANCE_MODEL.md` explaining the bandwidth ceiling, Little's Law and the utilization knee in your own words

## Checkpoint questions

1. Estimate the decode ceiling for a 7B Q4 model on your GPU. Show your working.
2. Your measured throughput is 8% of the ceiling. List five candidate causes in the order you would check them.
3. 12 requests/second arrive and average latency is 6 seconds. How many concurrent sequences must the engine support?
4. Why does moving 10% of layers to the CPU often cost far more than 10% of throughput?
5. Why is a server at 95% GPU utilization a reliability problem?

---

# PHASE 2 - Quantization and Local Deployment

## Weeks 4-5

# Week 4 - Quantization Deep Dive

## Learning objectives

Understand quantization as a numerical representation and deployment decision, not a magic compression checkbox.

## Theory

### Floating point refresher

Review:

- FP32
- FP16
- BF16
- FP8 conceptually

Focus on exponent/mantissa trade-offs and hardware support.

### Integer / low-bit quantization

Understand:

- symmetric vs asymmetric quantization
- scale
- zero point
- per-tensor
- per-channel
- per-group
- group size
- calibration
- outliers
- weight-only vs weight-and-activation quantization

### GGUF

GGUF is a **container/model format**, not one specific quantization algorithm.

Study common llama.cpp quant families:

- Q4_0
- Q4_K_S
- Q4_K_M
- Q5_K_M
- Q6_K
- IQ variants

Use GGUF primarily for:

- llama.cpp
- Ollama
- CPU inference
- hybrid CPU/GPU inference
- edge/local deployment

### AWQ

Activation-Aware Weight Quantization protects important weight channels based on activation behavior.

Operationally important because AWQ is common in production GPU-serving stacks and supported by engines such as vLLM.

### GPTQ

Study:

- post-training quantization
- layer-wise error minimization
- calibration data
- second-order/Hessian intuition

Treat GPTQ as an important ecosystem format/algorithm. Avoid tying your knowledge to obsolete tooling implementations.

### EXL-style mixed-bit quantization

Understand mixed precision across weights and average bits-per-weight.

Use case:

- enthusiast/local NVIDIA deployment
- aggressively fitting larger models on small VRAM

Do not make it the only quantization approach you know for enterprise infrastructure.

### Quantization evaluation

Quantization should be validated on:

- downstream task quality
- instruction following
- structured output
- tool calling
- domain-specific accuracy
- perplexity when useful
- latency
- memory

A smaller quantization error metric is not the same thing as preserving your product's quality.

### FP8, W8A8 and modern datacenter precisions

On Hopper-class and newer hardware, FP8 changes the economics of serving because both weights and activations can be reduced with hardware support. Understand:

- weight-only quantization (W4A16, W8A16) versus weight-and-activation quantization (W8A8)
- why W8A8 helps compute-bound prefill while weight-only mainly helps bandwidth-bound decode
- FP8 KV cache as a separate decision from FP8 weights
- why FP8 is largely irrelevant on your RTX 3060 but central to any A100/H100 cost conversation

This is the clearest example in the course of a technique you must be able to reason about without being able to run it.

### Format support is not kernel support

A serving engine may accept a quantization format and still run it slowly, because the fast kernel for that format/hardware combination does not exist or is not selected. Always check:

- which kernel the engine reports selecting at startup
- whether the format is marked as supported *and* optimized for your compute capability
- whether a fallback path was silently taken

Related trap: quantization libraries intended for **training** memory savings are not serving formats. If a format exists mainly to make fine-tuning fit on a small GPU, do not deploy it for throughput-sensitive serving without benchmarking against a serving-oriented format.

### Measuring quantization damage properly

Perplexity is a weak signal and file size is not a quality metric. Use a layered approach:

1. **Logit-level divergence.** Compare the quantized model's output distribution against the higher-precision baseline on a fixed prompt set (KL divergence or top-1 agreement rate). This is cheap, sensitive and does not require a task dataset.
2. **Deterministic contract tests.** Structured output validity, tool-call schema conformance, instruction following. These usually break before free-text quality visibly degrades.
3. **Task quality with a confidence interval.** A 2-point difference on 20 questions is noise. Module S8 covers sample sizes.
4. **Long-context behaviour.** Quantization damage often shows up as degradation late in long contexts rather than on short prompts.

Known sensitivities worth remembering: quantization tends to hurt structured output, tool calling and multilingual behaviour before it hurts casual chat, and MoE models are often more sensitive than dense models of the same effective size because expert routing amplifies small errors.

### Calibration and leakage

Where an algorithm uses calibration data:

- the calibration set is part of the artifact and must be recorded
- calibrating on data resembling your evaluation set inflates your results
- domain-shifted calibration can measurably hurt your actual workload

Treat calibration data with the same discipline as training data.

## Lab 4 - Quantization comparison

Run at least two GGUF precisions of the same small model, for example:

```text
Q4_K_M
Q5_K_M
```

Measure:

- model file size
- VRAM
- RAM
- TTFT
- decode TPS
- quality on a 20-question mini evaluation set

## Lab 4B - Quantization damage measurement

Using a higher-precision variant as reference (Q8 or FP16 if it fits, otherwise the largest quant your machine can run):

1. Fix 50 prompts covering chat, extraction, JSON output and a tool call.
2. For each quantization, capture greedy outputs with a fixed seed.
3. Compute top-1 token agreement rate against the reference.
4. Compute structured-output validity rate (does the JSON parse, does it match the schema).
5. Score task quality and report a confidence interval, not a point estimate.

Add these columns to `benchmarks/quantization_comparison.csv`:

```text
top1_agreement_rate
json_valid_rate
toolcall_valid_rate
quality_score
quality_ci_low
quality_ci_high
```

Then answer: which measurement would have caught the degradation earliest, and which would you actually put in a CI gate?

## Deliverable

`benchmarks/quantization_comparison.csv`

and

`notes/QUANTIZATION_DECISION.md`

Your decision document should answer:

> Which quantization would I deploy on 6 GB VRAM and why?

---

# Week 5 - Ollama and llama.cpp Local Deployment

## Theory

Understand the difference between:

- model format
- inference runtime
- model manager
- API server
- client SDK

Ollama optimizes developer ergonomics and model management.

llama.cpp gives you more direct control over local inference behavior and is the main learning runtime for this course.

### CLI compatibility warning

llama.cpp's tooling has been through a naming transition. Recent builds ship a unified `llama` command (`llama serve`, `llama cli`, `llama bench`); older builds and most existing documentation use separate binaries (`llama-server`, `llama-cli`, `llama-bench`). Flag spellings have also shifted, for example flash attention moving from a boolean switch to an on/off/auto option, and `--parallel` also being available as `-np`.

The commands in this syllabus follow the unified CLI. If a flag is rejected:

```bash
llama serve --help | less        # or: llama-server --help
```

Read the help output of the build you actually installed, and record the build version in `VERSIONS.md`. Do not copy flags from blog posts, including this one, without checking.

### Memory mapping, locking and load behaviour

llama.cpp memory-maps GGUF files by default. This has real operational consequences:

| Option            | Effect                                    | When it matters                                         |
| ----------------- | ----------------------------------------- | ------------------------------------------------------- |
| default (mmap on) | Weights paged in on demand via page cache | Fast warm restarts, misleading RSS                      |
| `--no-mmap`     | Read the whole file into process memory   | Predictable memory accounting; slower cold start        |
| `--mlock`       | Pin pages, prevent eviction               | Prevents swap thrash during offload; risky at 16 GB RAM |

On a 16 GB machine running partial offload, mmap plus page cache means "how much RAM is this using" has several defensible answers. Measure RSS, page cache and available memory, and say which one you are reporting.

Also understand:

- prompt/slot caching, which many builds enable by default and which will silently make a repeated benchmark look faster
- how to disable caching for clean benchmarks, and how to exploit it deliberately in production
- `--slot-save-path` style slot persistence for skipping prefill on returning conversations

If your second benchmark run is much faster than your first, suspect the cache before you believe the improvement.

## Lab 5A - Install/validate Ollama

Example Linux install inside WSL2:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama -v
```

Run a safe small model first.

For a low-memory daemon configuration, use conservative settings such as:

```bash
OLLAMA_CONTEXT_LENGTH=4096 \
OLLAMA_NUM_PARALLEL=1 \
OLLAMA_MAX_LOADED_MODELS=1 \
OLLAMA_FLASH_ATTENTION=1 \
OLLAMA_KV_CACHE_TYPE=q8_0 \
ollama serve
```

In another shell, run your selected 3-4B quantized model.

Observe:

```bash
ollama ps
watch -n 1 nvidia-smi
```

## Lab 5B - llama.cpp server

Install a current llama.cpp build using the project's supported install method, or compile with CUDA if you intentionally want a build exercise.

Validate device recognition:

```bash
llama --version
llama --list-devices
```

Start a conservative server:

```bash
llama serve \
  -hf bartowski/Phi-3.5-mini-instruct-GGUF:Q4_K_M \
  -ngl all \
  --ctx-size 4096 \
  --parallel 1 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --alias phi35 \
  --metrics \
  --host 127.0.0.1 \
  --port 8080
```

Test the OpenAI-compatible API:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "phi35",
    "messages": [
      {"role": "user", "content": "Explain KV caching in 100 words."}
    ],
    "max_tokens": 128
  }'
```

## Lab 5C - 8B partial offload experiment

This is intentionally a systems lab.

Start an 8B Q4 model with **partial**, not full, GPU offload:

```bash
llama serve \
  -hf bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_S \
  -ngl 16 \
  --ctx-size 4096 \
  --parallel 1 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --alias llama8b \
  --metrics \
  --host 127.0.0.1 \
  --port 8080
```

Test GPU-layer values such as:

```text
12
16
20
22
```

Stop increasing when headroom becomes unsafe.

Record:

- GPU layers
- VRAM
- RAM
- TTFT
- decode TPS

Explain why performance changes.

## Lab 5D - MoE expert offload

Modern small local models are increasingly Mixture-of-Experts, which changes offload strategy completely. In an MoE model, expert weights dominate size but only a few experts activate per token, while attention and dense layers are used on every token. That asymmetry has an obvious exploit: **keep attention and dense layers on the GPU, push expert weights to system RAM.**

llama.cpp exposes this directly (`--cpu-moe` for all expert layers, `--n-cpu-moe N` for the first N), which is a fundamentally better trade than the layer-wise `-ngl` split for MoE architectures.

Using a small MoE GGUF model:

1. Baseline: `-ngl` layer-split offload only, tuned to just fit.
2. MoE-aware: full `-ngl` with `--n-cpu-moe` raised until it fits.
3. For each, record VRAM, RAM, TTFT, decode TPS and the maximum context you can hold.

Then answer:

- Why does MoE-aware offload beat layer-wise offload at equal VRAM?
- What is the freed VRAM best spent on: more context, more concurrency, or more expert layers on GPU?
- Which offload strategy degrades more gracefully as context grows?

This lab is directly transferable: the same reasoning governs how large MoE models are served on datacenter GPUs, only with the boundary drawn between GPUs rather than between GPU and CPU.

## Lab 5E - Cold start measurement

Measure and decompose cold start for your daily-driver model:

```text
process start -> model file read -> weights on device -> first token of first request -> steady state
```

Compare:

- first ever load (file not in page cache)
- warm load (file in page cache)
- load with `--no-mmap`
- load after `echo 3 | sudo tee /proc/sys/vm/drop_caches`

Record each phase separately. Cold start is the number that determines whether autoscaling can help you in Week 14, so understanding its components now pays off later.

## Deliverables

- `benchmarks/gpu_offload.csv`
- `benchmarks/moe_offload.csv`
- `benchmarks/cold_start.csv`
- `notes/LOCAL_ENGINE_COMPARISON.md`

The comparison should cover:

```text
Ollama vs llama.cpp
operability
configuration control
model management
CPU/GPU offload
MoE expert offload
model storage layout
chat template handling
default caching behaviour
cold start time
metrics
API compatibility
best use cases
which one you would put behind a gateway, and why
```

---

# PHASE 3 - Multi-User Serving and Production Inference Engines

## Weeks 6-8

# Week 6 - Continuous Batching and Scheduling

## Theory

### Why static batches fail for generative workloads

Requests have different:

- arrival times
- prompt lengths
- output lengths
- sampling parameters

Static batching can leave GPU capacity idle while waiting for long sequences.

### Continuous / in-flight batching

At each decoding iteration, the scheduler can retire completed sequences and admit work from new requests.

Conceptually:

```text
iteration 1: A B C
iteration 2: A B C
iteration 3: A B C
C completes
iteration 4: A B D
B completes
iteration 5: A E D
```

This improves aggregate utilization while making scheduler design important.

### Scheduler fairness

Study problems such as:

- short request starvation
- long prefill blocking decode
- head-of-line blocking
- priority requests
- tenant fairness
- preemption

### Chunked prefill

Large prefills can be split into chunks so decode work is not monopolized by a giant prompt.

Trade-off:

- improved responsiveness/fairness
- more scheduling complexity

### Slots, parallel sequences and how context is divided

In llama.cpp, `--parallel N` creates N slots that share the configured context. Setting a 4096 context with 4 parallel slots may give each slot roughly 1024 tokens rather than 4096 each. Misunderstanding this produces confusing truncation bugs that look like model failures.

For every engine you use, establish precisely:

- is the context limit per request or per server?
- how is KV memory divided or pooled across concurrent sequences?
- what happens when a request exceeds the per-slot budget: rejection, truncation, or queueing?
- can a long request preempt or block short ones?

Write the answers down per engine. This is exactly the kind of detail interviewers use to distinguish people who have run a server from people who have read about one.

### Cancellation and wasted work

A client that disconnects mid-stream does not automatically stop GPU work. Under load, abandoned requests can consume a meaningful fraction of capacity.

Understand:

- how your engine detects disconnects, and whether it aborts the sequence
- what a proxy in the middle does to disconnect propagation (this is where cancellation usually dies)
- why client-side timeouts without server-side cancellation make overload worse
- request deadlines as an admission-control mechanism

### Admission control at the engine boundary

Before the gateway work in Week 10, understand what the engine itself does when saturated: bounded queue, unbounded queue, immediate rejection, or preemption. An engine with an unbounded internal queue will happily accept work it cannot finish before clients time out, converting a throughput problem into a total outage.

## Lab 6 - llama.cpp concurrency test

Start:

```bash
llama serve \
  -hf bartowski/Phi-3.5-mini-instruct-GGUF:Q4_K_M \
  -ngl all \
  --ctx-size 4096 \
  --parallel 2 \
  --cont-batching \
  --batch-size 512 \
  --ubatch-size 128 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --alias phi35 \
  --metrics \
  --host 0.0.0.0 \
  --port 8080
```

Use an asyncio/httpx load generator at concurrency:

```text
1
2
4
8
```

Do not increase model size during this experiment.

Record:

- P50 TTFT
- P95 TTFT
- P50 E2E
- P95 E2E
- aggregate generated TPS
- per-request TPS
- queue depth/deferred requests
- VRAM
- GPU utilization

## Lab 6B - Cancellation behaviour

1. Start a long generation (1000+ output tokens).
2. Kill the client mid-stream.
3. Watch GPU utilization and the server's active-slot metric.

Determine whether work continued after disconnect, both directly against the engine and through a proxy. Then repeat with 8 concurrent requests where half disconnect early, and measure the effect on the survivors' latency.

Document the result in `notes/CANCELLATION.md`. Whatever you find, this becomes a required check in your capstone runbooks.

## Deliverable

`benchmarks/concurrency_curve.csv`

Create graphs later in Grafana; for now analyze the raw data.

## Checkpoint questions

1. With a 4096-token context and 4 parallel slots, what is the maximum prompt one request can send?
2. What happens to in-flight GPU work when a client disconnects, in your engine, through your proxy?
3. Why does an unbounded internal queue turn a slow service into a broken one?
4. Aggregate throughput rose 40% and per-user tokens/sec fell 30%. Is that a good change? What would you need to know to answer?

---

# Week 7 - PagedAttention, Prefix Caching and KV Management

## Theory

### The fragmentation problem

Naive KV allocation can reserve large contiguous buffers based on maximum sequence lengths even when requests use far less memory.

### Paged KV cache / PagedAttention

Think of KV memory as a block pool:

```text
KV blocks:
[1][2][3][4][5][6][7][8]

request A -> 1,4,7
request B -> 2,5
request C -> 3
```

Benefits:

- less fragmentation
- dynamic allocation
- easier recycling
- higher concurrency
- preemption support

### Prefix caching

Requests often share prefixes:

```text
system prompt
company policy
few-shot examples
shared RAG context prefix
```

If KV state for the common prefix can be reused, later requests may reduce prefill work and TTFT.

Learn:

- cache key correctness
- invalidation
- tenant isolation
- cache hit rate
- memory trade-offs

### Speculative decoding

Understand conceptually:

```text
small/draft model proposes tokens
large/target model verifies them
```

Goal: reduce sequential decode bottleneck when acceptance rate is good.

Do not make speculative decoding the first optimization you reach for. First fix model size, batching, KV policy and basic server configuration.

### Measuring prefix cache effectiveness

Prefix caching is only valuable if your real traffic shares prefixes. Before enabling it in production, characterise the workload:

- distribution of shared prefix length across requests
- cache hit rate at the block level
- how much of TTFT is prefill in the first place (if prefill is 10% of TTFT, perfect prefix caching wins you 10%)
- memory spent on cached blocks versus memory available for concurrency

The failure mode is spending KV memory on cache blocks that reduce the concurrency you could have had.

### Prefix caching as a security boundary

Cached KV state is derived from prompt content. If cache keys are not scoped correctly, a request from tenant B can hit a block populated by tenant A's request. Even without direct content leakage, timing differences can reveal whether a specific prefix has been seen before.

Requirements to understand:

- cache keys must include tenant identity where prompts can contain private data
- cache invalidation on model, template or sampling changes
- timing side channels as a real, documented class of concern
- whether your engine's cache is process-local, shared, or offloaded to storage

Add this to your Week 10 security notes. It is the most commonly overlooked risk in a prefix-caching rollout.

## Lab 7 - Shared-prefix benchmark

Construct two workloads:

1. requests with unrelated prompts
2. requests sharing a long common prefix

If your chosen engine/runtime supports prefix caching, compare TTFT and prompt processing cost.

Even if your local engine does not expose every optimization, produce a design note describing how you would measure it on vLLM/SGLang/TensorRT-LLM.

## Lab 7B - Speculative decoding

Speculative decoding is the one advanced optimization you can genuinely run on 6 GB, provided you pick a small enough pair. Draft model and target model must share a tokenizer.

1. Baseline: target model alone, decode TPS at batch size 1.
2. With a draft model, varying the number of drafted tokens (for example 2, 4, 8).
3. If your build supports it, an n-gram or prompt-lookup draft method, which needs no second model and works well on repetitive/extractive tasks.

Record: decode TPS, acceptance rate, VRAM, TTFT.

Then explain:

- Why does acceptance rate depend on the task? Test a summarisation prompt against a code-completion prompt.
- Why does speculative decoding help at low batch size but often hurt at high batch size?
- Why does it not improve prefill?
- At what acceptance rate does it become a net loss for you?

The last question is the important one. Speculative decoding is a bandwidth-for-compute trade, and if the GPU is already compute-saturated by batching, there is nothing to trade.

## Deliverables

- `notes/KV_AND_PREFIX_CACHING.md`
- `benchmarks/speculative_decoding.csv`
- one paragraph in `notes/SECURITY.md` on prefix-cache tenant isolation

---

# Week 8 - vLLM, SGLang, TensorRT-LLM and TGI Decision-Making

## Theory

### vLLM

Make vLLM your primary production engine to master.

Important concepts/features to understand:

- PagedAttention
- continuous batching
- chunked prefill
- prefix caching
- OpenAI-compatible serving
- distributed parallelism
- quantization support
- structured output
- multi-LoRA concepts
- speculative decoding
- metrics

### SGLang

Study SGLang as a peer production-serving architecture, especially:

- low-latency/high-throughput serving
- RadixAttention/prefix-oriented caching
- OpenAI-compatible APIs
- multi-GPU serving
- broad model support

You do not need to become an expert in two engines simultaneously. Be able to benchmark vLLM and SGLang and explain why an organization might choose one.

### TensorRT-LLM

Use when:

- NVIDIA hardware is fixed
- maximum throughput/cost efficiency matters
- engine-specific optimization effort is justified
- production fleet is large enough for deeper optimization

Study:

- in-flight batching
- paged KV cache
- KV reuse
- chunked context/prefill
- quantization
- parallelism
- disaggregated prefill/decode

### TGI

TGI entered maintenance mode in late 2025. Learn enough to:

- understand existing deployments
- migrate workloads
- recognize its architecture

For a fresh 2026 learning path, prioritize vLLM and SGLang.

### Verify engine defaults yourself

Serving engines change defaults between minor releases. Features that were opt-in become default, schedulers are rewritten, and flags are deprecated. Any document that lists current defaults, including this one, is a snapshot.

Build the habit of establishing ground truth from the running process:

```bash
# 1. read the actual startup log; engines print resolved configuration
vllm serve <model> ... 2>&1 | tee logs/vllm_startup.log

# 2. read the help for your installed version, not the website
vllm serve --help | less

# 3. confirm the version you are running
pip show vllm | head -3

# 4. check what the metrics endpoint actually exposes
curl -s localhost:8000/metrics | grep -E '^# (HELP|TYPE)' | head -50
```

Record the resolved configuration alongside every benchmark. "vLLM with default settings" is not a reproducible statement.

### What to establish about any engine

Use this checklist when evaluating an engine, including ones released after this syllabus was written:

```text
[ ] scheduling model (continuous batching? chunked prefill? preemption policy?)
[ ] KV management (paged? quantized KV? offload? reuse across requests?)
[ ] how max context and concurrency interact
[ ] admission control and queue behaviour under overload
[ ] quantization formats supported AND optimized on my hardware
[ ] structured output support and its performance cost
[ ] adapter/LoRA serving support
[ ] metrics exposed, and whether they include queue time and KV utilization
[ ] cancellation handling
[ ] parallelism options (TP/PP/EP/DP) and their minimum viable scale
[ ] release cadence, deprecation policy, and who maintains it
```

An engineer with this checklist can evaluate a new engine in a day. An engineer who memorised one engine's flags cannot.

### Offline versus online serving

Both major engines can also run as a library for offline batch inference, where there is no latency SLO and the only goal is throughput. Configuration for that mode is nearly the opposite of online serving: maximum batch size, maximum context, no concern for TTFT. Module S6 covers this properly. Note here that "which engine is faster" is meaningless without saying which of these two workloads you mean.

## Framework decision matrix

| Use case                                        | First choice to learn/use           |
| ----------------------------------------------- | ----------------------------------- |
| Easy local developer model                      | Ollama                              |
| Consumer GPU / CPU / edge / partial offload     | llama.cpp                           |
| General production GPU serving                  | vLLM                                |
| Alternative high-performance production serving | SGLang                              |
| NVIDIA-only maximum optimization                | TensorRT-LLM                        |
| Existing legacy TGI estate                      | TGI migration/maintenance knowledge |

## Lab 8A - vLLM on 6 GB

Use a small model. Do not use an 8B model for the first vLLM lab.

Create environment:

```bash
python3 -m venv ~/venvs/vllm
source ~/venvs/vllm/bin/activate
python -m pip install -U pip
pip install vllm
```

A conservative server configuration:

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct-AWQ \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype half \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.75 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 1024 \
  --enforce-eager
```

If OOM occurs, reduce in this order:

```text
max-model-len:           2048 -> 1024
max-num-seqs:            2 -> 1
gpu-memory-utilization:  0.75 -> 0.70
```

Do not hide memory problems by immediately adding a large CPU-offload configuration; it distorts the experiment.

## Lab 8B - Engine comparison

Run the same 20-request workload against:

- llama.cpp
- vLLM

Use models as similar in parameter count as practical. Do **not** interpret results as a pure engine benchmark if model/quantization formats differ. State the confounders.

## Lab 8C - Structured output cost

Constrained decoding is used in nearly every production LLM application and it is not free. Using vLLM or llama.cpp with grammar/JSON-schema constraints:

1. Baseline: unconstrained generation of a JSON object, measuring validity rate.
2. Constrained with a JSON schema, measuring validity rate, TTFT and decode TPS.
3. A deliberately complex schema (nested objects, enums, arrays, regex-constrained strings).

Record first-request versus subsequent-request TTFT separately, because grammar compilation is often a one-time cost per unique schema, and a workload with many distinct schemas behaves very differently from one with a few.

Module S1 covers the theory. The measurement matters more: most teams adopt structured output without ever quantifying what it costs them.

## Deliverables

`notes/INFERENCE_ENGINE_DECISION_RECORD.md`, written as an ADR (Architecture Decision Record):

```text
Context
Decision
Alternatives
Trade-offs
Local choice
Production choice
Migration path
```

Plus:

- `notes/ENGINE_CAPABILITY_MATRIX.md` completing the engine checklist above for llama.cpp and vLLM, with the version of each recorded
- `benchmarks/structured_output.csv`

---

# PHASE 4 - Core LLMOps Engineering

## Weeks 9-11

LLMOps begins where "the model runs" stops being sufficient.

# Week 9 - LLMOps Lifecycle, Reproducibility and Artifact Management

## Theory

### What LLMOps adds to MLOps

Traditional MLOps focuses heavily on:

- dataset versioning
- training
- model registry
- deployment
- monitoring

LLMOps adds or emphasizes:

- foundation-model dependency management
- prompt/template versioning
- quantization variants
- context policies
- sampling configuration
- tool schemas
- retrieval configuration
- structured-output contracts
- safety/policy configurations
- non-deterministic evaluation
- token and latency economics
- external model/API fallback policies

### Treat the serving configuration as an artifact

The deployed behavior is not just:

```text
model = X
```

It is closer to:

```text
model revision
+ tokenizer revision
+ chat template
+ quantization
+ inference engine version
+ engine flags
+ context limit
+ sampling defaults
+ system prompt
+ tool definitions
+ retrieval settings
```

All should be reproducible.

### Model registry concepts

You should be able to identify:

- source model ID
- exact revision/hash
- license
- quantization format
- quantizer version
- calibration dataset identifier if applicable
- tokenizer
- context policy
- engine compatibility
- benchmark results
- evaluation results
- approval stage

### Immutable promotion

Prefer:

```text
build once
validate
promote same artifact/config
```

over rebuilding differently in dev/staging/prod.

### Model supply chain

A model is third-party code plus third-party weights. Treat acquisition as a supply-chain problem.

- **Pin revisions by commit hash, never by branch or tag.** A tag can move.
- **Verify checksums** of downloaded weights and record them in the manifest.
- **Prefer formats that do not execute code on load.** Pickle-based checkpoints can run arbitrary code during deserialization; safetensors and GGUF do not have that property. Never load a pickle-format checkpoint from an unvetted source.
- **Record the quantizer, not just the quantization.** "Q4_K_M" produced by two different maintainers with different imatrix data are different artifacts with different quality.
- **Track licences per model** and per derivative. Quantized re-uploads sometimes lose licence files.
- **Vendor or mirror what you depend on.** Models are deleted, renamed and made gated without notice, and a model that disappears mid-incident is an outage.

### Prompt and configuration registry

System prompts and templates change behaviour as much as model weights, and they change far more often. Requirements:

- prompts stored as versioned files or registry entries, never inline in application code
- a stable identifier per prompt version that appears in traces and logs
- the ability to answer "which prompt version produced this output" for any historical request
- evaluation results attached to prompt versions, not just model versions
- rollback of a prompt without a redeploy, with the same gates as a model change

### Configuration validation as code

Your model manifest should be schema-validated in CI, and validation should include semantic checks a schema cannot express:

```text
[ ] required fields present
[ ] revision is a pinned hash, not a branch
[ ] context_length is within the model's supported maximum
[ ] context x parallel_sequences fits the measured KV budget
[ ] quantization is supported by the declared runtime
[ ] evaluation thresholds are present and non-trivial
[ ] a rollback target is declared and exists
```

The last item catches the most common real failure: a deployment with no defined way back.

### Endpoint versioning and deprecation

Consumers depend on behaviour, not just on your API schema. Decide and document:

- whether a model upgrade is a new endpoint version or a silent in-place change
- how long the previous version stays available
- what constitutes a breaking behavioural change (output format? tone? latency profile? token cost?)
- how consumers are notified and how you verify migration

## Lab 9 - Create a model manifest

Create:

`configs/model-manifest.yaml`

Example fields:

```yaml
model:
  logical_name: local-assistant
  source: huggingface
  repo: example/model
  revision: pinned-revision
  quantization: Q4_K_M
  runtime: llama.cpp

serving:
  context_length: 4096
  parallel_sequences: 1
  kv_cache_dtype: q8_0
  max_output_tokens: 256

validation:
  benchmark_file: benchmarks/baseline.csv
  evaluation_set: eval/golden.jsonl
  min_quality_score: 0.90
  max_p95_ttft_seconds: 3.0
```

The exact thresholds are illustrative; choose values from your own machine.

## Lab 9B - Manifest validation

Extend `configs/model-manifest.yaml` with supply-chain and rollback fields:

```yaml
model:
  logical_name: local-assistant
  version: 3
  source: huggingface
  repo: example/model
  revision: 7f3c1a9e2b...        # pinned commit hash
  file: model-Q4_K_M.gguf
  sha256: 9a1f...
  quantizer: maintainer/tool-version
  license: apache-2.0
  license_reviewed: true

runtime:
  engine: llama.cpp
  engine_version: b1234
  container_digest: sha256:...

serving:
  context_length: 4096
  parallel_sequences: 1
  kv_cache_dtype: q8_0
  max_output_tokens: 256
  chat_template: templates/model-v3.jinja
  sampling_defaults:
    temperature: 0.2
    top_p: 0.95

prompts:
  system_prompt: prompts/assistant-v7.md

validation:
  benchmark_file: benchmarks/baseline.csv
  evaluation_set: eval/golden.jsonl
  min_quality_score: 0.90
  max_p95_ttft_seconds: 3.0
  max_vram_mb: 5200

rollback:
  previous_version: 2
  previous_manifest: configs/archive/manifest-v2.yaml
```

Write `scripts/validate_manifest.py` that enforces the checklist above and exits non-zero on failure. This script becomes the first stage of your Week 11 pipeline.

## Deliverable

- `configs/model-manifest.yaml`
- `notes/LLM_ARTIFACT_LIFECYCLE.md`

---

# Week 10 - Containers, APIs, Gateways and Routing

## Theory

### Why put a gateway in front of the model server?

A model server should not automatically be your public internet edge.

The gateway can own:

- TLS
- authentication
- authorization
- rate limiting
- request size limits
- model routing
- tenant quotas
- retries where safe
- request IDs
- access logs
- circuit breakers

vLLM's own documentation notes that built-in API-key handling should not be treated as complete endpoint security; production hardening generally belongs at a reverse proxy/gateway boundary.

### Request routing

Study routing strategies:

- round robin
- least connections
- least outstanding requests
- queue-depth-aware
- token-aware
- prefix-cache-aware
- model-aware
- tenant-aware

### Why request count is misleading

Compare:

```text
request A: 100 input + 50 output tokens
request B: 20,000 input + 2,000 output tokens
```

Both are one HTTP request, but have very different infrastructure cost.

### Backpressure

An overloaded LLM endpoint should not accept infinite work.

Study:

- bounded queues
- 429 vs 503
- client retries
- exponential backoff
- jitter
- deadlines
- cancellation
- admission control

### Streaming

Understand Server-Sent Events / streaming response implications:

- connection duration
- load balancer idle timeout
- client disconnect handling
- request cancellation
- proxy buffering

### Token-aware rate limiting

Rate limiting by requests per minute is nearly meaningless for LLM traffic, because request cost varies by orders of magnitude. Understand the mechanics of doing it properly:

- **Two-phase accounting.** Input tokens are known at admission; output tokens are not. Reserve against `max_tokens` at admission, then reconcile against actual usage on completion.
- **Token buckets with separate input and output rates**, since they consume different resources.
- **Concurrency limits per tenant** in addition to rate limits, because concurrency is what consumes KV memory.
- **What to do when a tenant exceeds its budget mid-stream**: truncate with a clear finish reason, or let it complete and charge against the next window. Both are defensible; silence is not.
- **429 with `Retry-After` versus 503**, and what each tells a well-behaved client.

### Degradation and fallback

An LLM service has more graceful-degradation options than a typical web service. Know them and their costs:

| Strategy                                          | Cost              |
| ------------------------------------------------- | ----------------- |
| Route to a smaller/faster model                   | Quality drop      |
| Reduce max output tokens                          | Truncated answers |
| Disable optional stages (reranking, verification) | Quality drop      |
| Serve a cached or templated response              | Staleness         |
| Shed load with a clear error                      | Availability drop |
| Queue with an honest wait estimate                | Latency           |

Decide these in advance and encode them in configuration. Under incident pressure nobody invents a good degradation policy.

### Streaming through a proxy

Streaming is where reverse proxies silently break LLM services. The specifics matter:

- response buffering must be disabled, or the whole point of streaming is lost (`proxy_buffering off` in NGINX and its equivalents)
- read timeouts must exceed the maximum generation duration, not the typical one
- keepalive and idle timeouts apply to long-lived streams
- gzip and other transforming filters interfere with SSE
- HTTP/1.1 chunked versus HTTP/2 behaviour differs
- client disconnects must propagate upstream (see Week 6)

Test all of it deliberately. A proxy that buffers a 60-second stream into one response passes every functional test and fails every user.

## Lab 10A - Containerize the gateway

Create a small reverse-proxy layer in front of llama.cpp or vLLM.

Logical architecture:

```text
client
  |
  v
NGINX / API gateway
  |
  v
local inference server
```

Implement:

- `/health`
- request ID propagation
- max request size
- basic request logging
- upstream timeout appropriate for generation

## Lab 10B - Model routing exercise

Create two logical endpoints:

```text
/v1/models/fast   -> small model
/v1/models/quality -> larger/partially-offloaded model
```

Even if you cannot keep both loaded simultaneously on 6 GB, implement the routing/config model and document the real hardware limitation.

## Lab 10C - Token-aware limiting and degradation

Extend your gateway with:

1. Per-API-key token budgets using two-phase accounting (reserve on admission, reconcile on completion).
2. A per-key concurrency cap enforced independently of the rate limit.
3. `429` responses with `Retry-After` when a budget is exhausted.
4. One degradation path: when the upstream queue exceeds a threshold, reduce `max_tokens` or route to a smaller model, and record that it happened in a response header and a metric.

Then verify with a load test:

- a heavy tenant cannot starve a light tenant
- streaming still works through the proxy with buffering disabled
- a client disconnect actually stops upstream work
- the degradation path triggers and is visible in metrics

## Lab 10D - Streaming proxy verification

Deliberately misconfigure and observe. Enable response buffering, then measure TTFT as seen by the client. Set the proxy read timeout below your generation time. Record what each misconfiguration looks like from the client side, because these are the symptoms you will have to diagnose later.

## Deliverables

- `gateway/` with configuration under version control
- `notes/API_GATEWAY_AND_ROUTING.md`
- `notes/DEGRADATION_POLICY.md` listing degradation steps in the order you would apply them
- `notes/SECURITY.md` covering auth, tenant isolation, log redaction and prefix-cache scoping

---

# Week 11 - CI/CD for LLM Serving

## Theory

### CI stages for inference infrastructure

A good pipeline may include:

```text
lint
 -> unit tests
 -> API contract tests
 -> build container
 -> vulnerability scan
 -> model/config validation
 -> smoke inference
 -> quality evaluation
 -> latency regression test
 -> artifact publish
 -> deploy staging
 -> load test
 -> canary
 -> production promotion
```

### What should trigger a re-evaluation?

- model revision
- quantization change
- tokenizer change
- chat template change
- system prompt change
- inference-engine upgrade
- CUDA/container-base change
- context change
- scheduler configuration change
- sampling default change

### Canary rollout

Example:

```text
v1 95%
v2  5%
```

Compare:

- error rate
- TTFT
- E2E
- output quality
- tool-call success
- safety/policy behavior
- token usage

### Rollback

Define rollback before deployment.

Do not rely on "we can rebuild the old image". Keep a previously validated immutable artifact and configuration available.

### Gating on noisy metrics

LLM quality evaluation is noisy, and a naive gate either blocks good releases or passes bad ones. Before writing a gate, decide:

- **Sample size.** A 10-prompt set cannot detect a 5% quality change. Module S8 covers how to size a set.
- **Deterministic versus judged tests.** Deterministic tests (schema validity, tool-call correctness, exact-match extraction) belong in blocking gates. Judged or scored tests belong in advisory gates or canary comparisons until you have calibrated them.
- **Comparison against baseline, not against an absolute.** Gate on `new >= baseline - delta`, where delta is derived from your measured run-to-run variance, not chosen by intuition.
- **Flake policy.** What happens on a borderline result: rerun, escalate, or block? Decide once and automate it.
- **Latency gates need percentiles and repetitions**, and must be run on hardware comparable to the baseline. A latency gate on shared CI runners measures the CI runner.

### Cost as a release gate

A change can preserve quality and latency while increasing cost, most commonly by making outputs longer or increasing tool-call rounds. Track tokens per successful task as a gated metric alongside latency.

### Shadow traffic

Before canarying, consider replaying real traffic against the new configuration without serving its responses. This gives you production-representative latency and token-cost data with zero user risk. Requirements: request capture with redaction, a replay harness, and comparison tooling. It does not validate quality on its own, since nobody sees the outputs, so pair it with offline evaluation.

## Lab 11 - Local CI simulation

Build a shell or Python pipeline that runs:

1. config validation
2. API health check
3. 10-prompt golden evaluation
4. latency smoke test
5. returns non-zero if thresholds fail

Example conceptual gate:

```text
quality >= baseline - allowed_delta
P95 TTFT <= threshold
HTTP error rate == 0 during smoke test
```

## Lab 11B - Variance-calibrated gates

1. Run your golden evaluation set five times against an unchanged configuration.
2. Compute the run-to-run spread of every metric you intend to gate on.
3. Set gate thresholds outside that observed noise band.
4. Now introduce a real regression (a worse quantization, a broken template, a lower context limit) and verify each gate fires.
5. Introduce a change that should be neutral and verify no gate fires.

A gate that has never been proven to fire is not a gate. A gate that fires on noise gets disabled by the third person who hits it.

## Deliverables

- `scripts/validate_release.py`
- a sample CI configuration
- `notes/RELEASE_GATES.md` documenting each gate, its threshold, the measured noise band that justifies the threshold, and the evidence that it fires correctly

---

# PHASE 5 - Observability, Reliability and Evaluation

## Weeks 12-13

# Week 12 - Metrics, Logs, Traces and LLM Observability

## Theory

### The three observability pillars

**Metrics:** aggregate system behavior.

Examples:

- TTFT histogram
- E2E histogram
- queue depth
- active requests
- GPU utilization
- VRAM
- token counters

**Logs:** discrete events.

Examples:

- load failure
- OOM
- upstream timeout
- invalid request
- model reload

**Traces:** one request's path across components.

Example:

```text
API gateway
  -> RAG retrieval
  -> reranking
  -> prompt assembly
  -> inference queue
  -> prefill
  -> decode
  -> post-processing
```

### LLM-specific request tracing

Capture metadata such as:

- trace/request ID
- model
- model revision
- prompt tokens
- completion tokens
- TTFT
- generation latency
- total latency
- finish reason
- error
- retrieval span
- tool calls
- evaluation scores

Do not casually store sensitive prompts/responses. Learn redaction and sampling policies.

### Prometheus metric types

Understand:

- counter
- gauge
- histogram
- summary concept

Histograms matter for P95/P99 latency.

### Percentiles

Never monitor only averages.

A service with:

```text
P50 = 500 ms
P95 = 8 s
P99 = 30 s
```

can have an acceptable-looking mean while giving a bad user experience.

### Metric cardinality

LLM metrics invite catastrophic label cardinality: user ID, prompt hash, session ID, full model path. Every unique label combination is a separate time series, and a metrics backend can be taken down by a well-intentioned dashboard.

Rules:

- labels for bounded sets only (model, model version, endpoint, tenant tier, status class)
- never label with user ID, request ID, prompt content or prompt hash
- per-request detail belongs in traces and logs, not metrics
- token counts are values, not labels

### GPU metrics

`nvidia-smi` in a loop is not monitoring. Use a proper exporter (`dcgm-exporter` or an equivalent `nvidia-smi`-based exporter) so GPU memory, utilization, temperature, power and throttling appear in the same Prometheus/Grafana views as your inference metrics. Correlating a latency spike with a clock throttle is impossible if the two live in different tools.

### Trace sampling and data protection

Full-fidelity tracing of prompts and completions is a data-protection liability and a storage cost. Decide explicitly:

- sampling rate for normal traffic, and always-sample rules for errors and slow requests
- what is stored: nothing, hashes, redacted text, or full text
- retention period per data class
- who can read traces containing user content
- how a deletion request propagates to your observability stack

Write the policy down before you turn tracing on. Retrofitting redaction after prompts are already stored is expensive.

### Metrics you will have to define yourself

Engines expose infrastructure metrics. Several operationally critical signals are yours to instrument:

- prompt/template version in use
- structured-output validation failure rate
- tool-call failure rate
- retrieval hit quality
- cache hit rate (response and semantic)
- degradation-path activations
- tokens per successful task
- cost per tenant

These are the metrics that tell you whether the product works, as distinct from whether the server is up.

## Lab 12A - Prometheus + Grafana

Start llama.cpp with metrics enabled.

Verify:

```bash
curl http://localhost:8080/metrics
```

Create `observability/prometheus.yml`:

```yaml
global:
  scrape_interval: 2s

scrape_configs:
  - job_name: llamacpp
    metrics_path: /metrics
    static_configs:
      - targets:
          - host.docker.internal:8080
```

Create `observability/docker-compose.yml`:

```yaml
services:
  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml:ro
    extra_hosts:
      - "host.docker.internal:host-gateway"

  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    volumes:
      - grafana-data:/var/lib/grafana

volumes:
  grafana-data:
```

Start:

```bash
cd observability
docker compose up -d
```

Build panels for:

- active requests
- deferred/waiting requests
- KV utilization where exposed
- generated token rate
- prompt token rate
- GPU memory from a GPU exporter if you later add one

## Lab 12B - vLLM metrics

Point Prometheus at a vLLM test server and identify metrics for:

- TTFT
- E2E latency
- queue time
- token throughput

Build P50/P95 charts.

## Lab 12C - Langfuse / OpenTelemetry

Add a tracing layer around your application request.

Trace at least:

```text
incoming HTTP request
retrieval
prompt construction
LLM call
post-processing
```

Use OpenTelemetry concepts so the tracing model remains portable.

Langfuse is useful here because it combines LLM tracing with prompt/evaluation workflows and can be self-hosted. Current Langfuse SDKs are OpenTelemetry-oriented.

## Lab 12D - GPU exporter and correlation

Add a GPU exporter to your Prometheus stack and build a single dashboard row containing, on a shared time axis:

- P95 TTFT
- queue depth / waiting requests
- GPU memory used
- GPU utilization
- SM clock and throttle reason

Then run a load test until latency degrades, and identify from the dashboard alone whether the cause was queueing, memory pressure or thermal throttling. Save the dashboard JSON and a screenshot of the degradation.

## Lab 12E - Redaction

Implement prompt/completion redaction in your tracing layer and prove it works: send prompts containing synthetic emails, card numbers and API keys, then inspect what was stored. Document what redaction misses, because it always misses something.

## Deliverables

- `observability/` including the GPU exporter
- exported Grafana dashboard JSON
- alert rules from R13
- `notes/OBSERVABILITY_RUNBOOK.md`
- `notes/TELEMETRY_DATA_POLICY.md` covering sampling, redaction, retention and access

---

# Week 13 - SLOs, Reliability, Evaluation and Incident Response

## Theory

### SLI vs SLO vs SLA

**SLI:** measured indicator.

Example:

```text
P95 TTFT
```

**SLO:** engineering target.

Example:

```text
99% of requests receive first token within 2 seconds
```

**SLA:** external contractual commitment.

### Suggested inference SLIs

- availability
- HTTP error rate
- TTFT
- E2E latency
- TPOT/ITL
- queue time
- request cancellation rate
- tokens/sec
- KV pressure
- GPU memory
- OOM/restart count

### Error budgets

Learn the concept of permitting a controlled amount of unreliability and using the remaining error budget to govern release velocity.

### LLM quality is also an operational metric

A server can be perfectly healthy while the LLM is wrong.

Therefore production LLMOps combines:

```text
system health
+
model/output quality
```

### Evaluation categories

Build evaluation layers:

1. deterministic contract tests
2. task-quality tests
3. structured-output validation
4. tool-use tests
5. retrieval tests
6. safety/policy tests
7. latency/cost tests
8. regression comparisons

### Incident classes

Practice diagnosing:

- OOM after context limit change
- latency spike after engine upgrade
- queue explosion under load
- model quality regression after quantization
- prompt-template breakage
- tokenizer mismatch
- GPU unavailable after restart
- gateway timeout during streaming
- model download/storage failure

### Burn-rate alerting

Alerting on "P95 exceeded the SLO right now" produces noise. Alerting on error-budget burn rate produces actionable pages. The pattern is to combine a fast window and a slow window so that only sustained, significant burn pages a human. Concrete rules are in R13.

### Incident severity and communication

Define severity levels before you need them, and tie each to a response expectation:

| Severity | Example                                        | Response                         |
| -------- | ---------------------------------------------- | -------------------------------- |
| SEV1     | Endpoint down, or wrong-model responses served | Immediate, page, roll back first |
| SEV2     | SLO breach affecting many users                | Urgent, mitigate then diagnose   |
| SEV3     | Degraded quality, elevated errors for a subset | Same-day                         |
| SEV4     | Cosmetic or single-tenant, workaround exists   | Backlog                          |

Note the LLM-specific SEV1: **serving correct-looking output from the wrong model, template or prompt version**. Every system health check passes while every answer is subtly wrong. Detecting this requires the identity of the serving artifact to be present in responses or traces, which is why Week 9's versioning work is a reliability control and not just paperwork.

### Additional incident classes

Add these to your practice set:

- prefix cache serving a cross-tenant hit after a key-scoping bug
- disk exhaustion from accumulated model downloads
- CUDA/driver mismatch after a host update, so the GPU disappears from a container
- tokenizer/template mismatch after an engine upgrade, producing quiet quality loss
- a runaway agent loop generating unbounded tokens against one tenant's budget
- a downstream tool timing out and holding LLM sequences open
- silent fallback to CPU inference, where the service is "up" at 2% of expected throughput

The last one deserves a specific alert. It is common, it is invisible in error rates, and it looks like a mysterious latency regression.

### Postmortems

Every failure injection in Lab 13 gets a written postmortem: timeline, detection, contributing causes, what would have detected it sooner, and one concrete change (an alert, a gate, a limit, a runbook entry). The habit of converting incidents into controls is what separates operations from firefighting.

## Lab 13 - Failure injection

Intentionally cause:

### Scenario A - Queue overload

Send more concurrent requests than the server handles comfortably.

Observe:

- queue time
- TTFT
- E2E latency

### Scenario B - Memory pressure

Increase context gradually until headroom becomes unsafe.

Do not deliberately hard-crash the workstation if avoidable. Stop when metrics indicate an imminent OOM.

### Scenario C - Bad release

Change a serving parameter so latency clearly regresses, run your release-validation script and verify it fails the deployment gate.

### Scenario D - Silent CPU fallback

Force the engine to run without GPU acceleration (wrong build, hidden device, or zero GPU layers) and observe. Does anything alert? How long would it take you to notice in production? Then write the detection rule.

### Scenario E - Wrong artifact served

Deploy a configuration that loads a different model or template than the manifest declares. Verify whether any check catches it. Then build the check: assert the resolved artifact identity at startup and expose it as a metric and in response metadata.

## Deliverables

`runbooks/INFERENCE_INCIDENTS.md`, covering every incident class in this week with:

```text
symptoms
metrics to inspect
likely causes
safe mitigation
permanent remediation
rollback condition
```

Plus:

- `notes/SLO_DEFINITION.md` with each SLI, its measurement point, its target and its error budget
- alert rules committed under `observability/alerts/` (recipes in R13)
- one postmortem per injected failure, each ending in a concrete control

---

# PHASE 6 - Enterprise Scaling and GPU Platform Engineering

## Weeks 14-15

These weeks are mostly architecture/theory on your current machine, with optional cloud labs.

# Week 14 - Kubernetes, GPU Scheduling and Autoscaling

## Theory

### Why Kubernetes enters the picture

Kubernetes helps with:

- scheduling
- desired state
- rollout
- health management
- service discovery
- secrets/config
- autoscaling ecosystem
- multi-node operations

It does **not** make LLM inference efficient automatically.

### GPU scheduling concepts

Study:

- node labels
- taints/tolerations
- resource requests/limits
- NVIDIA device plugin concepts
- GPU node pools
- topology considerations
- MIG concept

### Readiness vs liveness

Inference servers can take a long time to load a model.

**Liveness:** is the process alive enough to recover without restart?

**Readiness:** should traffic be sent to it now?

A model-loading pod should normally be alive but not ready.

### Rolling updates and GPU scarcity

A standard deployment may try to create a new pod before deleting the old one.

On a cluster with no spare GPU, that rollout can deadlock.

Understand:

- maxSurge
- maxUnavailable
- canaries
- blue/green deployment
- GPU capacity reservations

### Autoscaling

CPU utilization is often a poor autoscaling signal for GPU inference.

Potential signals:

- queue depth
- waiting requests
- tokens queued
- TTFT
- active sequences
- GPU utilization
- KV pressure

Scale-up latency is complicated by model loading time.

### Model storage

Study trade-offs:

- baked into container image
- downloaded on startup
- shared object storage
- local NVMe cache
- model prefetch/init containers

Large model images create operational problems.

### GPU sharing

A GPU is not always dedicated to one pod. Understand the options and their isolation properties:

| Mechanism        | Isolation                     | Use case                                  |
| ---------------- | ----------------------------- | ----------------------------------------- |
| Exclusive device | Full                          | Production serving, the default choice    |
| Time-slicing     | None (memory not partitioned) | Dev/test, bursty low-priority work        |
| MPS              | Partial, concurrent kernels   | Multiple small models, careful tuning     |
| MIG              | Hardware-partitioned          | Multi-tenant on supported datacenter GPUs |

The critical point for inference: time-slicing does **not** partition memory, so two pods on one time-sliced GPU can OOM each other. MIG partitions memory but at fixed granularities that may not match your model.

### Disruption, priority and preemption

- **PodDisruptionBudgets** prevent voluntary disruption from taking down all replicas at once, which matters when model load time is minutes.
- **PriorityClasses** let production inference preempt batch or dev workloads for scarce GPUs.
- **Node drains** during cluster upgrades will evict inference pods; with slow model loading and no spare GPU capacity, this is an availability event rather than a routine operation.
- **Spot/preemptible GPUs** need graceful shutdown, in-flight request draining and fast re-scheduling. Streaming responses complicate draining because connections are long-lived.

### Scale-up latency is the whole problem

Autoscaling GPU inference is dominated by time-to-ready:

```text
scale decision -> node provisioning (0-10 min) -> image pull (1-10 min)
  -> model download (1-20 min) -> weight load (0.5-5 min) -> warmup -> ready
```

Mitigations, in rough order of effectiveness: pre-provisioned warm capacity, model caching on node-local storage, small images with weights fetched separately, prefetch via init containers or a DaemonSet, aggressive scale-up with lazy scale-down, and queue-based admission that buys time rather than dropping traffic.

The honest conclusion for most teams is that GPU inference autoscaling absorbs *predictable* load variation, and that unpredictable spikes are handled by queueing and degradation rather than by scaling. Say this out loud in interviews; it is the answer that demonstrates operating experience.

### Platform layers above Kubernetes

Know what exists and what problem each solves: KServe and Ray Serve as model-serving platform layers, KEDA and custom-metrics HPA for queue-based scaling, and the inference-aware gateway/routing extensions that route by KV-cache locality and queue depth rather than round robin. You are not expected to deploy these on 6 GB. You are expected to know why plain round-robin load balancing across LLM replicas leaves substantial performance on the table.

## Lab 14 - Write Kubernetes manifests without deploying

Create conceptual manifests for:

- inference Deployment
- Service
- ConfigMap
- Secret reference
- readiness probe
- GPU resource request

Document how they would differ between:

```text
local RTX 3060
single A100
4x A100
8x H100
```

Extend your manifests to include:

- a PodDisruptionBudget
- a PriorityClass for production inference
- an init container that pre-fetches the model to a node-local volume
- readiness and liveness probes with timeouts justified by your measured cold start from Lab 5E
- `terminationGracePeriodSeconds` justified by your maximum streaming response duration
- an HPA or KEDA scaler definition using queue depth rather than CPU, with a comment explaining the scale-up latency it cannot overcome

Every probe timeout and grace period in the file must trace back to a number you measured in an earlier week. That is the point of the exercise.

## Deliverable

`k8s/`

plus

`notes/GPU_K8S_DESIGN.md`

---

# Week 15 - Distributed Inference and Capacity Planning

## Theory

### Tensor parallelism

Split tensors/layers' matrix work across GPUs.

Reasons:

- model does not fit on one GPU
- increase compute bandwidth

Costs:

- frequent collective communication
- topology sensitivity

### Pipeline parallelism

Different layer groups execute on different GPUs/stages.

Understand bubbles and pipeline scheduling conceptually.

### Data parallel / replica serving

Multiple independent model replicas handle different requests.

Often ideal when the model fits on one GPU and the goal is serving more users.

### Expert parallelism

Important for Mixture-of-Experts models.

Study routing and communication implications at a conceptual level.

### Context parallelism / sequence parallel concepts

Understand why very long contexts can require distribution across devices.

### Disaggregated prefill/decode

At large scale, prefill and decode have different resource profiles.

Architecture:

```text
request
  |
  v
prefill workers
  |
  | KV transfer
  v
decode workers
  |
  v
streamed output
```

This is an advanced pattern supported by modern high-performance serving stacks. Learn it after aggregated serving.

### Capacity planning

Begin with workload distributions, not an arbitrary requests-per-second number.

Collect:

```text
prompt tokens P50/P95/P99
output tokens P50/P95/P99
arrival rate
concurrency
TTFT SLO
TPOT/ITL SLO
model
precision
context policy
```

Estimate:

- model replicas
- KV capacity
- throughput ceiling
- safe utilization
- headroom
- failure tolerance

### Cost metrics

Useful metrics:

```text
$/1M input tokens
$/1M generated tokens
GPU-hours / 1M tokens
average GPU utilization
cost per successful task
```

Do not optimize only cost/token if quality drops enough to reduce successful-task rate.

### Utilization targets and headroom

Pick a target utilization from the queueing behaviour in Week 3, not from a wish to look efficient. Then account for what headroom buys:

- burst absorption
- failure tolerance (if one of N replicas dies, the rest must absorb its load)
- rollout capacity (a rolling update needs spare GPU capacity or it deadlocks)
- the fact that latency SLOs are violated long before saturation

A capacity plan that assumes 95% utilization is a plan to breach the SLO.

### Batch versus online capacity

Offline/batch inference (module S6) can use a different configuration on the same hardware and is a legitimate lever: run batch work in low-traffic windows on capacity you already pay for, at maximum batch size and with no latency target. Many organisations discover their GPU bill is dominated by a batch workload that was accidentally configured for online serving.

## Lab 15 - Capacity planning worksheet

Create a spreadsheet or Markdown table for an imaginary production service:

```text
model:              8B or 70B
traffic:            chosen by you
P50 prompt:         800 tokens
P95 prompt:         5,000 tokens
P50 output:         200 tokens
P95 output:         1,000 tokens
P95 TTFT target:    2 s
availability:       99.9%
```

Compare architectures:

1. one model per GPU replica
2. tensor-parallel model
3. quantized model with more replicas

Explain which metric determines your choice.

## Lab 15B - Worked capacity model

Build the model in a spreadsheet, showing formulas rather than only results:

```text
Inputs
  peak arrival rate            R  req/s
  P50/P95 prompt tokens
  P50/P95 output tokens
  target P95 TTFT
  target per-user output rate  tok/s
  measured per-replica throughput at target latency

Derived
  average latency              L  = TTFT + output_tokens / per_user_rate
  required concurrency         C  = R x L                      (Little's Law)
  concurrency per replica      Cr = f(KV budget, max-num-seqs)
  replicas for throughput      Nt = C / Cr
  replicas for KV capacity     Nk = total_KV_needed / KV_per_replica
  replicas required            N  = max(Nt, Nk) / target_utilization
  plus failure tolerance       N' = N + 1 (or N x 1.5 across zones)

Cost
  GPU-hours per month
  $ per 1M input tokens
  $ per 1M output tokens
  $ per successful task
```

Then compare three architectures (single-GPU replicas, tensor-parallel, quantized with more replicas) on the same inputs and state which term in the model decides the answer. Module S10 provides a fully worked numeric example to check your reasoning against.

## Deliverables

- `notes/CAPACITY_PLAN.md`
- `analysis/capacity_model.xlsx` or a scripted equivalent with visible formulas
- a sensitivity note: which single input, if wrong by 2x, most changes your answer

---

# PHASE 7 - Capstone

## Week 16

Build a small production-style local inference platform.

## C1. Required architecture

```text
                       +----------------+
client/load generator -> API gateway    |
                       +--------+-------+
                                |
                                v
                       +----------------+
                       | inference API  |
                       | llama.cpp/vLLM |
                       +--------+-------+
                                |
                                v
                           RTX 3060

metrics -----------------> Prometheus ----> Grafana
traces ------------------> Langfuse/OTel
logs --------------------> local structured logs
```

## C2. Repository layout

```text
local-llm-platform/
|
+-- README.md
+-- configs/
|   +-- model-manifest.yaml
|
+-- inference/
|   +-- llamacpp/
|   +-- vllm/
|
+-- gateway/
|   +-- nginx.conf
|
+-- load-test/
|   +-- benchmark_streaming.py
|   +-- concurrent_requests.py
|
+-- evaluation/
|   +-- golden.jsonl
|   +-- evaluate.py
|
+-- observability/
|   +-- docker-compose.yml
|   +-- prometheus.yml
|   +-- dashboards/
|
+-- runbooks/
|   +-- OOM.md
|   +-- HIGH_TTFT.md
|   +-- QUEUE_OVERLOAD.md
|
+-- benchmarks/
|   +-- baseline.csv
|   +-- concurrency.csv
|
+-- k8s/
|   +-- conceptual-production-manifests/
|
+-- scripts/
    +-- validate_release.py
```

## C3. Functional requirements

Your capstone must provide:

1. OpenAI-compatible inference endpoint.
2. Quantized local model that fits safely on 6 GB.
3. Controlled context limit.
4. Controlled concurrency.
5. Streaming responses.
6. Health/readiness concept.
7. Gateway/reverse proxy.
8. Concurrent load generator.
9. Prometheus scrape.
10. Grafana dashboard.
11. Request tracing.
12. Golden evaluation set.
13. Release-validation script.
14. At least three incident runbooks.
15. Benchmark results.
16. Production-scale architecture document explaining how the design changes on A100/H100 infrastructure.

## C4. Required experiments

### Experiment A - Concurrency curve

Run:

```text
1 user
2 users
4 users
8 users
16 users
```

Stop a run early if the machine becomes unstable or VRAM headroom becomes unsafe.

Plot:

- concurrency vs P95 TTFT
- concurrency vs P95 E2E
- concurrency vs aggregate TPS
- concurrency vs per-user TPS
- concurrency vs queue depth

### Experiment B - Context curve

Run safe context sizes:

```text
1024
2048
4096
```

Measure memory and TTFT.

### Experiment C - Quantization curve

Compare two quantizations of the same model.

### Experiment D - GPU offload curve

For an 8B model, compare several `-ngl` values.

### Experiment E - Release regression

Change one configuration so performance becomes worse. Verify your validation gate rejects the release.

## C5. Capstone write-up

Your README should answer:

1. Why did you choose this model?
2. Why this quantization?
3. How much VRAM remains at idle and under load?
4. What limits concurrency first?
5. What is your observed saturation point?
6. How does TTFT behave as concurrency rises?
7. What is the difference between per-user TPS and aggregate TPS?
8. What happens as context grows?
9. Why would vLLM or SGLang be preferable at production scale?
10. When would TensorRT-LLM justify additional engineering effort?
11. How would you deploy this on A100/H100 GPUs?
12. What SLOs would you define?
13. How would you autoscale?
14. How would you prevent one tenant from consuming all KV capacity?
15. How would you canary a new quantization?
16. What telemetry would trigger rollback?

## C6. Acceptance criteria

Grade your own capstone against this before declaring it finished. Partial credit is fine; self-deception is not.

| Criterion    | Evidence required                                                                 |
| ------------ | --------------------------------------------------------------------------------- |
| Reproducible | Someone else can start the stack from the repo and a README, with pinned versions |
| Measured     | Every claim in the README traces to a committed CSV                               |
| Predicted    | At least five experiments have a written pre-registered prediction                |
| Bounded      | Load beyond capacity produces 429s, not timeouts or an OOM                        |
| Observable   | A degradation can be diagnosed from dashboards alone                              |
| Gated        | A deliberate regression is caught automatically                                   |
| Recoverable  | Rollback is demonstrated, not just described                                      |
| Honest       | Confounders and failed experiments are documented                                 |
| Scaled       | The production architecture document explains what changes at fleet scale and why |

## C7. Optional stretch goals

In rough order of value:

1. **Semantic or response cache** in the gateway, with hit-rate and cost-saving measurement (module S4).
2. **Embedding + reranker endpoints** alongside generation, to feel the difference between encoder and decoder serving profiles (module S3).
3. **A LoRA-served endpoint** where two adapters share one base model (module S2).
4. **Structured-output endpoint** with a schema registry and validation metrics (module S1).
5. **Speculative decoding** enabled behind a flag, with acceptance-rate monitoring.
6. **Offline batch pipeline** reusing the same model artifact under a throughput-optimized config (module S6).
7. **Shadow-traffic replay** harness for release validation.
8. **Cloud lab:** run one experiment on a rented A100/H100 and compare it against your local scaling predictions. This is the single most valuable optional item, because it tests whether your mental model generalises.

## C8. Presenting the work

Write a two-page summary aimed at a hiring manager or platform lead, containing:

- the architecture in one diagram
- three graphs (concurrency curve, context curve, quantization comparison)
- your measured saturation point and the resource that caused it
- one surprising result and what it changed in your understanding
- what you would do with 8x the VRAM and what you would do with 8x the traffic

The last question separates people who tuned a local server from people who can reason about a fleet.

---

---

# Part III - Supplementary Modules

These modules cover topics that appear in nearly every production LLM platform but do not fit neatly into a single week. Each one is 2-4 hours and slots into the week indicated. Treat them as required if the topic is relevant to your target role, optional otherwise.

---

# S1. Structured Output and Constrained Decoding

**Slots into:** Week 8
**Why it matters:** Most production LLM traffic is not free-form chat. It is JSON extraction, tool calls and classification, where an unparseable response is a failed request regardless of how good the prose was.

## Theory

### Three ways to get structured output

| Approach             | Mechanism                        | Failure mode                                      |
| -------------------- | -------------------------------- | ------------------------------------------------- |
| Prompt and hope      | Ask for JSON in the prompt       | Invalid output, silently drifting rate            |
| Retry and validate   | Parse, reject, retry             | Latency and cost multiplier, unbounded tail       |
| Constrained decoding | Mask invalid tokens at each step | Structurally valid but possibly semantically poor |

Constrained decoding is the only approach that guarantees the shape of the output. It does not guarantee the content is correct, and that distinction is where teams get burned: a schema-valid response with hallucinated field values passes every structural check.

### How constrained decoding works

At each decoding step, the sampler is restricted to tokens that could continue a valid string in the target grammar or schema. Implementations compile the schema into a state machine and precompute, per state, which vocabulary tokens are permissible.

Consequences that show up in operations:

- **Compilation cost.** Building the state machine for a complex schema is not free and typically happens on first use of that schema. A workload with thousands of distinct schemas pays this repeatedly; a workload with five schemas pays it once.
- **Per-token masking cost.** Usually small, but non-zero, and worse for large vocabularies and complex grammars.
- **Interaction with batching.** Different requests in one batch may use different grammars, which complicates the fast path.
- **Interaction with speculative decoding and prefix caching.** Support is uneven; verify rather than assume.
- **Tokenizer alignment.** Grammars operate on text, models operate on tokens, and the mapping is imperfect. This is the source of subtle bugs where a schema-valid string cannot actually be produced by the tokenizer's token boundaries.

### Quality effects

Constraining a model can reduce output quality, because the model's preferred token is sometimes masked and the forced alternative pushes generation onto a lower-probability path. Effects to watch:

- reasoning quality drops when the model is forced into a rigid structure immediately, which is why "reason first in a free-text field, then emit structured fields" often outperforms a fully constrained response
- enum fields with values that tokenize awkwardly can bias selection
- required fields in an unnatural order can degrade content
- heavily quantized models suffer more under constraint, since their distributions are already distorted

Design rule: constrain the **shape**, and give the model a free-text field for the thinking that shape would otherwise prevent.

### Tool calling as a special case

Tool/function calling is structured output plus a protocol. Operationally you must track:

- tool-call validity rate (does it parse, does it match the declared schema)
- tool-selection accuracy (right tool, right arguments)
- tool schemas as versioned artifacts subject to the same evaluation gates as prompts
- what happens when the model calls a tool that no longer exists
- token cost of tool definitions, which are prepended to every request and are often the largest fixed cost in an agent system

That last point is worth measuring: large tool definitions in the system prompt can dominate prefill, which makes prefix caching disproportionately valuable for agent workloads.

## Lab S1

1. Define three schemas: simple flat object, nested with arrays and enums, and one with regex-constrained strings.
2. For each, measure across your local engines: first-request TTFT, subsequent TTFT, decode TPS, validity rate, and task accuracy against a labelled set.
3. Compare against a prompt-only baseline with a retry loop, and compute the effective cost per successful structured response including retries.
4. Test the reasoning-field pattern: fully constrained response versus a schema with a free-text `reasoning` field first. Measure accuracy on a task requiring multi-step reasoning.

## Deliverable

`notes/STRUCTURED_OUTPUT.md` answering: which approach would you deploy, what does it cost you, and what would you monitor to detect degradation?

---

# S2. Multi-LoRA and Adapter Serving

**Slots into:** Week 9
**Why it matters:** Serving 50 fine-tuned variants as 50 full model deployments is unaffordable. Serving them as adapters over one shared base model is the standard answer, and it introduces a whole artifact lifecycle.

## Theory

### The mechanism

A LoRA adapter is a pair of low-rank matrices per targeted layer, applied as an additive correction to the base weights. Adapters are small (megabytes rather than gigabytes), so many can be held alongside one set of base weights.

Two ways to serve them:

| Mode                           | Behaviour                                     | Trade-off                                      |
| ------------------------------ | --------------------------------------------- | ---------------------------------------------- |
| **Merged**               | Adapter folded into base weights at load time | Full speed, one variant per deployment         |
| **Dynamic (multi-LoRA)** | Adapter applied at inference, per request     | Many variants on one GPU, some throughput cost |

Dynamic serving requires kernels that can apply different adapters to different sequences within the same batch. The per-request routing is what makes it operationally interesting: one deployment, many logical models.

### What you must understand as an operator

- **Memory:** base weights once, plus adapter weights per loaded adapter, plus a cap on concurrently loaded adapters. Adapter rank drives size.
- **Throughput cost:** batching sequences that use different adapters is less efficient than batching identical ones. Grouping requests by adapter improves throughput at the cost of latency fairness, which is the same trade-off as prefix-cache-aware routing.
- **Cold adapter loading:** an adapter not currently resident must be fetched and loaded, adding latency to the first request. This is a mini cold-start problem with its own cache-hit dynamics.
- **Base model coupling:** an adapter is valid only against the exact base model and revision it was trained on. Upgrading the base model invalidates every adapter. This is the single biggest operational hazard in adapter serving, and it means your base model upgrade is a fleet-wide re-training and re-validation event.
- **Quantization interaction:** applying adapters over a quantized base is supported in some stacks and not others, and quality behaviour differs from adapters over a full-precision base.

### Adapter lifecycle

Everything in Week 9 applies per adapter, plus:

```text
adapter_id
base_model + exact revision   (hard compatibility constraint)
training data reference
rank / target modules
evaluation results against the adapter's own task set
owner / tenant
promotion stage
deprecation date
```

You now have a many-to-one artifact graph rather than a single deployment. Design questions to be able to answer:

1. Who is allowed to publish an adapter, and what gates apply?
2. How do you evaluate 50 adapters when the base model changes?
3. How do you prevent one tenant's adapter from consuming all adapter slots?
4. How do you attribute cost across adapters sharing one GPU?
5. What is the blast radius of a bad base model upgrade?

The third and fifth questions are where platform engineering lives.

## Lab S2

On 6 GB, use a small base model and two small adapters (train trivial ones or use published ones for a supported base).

1. Serve the base model alone; record baseline throughput.
2. Serve with two adapters loaded; route requests to adapter A, adapter B and the base.
3. Measure: VRAM per adapter, throughput with a single-adapter batch versus a mixed-adapter batch, and first-request latency for a cold adapter.
4. Deliberately break compatibility: point an adapter at a different base revision and document the failure mode.

If your hardware cannot run this, write the design note instead: how you would serve 50 tenant adapters on 4 GPUs, including routing, memory budget, promotion gates and base-upgrade procedure.

## Deliverable

`notes/ADAPTER_SERVING.md`

---

# S3. Serving Embeddings, Rerankers and Classifiers

**Slots into:** Week 10
**Why it matters:** If you came from RAG, your retrieval path has embedding and reranking models in it. They are usually a larger share of request volume than the LLM and they behave nothing like it. Most RAG latency problems live here, not in generation.

## Theory

### A completely different workload profile

| Property           | Generative LLM               | Embedding / reranker            |
| ------------------ | ---------------------------- | ------------------------------- |
| Architecture       | Decoder-only, autoregressive | Usually encoder-only            |
| Passes per request | One prefill + N decode steps | One forward pass                |
| KV cache           | Central concern              | None                            |
| Latency profile    | TTFT + streaming             | Single latency number           |
| Batching           | Continuous, in-flight        | Static batching works well      |
| Bottleneck         | Bandwidth during decode      | Compute, and often tokenization |
| Typical QPS        | Low                          | High                            |
| Output size        | Variable, unbounded          | Fixed                           |

Because there is no KV cache and no decode loop, static batching is genuinely appropriate: you can pad to a fixed shape and saturate the GPU. This is the one place in the course where the Week 6 argument against static batching does not apply, and understanding *why* is a good test of whether you internalised it.

### Operational specifics

- **Batching is the dominant lever.** Throughput can improve by an order of magnitude with proper batch sizes, since a single short text barely occupies the GPU.
- **Truncation policy is a correctness issue.** Embedding models have short maximum sequence lengths. Silent truncation of a long document produces an embedding of its first paragraph, which is a retrieval-quality bug that no infrastructure metric will show you.
- **Tokenization can be the bottleneck** at high QPS on short texts, and it usually runs on CPU.
- **Normalisation and pooling must match indexing.** If documents were embedded with mean pooling and normalisation, queries must be too. Mismatches degrade retrieval silently.
- **Model changes are migrations, not deploys.** Changing an embedding model invalidates the entire vector index. Plan re-indexing, dual-write and cutover. This is the most expensive model upgrade in a typical RAG system and it should appear in your release process explicitly.
- **Rerankers are cross-encoders**, so cost scales with query-document pairs, not documents. Reranking 100 candidates is 100 forward passes and often costs more than the generation step it precedes.
- **Dimension and dtype choices** affect index size and memory as much as retrieval quality; quantized or truncated embeddings are a legitimate cost lever with measurable quality cost.

### End-to-end latency budget

For a RAG request, write out the budget and measure each term:

```text
embed query        (10-40 ms)
vector search      (5-50 ms)
rerank candidates  (50-300 ms)   <- frequently the largest non-LLM term
prompt assembly    (1-5 ms)
LLM prefill        (100-2000 ms)
LLM decode         (streaming)
```

Teams routinely optimize the LLM while the reranker consumes 30% of TTFT. The lesson is to measure the whole path before optimizing any part of it, which is exactly what the Week 12 tracing work gives you.

## Lab S3

1. Serve a small embedding model locally (llama.cpp exposes an embedding mode and an OpenAI-compatible `/v1/embeddings` endpoint; sentence-transformers or an ONNX runtime also work).
2. Measure throughput at batch sizes 1, 8, 32, 128 for short and long inputs. Plot texts/second against batch size and identify the knee.
3. Serve a reranker and measure latency versus candidate count (5, 20, 50, 100).
4. Build the full RAG latency budget for a realistic query and identify the largest term.
5. Demonstrate the truncation bug: embed a long document, embed only its first paragraph, and compare the vectors.

## Deliverable

- `benchmarks/embedding_batching.csv`
- `notes/RETRIEVAL_SERVING.md` including your latency budget and an embedding-model migration plan

---

# S4. Caching Layers: Prefix, Response and Semantic

**Slots into:** Week 7 (prefix) and Week 10 (response/semantic)
**Why it matters:** Caching is the highest-leverage cost optimization available in LLM serving, and the easiest to get dangerously wrong.

## Theory

### Four distinct caches

| Cache                               | Stores                                 | Saves                 | Risk                                                                 |
| ----------------------------------- | -------------------------------------- | --------------------- | -------------------------------------------------------------------- |
| **KV / prefix cache**         | Attention state for shared prefixes    | Prefill compute       | Cross-tenant leakage if keys are unscoped                            |
| **Response cache (exact)**    | Full response for an identical request | Everything            | Staleness; personalised answers served to the wrong user             |
| **Semantic cache**            | Response keyed by embedding similarity | Everything            | **Serving a wrong answer to a similar-but-different question** |
| **Slot / conversation cache** | KV state for an ongoing conversation   | Re-prefill of history | Memory cost; correctness on branch/edit                              |

The first is an inference-engine feature. The rest live in your application or gateway, and they are your responsibility.

### Exact response caching

Cheap and safe if the key is right. The key must include everything that changes the output:

```text
model + revision + quantization
prompt (system + user, fully rendered)
sampling parameters (including seed)
tool definitions
structured-output schema
tenant / user, where responses could be personalised
```

Omit any of these and you serve a response generated under different conditions. Temperature above zero also means an exact-match cache freezes one sample of a distribution, which may or may not be acceptable.

Realistic hit rates are low for chat and high for well-defined machine-driven workloads (classification, extraction, repeated report generation). Measure before building.

### Semantic caching: use with real caution

A semantic cache returns a stored response when a new query is *similar* to a previous one. The failure mode is not a slow answer, it is a **confidently wrong answer**, and it is invisible in every infrastructure metric you have.

Consider: "What is our refund policy for orders over $100?" versus "...under $100?". These are near-identical in embedding space and have opposite correct answers. Negations, numbers, dates, names and units are all poorly represented by similarity.

If you deploy one:

- set a conservative similarity threshold and validate it against real query pairs from your own traffic
- exclude queries containing numbers, negations, dates or entity names from cache hits
- never cache across tenants or users where responses could be scoped
- log every hit with the original query, the matched query and the similarity score, so incorrect hits can be audited after the fact
- expose a hit-rate metric **and** an incorrect-hit rate measured by sampling
- give users a way to bypass it, and make hits identifiable in the response

The honest summary: semantic caching is a cost optimization that trades correctness for money. Fine for FAQ deflection, unacceptable for anything where a wrong answer has consequences. Know how to build one, and know how to argue against it.

### Cache invalidation

Every cache must be invalidated on: model or revision change, quantization change, template change, system prompt change, tool schema change, or retrieval corpus change. The standard implementation is to include a version hash of the entire serving configuration in the cache key, so that a configuration change orphans the old entries automatically rather than requiring a purge.

## Lab S4

1. Add an exact-match response cache to your gateway with a key that includes the full serving-configuration hash.
2. Replay a realistic query log and measure hit rate, latency saving and token saving.
3. Demonstrate invalidation: change the system prompt and verify old entries are not served.
4. Build a semantic cache with a configurable threshold. Construct 20 query pairs that are similar but have different correct answers, and find the threshold at which incorrect hits begin. Report the hit rate you would need to accept to reach an acceptable incorrect-hit rate.

## Deliverable

`notes/CACHING.md` with your measured semantic-cache threshold curve and a recommendation you would defend.

---

# S5. MoE, Multimodal and Hybrid Architectures on Small GPUs

**Slots into:** Week 5
**Why it matters:** The naive "params x bits" mental model breaks on every architecture that is not a dense text-only transformer, and by 2026 most interesting small models are one of those exceptions.

## Theory

### Mixture-of-Experts

An MoE model routes each token to a small subset of expert FFNs. The consequences invert the usual assumptions:

```text
memory  scales with TOTAL parameters
compute scales with ACTIVE parameters
```

A 30B model with 3B active needs 30B-worth of weight memory but generates at roughly 3B-model speed. That is an excellent deal on a GPU with enough memory and a difficult one on 6 GB.

What follows for operations:

- **Weight memory is the constraint, throughput is not.** This is the opposite of dense models, where the two move together.
- **Expert offload is the right lever** (see Lab 5D): attention and dense layers on GPU, expert weights in system RAM. Only a few experts are read per token, so the PCIe cost is far lower than moving whole layers.
- **Routing is load-imbalanced.** Some experts are hot; at scale this creates uneven work distribution across GPUs holding different experts, which is the core difficulty of expert parallelism.
- **Batching changes the memory access pattern.** More sequences in a batch activate more distinct experts per step, so an offloaded MoE degrades faster with concurrency than a dense model does.
- **Quantization sensitivity is higher**, because router decisions amplify small numerical differences.

### Multimodal (vision/audio) models

Non-text input becomes tokens, and the accounting is unintuitive.

- An image is tiled and encoded, producing anywhere from tens to thousands of tokens depending on resolution and the model's tiling scheme. **A single high-resolution image can cost more prefill than a long document.**
- The vision encoder is extra weights and extra compute that exist only during prefill, and it may have its own memory spike.
- Prefill dominates: a VLM request is often almost entirely prefill, which changes the latency profile and makes TTFT the whole story.
- Prefix caching frequently does not apply to multimodal inputs, and support varies by engine.
- **Capacity planning must be in tokens, not requests**, and a request-based rate limit is catastrophic here: one user uploading high-resolution images can consume the capacity of a hundred text users.

Operational rule: rate-limit and price multimodal traffic on resolved token counts, and cap input resolution at the gateway.

### Hybrid and long-context architectures

Sliding-window attention, interleaved local/global layers, latent/compressed KV and SSM-style recurrent layers all break the linear KV formula from Week 2. Each shifts the memory/context trade-off, and each has uneven engine support.

The practical takeaway is a process, not a fact: **for any model you intend to serve, read its config and determine what the KV cost per token actually is before you plan capacity.** The formula in Week 2 is the dense full-attention case, which is now a special case rather than the general one.

## Lab S5

1. Complete Lab 5D (MoE expert offload) if you have not.
2. Serve a small vision-language model. Send the same query with images at three resolutions and record resolved input tokens, TTFT and VRAM. Compute the token cost per megapixel.
3. Take the config files of three models with different attention schemes and compute KV bytes per token for each. Compare against the naive dense formula and explain each divergence.

## Deliverable

`notes/ARCHITECTURE_MEMORY_MODELS.md` with a table of KV cost per token per architecture, and a gateway policy for multimodal input limits.

---

# S6. Offline and Batch Inference

**Slots into:** Week 6
**Why it matters:** A large share of real LLM compute is not interactive. Document processing, dataset labelling, evaluation runs, embedding backfills and report generation have no user waiting, which means the correct configuration is close to the opposite of online serving.

## Theory

### Different objective, different configuration

| Dimension        | Online serving                | Offline batch                 |
| ---------------- | ----------------------------- | ----------------------------- |
| Objective        | Latency SLO                   | Throughput and cost per token |
| TTFT             | Critical                      | Irrelevant                    |
| Batch size       | Bounded by latency            | As large as memory allows     |
| Context limit    | Restricted to protect density | Whatever the work needs       |
| Queueing         | Backpressure and rejection    | Fine, work through it         |
| Failure handling | Fail fast, return an error    | Checkpoint and resume         |
| Scaling signal   | Queue depth and TTFT          | Completion deadline           |
| Preemption       | Unacceptable                  | Perfectly acceptable          |

Running batch work through an online endpoint is one of the most common sources of unnecessary GPU spend, and it also damages interactive latency because long prefills monopolise the scheduler.

### Engineering a batch pipeline

Requirements that differ from an online service:

- **Idempotency and checkpointing.** A 6-hour job that dies at hour 5 must resume, not restart. Key outputs by input hash.
- **Deterministic ordering is not guaranteed** by continuous batching; if order matters, carry an explicit index.
- **Sorting inputs by length** improves throughput substantially by reducing padding and scheduling waste.
- **Cost accounting per job**, so the batch bill is attributable.
- **Failure isolation**: one malformed input should not kill the job.
- **Rate-limit awareness** if any part of the pipeline calls an external API.

### Scheduling batch alongside online

Options, in increasing sophistication:

1. Time-window separation (batch overnight on the same hardware).
2. Separate replicas with a lower priority class, preempted by online demand.
3. Shared replicas with request priorities, where batch work fills scheduling gaps.

Option 3 is the most efficient and the hardest to get right, because a long batch prefill can still block interactive decode unless chunked prefill and priority scheduling are both working.

### Evaluation runs are batch workloads

Your Week 11 evaluation gate is itself a batch job. Configuring it as one, with maximum batch size and no latency target, is often the difference between an evaluation suite that runs on every commit and one that gets skipped because it takes too long.

## Lab S6

1. Take 500 prompts and process them through your online endpoint at the concurrency you configured for interactive use. Record wall-clock time and tokens/second.
2. Reconfigure the same model for throughput (large batch, higher context, no latency constraint) and process the same 500 prompts, either offline as a library or via the reconfigured server.
3. Compare total time, tokens/second and peak VRAM.
4. Add length-sorting to the batch path and re-measure.
5. Add checkpointing, kill the job halfway, and verify it resumes correctly.
6. Convert your golden evaluation set to run through the batch path and measure the speedup.

## Deliverable

- `benchmarks/batch_vs_online.csv`
- `scripts/batch_inference.py` with checkpointing and length-sorting
- `notes/BATCH_INFERENCE.md` stating the throughput ratio you measured and what you would do with it

---

# S7. Guardrails and Safety in the Serving Path

**Slots into:** Week 10
**Why it matters:** Almost every production deployment has input/output checks in the request path. They have latency, cost and failure characteristics that are frequently ignored until they cause an incident.

## Theory

### Where checks can live

```text
gateway (pre)  -> input validation, size limits, policy classifier
                  |
inference      -> constrained decoding, stop sequences, token limits
                  |
gateway (post) -> output validation, schema check, policy classifier
                  |
async          -> sampled review, offline scoring, alerting
```

Each placement trades latency against coverage. Synchronous post-checks are the expensive ones because they cannot start until generation finishes.

### Streaming versus output checking: the core conflict

You cannot fully validate an output you have already streamed to the user. The options:

| Approach                                         | Effect                                               |
| ------------------------------------------------ | ---------------------------------------------------- |
| Buffer fully, check, then send                   | Destroys streaming UX; TTFT becomes total latency    |
| Stream, check in chunks                          | Partial coverage; a violation may already be visible |
| Stream, check async, retract                     | Requires client cooperation; awkward but honest      |
| Stream, rely on input checks and model behaviour | Fastest, least coverage                              |

There is no free option. Pick deliberately, document the choice, and make sure whoever owns the risk knows which one they have.

### Operational properties of guardrail models

A policy classifier is another model with its own serving profile:

- it adds a forward pass to every request, on both input and output paths
- it competes for the same GPU unless separately provisioned
- it has its own false-positive/false-negative trade-off, and the threshold is a product decision
- it can become the availability bottleneck: if the guardrail is down, do you fail open or fail closed?

**Fail-open versus fail-closed must be an explicit, documented decision.** Fail-open preserves availability and drops the control; fail-closed preserves the control and drops availability. Both are wrong in some contexts.

### Prompt injection is an application-architecture problem

An LLM cannot reliably distinguish instructions from data. Retrieved documents, tool outputs and user content all arrive as tokens with equal authority. Mitigations are architectural rather than model-level:

- least-privilege tool permissions; a tool the model cannot call cannot be abused
- human confirmation for consequential or irreversible actions
- treating all model output as untrusted input to downstream systems
- separating retrieval context from instruction context and never granting retrieved content authority
- output encoding and validation before anything acts on model output

As the platform owner, your contribution is enforcing tool permission boundaries, per-tenant isolation and audit logging, not filtering prompts.

## Lab S7

1. Add a synchronous input check to your gateway and measure the TTFT increase.
2. Add an output check and measure the two variants: fully buffered, and chunked streaming validation.
3. Kill the guardrail service and verify your documented fail-open/fail-closed behaviour actually happens.
4. Measure the throughput cost when guardrail and main model share your single GPU.

## Deliverable

`notes/GUARDRAILS.md` with measured latency cost per placement and your documented failure policy.

---

# S8. Evaluation Sets and Statistics

**Slots into:** Week 11
**Why it matters:** Every quality gate in this course depends on an evaluation set. A badly built set produces confident, wrong decisions, which is worse than no gate.

## Theory

### Building a golden set

Properties of a useful set:

- **Derived from real traffic** where possible, sampled to cover the actual distribution rather than the interesting cases.
- **Stratified** across task types, input lengths, difficulty and edge cases, with the strata recorded so you can score them separately.
- **Deterministically scoreable where possible.** Extraction, classification, schema conformance and tool selection can be scored exactly; free-text quality cannot.
- **Held out and access-controlled.** A set that leaks into prompt engineering iterations stops measuring generalisation.
- **Versioned**, with a changelog. Adding hard cases makes scores drop for reasons unrelated to the model, and without a version you will misattribute that drop.
- **Large enough to detect the effect you care about**, which is a statistical question, not a matter of taste.

### Sample size, honestly

For a pass/fail metric, the uncertainty on a measured rate is roughly:

```text
standard error  ~=  sqrt( p x (1-p) / n )
95% interval    ~=  measured rate  +/-  2 x standard error
```

At p = 0.9:

| n    | 95% interval width (approx) |
| ---- | --------------------------- |
| 20   | +/- 13 points               |
| 50   | +/- 8 points                |
| 100  | +/- 6 points                |
| 500  | +/- 2.6 points              |
| 1000 | +/- 1.9 points              |

So the 20-question set in Week 4 can detect a catastrophic regression and nothing subtler. That is a legitimate use, but the limitation must be stated. **A gate that claims to detect a 3% quality change needs several hundred examples.**

Paired comparison helps considerably: scoring the same items under both configurations and analysing the differences removes item difficulty as a source of variance, and detects smaller effects with fewer examples than two independent samples would.

### LLM-as-judge, used responsibly

Judges are useful and biased. Known issues: position bias, verbosity bias, self-preference toward outputs from similar models, and sensitivity to the judge's own prompt version.

Minimum discipline:

- calibrate against human labels on a subset and report agreement
- randomise position in pairwise comparisons
- pin and version the judge model and its prompt, and re-calibrate when either changes
- prefer pairwise comparison over absolute scoring
- never use a single judge score as the only blocking gate
- track judge cost, which can exceed the cost of the system under test

### Beyond averages

Report distributions and slices, not means. A change that improves the average while breaking one important stratum is a regression. Slice by task type, input length, tenant, and language at minimum.

## Lab S8

1. Build a 200-item stratified evaluation set, recording strata and provenance for each item.
2. Score two quantizations, computing per-stratum results and confidence intervals.
3. Run a paired analysis and compare the detectable effect size against the unpaired analysis.
4. Add an LLM-as-judge scorer, calibrate against your own labels on 50 items, and report the agreement rate.
5. Compute the minimum sample size your gate needs to detect the smallest regression you would care about.

## Deliverable

- `eval/golden.jsonl` with strata metadata and a version
- `eval/README.md` documenting provenance, versioning policy and the detectable effect size
- `analysis/eval_stats.py`

---

# S9. Determinism, Reproducibility and Batch Invariance

**Slots into:** Week 3
**Why it matters:** People assume that greedy decoding with a fixed seed gives identical outputs. In a batched serving engine it often does not, and this surprises teams in the middle of debugging something else.

## Theory

### Why identical requests can differ

Even at temperature 0:

1. **Batch composition changes reduction order.** Many GPU kernels split work differently depending on batch shape, and floating-point addition is not associative. A different split gives slightly different sums.
2. **Tiny logit differences flip argmax** when two candidate tokens are close in probability, and one flipped token changes everything after it.
3. **Kernel selection can vary** with shape, autotuning or library version.
4. **Chunked prefill and prefix caching** change how a prompt is processed, which can change the numerics of its own KV state.
5. **Quantized KV cache** adds rounding that depends on what else is in the cache.

The term for the underlying property is **batch invariance**: whether a kernel produces bit-identical results regardless of batch composition. Standard high-performance kernels are generally not batch-invariant, and making them so costs throughput. Some stacks now offer a batch-invariant or deterministic mode; expect to pay for it.

### What this means operationally

- **Reproducibility of outputs is not free.** Do not promise bit-identical responses unless you have verified them under concurrent load, not just at batch size 1.
- **Evaluation gates must tolerate this.** Run your set at fixed concurrency, and treat small score movements as noise until you have measured your own run-to-run variance (Lab 11B).
- **Debugging is affected.** "It works when I run it alone" may be literally true.
- **Caching interacts with it.** An exact-match cache freezes one particular sample, which is arguably a feature.
- **Reproducibility means the configuration, not the tokens.** Record everything needed to rerun the experiment, and report distributions rather than single outputs.

### What you can control

| Control                                               | Effect                                          |
| ----------------------------------------------------- | ----------------------------------------------- |
| Fixed seed                                            | Necessary, not sufficient                       |
| Greedy decoding                                       | Removes sampling variance, not numeric variance |
| Batch size 1, no concurrency                          | Usually reproducible; not how you serve         |
| `enforce-eager` / disabling graph capture           | Removes one source of variation                 |
| Deterministic/batch-invariant mode where offered      | Strongest guarantee, costs throughput           |
| Recording the full config and reporting distributions | Always correct                                  |

## Lab S9

1. Send the same prompt 20 times, greedy, fixed seed, at concurrency 1. Count distinct outputs.
2. Repeat at concurrency 8 with unrelated filler requests in flight. Count distinct outputs.
3. Repeat with varying batch composition (change what the other requests are). Count distinct outputs.
4. Repeat with a quantized KV cache versus a full-precision KV cache.
5. If your engine offers a deterministic mode, measure the throughput cost of enabling it.

Then write down what you would tell a stakeholder who asks for "reproducible LLM outputs".

## Deliverable

`notes/DETERMINISM.md`

---

# S10. Cost Modeling: A Worked Example

**Slots into:** Week 15
**Why it matters:** Capacity and cost conversations are where infrastructure engineers earn credibility. Being able to produce a defensible number, with stated assumptions, is a distinguishing skill.

## The scenario

```text
Service:            internal document assistant
Peak arrival rate:  8 requests/second
P50 prompt:         900 tokens      P95 prompt: 5,000 tokens
P50 output:         250 tokens      P95 output: 900 tokens
SLO:                P95 TTFT <= 2 s, per-user output >= 20 tokens/s
Availability:       99.9%
Model:              8B class, served in a quantized format
```

## Step 1 - Convert requests to tokens

```text
input tokens/s   =  8 x 900   =  7,200
output tokens/s  =  8 x 250   =  2,000
```

Immediately useful: the workload is prefill-heavy by token count but decode-heavy by time. Note both, because they size different things.

## Step 2 - Required concurrency (Little's Law)

```text
average latency  =  TTFT + output_tokens / per_user_rate
                 =  1.0 s + 250 / 20
                 =  13.5 s

concurrency      =  arrival rate x latency
                 =  8 x 13.5
                 =  108 concurrent sequences
```

That number, not the request rate, is what your engine configuration and KV budget must accommodate.

## Step 3 - Per-replica capacity

From measurement on the target GPU (never from a vendor claim), suppose one replica sustains 30 concurrent sequences while meeting the latency SLO, limited by KV memory rather than compute.

```text
replicas for concurrency  =  108 / 30  =  3.6  ->  4
```

## Step 4 - Apply utilization headroom and failure tolerance

```text
target utilization        =  0.7
replicas after headroom   =  4 / 0.7  =  5.7  ->  6
plus N+1 failure tolerance            ->  7
```

The step from 4 to 7 is where naive plans go wrong, and it is worth being able to justify each factor separately.

## Step 5 - Cost

Assume a GPU instance at $2.50/hour:

```text
monthly GPU cost  =  7 x $2.50 x 730  =  $12,775

monthly tokens
  input   =  7,200 x 86,400 x 30 x (peak-to-average factor 0.3)  ~=  5.6e9
  output  =  2,000 x 86,400 x 30 x 0.3                            ~=  1.55e9

$/1M input tokens   ~=  $12,775 x (input share of compute) / 5,600   ~=  $1.15
$/1M output tokens  ~=  $12,775 x (output share) / 1,550            ~=  $4.95
```

Attributing shared cost across input and output requires an assumption; state which one you used. A common approach is to split by measured prefill versus decode GPU time.

## Step 6 - Cost per successful task

This is the metric that actually matters:

```text
tokens per task     =  900 in + 250 out
task success rate   =  0.85          (from evaluation)
retries per task    =  1.18          (1 / 0.85)

effective cost/task =  (0.9 x $1.15 + 0.25 x $4.95) / 1000 x 1.18
                    ~=  $0.0027
```

The lever here is worth internalising: **improving success rate from 85% to 95% cuts cost per task by roughly 11%, which is competitive with most infrastructure optimizations and often much easier to achieve.** This is why a cheaper model that fails more often can be more expensive overall, and it is the strongest argument for treating quality as an operational metric.

## Step 7 - Sensitivity analysis

Vary each input by 2x and record the effect on replica count:

| Input                     | Sensitivity                                      |
| ------------------------- | ------------------------------------------------ |
| Output tokens per request | High - drives latency and therefore concurrency  |
| Per-user output rate SLO  | High - relaxing it cuts required replicas        |
| Prompt tokens             | Medium - prefill compute and KV                  |
| Arrival rate              | Linear                                           |
| Target utilization        | High and non-linear near saturation              |
| Peak-to-average ratio     | High - determines whether you provision for peak |

State the two inputs you are least confident about. Those are what to measure first, and in most real plans they are the output-length distribution and the peak-to-average ratio.

## Lab S10

Rebuild this model for your own scenario with formulas visible, then re-run it for three architectures: single-GPU replicas, tensor-parallel, and a more aggressively quantized model with more replicas. Report which term in the model decides the answer and what quality cost the cheapest option carries.

## Deliverable

`analysis/cost_model.xlsx` (or scripted equivalent) and `notes/COST_MODEL.md`

---

# Part IV - Reference Library

# R1. Parallel Theory Track: LLMOps Concepts You Should Master

The weekly plan above integrates these topics, but use this section as a checklist.

## A. Reproducibility

Know how to version:

- model revision
- tokenizer
- quantization
- engine version
- CUDA/container version
- prompt template
- tool schemas
- sampling parameters
- context policy

## B. Model and configuration registry

Understand stages such as:

```text
experimental
validated
staging
production
retired
```

Store benchmark/evaluation evidence with promotion decisions.

## C. CI/CD

Know how to build gates for:

- API correctness
- quality regression
- latency regression
- memory regression
- security scan
- compatibility

## D. Observability

Know the role of:

- metrics
- logs
- traces
- profiling

and LLM-specific telemetry:

- prompt/completion tokens
- TTFT
- TPOT/ITL
- queue time
- finish reason
- model
- retrieval latency
- tool latency
- evaluation scores

## E. Reliability

Understand:

- SLI/SLO/SLA
- error budgets
- retries
- idempotency concerns
- timeouts
- cancellation
- backpressure
- circuit breakers
- graceful degradation
- fallback models

## F. Security

Study:

- authentication
- authorization
- tenant isolation
- TLS
- secrets management
- prompt/response logging policy
- PII redaction
- model supply-chain security
- container vulnerabilities
- prompt injection as an application concern
- tool permission boundaries

## G. Cost and capacity

Understand:

- GPU utilization
- memory headroom
- batch/concurrency economics
- cost per generated token
- cost per successful task
- scale-out vs scale-up
- quantization economics

## H. Evaluation

Know the differences between:

- offline evaluation
- online evaluation
- shadow traffic
- A/B test
- canary
- human evaluation
- LLM-as-judge
- deterministic assertions

Never use one LLM-as-judge score as the only deployment gate.

---

# R2. Framework Selection Guide

## Ollama

### Use when

- developer workstation
- local RAG/agent development
- demos
- quick model switching
- you want good ergonomics

### Do not choose primarily for

- squeezing maximum throughput from a large production GPU fleet

---

## llama.cpp

### Use when

- constrained VRAM
- CPU inference
- CPU/GPU hybrid inference
- edge deployment
- desktop applications
- GGUF ecosystem
- you need granular local memory control

### This course

**Primary local learning engine.**

---

## vLLM

### Use when

- multi-user GPU serving
- OpenAI-compatible production APIs
- continuous batching
- PagedAttention
- high-throughput serving
- distributed inference
- modern quantization support

### This course

**Primary production engine to master deeply.**

---

## SGLang

### Use when

- high-performance production serving
- prefix-heavy workloads
- you want to evaluate RadixAttention/prefix caching behavior
- your organization is comparing modern serving stacks

### This course

**Secondary production engine. Learn architecture and benchmarking; mastery can follow vLLM.**

---

## TensorRT-LLM

### Use when

- NVIDIA fleet
- large enough scale to justify NVIDIA-specific optimization
- very high throughput/cost sensitivity
- advanced quantization/kernel optimization
- disaggregated serving or sophisticated KV optimization

### This course

Learn the concepts locally; perform serious benchmarking later on datacenter GPUs.

---

## TGI

### Use when

- maintaining an existing TGI deployment
- migrating a TGI environment

### This course

Know it historically/operationally, but do not make it your primary new 2026 serving specialization.

---

## Langfuse

### Use when

- tracing RAG/agent/LLM application flows
- prompt/version experimentation
- latency/cost inspection
- evaluations
- you want a self-hostable LLM observability platform

Current Langfuse tracing is OpenTelemetry-oriented, which makes OTEL knowledge transferable beyond one product.

---

## Prometheus + Grafana

### Use when

- infrastructure/service metrics
- SLO dashboards
- alerting
- GPU/server monitoring

Do not replace infrastructure metrics with only an LLM tracing UI. Use both layers.

---

# R3. Local 3060 vs Production A100/H100 Mental Model

## RTX 3060 6 GB

Optimize for:

- fitting safely
- understanding memory
- quantization
- offload
- low concurrency
- local experimentation

Typical lab posture:

```text
3-4B Q4 model
2K-4K context
1-2 active sequences
Q8 KV where supported
conservative batch settings
```

## A100/H100-class deployment

Optimize for:

- aggregate throughput
- SLOs
- KV capacity
- batching policy
- parallelism
- replica count
- cost per token

Production questions become:

```text
How much VRAM should weights consume?
How much should remain for KV?
How many concurrent sequences meet TTFT SLO?
Does FP8/INT4 improve cost without unacceptable quality loss?
Should the model be replicated or tensor-parallel?
Is prefix caching effective for our real prompts?
Should prefill and decode be disaggregated?
```

---

# R4. Benchmarking Rules for the Entire Course

Use these rules consistently.

## Rule 1 - Pin the model and config

Never compare two runs if model revision or config changed without recording it.

## Rule 2 - Separate cold and warm results

Record which one you are measuring.

## Rule 3 - Control prompt/output sizes

Use fixed token buckets where possible.

## Rule 4 - Measure percentiles

At minimum:

```text
P50
P95
```

Use P99 when you have enough samples.

## Rule 5 - Track both user latency and server throughput

A configuration can increase aggregate TPS while making each user's stream slower.

## Rule 6 - Record memory

Every inference benchmark should include VRAM.

## Rule 7 - Do not compare unlike quantizations as if they are identical workloads

State differences explicitly.

## Rule 8 - Re-run experiments

One run is not evidence.

## Rule 9 - Avoid OOM as a benchmarking strategy

Approach capacity gradually and preserve safety headroom.

## Rule 10 - Write a conclusion

For every benchmark write:

```text
What changed?
Why do I think it changed?
What evidence supports that?
What would I test next?
```

---

## Rule 11 - Verify the machine was in a comparable state

Check clocks and throttle reasons before and after each run. A throttled run is not comparable to an unthrottled one. Close other GPU consumers, including the browser.

## Rule 12 - Assume a cache until you have ruled one out

Prompt caches, prefix caches, page cache and response caches all make repeated runs faster. Either disable caching for baselines or measure cold and warm separately and label them.

## Rule 13 - Attach a configuration hash to every row

Every benchmark row should carry the hash of the `VERSIONS.md` state that produced it (R17). A result you cannot tie to an environment is not evidence.

## Rule 14 - Predict before you measure

Write the expected result and the reasoning first. Benchmarks that only confirm what you already saw teach nothing; the value is in the gap between prediction and measurement.

# R5. Interview-Level Questions to Answer by the End

You should be able to answer these without hand-waving.

## Inference

1. Why does KV cache exist?
2. What variables determine its size?
3. How does GQA reduce inference memory?
4. What is the difference between prefill and decode?
5. Why is decode often memory-bandwidth-bound?
6. Why does batching help?
7. Why can batching hurt latency?
8. What does quantization actually change?
9. What is GGUF?
10. AWQ vs GPTQ: what problem do they solve?

## Serving

11. What is continuous batching?
12. What is PagedAttention?
13. What is chunked prefill?
14. What is prefix caching?
15. What causes scheduler head-of-line blocking?
16. Why does concurrency consume KV memory?
17. Why does maximum context affect serving density even when average requests are smaller?
18. When would you use vLLM vs llama.cpp?
19. When would TensorRT-LLM make sense?
20. What would cause you to evaluate SGLang?

## LLMOps

21. What exactly must be versioned for a reproducible LLM endpoint?
22. How do you test a new quantization before production?
23. How do you canary a new model?
24. Which metrics trigger rollback?
25. Why are averages insufficient for latency monitoring?
26. How would you rate-limit by tokens rather than requests?
27. What happens when the request queue is unbounded?
28. Which signals would you autoscale on?
29. How do you monitor output quality in addition to infrastructure health?
30. How would you protect prompt/response data in observability systems?

## Distributed systems

31. Replica serving vs tensor parallelism: when do you use each?
32. What network costs does tensor parallelism introduce?
33. What problem does disaggregated prefill/decode solve?
34. How does model load time affect autoscaling?
35. Why can a Kubernetes rolling update fail when all GPUs are occupied?

## Architecture scenario

36. You must serve a 70B model to hundreds of concurrent users with a strict P95 TTFT SLO. Walk through:

- hardware selection
- precision
- model parallelism
- KV sizing
- context limits
- batching
- queue/admission control
- routing
- autoscaling
- monitoring
- rollout strategy

If you can reason through this systematically, you have moved from application-level LLM engineering into ML infrastructure/LLMOps thinking.

---

## Estimation (be able to do these on a whiteboard)

37. Estimate the VRAM needed for a 13B model at 4-bit with 8K context and 16 concurrent sequences.
38. Estimate the decode-speed ceiling for that model on a GPU with 2 TB/s of bandwidth.
39. 20 requests/second arrive, average latency is 8 seconds. How many concurrent sequences must the fleet support?
40. Your evaluation set has 50 items and quality moved by 4 points. Is that a regression?
41. A workload is 90% prefill by token count. Where should optimization effort go, and why might that be the wrong answer?

## Modern serving topics

42. Why does an MoE model's memory scale with total parameters while its speed scales with active parameters?
43. Why is expert offload a better trade than layer offload for MoE models?
44. What does constrained decoding cost you, and where does that cost appear?
45. How would you serve 50 fine-tuned variants of one base model on 4 GPUs?
46. What breaks when you upgrade the base model under a fleet of LoRA adapters?
47. Why is a semantic cache a correctness risk rather than only a performance feature?
48. Why can identical requests produce different outputs at temperature 0?
49. How does serving an embedding model differ from serving a generative model, and why does static batching become acceptable?
50. How would you rate-limit multimodal traffic fairly against text traffic?
51. Why does changing an embedding model cost more than changing a generation model?
52. What is the highest-severity failure mode in LLM serving that every infrastructure health check will pass?

# R6. Suggested Reading Order

Do not read every framework document front-to-back. Read in the order in which concepts become useful.

## First

1. llama.cpp server and GPU-offload documentation
2. GGUF / quantization references
3. vLLM architecture and serving documentation

## Then

4. vLLM PagedAttention / scheduler / metrics documentation
5. SGLang serving and RadixAttention documentation
6. TensorRT-LLM in-flight batching and KV-cache documentation

## LLMOps

7. Prometheus metric types and histograms
8. Grafana dashboard/alerting basics
9. OpenTelemetry traces/spans/context propagation
10. Langfuse tracing/evaluation concepts
11. Kubernetes Deployment, Service, probes and resource scheduling
12. NVIDIA Kubernetes GPU scheduling/device-plugin concepts

---

# R7. Tooling Notes - September 2026, and How to Verify Them

These recommendations were checked against current project documentation while preparing this syllabus.

1. **vLLM** currently documents PagedAttention, continuous batching, chunked prefill, prefix caching, broad quantization support, distributed parallelism and OpenAI-compatible serving. It remains a strong primary production-serving framework to learn.
2. **SGLang** describes itself as a production inference framework focused on low latency and high throughput, with RadixAttention, prefix caching, multi-GPU parallelism and OpenAI API compatibility.
3. **Hugging Face TGI** has been in maintenance mode since December 11, 2025; Hugging Face recommends engines such as vLLM or SGLang for new Inference Endpoint deployments.
4. **TensorRT-LLM** currently documents in-flight batching, paged KV-cache management, KV reuse, chunked context and disaggregated serving.
5. **Langfuse** supports self-hosting and uses OpenTelemetry-oriented observability SDKs. Learn OTEL concepts rather than coupling your tracing knowledge only to one UI.

Official references:

- vLLM documentation: https://docs.vllm.ai/
- SGLang documentation: https://docs.sglang.io/
- TensorRT-LLM documentation: https://nvidia.github.io/TensorRT-LLM/
- Hugging Face TGI documentation: https://huggingface.co/docs/text-generation-inference/
- Langfuse documentation: https://langfuse.com/docs
- llama.cpp repository: https://github.com/ggml-org/llama.cpp
- Ollama documentation: https://docs.ollama.com/
- Prometheus documentation: https://prometheus.io/docs/
- Grafana documentation: https://grafana.com/docs/
- OpenTelemetry documentation: https://opentelemetry.io/docs/

---

## How to verify any of this yourself

Everything above is a snapshot. Defaults, flag names and feature support change between minor releases, and a syllabus cannot stay current. Build the habit of establishing ground truth from the software you have installed:

```bash
# what version am I actually running?
pip show vllm | head -3
llama serve --version    # or: llama-server --version
ollama -v

# what flags does THIS build accept?
llama serve --help | less
vllm serve --help | less

# what configuration did the server resolve at startup?
vllm serve <model> ... 2>&1 | tee logs/startup.log

# what metrics does it really expose?
curl -s localhost:8000/metrics | grep -E '^# HELP'
```

Then record the answers in `VERSIONS.md` (R17). Three rules that age better than any version number:

1. **Read the startup log.** Engines print the configuration they resolved, which is frequently not the configuration you thought you passed.
2. **A flag being accepted is not proof a fast path was taken.** Verify with measurements.
3. **Prefer primary sources.** Project documentation and release notes over blog posts, including this document.

## Additional references

- llama.cpp documentation: https://llama.app/docs/
- NVIDIA DCGM exporter: https://github.com/NVIDIA/dcgm-exporter
- NVIDIA container toolkit: https://docs.nvidia.com/datacenter/cloud-native/
- Kubernetes device plugins: https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/
- KServe: https://kserve.github.io/website/
- Ray Serve: https://docs.ray.io/en/latest/serve/index.html
- KEDA: https://keda.sh/docs/
- Google SRE workbook (SLOs, error budgets, burn-rate alerting): https://sre.google/workbook/

# R8. Weekly Completion Checklist

Use this for every week.

```text
[ ] I can explain the theory without looking at notes.
[ ] I completed the lab.
[ ] I saved the exact model and serving configuration.
[ ] I collected VRAM measurements.
[ ] I collected latency/throughput data when applicable.
[ ] I wrote what I expected before the experiment.
[ ] I compared expectation with result.
[ ] I documented one failure or surprising result.
[ ] I committed the artifacts to Git.
[ ] I can explain how this topic changes on A100/H100 hardware.
```

Two additions that matter more than the rest:

```text
[ ] I wrote a prediction BEFORE the experiment and compared it afterwards.
[ ] Every benchmark row carries a config hash traceable to VERSIONS.md.
```

---

# R9. Final Mastery Checklist

You are ready to claim strong practical familiarity with **local inference + LLMOps fundamentals** when you can do all of the following without following a copy/paste tutorial:

```text
[ ] Predict whether a quantized model will fit in 6 GB VRAM.
[ ] Explain the remaining VRAM budget after model load.
[ ] Tune context and concurrency without immediately OOMing.
[ ] Run Ollama and llama.cpp locally.
[ ] Partially offload an 8B model and explain the performance impact.
[ ] Build an OpenAI-compatible local endpoint.
[ ] Generate concurrent traffic and identify saturation.
[ ] Explain continuous batching and PagedAttention.
[ ] Run a small vLLM server safely on the RTX 3060.
[ ] Explain vLLM vs SGLang vs TensorRT-LLM vs llama.cpp.
[ ] Capture TTFT, E2E latency and TPS correctly.
[ ] Build Prometheus/Grafana dashboards.
[ ] Trace a RAG/agent request with OpenTelemetry/Langfuse.
[ ] Define useful inference SLOs.
[ ] Implement a release-quality gate.
[ ] Explain bounded queues and admission control.
[ ] Design token-aware rate limiting conceptually.
[ ] Write a GPU-aware Kubernetes deployment design.
[ ] Explain replica serving, tensor parallelism and pipeline parallelism.
[ ] Produce a capacity plan for a datacenter-GPU deployment.
[ ] Present benchmark evidence supporting your architecture choices.
```

---

Additional items covering the supplementary modules:

```text
[ ] Estimate a decode-speed ceiling from memory bandwidth and compare it to measurement.
[ ] Apply Little's Law to size concurrency for a given arrival rate and latency.
[ ] Explain and measure the cost of constrained decoding.
[ ] Explain how MoE changes memory/compute scaling, and offload experts accordingly.
[ ] Account for image tokens when planning multimodal capacity.
[ ] Design multi-adapter serving over a shared base model, including the base-upgrade problem.
[ ] Serve an embedding model and explain why static batching is appropriate there.
[ ] Argue both sides of deploying a semantic cache.
[ ] Explain why temperature-0 requests can differ, and what you would promise a stakeholder.
[ ] Size an evaluation set for a target detectable effect.
[ ] Produce a cost-per-successful-task figure with stated assumptions.
[ ] Write a burn-rate alert and justify its windows.
[ ] Name the failure mode that passes every infrastructure health check.
```

# R10. What to Study After This Syllabus

Once the capstone is complete, specialize based on your goal.

## ML Infrastructure / Inference Engineer

Go deeper into:

- CUDA profiling
- Nsight Systems/Compute
- FlashAttention
- custom kernels / Triton
- NCCL
- tensor-parallel communication
- model sharding
- FP8
- speculative decoding
- disaggregated serving
- scheduler internals

## LLM Platform / LLMOps Engineer

Go deeper into:

- Kubernetes GPU fleets
- KServe/Ray Serve or equivalent platform layer
- model gateways
- multi-tenancy
- fleet autoscaling
- centralized evaluation
- prompt/config registries
- data governance
- secrets and policy
- FinOps

## Applied AI Engineer moving toward platform ownership

Go deeper into:

- RAG evaluation
- agent trace evaluation
- tool permissions
- prompt/version rollouts
- semantic caching
- inference routing
- fallback policies
- model-selection/routing systems

---

# R11. Recommended Primary Path (Compressed Route)

If you want the shortest high-value path through the syllabus, prioritize this exact sequence:

```text
1. WSL2 + NVIDIA fundamentals
2. transformer prefill/decode/KV theory
3. memory estimation
4. GGUF + Q4 quantization
5. llama.cpp full-GPU small model
6. llama.cpp partial-offload 8B model
7. concurrent llama.cpp serving
8. TTFT/TPS benchmarking
9. vLLM with a 1-2B AWQ model
10. continuous batching + PagedAttention theory
11. Prometheus + Grafana
12. OpenTelemetry + Langfuse
13. gateway + backpressure
14. CI/CD + evaluation gates
15. Kubernetes/GPU scheduling theory
16. production capacity-planning capstone
```

That sequence produces the strongest connection between what your **6 GB GPU physically forces you to learn** and what a production LLM platform engineer must understand at **A100/H100 fleet scale**.

---

# R12. Formula and Estimation Cheat Sheet

Everything you should be able to write on a whiteboard without notes.

## KV cache size

```text
KV bytes  =  layers x 2 x kv_heads x head_dim x bytes_per_element
             x cached_tokens x active_sequences
```

Caveats: applies to dense full attention. Sliding-window, hybrid and latent-KV architectures deviate (module S5). Add per-block overhead for paged implementations.

## VRAM budget

```text
VRAM  =  weights
       + KV cache
       + activations / compute buffers
       + CUDA context and runtime
       + graph / kernel workspaces
       + fragmentation and headroom
```

Never plan above roughly 85-90% of physical VRAM.

## Weight size from parameters

```text
weight bytes  ~=  parameters x effective_bits / 8
```

Effective bits exceed the nominal quantization label, because scales, zero points and unquantized tensors (embeddings, norms, sometimes the output head) are included. Assume roughly 10-20% above the nominal figure unless you have measured the file.

## Decode throughput ceiling (bandwidth bound)

```text
max tokens/s  ~=  usable_memory_bandwidth / bytes_read_per_token
bytes_read_per_token  ~=  active_weight_bytes + KV_bytes_touched
```

Achieving 40-60% of the ceiling is normal at batch size 1. Below 20% means investigate.

## Prefill time (compute bound)

```text
prefill FLOPs  ~=  2 x active_parameters x prompt_tokens
prefill time   ~=  prefill_FLOPs / (achieved_FLOPS)
```

Achieved FLOPS is typically well under peak. Measure once, then reuse the ratio.

## Little's Law

```text
concurrency  =  arrival_rate x average_latency
```

The most useful capacity formula in the course.

## Request latency decomposition

```text
E2E  =  queue_time + prefill_time + (output_tokens x TPOT) + overhead
TTFT =  queue_time + prefill_time + first_token_overhead
```

## Replica count

```text
replicas  =  max(throughput_requirement, KV_requirement)
             / per_replica_capacity
             / target_utilization
           + failure_tolerance
```

## Cost per token and per task

```text
$/1M tokens         =  GPU_hourly_cost x hours / (tokens / 1e6)
$/successful task   =  $/task / success_rate
```

## Quick sanity checks

| Question                        | Check                                                       |
| ------------------------------- | ----------------------------------------------------------- |
| Will this model load?           | weights + KV at target context + 1 GB overhead < VRAM x 0.9 |
| Is my decode speed reasonable?  | Compare against the bandwidth ceiling                       |
| How many sequences do I need?   | Little's Law                                                |
| Will context X fit?             | KV formula x sequences                                      |
| Is my utilization safe?         | Below 70-80% sustained                                      |
| Is the quality difference real? | Confidence interval from module S8                          |

---

# R13. Alerting and SLO Burn-Rate Recipes

Alert on symptoms users feel, plus a small number of leading indicators. Every alert needs a runbook entry; an alert without one is noise with extra steps.

## Multi-window burn-rate alerting

For a 99.9% availability SLO over 30 days, the error budget is 0.1% of requests. Burn rate is the multiple of budget consumption relative to the sustainable rate.

| Severity | Long window | Short window | Burn rate | Meaning                      |
| -------- | ----------- | ------------ | --------- | ---------------------------- |
| Page     | 1 hour      | 5 min        | 14.4x     | Budget exhausted in ~2 days  |
| Page     | 6 hours     | 30 min       | 6x        | Budget exhausted in ~5 days  |
| Ticket   | 24 hours    | 2 hours      | 3x        | Budget exhausted in ~10 days |
| Ticket   | 3 days      | 6 hours      | 1x        | Sustained marginal burn      |

Requiring both windows to breach simultaneously is what suppresses noise: the long window establishes significance, the short window establishes that the problem is still happening.

## Inference-specific alerts

| Alert                      | Condition                                                    | Why                                       |
| -------------------------- | ------------------------------------------------------------ | ----------------------------------------- |
| TTFT SLO burn              | Burn-rate rule on the TTFT SLI                               | User-visible latency                      |
| Queue growing              | Queue depth rising for 5+ min                                | Saturation, leading indicator             |
| KV pressure                | KV utilization above 90% for 5 min                           | Preemption and rejection imminent         |
| VRAM headroom              | Free VRAM below threshold                                    | OOM risk                                  |
| OOM / restart              | Any occurrence                                               | Always investigate                        |
| Silent CPU fallback        | Decode TPS below X% of baseline while healthy                | Common, invisible in error rates          |
| Wrong artifact             | Reported model/template/prompt version differs from expected | Highest-severity LLM failure              |
| Throttling                 | Clocks reduced, throttle reason active                       | Explains otherwise mysterious regressions |
| Structured-output failures | Validation failure rate above baseline                       | Quality regression, infra looks fine      |
| Tool-call failures         | Tool-call error rate above baseline                          | Agent breakage                            |
| Cache anomaly              | Hit rate moves sharply in either direction                   | Invalidation bug or key-scoping bug       |
| Token budget anomaly       | Tokens per request rising                                    | Cost regression or runaway loop           |
| Model load stuck           | Pod not ready beyond expected load time + margin             | Failed rollout                            |

## Anti-patterns

- alerting on GPU utilization (high is normal, low can be fine)
- alerting on average latency (percentiles or nothing)
- alerting on individual slow requests (that is a trace, not an alert)
- alerting on every metric you happen to have
- alerts with no owner and no runbook

---

# R14. Failure-Mode and Error-Message Decoder

Symptoms you will meet, and where to look first.

## Memory

| Symptom                              | Likely causes                                                                  | First checks                                                  |
| ------------------------------------ | ------------------------------------------------------------------------------ | ------------------------------------------------------------- |
| CUDA out of memory on load           | Weights + context too large; other GPU consumers; fragmentation                | Free VRAM before load; reduce context first, then concurrency |
| OOM after minutes of healthy running | KV growth from concurrency or long context; memory not released after requests | KV utilization over time; peak versus idle VRAM               |
| Host OOM / WSL freeze                | Offload exceeding system RAM; page cache pressure; no swap                     | `.wslconfig` memory and swap; `dmesg` for OOM killer      |
| Reported memory keeps growing        | mmap page cache, not a leak                                                    | Compare RSS, page cache and available memory                  |
| OOM only under concurrency           | Per-sequence KV not budgeted                                                   | Recompute KV formula x max sequences                          |

## Performance

| Symptom                                 | Likely causes                                                     | First checks                                |
| --------------------------------------- | ----------------------------------------------------------------- | ------------------------------------------- |
| Decode far below bandwidth ceiling      | CPU fallback; layers offloaded; wrong build; missing fast kernels | Startup log for device and kernel selection |
| Sudden slowdown mid-run                 | Thermal or power throttling                                       | Clocks and throttle reasons                 |
| Second run much faster                  | Prompt/prefix cache; page cache warm                              | Disable caching for clean baselines         |
| High TTFT, normal decode                | Long prefill; queueing; head-of-line blocking                     | Queue time versus prefill time separately   |
| Throughput up, users unhappy            | Batching improved aggregate while degrading per-stream rate       | Per-request TPS alongside aggregate         |
| Latency collapses past a load threshold | Utilization knee; unbounded queue                                 | Queue depth versus latency curve            |
| First request with a new schema is slow | Grammar compilation                                               | Compare first versus subsequent TTFT        |

## Correctness

| Symptom                                       | Likely causes                                                  | First checks                                               |
| --------------------------------------------- | -------------------------------------------------------------- | ---------------------------------------------------------- |
| Quality dropped after a deploy, infra healthy | Template, prompt version, tokenizer or quantization change     | Diff the resolved serving config; assert artifact identity |
| Model never stops generating                  | Wrong or missing stop tokens; template mismatch                | Inspect finish reasons                                     |
| Output truncated unexpectedly                 | Per-slot context division;`max_tokens`; proxy timeout        | Effective per-slot context; finish reason                  |
| Non-deterministic output at temperature 0     | Batch composition and numerics                                 | Module S9                                                  |
| Structured output invalid                     | No constraint; schema/tokenizer mismatch; over-quantized model | Validity rate by schema                                    |
| Another tenant's content appears              | Prefix-cache key scoping; response-cache key missing tenant    | Cache key construction                                     |
| Semantic cache wrong answers                  | Threshold too permissive                                       | Hit log with similarity scores                             |

## Platform

| Symptom                                | Likely causes                            | First checks                               |
| -------------------------------------- | ---------------------------------------- | ------------------------------------------ |
| Streaming arrives all at once          | Proxy buffering enabled                  | `proxy_buffering` and equivalents        |
| Stream cut at a fixed duration         | Proxy read/idle timeout                  | Timeout versus max generation time         |
| Work continues after client disconnect | Cancellation not propagated              | Module and Lab 6B                          |
| Rolling update never completes         | No spare GPU; readiness never satisfied  | `maxSurge`, GPU capacity, probe timeouts |
| Pod restarts during model load         | Liveness probe fires before ready        | Probe timings versus measured cold start   |
| GPU vanished after host update         | Driver/CUDA/container mismatch           | Driver version, container toolkit          |
| Scale-up too slow to help              | Image pull plus model download plus load | Decompose time-to-ready; pre-warm          |
| Disk full                              | Accumulated model downloads              | Cache retention policy                     |

---

# R15. Glossary

**Activation** - intermediate tensor produced during a forward pass.
**Admission control** - deciding whether to accept a request before it consumes resources.
**Arithmetic intensity** - FLOPs per byte of memory traffic; determines compute- versus bandwidth-bound behaviour.
**AWQ** - activation-aware weight quantization.
**Batch invariance** - the property that a kernel returns identical results regardless of batch composition.
**Chunked prefill** - splitting a long prompt's prefill across scheduler steps so decode is not starved.
**Continuous batching** - admitting and retiring sequences between decoding iterations rather than per batch.
**Cross-encoder** - model scoring a query-document pair jointly; the usual reranker architecture.
**Decode** - generating output tokens one step at a time; usually bandwidth-bound.
**Disaggregated serving** - running prefill and decode on separate workers.
**E2E latency** - request arrival to completion.
**Error budget** - permitted unreliability implied by an SLO.
**Expert parallelism** - distributing MoE experts across devices.
**FlashAttention** - fused, tiled attention that avoids materialising the full score matrix.
**GGUF** - container format used by llama.cpp; holds weights plus metadata and template.
**GPTQ** - post-training quantization using layer-wise error minimisation.
**GQA** - grouped-query attention; fewer KV heads than query heads.
**Head-of-line blocking** - a request at the front of a queue delaying everything behind it.
**ITL** - inter-token latency.
**KV cache** - stored keys and values from previous positions, reused to avoid recomputation.
**Little's Law** - concurrency equals arrival rate times average latency.
**LoRA** - low-rank adapter applied as an additive correction to base weights.
**MIG** - hardware partitioning of a datacenter GPU into isolated instances.
**MoE** - Mixture-of-Experts; memory scales with total parameters, compute with active parameters.
**MQA** - multi-query attention; a single shared KV head.
**PagedAttention** - block-based KV allocation that reduces fragmentation and enables sharing.
**Prefill** - processing the prompt and populating the KV cache; usually compute-bound.
**Prefix caching** - reusing KV state for shared prompt prefixes across requests.
**Quantization** - representing weights (and sometimes activations) at reduced precision.
**Roofline** - model of whether a kernel is limited by compute or memory bandwidth.
**Speculative decoding** - a draft model proposes tokens that the target model verifies in parallel.
**SLI / SLO / SLA** - measured indicator, internal target, external commitment.
**Tensor parallelism** - splitting individual layers' matrix work across devices.
**TPOT** - time per output token.
**TTFT** - time to first token.

---

# R16. Assessment Rubric

Score yourself honestly at weeks 4, 8, 12 and 16.

| Level                  | Description                                                                                       |
| ---------------------- | ------------------------------------------------------------------------------------------------- |
| **1 - Tutorial** | Can run commands from documentation; cannot predict outcomes                                      |
| **2 - Operator** | Can configure a server safely and read its metrics; diagnoses by trial and error                  |
| **3 - Engineer** | Predicts behaviour before measuring; explains deviations; designs experiments                     |
| **4 - Owner**    | Designs the serving system and its operational envelope; makes defensible cost/quality trade-offs |

Per phase, level 3 looks like:

| Phase | Level 3 evidence                                                                                     |
| ----- | ---------------------------------------------------------------------------------------------------- |
| 1     | Predicts VRAM and decode speed within ~25% before loading a new model                                |
| 2     | Chooses a quantization from measured quality/latency data and defends it                             |
| 3     | Predicts the saturation point and names the binding resource before load testing                     |
| 4     | Ships a change through a gated pipeline and can roll it back on demand                               |
| 5     | Diagnoses an injected failure from dashboards alone, then adds the control that would have caught it |
| 6     | Produces a capacity plan with stated assumptions and a sensitivity analysis                          |
| 7     | Presents benchmark evidence that justifies each architectural choice                                 |

The most reliable signal of level 3 is that your written predictions start being right, and that when they are wrong you can explain why without rerunning the experiment.

---

# R17. VERSIONS.md Template

Every benchmark result must be traceable to a state of the machine. Regenerate this file whenever anything changes, and record a hash of it alongside each benchmark run.

```markdown
# Environment Versions

Generated: <ISO timestamp>
Config hash: <hash of this file, referenced by benchmark rows>

## Host
Windows build:
WSL version:
.wslconfig memory / swap / processors:
Ubuntu version:
Kernel:
CPU:
System RAM:
Disk free (model volume):

## GPU
GPU model:
VRAM:
NVIDIA driver:
CUDA runtime available in WSL:
Power limit:
Idle temperature:

## Runtimes
llama.cpp build / commit:
llama.cpp CLI style (unified `llama` vs `llama-server`):
Ollama version:
vLLM version:
PyTorch version:
Python version:
Container runtime:

## Models
| Slot | Repo | Revision (hash) | File | SHA256 | Quantizer |
|---|---|---|---|---|---|
| A |  |  |  |  |  |
| B |  |  |  |  |  |
| C |  |  |  |  |  |

## Serving configuration in use
Engine flags (verbatim):
Context length:
Parallel sequences / slots:
KV cache dtype:
Flash attention:
Prompt/prefix caching enabled:
Sampling defaults:
Chat template source and version:
System prompt version:

## Observability
Prometheus version:
Grafana version:
GPU exporter version:
OTel SDK / collector version:
Langfuse version:

## Notes
Known deviations from a clean baseline (background processes, browser open, battery power, etc.):
```

A benchmark CSV row should carry the config hash. Without it, a result from week 3 cannot be compared to a result from week 12, and the whole benchmarking discipline collapses.
