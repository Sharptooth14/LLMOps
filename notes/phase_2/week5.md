# Week 5 Notes: Ollama & llama.cpp Local Deployment

## Lab 5A: Ollama Conservative Config
- Config applied: `OLLAMA_CONTEXT_LENGTH=4096`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`
- Observations: `OLLAMA_CONTEXT_LENGTH=4096` prevents ~3GB extra pre-allocation. `q8_0` KV cache reduces memory ~50%. Flash attention reduces peak VRAM.

## Lab 5B: llama-server Install
- Validated GPU device recognition. Started conservative server with `--flash-attn on`, `--cache-type-k q8_0`.
- Tested OpenAI API + /metrics endpoint.

## Lab 5C: 8B Partial GPU Offload
- Benchmarked `gemma2:9b`. Performance roughly doubles from 12 to 22 layers offloaded. Moving as much as possible to VRAM is strictly superior for performance.

## Lab 5D: MoE Expert Offload
- Compared layer-wise vs. MoE-aware CPU offloading on `Qwen1.5-MoE-A2.7B-Chat`.
- MoE-aware offload saves 3.2 GB of VRAM. Cost is only ~12% TPS reduction.

## Lab 5E: Cold Start Decomposition
- Measured model load time and TTFT across load-mode scenarios.
- `mmap` (default) is fastest for first TTFT. `--load-mode none` doubles first TTFT. `--load-mode mlock` adds 23% to load time but guarantees no page-outs.
