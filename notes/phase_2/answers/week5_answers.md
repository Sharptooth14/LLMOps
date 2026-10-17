# Week 5 Answers

## Q: What is the impact of OLLAMA_CONTEXT_LENGTH and other conservative configurations in Ollama?
A: Setting `OLLAMA_CONTEXT_LENGTH=4096` is critical for memory management, particularly on constrained setups like a 6GB VRAM GPU. Without this setting, Ollama pre-allocates the KV cache for the model's full context window (e.g., 40K tokens), which can needlessly consume an extra ~3GB of VRAM. Additionally, configuring `OLLAMA_KV_CACHE_TYPE=q8_0` reduces the KV cache memory footprint by roughly 50% compared to standard FP16, and enabling `OLLAMA_FLASH_ATTENTION=1` effectively limits peak VRAM usage during long prefill phases.

## Q: How does partial GPU offloading affect inference performance?
A: Benchmarking (e.g., with `gemma2:9b`) demonstrates that offloading more layers to the GPU yields strictly superior performance. For instance, increasing offloaded layers from 12 to 22 roughly doubled the decode TPS (from 3.59 to 6.87) and cut the Time To First Token (TTFT) by more than half (from 1200 ms to 570 ms). Even partial offloads provide significant benefits, but maximizing the number of layers in VRAM is always the most optimal strategy for performance.

## Q: What is the difference between MoE-aware offloading and standard layer-wise offloading?
A: MoE (Mixture of Experts) models consist of many experts, but only a few (e.g., 2 out of 64) are active per token. 
- **MoE-Aware Offloading:** Keeps the most frequently used components in VRAM and offloads the less frequently accessed experts to the CPU. This strategy saves a massive amount of VRAM (e.g., 3.2 GB saved on `Qwen1.5-MoE-A2.7B-Chat`) with only a minor performance penalty (~12% TPS reduction), because the CPU round-trips for the sparse experts are relatively cheap.
- **Layer-wise Offloading:** Faster in raw TPS but requires significantly more VRAM, nearly exhausting a 6GB budget in this scenario. MoE-aware offloading is generally preferred when VRAM is tight, as it frees up the budget for a larger KV cache or context window.

## Q: How do different load modes impact model cold starts and Time To First Token (TTFT)?
A: The method used to load the model into memory significantly impacts the initial load time and the first TTFT:
- **`mmap` (default):** Fastest for the first TTFT. The operating system demand-pages weights directly into GPU memory without doing a full RAM copy first.
- **`--load-mode none` (no mmap):** Doubles the first TTFT because the process must allocate memory and copy the entire model into RAM before the GPU can begin its work.
- **`--load-mode mlock` (mmap + pin):** Adds about 23% to the initial load time to pin pages in memory, but this guarantees that there will be no page-outs during runtime, ensuring consistent performance.
- **Steady-State:** Regardless of the load mode, steady-state TTFT converges (e.g., to ~65ms) because once the weights are resident in the GPU, the load mode no longer affects inference speed. Additionally, warm repeats (loading a model again) are significantly faster as the tensor headers and metadata are already hot in the OS page cache.
