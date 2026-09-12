# Phase 0 — Checkpoint Question Answers

## Week 0: Environment and Systems Foundations

---

**Q1. Why can a process OOM on GPU while system RAM is mostly unused?**

GPU VRAM and system RAM are completely separate memory spaces. A process allocates VRAM for model weights, KV cache, and CUDA buffers. If those allocations exceed the GPU's physical VRAM limit (6 GB on the RTX 3060), the GPU OOMs regardless of how much system RAM is free. The GPU cannot transparently swap to system RAM the way the CPU/OS does with virtual memory — unless explicit layer offloading is configured (e.g., `--n-gpu-layers` in llama.cpp). Even then, it's a deliberate trade-off, not an automatic fallback.

---

**Q2. What happens when layers are offloaded from VRAM to system RAM?**

Weights for offloaded layers are stored in system RAM instead of VRAM. During each decode step, those weights must be transferred across the PCIe bus into the GPU to perform computation, then the results are written back. This creates a bandwidth bottleneck: PCIe 4.0 x16 provides ~32 GB/s, compared to the RTX 3060's ~336 GB/s VRAM bandwidth. Offloading even 25% of layers can cut decode TPS by more than 50% because the bottleneck becomes PCIe, not VRAM bandwidth.

---

**Q3. Why does PCIe bandwidth matter in partial-offload inference?**

In decode mode at batch size 1, the GPU must read almost all of the model weights once per output token. When some layers live in system RAM, those weight reads travel over PCIe at ~32 GB/s instead of being served from VRAM at ~300+ GB/s. Since decode is already memory-bandwidth-bound, routing any fraction of the weight traffic through the much slower PCIe lane disproportionately degrades throughput — the slowest layer sets the pace for the entire token.

---

**Q4. What is the difference between CUDA driver availability and installing a CUDA toolkit?**

- **CUDA Driver** (e.g., `nvidia-smi` shows `CUDA Version: 13.4`): Installed with the GPU driver on Windows, exposed to WSL2 via GPU virtualization. Required to run CUDA code at all. No installation needed inside WSL2.
- **CUDA Toolkit** (`nvcc`, `cuBLAS`, `cuDNN`, etc.): A separate developer toolchain for *compiling* CUDA code. Tools like Ollama ship pre-compiled binaries that need only the driver. Tools like llama.cpp built from source, or vLLM, need the full toolkit to compile GPU kernels.

On this machine, `nvcc` is absent but Ollama works fine because it ships pre-compiled CUDA binaries.

---

**Q5. Why does `nvidia-smi` report memory in use before you load any model?**

The CUDA context itself consumes VRAM — typically 300–600 MB — just from initialising the CUDA runtime, loading driver libraries, and setting up kernel workspace buffers. Additionally, on Windows, the display compositor (WDDM) and browser GPU acceleration consume VRAM that shows up in `nvidia-smi`. These costs are paid once per process/session before any model weights are loaded.

---

**Q6. Why can the same model load in 4 seconds on the second attempt and 40 on the first?**

llama.cpp and Ollama load GGUF model files using memory-mapped I/O (`mmap`). On the first load, the OS must read all pages from disk into the page cache (cold start — limited by disk throughput). On the second load, the pages are still resident in the Linux page cache (RAM), so the "load" is effectively a memory copy at RAM speed, which is orders of magnitude faster. Antivirus real-time scanning on Windows also adds to the first-load cost.

---

**Q7. Why is GPU utilization percentage a poor measure of decode efficiency?**

`nvidia-smi` GPU utilization measures the *fraction of time any CUDA kernel was executing* on the GPU — not how efficiently the GPU's compute resources were used. During decode at batch size 1, many tiny matrix-vector multiply kernels run but they have very low arithmetic intensity: the GPU is mostly waiting for VRAM to deliver data. Utilization can read 95%+ while the GPU is actually spending most of that time stalled on memory, delivering only 10–20% of its theoretical FLOPS. High utilization with low throughput is the normal signature of a memory-bandwidth-bound workload.

---

**Q8. What does your `.wslconfig` memory setting have to do with an 8B partial-offload experiment?**

When offloading layers to system RAM, those weight tensors are mmapped from the GGUF file and held in the Linux page cache. WSL2's memory limit (set to 12 GB) caps how much system RAM the Linux kernel can use. An 8B Q4 model is ~4.5 GB of weights. With 6 GB VRAM fitting only some layers, the remainder (~2+ GB) must live in system RAM — plus the OS, Python runtime, and other processes. If `.wslconfig` is set too low (e.g., 6–8 GB), WSL2 will start evicting pages mid-experiment, causing OOM errors or dramatically degraded performance from constant re-loading from disk.

