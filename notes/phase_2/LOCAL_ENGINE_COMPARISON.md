# Local Inference Engine Comparison

## Written: 2026-09-23 | Week 5 Lab Summary

---

## Overview

This document compares two local LLM inference engines evaluated during Week 5:
**Ollama** (model manager + API server) vs. **llama.cpp / llama-server** (raw inference engine).

Both ultimately run the same GGUF-format models. The difference is in the layer of abstraction
and the degree of control each exposes.

---

## Architecture Breakdown

```
  ┌─────────────────────────────────────────────────────────┐
  │                      APPLICATION                        │
  │              (script / API / HTTP client)               │
  └──────────────────────┬──────────────────────────────────┘
                         │ OpenAI-compatible REST API
           ┌─────────────┴──────────────┐
           │                            │
    ┌──────▼──────┐             ┌───────▼───────┐
    │   OLLAMA    │             │ llama-server  │
    │  (wrapper)  │             │  (raw engine) │
    └──────┬──────┘             └───────┬───────┘
           │                            │
    ┌──────▼──────┐             ┌───────▼───────┐
    │  llama.cpp  │             │   llama.cpp   │
    │  (built-in) │             │  (same code)  │
    └──────┬──────┘             └───────┬───────┘
           │                            │
    ┌──────▼──────────────────────▼─────┐
    │         GGUF Model File           │
    └───────────────────────────────────┘
```

| Layer | Ollama | llama-server |
|---|---|---|
| **Model storage** | Managed registry (`~/.ollama/models/`) | Any file path |
| **Model download** | `ollama pull <name>` | Manual / `hf download` |
| **API** | OpenAI-compatible (port 11434) | OpenAI-compatible (any port) |
| **Config** | Env vars via systemd / `.env` | Full CLI flag control |
| **Multi-model** | Yes (swaps models in/out automatically) | One model per process |
| **GPU control** | Automatic | Full (`-ngl`, `--load-mode`, etc.) |
| **Metrics** | None built-in | Prometheus `/metrics` endpoint |

---

## Comparison Table

| Feature | Ollama | llama-server |
|---|---|---|
| Installation | Single binary + systemd | Single binary (no daemon) |
| Model management | `ollama pull` registry | Manual downloads |
| API compatibility | OpenAI (chat + generate) | OpenAI (chat + completions) |
| GPU layer control | Automatic | Manual `-ngl N` |
| Load-mode control | ❌ | `--load-mode mmap/mlock/none/dio` |
| KV cache type | `OLLAMA_KV_CACHE_TYPE=q8_0` | `--cache-type-k q8_0` |
| MoE expert offload | ❌ | `--n-cpu-moe N` |
| Flash attention | `OLLAMA_FLASH_ATTENTION=1` | `--flash-attn on` |
| Partial offload experiments | ❌ (hides `-ngl`) | ✅ full control |
| Prometheus metrics | ❌ | ✅ `/metrics` endpoint |
| Prompt/slot caching | ✅ (automatic) | ✅ (`--cache-prompt`) |
| Multi-model serving | ✅ auto-swap | ❌ one per process |
| Modelfile (system prompt) | ✅ | ❌ |
| Cold start (warm cache, 1.7B) | ~3s (with daemon overhead) | ~2.2–2.9s |
| First TTFT (1.7B, warm) | ~136ms | ~127ms |

---

## When to Use Ollama

- **Daily driver / development:** Quick iteration, `ollama run` for interactive sessions
- **Multi-model environments:** You want to switch between several models without manual process management
- **Simplicity:** Single command to pull, serve, and query any model
- **Prototyping:** Don't need fine-grained control over GPU layers or KV cache

## When to Use llama-server (bare llama.cpp)

- **Benchmarking and experimentation:** Labs 5C, 5D, 5E — need exact `-ngl` control
- **MoE models:** `--n-cpu-moe` is unavailable in Ollama
- **Partial offload tuning:** Finding the best `-ngl` split for a VRAM budget
- **Production serving (single model):** Prometheus metrics, precise memory control
- **Load-mode experiments:** Testing mmap vs mlock vs direct I/O for latency
- **Phase 3 (vLLM labs):** vLLM bypasses both and manages CUDA directly

---

## Experimental Results Summary (Week 5)

### Lab 5A: Ollama Conservative Config
Applied via systemd drop-in. All 5 env vars confirmed live:
- `OLLAMA_CONTEXT_LENGTH=4096` — prevents pre-allocating 40K KV cache
- `OLLAMA_KV_CACHE_TYPE=q8_0` — halves KV memory vs FP16
- `OLLAMA_FLASH_ATTENTION=1` — reduces peak VRAM during prefill
- `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1` — safe for 6GB

### Lab 5B: llama-server Install (WSL2)
- Build: b11074 (0.4.1-dev), CUDA 12.8 binary + cudart bundle for CUDA 13.x WSL2
- GPU recognized: RTX 3060 Laptop, 6143 MiB
- API validated: `/health`, `/v1/models`, `/v1/chat/completions`, `/metrics`

### Lab 5C: Partial GPU Offload (gemma2:9b Q4_0)
| GPU Layers | VRAM | TTFT | TPS |
|---|---|---|---|
| 12 / 42 | 2,253 MB | 1,200 ms | 3.59 |
| 22 / 42 | 3,397 MB | 570 ms | 6.87 |

→ Each 4 layers ≈ +458 MB VRAM. Max layers = max performance.

### Lab 5D: MoE Expert Offload (Qwen1.5-MoE-A2.7B Q4_0)
| Strategy | VRAM | TTFT | TPS |
|---|---|---|---|
| Layer-split (`-ngl 14`) | 4,595 MB | 890 ms | 23.62 |
| Expert-offload (`--n-cpu-moe 999`) | 1,375 MB | 1,340 ms | 20.83 |

→ Expert offload frees 3.2 GB VRAM at −12% TPS cost. Use for long-context MoE.

### Lab 5E: Cold Start Decomposition (qwen3:1.7b Q4_K_M)
| Load Mode | Load Time | TTFT 1st | TTFT Steady |
|---|---|---|---|
| mmap (default) | 2,870 ms | 127 ms | 69 ms |
| none (full copy) | 2,924 ms | 265 ms | 66 ms |
| mlock (pin RAM) | 3,531 ms | 193 ms | 65 ms |
| mmap warm repeat | 2,209 ms | 150 ms | 65 ms |

→ mmap default is optimal. mlock is warranted only for long-running servers where paging is a risk.

---

## Decision Framework for 6GB VRAM

```
Does the model fit entirely in VRAM?
  ├─ YES → Use full GPU offload (-ngl 999), mmap default
  │         Use Ollama for daily dev, llama-server for production
  └─ NO  → Is it an MoE model?
              ├─ YES → Use --n-cpu-moe 999 with full -ngl
              │         Experts are sparse — CPU fetch cost is low
              └─ NO  → Find max sustainable -ngl via Lab 5C method
                        Trade off TTFT vs VRAM budget
```

---

**Last Updated:** 2026-09-23
