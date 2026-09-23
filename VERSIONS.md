# VERSIONS.md
<!-- Regenerate whenever any version changes (see R17 in syllabus) -->

## Recorded: 2026-09-09

## System
| Component | Version |
|-----------|---------|
| OS | Ubuntu 26.04 LTS (resolute) |
| WSL Kernel | 6.6.87.2-microsoft-standard-WSL2 |
| NVIDIA Driver | 616.56 |
| CUDA Toolkit | Not installed (nvcc absent) |
| Python | 3.14.4 |
| Container Runtime | Podman 5.7.0 |
| Ollama | 0.33.3 |

## Pinned Models (fix for 16 weeks — do not change mid-course)

### Model A — Daily Driver
| Field | Value |
|-------|-------|
| Name | qwen3:1.7b |
| Family | Qwen3 |
| Parameters | 2.03B |
| Format | GGUF |
| Quantization | Q4_K_M |
| Context Length | 40960 |
| Attention heads | 16 |
| KV heads | 8 (GQA) |
| Head dim | 128 |
| Embedding dim | 2048 |
| Layers | 28 |
| Digest | 8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7 |
| Pulled | 2026-09-09 |
| Used for | Weeks 1–7, all prefill/decode/KV benchmarks |

### Model B — vLLM Model
| Field | Value |
|-------|-------|
| Name | TBD (Week 5+) |
| Requirement | 1–2B AWQ/GPTQ/FP16 |
| Used for | Phase 3 vLLM labs |

### Model C — Stress Model
| Field | Value |
|-------|-------|
| Name | gemma2:9b |
| Family | Gemma 2 |
| Parameters | 9.2B |
| Format | GGUF |
| Quantization | Q4_0 |
| Context Length | 8192 |
| Digest | ff1d1fc78170d787ee1201778e2dd65ea211654ca5fb7d69b5a2e7b123a50373 |
| Pulled | 2026-09-21 |
| Used for | Memory-stress and partial offload labs |
