# Implementation Overview

> Last updated: 2026-09-09

## Overall Progress

| Phase               | Weeks        | Title                                         | Status         |
| ------------------- | ------------ | --------------------------------------------- | -------------- |
| [0](phase_0_plan.md) | Week 0       | Environment & Systems Foundations             | ✅ Complete    |
| [1](phase_1_plan.md) | Weeks 1–3   | Core Inference Mechanics                      | ✅ Complete    |
| [2](phase_2_plan.md) | Weeks 4–5   | Quantization & Local Deployment               | ✅ Complete    |
| [3](phase_3_plan.md) | Weeks 6–8   | Multi-User Serving & Production Engines       | ⬜ Not Started |
| [4](phase_4_plan.md) | Weeks 9–11  | Core LLMOps Engineering                       | ⬜ Not Started |
| [5](phase_5_plan.md) | Weeks 12–13 | Observability, Reliability & Evaluation       | ⬜ Not Started |
| [6](phase_6_plan.md) | Weeks 14–15 | Enterprise Scaling & GPU Platform Engineering | ⬜ Not Started |
| [7](phase_7_plan.md) | Week 16      | Production-Style Capstone                     | ⬜ Not Started |

---

## Current Focus: Phase 2 — Quantization and Local Deployment

### Active Work

- Week 4: Quantization Deep Dive

### Immediate Next Steps

1. Answer the Checkpoint Questions for Week 3.
2. Read the Week 4 theory on quantization types (GGUF, AWQ, GPTQ).

---

## Phase 0 Completion Notes

**Status: ✅ Complete** — confirmed 2026-09-09

| Item              | Value                                                              |
| ----------------- | ------------------------------------------------------------------ |
| GPU               | NVIDIA GeForce RTX 3060 Laptop GPU                                 |
| VRAM              | 6144 MiB (5994 MiB free at idle)                                   |
| System RAM        | 11 GiB                                                             |
| Swap              | 8 GiB                                                              |
| CPUs              | 6                                                                  |
| Disk              | 1007 GiB total, 918 GiB free                                       |
| GPU idle temp     | 44°C                                                              |
| GPU idle power    | 28.58 W / 85 W cap                                                 |
| NVIDIA Driver     | 616.56                                                             |
| CUDA Toolkit      | ⚠️ Not installed (`nvcc` absent) — needed for Phase 2 Week 5+ |
| Python            | 3.14.4                                                             |
| Container Runtime | Podman 5.7.0                                                       |
| OS                | Ubuntu 26.04 LTS                                                   |
| WSL Kernel        | 6.6.87.2-microsoft-standard-WSL2                                   |

**Known gap:** `nvcc` (CUDA toolkit) is not installed. Ollama abstracts this for Phases 0–1. Install before Phase 2 Week 5 (llama.cpp CUDA build) and Phase 3 (vLLM).

---

## Key Constraints (Hardware Envelope)

- **6 GB VRAM** — the central constraint of the whole course
- Use 3–4B GGUF Q4_K_M as daily driver (Model A)
- For vLLM labs: use 1–2B AWQ/GPTQ/FP16 (Model B)
- For stress tests: 7–9B GGUF Q4 with partial CPU offload (Model C)
- Always close browser before benchmarking (Chrome can consume 200–800 MB VRAM)
- Default safe settings: ctx=2048–4096, parallel_seqs=1, KV=Q8

---

## Repository Structure

```
llm-infra-lab/
├── SYSTEM_BASELINE.md      ✅ done
├── notes/
│   ├── versions.env        ✅ done
│   ├── week1_predictions.md   ← Week 1 (create before running labs)
│   ├── KV_CACHE_MODEL.md      ← Week 2
│   └── PERFORMANCE_MODEL.md   ← Week 3
├── benchmarks/
│   ├── week1_token_counts.csv ← Week 1
│   ├── week1_prefill_decode.csv ← Week 1
│   └── roofline.csv           ← Week 3
├── scripts/
│   ├── lab1a_token_count.py   ← Week 1
│   ├── lab1b_prefill_decode.py ← Week 1
│   └── benchmark_streaming.py ← Week 3 (reused all course)
├── configs/
├── dashboards/
└── plan/
    └── implementation/        ← this folder
```


> **Note:** When executing this plan, please strictly adhere to the guidelines outlined in [/home/shreyash/projects/llm-infra-lab/plan/practice.md](/home/shreyash/projects/llm-infra-lab/plan/practice.md).
