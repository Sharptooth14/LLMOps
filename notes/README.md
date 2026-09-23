# Notes & Decision Records

This directory contains theoretical write-ups, architecture decision records (ADRs), mathematical models, and checkpoint question answers organized by lab phase.

---

## Directory Structure

```
notes/
├── README.md                           # This index
├── phase_0/
│   ├── versions.env                    # Environment and tool version pinning
│   └── answers.md                      # Phase 0 setup & environment checkpoint answers
├── phase_1/
│   ├── week1_predictions.md            # Week 1 prefill/decode predictions and takeaways
│   ├── KV_CACHE_MODEL.md               # Week 2 KV cache sizing formula and benchmark validation
│   ├── PERFORMANCE_MODEL.md            # Week 3 Roofline model, arithmetic intensity, memory bandwidth
│   └── answers/
│       ├── week1_answers.md            # Transformer inference from first principles
│       ├── week2_answers.md            # KV cache, memory bounds, GQA
│       └── week3_answers.md            # Roofline, bandwidth limits, Little's Law
└── phase_2/
    ├── week4_quantization_theory.md    # Number formats, integer quants, GGUF/AWQ/GPTQ
    ├── week4_day1_summary.md           # Quantization benchmark summary
    ├── QUANTIZATION_DECISION.md        # Quantization selection rationale for 6GB VRAM
    ├── LOCAL_ENGINE_COMPARISON.md      # Ollama vs llama-server architecture & benchmark comparison
    └── answers/
        └── week4_damage_analysis.md    # Lab 4B quantization damage measurement & analysis
```

---

## Phase 0: Setup & Environment
- [versions.env](file:///home/shreyash/projects/llm-infra-lab/notes/phase_0/versions.env) — System configuration and pinned environment variables.
- [Phase 0 Answers](file:///home/shreyash/projects/llm-infra-lab/notes/phase_0/answers.md) — GPU, WSL2, and CUDA fundamentals.

## Phase 1: Core Inference Mechanics
- [Week 1 Predictions](file:///home/shreyash/projects/llm-infra-lab/notes/phase_1/week1_predictions.md) — Prompt length vs TTFT and single-batch decode scaling.
- [KV Cache Model](file:///home/shreyash/projects/llm-infra-lab/notes/phase_1/KV_CACHE_MODEL.md) — Exact KV cache byte calculation for GQA architectures and context VRAM scaling.
- [Performance Model](file:///home/shreyash/projects/llm-infra-lab/notes/phase_1/PERFORMANCE_MODEL.md) — Roofline analysis, memory bandwidth limits, and arithmetic intensity.
- **Checkpoint Answers:**
  - [Week 1 Answers](file:///home/shreyash/projects/llm-infra-lab/notes/phase_1/answers/week1_answers.md) — Inference fundamentals and chat template mechanics.
  - [Week 2 Answers](file:///home/shreyash/projects/llm-infra-lab/notes/phase_1/answers/week2_answers.md) — KV cache, GQA savings, and VRAM management.
  - [Week 3 Answers](file:///home/shreyash/projects/llm-infra-lab/notes/phase_1/answers/week3_answers.md) — Bandwidth bottlenecks and Little's Law.

## Phase 2: Quantization & Local Deployment
- [Quantization Theory](file:///home/shreyash/projects/llm-infra-lab/notes/phase_2/week4_quantization_theory.md) — FP32/FP16/BF16/FP8, INT8/INT4, symmetric/asymmetric quantization.
- [Week 4 Summary](file:///home/shreyash/projects/llm-infra-lab/notes/phase_2/week4_day1_summary.md) — Lab 4A performance and memory footprint comparison.
- [Quantization Decision Record](file:///home/shreyash/projects/llm-infra-lab/notes/phase_2/QUANTIZATION_DECISION.md) — Formal ADR on selecting Q6_K for structured outputs on 6GB VRAM.
- [Local Engine Comparison](file:///home/shreyash/projects/llm-infra-lab/notes/phase_2/LOCAL_ENGINE_COMPARISON.md) — Deep dive comparing Ollama vs bare llama.cpp across memory, offloading, MoE, and cold starts.
- **Checkpoint / Lab Analyses:**
  - [Week 4 Damage Analysis](file:///home/shreyash/projects/llm-infra-lab/notes/phase_2/answers/week4_damage_analysis.md) — Token agreement and structured output damage across quants.
