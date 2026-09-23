# QUANTIZATION_DECISION.md

> **Decision recorded:** 2026-09-15  
> **Hardware:** RTX 3060 Laptop — 6 GB VRAM, ~300 GB/s bandwidth  
> **Model family:** qwen3:1.7b (2.03B parameters)  
> **Labs:** 4A (performance) + 4B (quality/damage measurement)

---

## TL;DR

| Use Case | Recommended Quant | Reason |
|---|---|---|
| Structured output (JSON, tool calls, code) | **Q6_K** | 2× JSON validity, 2.7× quality score vs Q4 |
| Chat / reasoning only | **Q5_K_M** | Better JSON than Q4 with same memory footprint feel |
| Memory-absolute-minimum | Q4_K_M | Only if VRAM is truly exhausted (<2 GB headroom) |
| Quality reference / testing | Q6_K | Best measurable quality; still fits on 6 GB |

---

## Data Summary

### Lab 4A — Performance (3 runs each, greedy decode, context 512)

| Model | File Size | VRAM Δ | RAM Δ | TTFT (mean) | Decode TPS | 
|---|---|---|---|---|---|
| Q4_K_M | 1,434 MB | 1,755 MB | 502 MB | 148 ms | **135.0 tok/s** |
| Q5_K_M | 1,536 MB | 1,825 MB | 564 MB | 136 ms | 127.6 tok/s |
| Q6_K   | 1,741 MB | 1,977 MB | 599 MB | 193 ms | 110.97 tok/s |
| Q8_0   | — | — | — | — | — (skipped: VRAM limit) |

**VRAM headroom on 6 GB with CUDA context (~400 MB):**
- Q4_K_M loaded: 1,755 MB → **~3.85 GB free**
- Q5_K_M loaded: 1,825 MB → **~3.78 GB free**  
- Q6_K loaded:   1,977 MB → **~3.62 GB free**

All three quantizations fit comfortably. No offloading observed.

### Lab 4B — Quality / Damage (50 prompts: chat, JSON, structured, reasoning, code)

> Reference model: **Q6_K** (greedy, temp=0, seed=42)

| Model | Token Agreement | JSON Valid | Struct Valid | Quality /3.0 | 95% CI |
|---|---|---|---|---|---|
| Q4_K_M | 24.4% | **30%** | 66.7% | 0.98 | [0.80 – 1.16] |
| Q5_K_M | 19.6% | 60% | 86.7% | 1.06 | [0.92 – 1.20] |
| Q6_K   | 100.0% | 60% | 80.0% | **2.64** | [2.37 – 2.91] |

*(Quality scale: 0=broken, 1=poor, 2=acceptable, 3=good)*

---

## Analysis

### 1. The Q5→Q6 quality cliff is the dominant signal

The jump from Q5_K_M (1.06) to Q6_K (2.64) is **+1.58 quality points** — more than 19× larger than the Q4→Q5 improvement (+0.08). This is not a gradual degradation curve; it's a cliff. The model's weight representations at 5 bits and below cross a threshold where many neurons lose the precision needed to make reliable discrete decisions (e.g., "output `{` or not").

For a 1.7B parameter model specifically, this is expected — very small models have less redundancy in their weights, so lower-bit quantization causes proportionally more damage than it would to a 7B or 13B model.

### 2. JSON validity is the earliest damage signal

JSON validity dropped from 60% (Q6) to 30% (Q4) — a 2× collapse — while overall quality only dropped from 2.64 to 0.98. This confirms the theory: **structured output validity fails before fluency fails**. Use JSON valid rate as your quantization health canary in production.

Q5_K_M recovers JSON to 60% (matching Q6), suggesting that the JSON validity signal saturates at the Q6_K level for this model — neither Q5 nor Q6 achieves 100% JSON validity on this task set, meaning the remaining failures (4/10) are likely a model capability limit, not a quantization artifact.

### 3. Token agreement is noisy — don't over-index on it

Q5_K_M actually had *lower* token agreement (19.6%) than Q4_K_M (24.4%), despite being a higher-quality quantization. This is expected behavior: near-tie logits get decided differently at 4-bit vs 5-bit quantization precision, and one "wrong" early token cascades into a different sequence. Token agreement measures **output similarity to reference**, not **task correctness**. Always supplement with structured validity and quality scores.

### 4. Decode speed tradeoff is real but acceptable

Q6_K decodes at **111 TPS** vs Q4's **135 TPS** — a **17.8% slowdown**. At batch size 1, this means:
- 256-token response: Q4 ≈ 1.9s, Q6 ≈ 2.3s (difference: ~400ms)
- Not perceptible in interactive use; meaningful only in high-throughput batch scenarios

The TTFT difference (148ms vs 193ms at Q4/Q6) is also within acceptable interactive range.

### 5. Memory delta is small; all quants fit on 6 GB

The spread between Q4 and Q6 VRAM usage is only **222 MB** (1,755 → 1,977 MB). With 6 GB total VRAM, we have 3.62–3.85 GB free after model load — enough for ~14,000 tokens of KV cache at FP16, or ~28,000 tokens at Q8 KV. Memory is **not** the limiting factor for quant selection on this hardware.

---

## Decision

### Primary recommendation: **Q6_K**

**For all tasks on this system, use `qwen3-q6k:1.7b` (Q6_K).**

Rationale:
- Fits in 6 GB with ample headroom (3.62 GB free)
- 2.7× higher quality score vs Q4 (2.64 vs 0.98)
- 2× better JSON validity vs Q4 (60% vs 30%)
- 17.8% decode speed reduction is acceptable at batch size 1
- The cost of using Q4 in any structured output context is high: 70% of JSON requests fail

### Fallback: **Q5_K_M** (if VRAM becomes constrained)

If future additions (larger KV cache, concurrent models, or a larger model family) push VRAM above ~5.5 GB, drop to Q5_K_M:
- Only 70 MB less VRAM than Q6 (1,825 MB vs 1,977 MB — negligible)
- JSON validity: 60% (matches Q6)
- Structured output valid: 86.7% (better than Q4)
- Quality score: 1.06 (significantly below Q6, but still passable for non-structured tasks)

> **Note:** The VRAM difference between Q5 and Q6 is only 152 MB. If you're in a situation where 152 MB matters, you likely have bigger problems (consider reducing KV cache size or context length first).

### Do not use: **Q4_K_M for structured output**

Q4_K_M is disqualified for any task requiring JSON, tool calls, or structured output. A 70% JSON failure rate makes it unreliable for production structured output workloads. It is acceptable **only** for:
- Pure chat (conversational, no output schema)
- Reasoning/summarization tasks where free-form prose is acceptable
- Environments where VRAM is genuinely exhausted and no other option exists

### Q8_0: deferred

Q8_0 was not benchmarked on this system due to VRAM constraints (estimated ~2.5–2.7 GB, pushing total to ~3.1 GB loaded, which would still fit but leave minimal KV cache headroom). If the hardware is upgraded or a smaller model is used, Q8_0 should be benchmarked as the practical quality ceiling.

---

## Decision Matrix

```
                  ┌─────────────────────────────────────────────────┐
                  │               Task Type                         │
                  │         Structured?    Free-form?               │
  ┌───────────────┼─────────────────────┬───────────────────────────┤
  │ VRAM OK       │  Q6_K  ✅ (60% JSON)│  Q6_K ✅ (2.64/3.0)      │
  │ (< 5.5 GB)    │                     │                           │
  ├───────────────┼─────────────────────┼───────────────────────────┤
  │ VRAM tight    │  Q5_K_M ⚠️ (60% JSON│  Q5_K_M ✅ (acceptable)  │
  │ (5.5–5.8 GB)  │  but quality 1.06)  │                           │
  ├───────────────┼─────────────────────┼───────────────────────────┤
  │ VRAM critical │  ❌ avoid            │  Q4_K_M ⚠️ (poor, 0.98)  │
  │ (> 5.8 GB)    │                     │                           │
  └───────────────┴─────────────────────┴───────────────────────────┘
```

---

## Applying This Decision

### Ollama (current setup)

```bash
# Default to Q6_K for all new sessions
ollama run qwen3-q6k:1.7b

# Check VRAM headroom before long sessions
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits
```

### For benchmarking/evaluation scripts

Use Q6_K as the reference when measuring other models or configurations.  
The `lab4b_damage_measurement.py` already uses Q6_K as the reference model.

### Future models

When choosing a quantization for a *new* model, apply this heuristic first:
1. Check if **Q6_K fits** in available VRAM (file_size × ~1.25 for overhead)
2. If yes → use Q6_K
3. If no → check Q5_K_M, benchmark JSON validity before committing
4. If Q5 also doesn't fit → reconsider model size, not quantization

---

## Limitations of This Evaluation

1. **50 prompts is a small sample** — confidence intervals are wide (especially at Q4/Q5). The Q4 vs Q5 quality scores [0.80–1.16] and [0.92–1.20] overlap, so the overall quality difference is statistically uncertain even though JSON validity shows a clear gap.

2. **Q6_K as reference is self-referential** — using Q6_K as the ground truth means its token agreement is trivially 100%. A true quality reference would require human judgement or a much larger reference model (e.g., GPT-4 class).

3. **Greedy decoding only** — temperature=0 eliminates sampling variance but doesn't reflect real-world use where users typically want some temperature. Quality differences may be smaller or larger with temperature > 0.

4. **Single model family** — results are specific to qwen3:1.7b. A different architecture or parameter count may have a different quality cliff point.

5. **Context length 512** — damage may be more pronounced at longer contexts where quantization errors in attention patterns compound.

---

*Generated from: Lab 4A `benchmarks/quantization_comparison.csv` · Lab 4B `benchmarks/quantization_damage.csv`*  
*Analysis: `notes/answers/phase2_week4_answers.md`*
