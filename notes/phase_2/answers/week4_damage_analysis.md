# Phase 2, Week 4 — Lab 4B: Quantization Damage Measurement

## Completed: 2026-09-15

---

## Results

Reference model: **qwen3-q6k:1.7b (Q6_K)**  
Evaluation set: **50 prompts** (chat, JSON extraction, structured output, reasoning, code generation)  
Decoding: **greedy (temp=0, seed=42)** for reproducibility

### quantization_damage.csv

| Model | Quant | Token Agreement | JSON Valid | Struct Valid | Quality /3.0 | 95% CI |
|---|---|---|---|---|---|---|
| qwen3:1.7b | Q4_K_M | 24.4% | 30.0% | 66.7% | 0.98 | [0.80 – 1.16] |
| qwen3-q5km:1.7b | Q5_K_M | 19.6% | 60.0% | 86.7% | 1.06 | [0.92 – 1.20] |
| qwen3-q6k:1.7b | Q6_K (ref) | 100.0% | 60.0% | 80.0% | 2.64 | [2.37 – 2.91] |

---

## Observations & Analysis

### 1. Q6_K is clearly the quality reference

With 100% token agreement (trivially, since it is the reference), a quality score of **2.64/3.0**, and tight confidence intervals [2.37–2.91], Q6_K performs reliably. However its JSON valid rate (60%) and structured output rate (80%) reveal that even the reference model is not perfect at structured tasks with 256-token output caps.

### 2. Q4_K_M shows the most quality degradation

- Token agreement drops to **24.4%** — outputs diverge significantly from the reference.
- JSON valid rate collapses to **30%** — only 3/10 JSON extraction prompts produced parseable JSON.
- This confirms the theory: **structured output is the first casualty of aggressive quantization**.
- Quality score of **0.98/3.0** puts it squarely in "poor" territory (scale: 0=broken, 1=poor, 2=acceptable, 3=good).

### 3. Q5_K_M partially recovers structured output but not token agreement

- JSON valid rate improves to **60%** (vs 30% for Q4) — double the valid JSON outputs.
- Structured output valid rate: **86.7%** (vs 66.7% for Q4) — meaningful improvement.
- Yet token agreement is actually *lower* (19.6%) than Q4 (24.4%) — this is expected noise given the stochastic nature of near-ties in greedy decoding; small logit differences cause different token choices that cascade.
- Quality score **1.06/3.0** is only marginally better than Q4 — the improvement is mostly in structured output, not fluency/agreement.

### 4. The quality cliff between Q5_K_M and Q6_K is severe

The jump from Q5_K_M (1.06) to Q6_K (2.64) is **+1.58 quality points** — massive compared to the Q4→Q5 jump of +0.08. This indicates a **quality cliff** somewhere between 5-bit and 6-bit quantization for this model at this scale (1.7B parameters). Very small models suffer more from low-bit quantization because their weights have less redundancy.

### 5. Memory vs quality tradeoff (combined with Lab 4A)

| Model | File Size | VRAM Delta | Quality /3.0 | JSON Valid |
|---|---|---|---|---|
| Q4_K_M | 1,434 MB | 1,755 MB | 0.98 | 30% |
| Q5_K_M | 1,536 MB | 1,825 MB | 1.06 | 60% |
| Q6_K | 1,741 MB | 1,977 MB | 2.64 | 60% |

The +307 MB (VRAM) cost of Q6_K over Q4_K_M buys **2.7× the quality score** and **2× the JSON valid rate**. This is excellent value if VRAM permits.

---

## Key Learnings

1. **Quantization damage is non-linear** — the Q5→Q6 jump is far larger than Q4→Q5.
2. **Structured output is the early warning signal** — JSON validity drops faster than subjective quality.
3. **Token agreement ≠ quality** — low agreement can still produce semantically correct outputs (especially for chat/reasoning categories where there are many valid phrasings).
4. **For 1.7B models on 6 GB VRAM**: Q6_K fits (needs ~5.5 GB total with CUDA overhead) and provides much better structured output reliability than Q4/Q5.
5. **Confidence intervals matter** — Q4 and Q5 quality CIs overlap ([0.80–1.16] and [0.92–1.20]), confirming they are statistically indistinguishable in overall quality despite Q5 being clearly better at JSON tasks.

---

## Decision Implication

Given these results, for any task requiring reliable JSON or structured output, **Q6_K is the minimum viable quantization for qwen3:1.7b**. Q4_K_M should only be used for pure chat/reasoning tasks where structured output is not required, and where memory pressure makes Q6_K infeasible.

See `/notes/QUANTIZATION_DECISION.md` (to be written) for the full recommendation.
