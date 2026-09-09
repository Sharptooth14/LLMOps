# Week 1 Predictions & Observations

## Lab 1A: Token Counting

**Goal:** Understand the relationship between character length, word count, and token count.

**Hypothesis:** Character count is a poor capacity metric because different types of data (code, JSON, prose) will tokenize at wildly different rates.

**Result:** 
- `50_word_plain`: 0.24 tokens/char, 1.39 tokens/word
- `1000_word_plain`: 0.18 tokens/char, 1.27 tokens/word
- `json_payload`: 0.31 tokens/char, 2.55 tokens/word
- `code_heavy`: 0.25 tokens/char, 2.71 tokens/word

**Explanation:** The hypothesis was correct. Code and JSON produce roughly double the tokens per word compared to plain text because special characters (braces, brackets, indentation spaces) often tokenize individually or in small clusters. Infrastructure sizing and rate-limiting must be built around tokens, as character-based logic will systematically miscalculate compute loads for structured data.

---

## Lab 1B: Prefill vs. Decode Timing

**Goal:** Measure the performance split between processing the prompt (prefill) and generating the output (decode).

**Hypothesis:** 
1. **TTFT** will be highest for cases with long prompts (Case 2 & 3).
2. **Decode TPS** will remain relatively constant across all cases.
3. **E2E Latency** will simply be TTFT + Decode Time.

**Result:**
| Case | Avg TTFT (s) | Avg Decode TPS | Avg E2E (s) |
|---|---|---|---|
| **Case 1** (~38 in, 200 out) | 0.121s | 128.8 | 1.66s |
| **Case 2** (~594 in, 50 out) | 0.157s | 138.8 | 0.50s |
| **Case 3** (~594 in, 200 out) | 0.263s | 135.5 | 1.72s |

**Explanation:** 
- **TTFT scales with prompt length:** Prefill is compute-bound. It processes all input tokens in parallel. A larger prompt means larger matrix multiplications, resulting in a higher Time To First Token (Case 3 TTFT > Case 1 TTFT).
- **Decode is bandwidth-bound:** Decode generates one token at a time autoregressively. The GPU must stream the entire model's weights from VRAM to compute cores for every single token. Because this memory bandwidth constraint is constant regardless of prompt size, the Decode TPS remains remarkably stable (~130-138 TPS) across all three cases.
- **Tension in Serving:** These results highlight why serving engines have complex schedulers. Optimizing for throughput (batching many requests) inevitably degrades TTFT, while optimizing for TTFT starves throughput.
