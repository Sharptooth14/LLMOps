# Phase 1, Week 1 — Checkpoint Question Answers

## Week 1: Transformer Inference From First Principles

---

**Q1. Why is TTFT affected strongly by prompt length?**

TTFT (Time To First Token) is dominated by the prefill phase — processing all input tokens in one forward pass. During prefill, the model must compute Q, K, V projections and attention for every input token in parallel. This is a compute-heavy operation: the work scales roughly linearly with the number of input tokens. A 600-token prompt requires ~15× more prefill computation than a 40-token prompt, so TTFT is correspondingly higher.

Measured evidence from Lab 1B:
- Case 1 (~38 tokens): avg TTFT = 0.121s
- Case 3 (~594 tokens): avg TTFT = 0.263s

---

**Q2. Why can decode be bandwidth-bound at batch size 1?**

At batch size 1, each decode step generates exactly one token. This requires a single forward pass through all model layers using a tiny input (one token's embedding). The matrix operations are small: a matrix-*vector* multiply (not matrix-matrix). The GPU's compute units are massively underutilised, but it still has to read *all* model weights from VRAM once per token. Throughput is therefore capped by how fast VRAM can deliver data to the compute cores (memory bandwidth), not by how fast the compute cores can multiply (FLOPS).

---

**Q3. Why does increasing GPU FLOPS not guarantee a proportional decode-speed increase?**

Because decode at batch size 1 is memory-bandwidth-bound, not compute-bound. Adding more CUDA cores or Tensor Cores only helps if the bottleneck is arithmetic — but the bottleneck here is moving weight data from VRAM to the compute units. A GPU with 2× the FLOPS but the same VRAM bandwidth would give no improvement in single-batch decode speed. You'd need 2× the VRAM bandwidth to see 2× improvement.

---

**Q4. What exactly is sent to the model when you call a chat endpoint?**

The server applies the model's chat template, which converts the list of `{role, content}` messages into a single flat token sequence. For Qwen3 this looks roughly like:
```
<|im_start|>system
{system message}
<|im_end|>
<|im_start|>user
{user message}
<|im_end|>
<|im_start|>assistant
```

The final `<|im_start|>assistant` acts as the generation prompt — the trigger for the model to begin generating. The full formatted token sequence (including all special tokens) is what actually gets passed to the model's embedding layer and forward pass. Lab 1C demonstrated that calling the raw completion endpoint without the template produces degraded or incoherent output even though the API returns 200 OK.

---

**Q5. How would you detect a chat-template regression automatically in CI?**

1. **Canary evaluation set:** Maintain a small golden set of prompts with expected outputs (or expected quality ranges). Run inference after every deployment and compare outputs with the pre-deployment baseline.
2. **Token-level diff:** Before and after a template change, compare the exact token IDs passed to the model for a fixed set of inputs. Any change in the input token sequence is a signal worth flagging.
3. **Finish-reason monitoring:** A wrong template often causes the model to stop too early (hitting a stop token from a different model family) or run to max tokens. Sudden shifts in the distribution of `finish_reason` values in production logs are an early warning.
4. **BOS count assertion:** Add a simple assertion that the BOS token appears exactly once in the rendered prompt.

---

**Q6. Why does a doubled BOS token often degrade quality without producing an error?**

The BOS (Beginning of Sequence) token is a learnt signal that tells the model "the sequence starts here." Models are never trained on sequences with two BOS tokens back-to-back. The model still runs — the forward pass doesn't crash — but it sees an out-of-distribution input pattern, which shifts the probability distribution over the vocabulary in unpredictable ways. The degradation is often subtle: slightly less coherent responses, worse instruction following, unexpected repetition. There is no error because nothing structurally breaks — the model just produces worse completions for inputs it wasn't trained to handle.

