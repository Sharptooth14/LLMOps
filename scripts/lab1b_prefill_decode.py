#!/usr/bin/env python3
"""
Lab 1B — Prefill vs Generation Timing Experiment
==================================================
Measures TTFT, E2E latency, and decode tokens/sec across three prompt configurations
that isolate the prefill vs decode cost split.

Three test cases (from syllabus):
  Case 1: Short prompt  (~100 tokens)  → Long output  (200 tokens)   [decode-heavy]
  Case 2: Long prompt  (~2000 tokens)  → Short output  (50 tokens)   [prefill-heavy]
  Case 3: Long prompt  (~2000 tokens)  → Long output  (200 tokens)   [both]

Uses Ollama streaming API so TTFT is measured at first chunk arrival,
not at response completion.

Usage:
    python scripts/lab1b_prefill_decode.py
    python scripts/lab1b_prefill_decode.py --model qwen3:1.7b --reps 3

Deliverable: benchmarks/week1_prefill_decode.csv
"""

import argparse
import csv
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Prompts — calibrated to approximate token counts
# ---------------------------------------------------------------------------

SHORT_PROMPT = (
    "Explain the difference between prefill and decode phases in large language "
    "model inference. What is time to first token and why does it matter?"
)  # ~45 tokens

LONG_PROMPT = (
    "You are an expert in distributed systems and machine learning infrastructure. "
    "I am building a production LLM serving system and need to understand several "
    "interconnected concepts in depth.\n\n"
    "First, explain the transformer architecture from an inference perspective — "
    "not from a training perspective. Focus specifically on which tensors must "
    "exist in GPU memory during a single forward pass, and why the key-value cache "
    "exists. Explain the difference between the prefill phase, where the entire "
    "prompt is processed in parallel, and the decode phase, where tokens are "
    "generated one at a time autoregressively.\n\n"
    "Second, explain why the decode phase is typically memory-bandwidth-bound at "
    "batch size 1, while the prefill phase is more compute-bound. Use the concept "
    "of arithmetic intensity to explain this distinction. Walk me through a worked "
    "example using a hypothetical 3 billion parameter model.\n\n"
    "Third, explain how grouped query attention (GQA) reduces the memory footprint "
    "of the key-value cache compared to multi-head attention (MHA). Give me the "
    "formula for KV cache size and show how GQA changes the relevant terms in that "
    "formula. Explain why this matters for serving economics — specifically for "
    "concurrency and context length.\n\n"
    "Fourth, describe the PagedAttention mechanism used in vLLM and explain why "
    "it was a significant innovation over earlier approaches to KV cache management. "
    "What problem does it solve, and what trade-offs does it introduce?\n\n"
    "Fifth, explain continuous batching and how it differs from static batching. "
    "Why does continuous batching improve GPU utilization for serving workloads with "
    "variable output lengths? What are the scheduling implications?\n\n"
    "Please structure your response clearly with headers for each of the five topics. "
    "Use concrete numbers and examples where possible. Assume I am an experienced "
    "software engineer who understands distributed systems but is new to LLM "
    "infrastructure specifically."
)  # ~350 tokens — we pad with repetition to get to ~500+ for a more realistic long prompt

# Pad the long prompt to simulate a more realistic long-context scenario
LONG_PROMPT = LONG_PROMPT + (
    "\n\nAdditional context for this question: I am working on a system that needs "
    "to serve a mix of short chat-style requests (50-200 tokens in, 100-300 tokens out) "
    "and longer document-analysis requests (2000-8000 tokens in, 500-1000 tokens out). "
    "My hardware is an NVIDIA RTX 3060 with 6 GB of VRAM. I need to understand the "
    "memory budget implications of each configuration before I start benchmarking. "
    "I want to understand what limits throughput in each scenario and how to measure "
    "whether I am approaching those limits. I am also interested in understanding "
    "how different quantization formats (GGUF Q4_K_M, AWQ, GPTQ) interact with "
    "these memory constraints, and whether the conclusions about prefill vs decode "
    "bottlenecks change depending on the quantization scheme used.\n\n"
    "Please also explain how I should interpret the GPU utilization percentage "
    "reported by nvidia-smi during inference. I have noticed that utilization can "
    "be high even when throughput seems low, and I want to understand what that "
    "actually means about the efficiency of the workload."
)

TEST_CASES = [
    {
        "name": "case1_short_prompt_long_output",
        "description": "Short prompt (~100 tok) → Long output (200 tok) — decode-heavy",
        "prompt": SHORT_PROMPT,
        "num_predict": 200,
    },
    {
        "name": "case2_long_prompt_short_output",
        "description": "Long prompt (~500 tok) → Short output (50 tok) — prefill-heavy",
        "prompt": LONG_PROMPT,
        "num_predict": 50,
    },
    {
        "name": "case3_long_prompt_long_output",
        "description": "Long prompt (~500 tok) → Long output (200 tok) — both",
        "prompt": LONG_PROMPT,
        "num_predict": 200,
    },
]


# ---------------------------------------------------------------------------
# Ollama helpers
# ---------------------------------------------------------------------------

def get_token_count(text: str, model: str, base_url: str) -> int:
    """
    Get exact prompt token count via Ollama /api/generate with num_predict=0.
    Ollama 0.33+ does not expose /api/tokenize; this is the correct alternative:
    run a zero-output prefill and read back prompt_eval_count.
    """
    payload = json.dumps({
        "model": model,
        "prompt": text,
        "stream": False,
        "options": {"num_predict": 0},
    }).encode()
    req = urllib.request.Request(
        f"{base_url}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
            return data.get("prompt_eval_count", int(len(text.split()) * 0.75))
    except Exception:
        return int(len(text.split()) * 0.75)


def run_streaming_request(
    prompt: str,
    model: str,
    base_url: str,
    num_predict: int,
    seed: int = 42,
) -> dict:
    """
    Run a single streaming inference request and capture timing metrics.

    Returns a dict with: ttft, e2e_latency, output_tokens, decode_tps, error
    """
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "seed": seed,
            "temperature": 0.0,   # deterministic — critical for benchmarking
            "num_predict": num_predict,
            "top_k": 1,
            "top_p": 1.0,
        },
    }).encode()

    req = urllib.request.Request(
        f"{base_url}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start_time = time.perf_counter()
    first_token_time: Optional[float] = None
    output_tokens = 0

    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue

                token_text = chunk.get("response", "") or chunk.get("thinking", "")

                # Capture first token arrival time
                if first_token_time is None and token_text:
                    first_token_time = time.perf_counter()

                if token_text:
                    output_tokens += 1

                if chunk.get("done"):
                    break

    except Exception as e:
        finish_time = time.perf_counter()
        return {
            "ttft": None,
            "e2e_latency": finish_time - start_time,
            "output_tokens": output_tokens,
            "decode_tps": None,
            "error": str(e),
        }

    finish_time = time.perf_counter()
    ttft = (first_token_time - start_time) if first_token_time else None
    e2e = finish_time - start_time
    decode_time = (finish_time - first_token_time) if first_token_time else None
    decode_tps = (output_tokens / decode_time) if (decode_time and decode_time > 0) else None

    return {
        "ttft": ttft,
        "e2e_latency": e2e,
        "output_tokens": output_tokens,
        "decode_tps": decode_tps,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def percentile(data: list, p: float) -> float:
    if not data:
        return float("nan")
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(sorted_data) - 1)
    return sorted_data[lo] + (sorted_data[hi] - sorted_data[lo]) * (k - lo)


def summarize(values: list, label: str, unit: str = "") -> str:
    valid = [v for v in values if v is not None]
    if not valid:
        return f"  {label}: N/A"
    mean = statistics.mean(valid)
    stdev = statistics.stdev(valid) if len(valid) > 1 else 0
    p50 = percentile(valid, 50)
    p95 = percentile(valid, 95)
    return (f"  {label}: mean={mean:.3f}{unit}  stdev={stdev:.3f}  "
            f"p50={p50:.3f}  p95={p95:.3f}  n={len(valid)}")


# ---------------------------------------------------------------------------
# Warmup
# ---------------------------------------------------------------------------

def run_warmup(model: str, base_url: str) -> None:
    """Send one warmup request and discard it. Avoids cold-kernel effects."""
    print("  [warmup] Loading model into GPU memory...", end="", flush=True)
    t0 = time.perf_counter()
    run_streaming_request("Hello.", model, base_url, num_predict=5, seed=0)
    print(f" done ({time.perf_counter() - t0:.1f}s)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Lab 1B — Prefill vs Generation Timing")
    parser.add_argument("--model", default="qwen3:1.7b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--output", default="benchmarks/week1_prefill_decode.csv")
    parser.add_argument("--reps", type=int, default=3, help="Repetitions per test case")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed for determinism")
    parser.add_argument("--skip-warmup", action="store_true")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    print(f"\nLab 1B — Prefill vs Generation Timing")
    print(f"Model : {args.model}  |  Server : {args.base_url}")
    print(f"Reps  : {args.reps}  |  Seed : {args.seed}")
    print(f"Output: {args.output}\n")

    # ---- PREDICTION PROMPT (core learning habit from syllabus) ----
    print("━" * 70)
    print("PREDICTION (fill in before running):")
    print("  Which case will have the highest TTFT?")
    print("  → Prediction: case2 or case3 (long prompt forces large prefill)")
    print("  Reasoning: prefill processes all input tokens in parallel, but")
    print("             more tokens = more compute = higher TTFT.")
    print("  Which case will have the highest decode TPS?")
    print("  → Prediction: All cases should be similar (same model, same batch)")
    print("     but case1 may be slightly faster (GPU fresh, no KV pressure).")
    print("━" * 70)
    print()

    if not args.skip_warmup:
        run_warmup(args.model, args.base_url)
        print()

    all_rows = []

    for case in TEST_CASES:
        print(f"┌─ {case['name']}")
        print(f"│  {case['description']}")

        # Get actual prompt token count
        prompt_tokens = get_token_count(case["prompt"], args.model, args.base_url)
        print(f"│  Prompt tokens: ~{prompt_tokens}  |  Max output: {case['num_predict']} tokens")
        print(f"│  Running {args.reps} repetitions...")

        ttfts, e2es, tpss, output_tokens_list = [], [], [], []

        for rep in range(1, args.reps + 1):
            print(f"│    rep {rep}/{args.reps} ...", end="", flush=True)
            result = run_streaming_request(
                prompt=case["prompt"],
                model=args.model,
                base_url=args.base_url,
                num_predict=case["num_predict"],
                seed=args.seed,
            )

            if result["error"]:
                print(f" ERROR: {result['error']}")
                continue

            ttfts.append(result["ttft"])
            e2es.append(result["e2e_latency"])
            tpss.append(result["decode_tps"])
            output_tokens_list.append(result["output_tokens"])

            ttft_str = f"{result['ttft']:.3f}s" if result['ttft'] is not None else "N/A"
            tps_str  = f"{result['decode_tps']:.1f}" if result['decode_tps'] is not None else "N/A"
            print(
                f" TTFT={ttft_str}  "
                f"E2E={result['e2e_latency']:.2f}s  "
                f"TPS={tps_str}  "
                f"out_tokens={result['output_tokens']}"
            )

            # Write raw row
            all_rows.append({
                "model": args.model,
                "quantization": "Q4_K_M",  # qwen3:1.7b default
                "case": case["name"],
                "rep": rep,
                "prompt_tokens": prompt_tokens,
                "max_output_tokens": case["num_predict"],
                "output_tokens": result["output_tokens"],
                "ttft_seconds": round(result["ttft"], 4) if result["ttft"] else "",
                "e2e_seconds": round(result["e2e_latency"], 4),
                "decode_tokens_per_second": round(result["decode_tps"], 2) if result["decode_tps"] else "",
                "error": result["error"] or "",
            })

        # Summary for this case
        print(f"│")
        print(summarize(ttfts, "TTFT", "s"))
        print(summarize(e2es, "E2E ", "s"))
        print(summarize(tpss, "TPS "))
        print(f"└─\n")

    # Write CSV
    fields = [
        "model", "quantization", "case", "rep", "prompt_tokens",
        "max_output_tokens", "output_tokens", "ttft_seconds",
        "e2e_seconds", "decode_tokens_per_second", "error",
    ]
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"✓ Results saved to: {args.output}")
    print()

    # ---- ANALYSIS ----
    print("━" * 70)
    print("RESULT ANALYSIS")
    print("━" * 70)

    case_data = {}
    for row in all_rows:
        c = row["case"]
        if c not in case_data:
            case_data[c] = {"ttft": [], "tps": []}
        if row["ttft_seconds"]:
            case_data[c]["ttft"].append(float(row["ttft_seconds"]))
        if row["decode_tokens_per_second"]:
            case_data[c]["tps"].append(float(row["decode_tokens_per_second"]))

    print(f"\n{'Case':<45} {'Avg TTFT':>10} {'Avg TPS':>10}")
    print("-" * 70)
    for case_name, data in case_data.items():
        avg_ttft = statistics.mean(data["ttft"]) if data["ttft"] else float("nan")
        avg_tps = statistics.mean(data["tps"]) if data["tps"] else float("nan")
        print(f"{case_name:<45} {avg_ttft:>10.3f}s {avg_tps:>10.1f}")

    print("""
Key takeaways to record in notes/week1_predictions.md:
  1. TTFT scales with prompt length (prefill is the bottleneck for long prompts).
  2. Decode TPS is roughly constant across cases — it's limited by memory bandwidth,
     not by what came before it.
  3. E2E latency = TTFT + (output_tokens / decode_tps).
  4. A system optimized only for throughput (batch many requests) will sacrifice TTFT.
     A system optimized only for TTFT (prioritize prefill) may reduce throughput.
     These are genuinely in tension — and managing that tension is what serving engines do.
""")


if __name__ == "__main__":
    main()
