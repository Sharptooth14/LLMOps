#!/usr/bin/env python3
"""
Lab 3A: Benchmark Streaming Harness
Reusable benchmark harness for LLM inference.
"""

import argparse
import csv
import json
import statistics
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Optional

def run_streaming_request(
    prompt: str,
    model: str,
    endpoint: str,
    num_predict: int,
    seed: int,
    num_ctx: int = 2048,
    num_gpu: Optional[int] = None
) -> dict:
    request_id = str(uuid.uuid4())[:8]
    
    options = {
        "seed": seed,
        "temperature": 0.0,
        "num_predict": num_predict,
        "top_k": 1,
        "top_p": 1.0,
        "num_ctx": num_ctx
    }
    
    if num_gpu is not None:
        options["num_gpu"] = num_gpu

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": options,
    }).encode()

    req = urllib.request.Request(
        endpoint,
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
                if not line: continue
                try: chunk = json.loads(line)
                except json.JSONDecodeError: continue

                token_text = chunk.get("response", "") or chunk.get("thinking", "")
                if first_token_time is None and token_text:
                    first_token_time = time.perf_counter()

                if token_text:
                    output_tokens += 1
                if chunk.get("done"):
                    break
    except Exception as e:
        finish_time = time.perf_counter()
        return {
            "request_id": request_id,
            "prompt_token_estimate": int(len(prompt.split()) * 0.75),
            "max_new_tokens": num_predict,
            "start_time": start_time,
            "first_token_time": None,
            "finish_time": finish_time,
            "status_code": 500,
            "ttft": None,
            "e2e_latency": finish_time - start_time,
            "output_tokens": output_tokens,
            "output_tps": None,
            "error": str(e),
        }

    finish_time = time.perf_counter()
    ttft = (first_token_time - start_time) if first_token_time else None
    e2e = finish_time - start_time
    decode_time = (finish_time - first_token_time) if first_token_time else None
    decode_tps = (output_tokens / decode_time) if (decode_time and decode_time > 0) else None

    return {
        "request_id": request_id,
        "prompt_token_estimate": int(len(prompt.split()) * 0.75),
        "max_new_tokens": num_predict,
        "start_time": start_time,
        "first_token_time": first_token_time,
        "finish_time": finish_time,
        "status_code": 200,
        "ttft": ttft,
        "e2e_latency": e2e,
        "output_tokens": output_tokens,
        "output_tps": decode_tps,
        "error": None,
    }

def percentile(data: list, p: float) -> float:
    if not data: return float("nan")
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(sorted_data) - 1)
    return sorted_data[lo] + (sorted_data[hi] - sorted_data[lo]) * (k - lo)

def summarize(values: list, label: str) -> None:
    valid = [v for v in values if v is not None]
    if not valid:
        print(f"  {label}: N/A")
        return
    mean = statistics.mean(valid)
    p50 = percentile(valid, 50)
    p95 = percentile(valid, 95)
    p99 = percentile(valid, 99)
    print(f"  {label}: mean={mean:.3f}  p50={p50:.3f}  p95={p95:.3f}  p99={p99:.3f}")

def main():
    parser = argparse.ArgumentParser(description="Streaming Benchmark Harness")
    parser.add_argument("--model", default="qwen3:1.7b")
    parser.add_argument("--endpoint", default="http://localhost:11434/api/generate")
    parser.add_argument("--num-requests", type=int, default=3)
    parser.add_argument("--prompt-file", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-predict", type=int, default=128)
    parser.add_argument("--num-ctx", type=int, default=2048)
    parser.add_argument("--num-gpu", type=int, default=None, help="Layers to put on GPU (useful for partial offload tests)")
    parser.add_argument("--output", default="benchmarks/streaming_benchmark_results.csv")
    args = parser.parse_args()

    prompt = "Explain the history of artificial intelligence in exactly 128 words."
    if args.prompt_file and os.path.exists(args.prompt_file):
        with open(args.prompt_file, 'r') as f:
            prompt = f.read()

    print(f"--- Benchmark Harness ---")
    print(f"Model: {args.model}")
    print(f"Requests: {args.num_requests}")
    
    # Warmup
    print("Running warmup...")
    run_streaming_request(prompt="Hello", model=args.model, endpoint=args.endpoint, num_predict=5, seed=0, num_gpu=args.num_gpu)
    
    results = []
    for i in range(args.num_requests):
        print(f"Request {i+1}/{args.num_requests}...", end="", flush=True)
        res = run_streaming_request(prompt, args.model, args.endpoint, args.num_predict, args.seed, args.num_ctx, args.num_gpu)
        results.append(res)
        
        ttft_str = f"{res['ttft']:.3f}s" if res['ttft'] else "N/A"
        tps_str = f"{res['output_tps']:.1f}" if res['output_tps'] else "N/A"
        print(f" TTFT={ttft_str} TPS={tps_str} E2E={res['e2e_latency']:.2f}s")

    ttfts = [r['ttft'] for r in results]
    tpss = [r['output_tps'] for r in results]
    e2es = [r['e2e_latency'] for r in results]

    print("\n--- Summary ---")
    summarize(ttfts, "TTFT (s)")
    summarize(tpss,  "Decode TPS")
    summarize(e2es,  "E2E Latency (s)")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
        
    print(f"\nSaved raw results to {args.output}")

if __name__ == "__main__":
    main()
