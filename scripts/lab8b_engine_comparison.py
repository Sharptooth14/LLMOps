#!/usr/bin/env python3
"""
Lab 8B: 20-Request Engine Comparison (llama.cpp vs vLLM)
Runs an identical 20-request streaming workload against an OpenAI-compatible
endpoint (llama-server or vllm serve) and records TTFT, E2E latency, Decode TPS,
Aggregate TPS, Peak VRAM, and engine-specific queue/KV telemetry.

Deliverable: benchmarks/engine_comparison.csv
"""

import argparse
import asyncio
import csv
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx

CSV_OUT = "benchmarks/engine_comparison.csv"

PROMPTS_20 = [
    "Explain why memory bandwidth limits autoregressive LLM decode throughput at batch size 1.",
    "Summarize the difference between static batching and continuous iteration-level batching.",
    "Describe how PagedAttention eliminates external KV cache fragmentation.",
    "Explain the security risk of cross-tenant prefix caching and timing side channels.",
    "Write a concise comparison between FP16 and Q8_0 KV cache quantization.",
    "Explain how chunked prefill protects inter-token latency for active decode streams.",
    "Describe what happens when a reverse proxy buffers SSE responses after a client disconnects.",
    "Explain why speculative decoding trades extra compute for memory bandwidth.",
    "Summarize the difference between tensor parallelism and pipeline parallelism.",
    "Describe how AWQ quantization preserves salient weights compared to naive RTN.",
    "Explain Little's Law in the context of LLM serving concurrency and latency.",
    "Summarize why non-streaming HTTP requests risk ghost generation on client timeout.",
    "Describe how GQA (Grouped Query Attention) reduces KV cache memory footprint.",
    "Explain why CPU layer offloading across PCIe degrades token generation speed.",
    "Summarize the trade-off between prefix cache retention and active sequence concurrency.",
    "Describe how constrained decoding compiles a JSON schema into a token mask.",
    "Explain why vLLM pre-allocates a KV block pool based on gpu-memory-utilization.",
    "Summarize the operational differences between online serving and offline batch inference.",
    "Describe how MoE expert offloading saves VRAM compared to uniform layer offloading.",
    "Explain why warming up CUDA graphs or JIT kernels matters before latency benchmarking.",
]


def get_vram_mb() -> Tuple[float, float, float]:
    """Query VRAM used, total (MB), and GPU util (%) via nvidia-smi."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        used, total, util = [float(x.strip()) for x in res.stdout.strip().split(",")]
        return used, total, util
    except Exception:
        return 0.0, 0.0, 0.0


async def send_request(
    client: httpx.AsyncClient,
    base_url: str,
    model_name: str,
    req_id: int,
    prompt: str,
    max_tokens: int,
) -> Dict:
    """Sends a single streaming chat completion request and measures client-side latencies."""
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    t_start = time.perf_counter()
    t_first: Optional[float] = None
    chunk_tokens = 0
    prompt_tokens = 0
    completion_tokens = 0

    try:
        async with client.stream(
            "POST", f"{base_url}/v1/chat/completions", json=payload, timeout=120.0
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                raw = line[6:].strip()
                if raw == "[DONE]":
                    break
                try:
                    data = json.loads(raw)
                except Exception:
                    continue

                if data.get("usage"):
                    prompt_tokens = data["usage"].get("prompt_tokens", prompt_tokens)
                    completion_tokens = data["usage"].get("completion_tokens", completion_tokens)
                if data.get("timings"):
                    prompt_tokens = data["timings"].get("prompt_n", prompt_tokens)
                    completion_tokens = data["timings"].get("predicted_n", completion_tokens)

                choices = data.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    tok = delta.get("content") or delta.get("reasoning_content")
                    if tok:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunk_tokens += 1
    except Exception as e:
        return {"req_id": req_id, "status": "error", "error": str(e)}

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end

    eff_tokens = completion_tokens if completion_tokens > 0 else chunk_tokens
    ttft_ms = (t_first - t_start) * 1000.0
    e2e_ms = (t_end - t_start) * 1000.0
    decode_ms = max(0.001, (t_end - t_first) * 1000.0)
    decode_tps = eff_tokens / (decode_ms / 1000.0) if eff_tokens > 0 else 0.0

    return {
        "req_id": req_id,
        "status": "ok",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": eff_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "e2e_ms": round(e2e_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "decode_tps": round(decode_tps, 2),
    }


async def sample_vram_and_metrics(
    base_url: str, engine: str, stop_event: asyncio.Event
) -> Dict[str, float]:
    """Polls nvidia-smi and /metrics while the 20-request batch is executing."""
    vram_samples = []
    waiting_samples = []

    async with httpx.AsyncClient() as client:
        while not stop_event.is_set():
            used, _, _ = get_vram_mb()
            if used > 0:
                vram_samples.append(used)
            try:
                r = await client.get(f"{base_url}/metrics", timeout=1.0)
                if r.status_code == 200:
                    for line in r.text.splitlines():
                        if engine == "llamacpp" and line.startswith("llamacpp:requests_deferred "):
                            waiting_samples.append(float(line.split()[1]))
                        elif engine == "vllm" and line.startswith("vllm:num_requests_waiting"):
                            if not line.startswith("#"):
                                waiting_samples.append(float(line.split()[-1]))
            except Exception:
                pass
            await asyncio.sleep(0.2)

    return {
        "peak_vram_mb": max(vram_samples) if vram_samples else 0.0,
        "avg_waiting": sum(waiting_samples) / len(waiting_samples) if waiting_samples else 0.0,
        "max_waiting": max(waiting_samples) if waiting_samples else 0.0,
    }


async def main():
    parser = argparse.ArgumentParser(description="Lab 8B: 20-Request Engine Comparison")
    parser.add_argument("--engine", required=True, choices=["llamacpp", "vllm"])
    parser.add_argument("--url", required=True, help="Base URL e.g. http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="Model identifier sent in API payload")
    parser.add_argument("--model-label", required=True, help="Human label for CSV")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--output", default=CSV_OUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    async with httpx.AsyncClient() as client:
        # Warmup request before timed 20-request run
        await send_request(client, args.url, args.model, -1, "Warmup: reply OK.", 8)

    stop_event = asyncio.Event()
    sampler_task = asyncio.create_task(sample_vram_and_metrics(args.url, args.engine, stop_event))

    sem = asyncio.Semaphore(args.concurrency)
    t_wall_start = time.perf_counter()

    async def worker(idx: int):
        async with sem:
            async with httpx.AsyncClient() as client:
                return await send_request(
                    client, args.url, args.model, idx, PROMPTS_20[idx], args.max_tokens
                )

    results = await asyncio.gather(*[worker(i) for i in range(len(PROMPTS_20))])
    wall_s = time.perf_counter() - t_wall_start

    stop_event.set()
    telemetry = await sampler_task

    ok_res = [r for r in results if r["status"] == "ok"]
    total_out = sum(r["completion_tokens"] for r in ok_res)
    agg_tps = total_out / wall_s if wall_s > 0 else 0.0
    ttfts = sorted(r["ttft_ms"] for r in ok_res)
    avg_ttft = sum(ttfts) / len(ttfts) if ttfts else 0.0
    p50_ttft = ttfts[len(ttfts) // 2] if ttfts else 0.0
    p95_ttft = ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))] if ttfts else 0.0
    avg_e2e = sum(r["e2e_ms"] for r in ok_res) / len(ok_res) if ok_res else 0.0
    avg_dec_tps = sum(r["decode_tps"] for r in ok_res) / len(ok_res) if ok_res else 0.0

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "timestamp", "engine", "model_label", "concurrency", "req_id",
        "prompt_tokens", "completion_tokens", "ttft_ms", "e2e_ms", "decode_ms",
        "decode_tps", "aggregate_tps", "wall_s", "avg_waiting", "max_waiting", "peak_vram_mb",
    ]
    write_header = args.overwrite or not out_path.exists()
    mode = "w" if args.overwrite else "a"
    iso_now = datetime.now(timezone.utc).isoformat()

    with open(out_path, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        for r in ok_res:
            writer.writerow({
                "timestamp": iso_now,
                "engine": args.engine,
                "model_label": args.model_label,
                "concurrency": args.concurrency,
                "req_id": r["req_id"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "ttft_ms": r["ttft_ms"],
                "e2e_ms": r["e2e_ms"],
                "decode_ms": r["decode_ms"],
                "decode_tps": r["decode_tps"],
                "aggregate_tps": round(agg_tps, 2),
                "wall_s": round(wall_s, 2),
                "avg_waiting": round(telemetry["avg_waiting"], 2),
                "max_waiting": round(telemetry["max_waiting"], 2),
                "peak_vram_mb": round(telemetry["peak_vram_mb"], 1),
            })

    print(f"\n=== Lab 8B Summary ({args.engine} | {args.model_label} | C={args.concurrency}) ===")
    print(f"  Completed      : {len(ok_res)}/20 in {wall_s:.2f}s ({total_out} tokens)")
    print(f"  Aggregate TPS  : {agg_tps:.2f} tok/s")
    print(f"  Avg Decode TPS : {avg_dec_tps:.2f} tok/s/req")
    print(f"  TTFT (ms)      : avg={avg_ttft:.1f} | p50={p50_ttft:.1f} | p95={p95_ttft:.1f}")
    print(f"  Avg E2E (ms)   : {avg_e2e:.1f}")
    print(f"  Queue Waiting  : avg={telemetry['avg_waiting']:.2f} | max={telemetry['max_waiting']:.1f}")
    print(f"  Peak VRAM (MB) : {telemetry['peak_vram_mb']:.1f}")


if __name__ == "__main__":
    asyncio.run(main())
