#!/usr/bin/env python3
"""
Lab 6A: llama.cpp Concurrency Test Harness
Measures TTFT, E2E Latency, Decode TPS, Aggregate TPS, Queue Depth, and VRAM
across concurrencies [1, 2, 4, 8] against llama.cpp (llama-server).

Deliverable: benchmarks/concurrency_curve.csv
"""

import argparse
import asyncio
import csv
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx

DEFAULT_MODEL = "models/qwen3-1.7b-base.gguf"
DEFAULT_PORT = 8085
DEFAULT_CTX = 8192
DEFAULT_SLOTS = 4
DEFAULT_MAX_TOKENS = 100
CSV_OUT = "benchmarks/concurrency_curve.csv"

TEST_PROMPTS = [
    "Explain the process of photosynthesis and how plants convert sunlight into chemical energy.",
    "Describe the key architectural differences between CPUs and GPUs in parallel computing.",
    "Summarize how public-key cryptography works using the concept of one-way mathematical functions.",
    "Explain how database indexes improve query performance and discuss the trade-offs of B-Trees.",
    "Discuss the role of DNS in the internet infrastructure and how hierarchical resolution operates.",
    "Explain the concept of virtual memory, paging, and how the operating system handles page faults.",
    "Describe the difference between TCP and UDP protocols, focusing on reliability and overhead.",
    "Explain how cache memory (L1, L2, L3) operates within modern microprocessors to bridge the memory wall."
]

def get_vram_mb() -> Tuple[float, float, float]:
    """Query current VRAM usage, total, and GPU utilization via nvidia-smi."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True
        )
        parts = [p.strip() for p in res.stdout.strip().split(",")]
        return float(parts[0]), float(parts[1]), float(parts[2])
    except Exception:
        return 0.0, 0.0, 0.0

class ServerManager:
    """Manages the background llama-server process."""
    def __init__(self, model_path: str, port: int, ctx_size: int, n_slots: int):
        self.model_path = model_path
        self.port = port
        self.ctx_size = ctx_size
        self.n_slots = n_slots
        self.proc: Optional[subprocess.Popen] = None
        self.base_url = f"http://127.0.0.1:{port}"

    def is_alive(self) -> bool:
        try:
            r = httpx.get(f"{self.base_url}/health", timeout=1.0)
            return r.status_code == 200
        except Exception:
            return False

    def start(self):
        if self.is_alive():
            print(f"[Server] llama-server already running on port {self.port}")
            return

        print(f"[Server] Launching llama-server on port {self.port} (slots={self.n_slots}, ctx={self.ctx_size})...")
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"/usr/lib/wsl/lib:{env.get('LD_LIBRARY_PATH', '')}"

        cmd = [
            os.path.expanduser("~/.local/bin/llama-server"),
            "-m", self.model_path,
            "-ngl", "999",
            "--ctx-size", str(self.ctx_size),
            "-np", str(self.n_slots),
            "--port", str(self.port),
            "--flash-attn", "on",
            "--cache-type-k", "q8_0",
            "--metrics",
            "-lv", "1"
        ]

        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid
        )

        for _ in range(30):
            time.sleep(1)
            if self.is_alive():
                print(f"[Server] Ready at {self.base_url}")
                return
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server terminated unexpectedly with code {self.proc.returncode}")

        raise TimeoutError("Timed out waiting for llama-server to become healthy")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            print("[Server] Terminating llama-server...")
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=5)
            except Exception:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            print("[Server] Stopped.")

async def stream_request(
    client: httpx.AsyncClient,
    base_url: str,
    req_id: int,
    concurrency: int,
    prompt: str,
    max_tokens: int
) -> Dict:
    """Sends a single streaming chat completion request and records granular latency metrics."""
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True
    }

    t_submit = time.perf_counter()
    t_first_token: Optional[float] = None
    t_last_token: Optional[float] = None
    output_tokens = 0
    prompt_tokens = 0
    slot_id = -1

    try:
        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, timeout=60.0) as resp:
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                line_data = line[6:].strip()
                if line_data == "[DONE]":
                    break
                try:
                    chunk = json.loads(line_data)
                except Exception:
                    continue

                if "timings" in chunk:
                    timings = chunk["timings"]
                    prompt_tokens = timings.get("prompt_n", prompt_tokens)

                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                tok = delta.get("content") or delta.get("reasoning_content")
                if tok:
                    now = time.perf_counter()
                    if t_first_token is None:
                        t_first_token = now
                    t_last_token = now
                    output_tokens += 1
    except Exception as e:
        print(f"[Req {req_id}] Error: {e}")
        return {
            "req_id": req_id,
            "concurrency": concurrency,
            "status": "error",
            "error": str(e)
        }

    t_end = time.perf_counter()
    if t_first_token is None:
        t_first_token = t_end
    if t_last_token is None:
        t_last_token = t_end

    ttft_ms = (t_first_token - t_submit) * 1000.0
    e2e_ms = (t_end - t_submit) * 1000.0
    decode_ms = max(0.001, (t_end - t_first_token) * 1000.0)
    decode_tps = output_tokens / (decode_ms / 1000.0) if output_tokens > 0 else 0.0
    request_tps = output_tokens / (e2e_ms / 1000.0) if output_tokens > 0 else 0.0

    return {
        "req_id": req_id,
        "concurrency": concurrency,
        "status": "ok",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": output_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "e2e_ms": round(e2e_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "decode_tps": round(decode_tps, 2),
        "request_tps": round(request_tps, 2),
    }

async def sample_metrics(base_url: str, stop_event: asyncio.Event) -> Dict[str, float]:
    """Background sampler recording queue depth, deferred requests, and active slots."""
    deferred_samples = []
    processing_samples = []
    busy_slots_samples = []

    async with httpx.AsyncClient() as client:
        while not stop_event.is_set():
            try:
                m_resp = await client.get(f"{base_url}/metrics", timeout=1.0)
                if m_resp.status_code == 200:
                    for line in m_resp.text.splitlines():
                        if line.startswith("llamacpp:requests_deferred "):
                            deferred_samples.append(float(line.split()[1]))
                        elif line.startswith("llamacpp:requests_processing "):
                            processing_samples.append(float(line.split()[1]))
                        elif line.startswith("llamacpp:n_busy_slots_per_decode "):
                            busy_slots_samples.append(float(line.split()[1]))
            except Exception:
                pass
            await asyncio.sleep(0.1)

    return {
        "avg_queue_depth": sum(deferred_samples) / len(deferred_samples) if deferred_samples else 0.0,
        "max_queue_depth": max(deferred_samples) if deferred_samples else 0.0,
        "avg_processing": sum(processing_samples) / len(processing_samples) if processing_samples else 0.0,
        "avg_busy_slots": sum(busy_slots_samples) / len(busy_slots_samples) if busy_slots_samples else 0.0,
    }

async def run_concurrency_batch(
    base_url: str,
    concurrency: int,
    total_requests: int,
    max_tokens: int
) -> Tuple[List[Dict], Dict]:
    """Runs a batch of requests with the given concurrency level."""
    print(f"\n=======================================================")
    print(f" Running Benchmark: Concurrency = {concurrency} (Total Requests = {total_requests})")
    print(f"=======================================================")

    vram_start_used, vram_total, _ = get_vram_mb()
    stop_sampler = asyncio.Event()
    sampler_task = asyncio.create_task(sample_metrics(base_url, stop_sampler))

    results = []
    t_batch_start = time.perf_counter()

    # Semaphore to constrain concurrent in-flight requests to exact concurrency level
    sem = asyncio.Semaphore(concurrency)

    async def worker(req_idx: int):
        async with sem:
            prompt = TEST_PROMPTS[req_idx % len(TEST_PROMPTS)]
            async with httpx.AsyncClient() as client:
                res = await stream_request(client, base_url, req_idx, concurrency, prompt, max_tokens)
                return res

    tasks = [worker(i) for i in range(total_requests)]
    results = await asyncio.gather(*tasks)

    t_batch_end = time.perf_counter()
    batch_wall_s = t_batch_end - t_batch_start

    stop_sampler.set()
    metrics_summary = await sampler_task

    vram_end_used, _, gpu_util = get_vram_mb()
    peak_vram_used = max(vram_start_used, vram_end_used)

    # Compute aggregate statistics
    valid_results = [r for r in results if r.get("status") == "ok"]
    total_output_tokens = sum(r["completion_tokens"] for r in valid_results)
    aggregate_tps = total_output_tokens / batch_wall_s if batch_wall_s > 0 else 0.0

    avg_ttft = sum(r["ttft_ms"] for r in valid_results) / len(valid_results) if valid_results else 0.0
    ttft_sorted = sorted(r["ttft_ms"] for r in valid_results)
    p50_ttft = ttft_sorted[len(ttft_sorted) // 2] if ttft_sorted else 0.0
    p95_ttft = ttft_sorted[int(len(ttft_sorted) * 0.95)] if ttft_sorted else 0.0

    avg_e2e = sum(r["e2e_ms"] for r in valid_results) / len(valid_results) if valid_results else 0.0
    avg_decode_tps = sum(r["decode_tps"] for r in valid_results) / len(valid_results) if valid_results else 0.0

    batch_summary = {
        "concurrency": concurrency,
        "total_requests": len(valid_results),
        "batch_wall_s": round(batch_wall_s, 2),
        "total_tokens": total_output_tokens,
        "aggregate_tps": round(aggregate_tps, 2),
        "avg_ttft_ms": round(avg_ttft, 2),
        "p50_ttft_ms": round(p50_ttft, 2),
        "p95_ttft_ms": round(p95_ttft, 2),
        "avg_e2e_ms": round(avg_e2e, 2),
        "avg_decode_tps": round(avg_decode_tps, 2),
        "avg_queue_depth": round(metrics_summary["avg_queue_depth"], 2),
        "max_queue_depth": round(metrics_summary["max_queue_depth"], 2),
        "vram_used_mb": round(peak_vram_used, 1),
        "vram_total_mb": round(vram_total, 1),
        "vram_util_pct": round((peak_vram_used / vram_total * 100) if vram_total > 0 else 0.0, 1),
        "gpu_util_pct": round(gpu_util, 1)
    }

    # Attach aggregate batch metrics to individual records for CSV export
    for r in valid_results:
        r["batch_wall_s"] = batch_summary["batch_wall_s"]
        r["aggregate_tps"] = batch_summary["aggregate_tps"]
        r["avg_queue_depth"] = batch_summary["avg_queue_depth"]
        r["max_queue_depth"] = batch_summary["max_queue_depth"]
        r["vram_used_mb"] = batch_summary["vram_used_mb"]
        r["vram_util_pct"] = batch_summary["vram_util_pct"]

    print(f" Summary (C={concurrency}):")
    print(f"   Total Requests : {len(valid_results)}/{total_requests}")
    print(f"   Batch Duration : {batch_wall_s:.2f} s")
    print(f"   Aggregate TPS  : {aggregate_tps:.2f} tok/s")
    print(f"   Avg TTFT       : {avg_ttft:.1f} ms (p50: {p50_ttft:.1f} ms, p95: {p95_ttft:.1f} ms)")
    print(f"   Avg E2E Latency: {avg_e2e:.1f} ms")
    print(f"   Avg Decode TPS : {avg_decode_tps:.2f} tok/s/req")
    print(f"   Queue Depth    : avg={metrics_summary['avg_queue_depth']:.1f}, max={metrics_summary['max_queue_depth']:.0f}")
    print(f"   Peak VRAM      : {peak_vram_used:.1f} MB / {vram_total:.1f} MB ({batch_summary['vram_util_pct']}%)")

    return valid_results, batch_summary

async def main():
    parser = argparse.ArgumentParser(description="Lab 6A: llama.cpp Concurrency Benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model GGUF path")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Server port")
    parser.add_argument("--ctx-size", type=int, default=DEFAULT_CTX, help="Total context size")
    parser.add_argument("--slots", type=int, default=DEFAULT_SLOTS, help="Number of slots (-np)")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Max tokens to generate")
    parser.add_argument("--output", default=CSV_OUT, help="Path to output CSV")
    parser.add_argument("--external-server", action="store_true", help="Do not manage llama-server lifecycle")
    args = parser.parse_args()

    server = ServerManager(args.model, args.port, args.ctx_size, args.slots)
    if not args.external_server:
        server.start()

    time.sleep(2)

    concurrency_matrix = [
        (1, 4),   # C=1: 4 requests sequential baseline
        (2, 6),   # C=2: 6 requests (3 concurrent pairs)
        (4, 8),   # C=4: 8 requests (2 full batches of 4 slots)
        (8, 16),  # C=8: 16 requests (oversaturated, 4 in slots, 4 queued)
    ]

    all_records = []
    batch_summaries = []

    try:
        for c, n_req in concurrency_matrix:
            records, summary = await run_concurrency_batch(server.base_url, c, n_req, args.max_tokens)
            all_records.extend(records)
            batch_summaries.append(summary)
            await asyncio.sleep(2) # Cool down between batches

    finally:
        if not args.external_server:
            server.stop()

    # Save CSV
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    csv_fields = [
        "timestamp", "concurrency", "req_id", "prompt_tokens", "completion_tokens",
        "ttft_ms", "e2e_ms", "decode_ms", "decode_tps", "request_tps",
        "aggregate_tps", "avg_queue_depth", "max_queue_depth", "vram_used_mb", "vram_util_pct"
    ]

    iso_now = datetime.utcnow().isoformat() + "Z"
    with open(out_path, mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in all_records:
            row = {
                "timestamp": iso_now,
                "concurrency": r["concurrency"],
                "req_id": r["req_id"],
                "prompt_tokens": r.get("prompt_tokens", 0),
                "completion_tokens": r.get("completion_tokens", 0),
                "ttft_ms": r.get("ttft_ms", 0.0),
                "e2e_ms": r.get("e2e_ms", 0.0),
                "decode_ms": r.get("decode_ms", 0.0),
                "decode_tps": r.get("decode_tps", 0.0),
                "request_tps": r.get("request_tps", 0.0),
                "aggregate_tps": r.get("aggregate_tps", 0.0),
                "avg_queue_depth": r.get("avg_queue_depth", 0.0),
                "max_queue_depth": r.get("max_queue_depth", 0.0),
                "vram_used_mb": r.get("vram_used_mb", 0.0),
                "vram_util_pct": r.get("vram_util_pct", 0.0)
            }
            writer.writerow(row)

    print(f"\n[Deliverable Saved] Results written to {out_path} ({len(all_records)} request records)")

    # Print summary table
    print("\n" + "=" * 95)
    print(f"{'Concurrency':<12}{'Reqs':<6}{'Agg TPS':<10}{'Avg TTFT':<12}{'p95 TTFT':<12}{'Avg E2E':<12}{'Queue Depth':<14}{'VRAM (MB)':<12}")
    print("=" * 95)
    for s in batch_summaries:
        print(f"{s['concurrency']:<12}{s['total_requests']:<6}{s['aggregate_tps']:<10.1f}{s['avg_ttft_ms']:<12.1f}{s['p95_ttft_ms']:<12.1f}{s['avg_e2e_ms']:<12.1f}{s['avg_queue_depth']:<14.1f}{s['vram_used_mb']:<12.1f}")
    print("=" * 95)

if __name__ == "__main__":
    asyncio.run(main())
