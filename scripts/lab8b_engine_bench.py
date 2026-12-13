#!/usr/bin/env python3
"""
Lab 8B: closed-loop streaming benchmark for any OpenAI-compatible server.

Run it once per engine with identical arguments except engine/url/model:

  python scripts/lab8b_engine_bench.py --engine vllm \
      --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-1.5B-Instruct-AWQ

  python scripts/lab8b_engine_bench.py --engine llamacpp \
      --base-url http://127.0.0.1:8080 --model qwen25

Both runs append to the same CSV, one row per request.
"""
import argparse
import asyncio
import csv
import json
import statistics
import time
import uuid
from datetime import datetime
from pathlib import Path

import httpx

# 20 different topics of similar length -> similar prompt sizes, different content.
TOPICS = [
    "how a CPU cache hierarchy works", "how TCP congestion control works",
    "how a B-tree index speeds up queries", "how garbage collection works in Java",
    "how DNS resolution works", "how public-key cryptography works",
    "how virtual memory and paging work", "how a compiler optimizes loops",
    "how Raft consensus elects a leader", "how HTTP/2 multiplexing works",
    "how a hash map handles collisions", "how Docker isolates processes",
    "how a GPU schedules thread blocks", "how SSDs manage wear levelling",
    "how Bloom filters trade accuracy for memory", "how Git stores commits",
    "how load balancers do health checks", "how write-ahead logging works",
    "how Kubernetes schedules pods", "how JPEG compression works",
]

FIELDS = [
    "run_started", "engine", "model", "concurrency", "request_idx", "status",
    "error", "prompt_tokens", "completion_tokens", "n_chunks", "ttft_s",
    "e2e_s", "decode_tps", "itl_mean_ms", "itl_p95_ms", "level_wall_s",
]


def pct(values, p):
    """Linear-interpolated percentile (same method as benchmark_streaming.py)."""
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def build_messages(i, run_id):
    # The unique tag goes at the START of the prompt so no engine can reuse a
    # cached prefix: requests share only the first ~4 template tokens.
    return [
        {"role": "system", "content": f"[req {run_id}-{i}] You are a concise technical writer."},
        {"role": "user", "content": f"Write a detailed explanation of {TOPICS[i % len(TOPICS)]}."},
    ]


async def one_request(client, args, i, run_id, concurrency):
    payload = {
        "model": args.model,
        "messages": build_messages(i, run_id),
        "max_tokens": args.max_tokens,
        "temperature": 0,                          # override generation_config defaults
        "ignore_eos": True,                        # force exactly max_tokens of output
        "stream": True,
        "stream_options": {"include_usage": True}, # server-side token counts in last chunk
    }
    row = {k: None for k in FIELDS}
    row.update(engine=args.engine, model=args.model, concurrency=concurrency,
               request_idx=i, error="", n_chunks=0)

    arrivals = []                                  # time each content chunk arrived
    t_send = time.perf_counter()
    try:
        async with client.stream("POST", f"{args.base_url}/v1/chat/completions",
                                 json=payload) as resp:
            row["status"] = resp.status_code
            if resp.status_code != 200:
                row["error"] = (await resp.aread()).decode(errors="replace")[:200]
                return row
            async for line in resp.aiter_lines():  # Server-Sent Events: "data: {...}"
                if not line.startswith("data: "):
                    continue
                data = line[len("data: "):]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    row["prompt_tokens"] = chunk["usage"].get("prompt_tokens")
                    row["completion_tokens"] = chunk["usage"].get("completion_tokens")
                for choice in chunk.get("choices") or []:
                    if (choice.get("delta") or {}).get("content"):
                        arrivals.append(time.perf_counter())
    except Exception as e:                         # timeouts, dropped connections
        row["error"] = repr(e)[:200]
        return row
    t_end = time.perf_counter()

    row["n_chunks"] = len(arrivals)
    row["e2e_s"] = t_end - t_send
    if arrivals:
        row["ttft_s"] = arrivals[0] - t_send
        gaps_ms = [(b - a) * 1000 for a, b in zip(arrivals, arrivals[1:])]
        if gaps_ms:
            row["itl_mean_ms"] = statistics.mean(gaps_ms)
            row["itl_p95_ms"] = pct(gaps_ms, 95)
        n_tokens = row["completion_tokens"] or len(arrivals)
        if arrivals[-1] > arrivals[0]:
            # tokens after the first, over the time after the first: pure decode rate
            row["decode_tps"] = (n_tokens - 1) / (arrivals[-1] - arrivals[0])
    return row


async def run_level(client, args, concurrency, n_requests, run_id):
    """Closed loop: `concurrency` workers; each sends its next request only
    after its previous one finished, until n_requests have been sent."""
    queue = asyncio.Queue()
    for i in range(n_requests):
        queue.put_nowait(i)
    rows = []

    async def worker():
        while True:
            try:
                i = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            rows.append(await one_request(client, args, i, run_id, concurrency))

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return rows, time.perf_counter() - t0


def summarize(rows, wall, concurrency, max_tokens):
    ok = [r for r in rows if r["status"] == 200 and not r["error"]]
    tokens = sum(r["completion_tokens"] or r["n_chunks"] for r in ok)
    print(f"\nconcurrency={concurrency}: {len(ok)}/{len(rows)} ok, "
          f"wall={wall:.1f}s, aggregate={tokens / wall:.1f} tok/s")
    for key in ["ttft_s", "e2e_s", "decode_tps", "itl_mean_ms", "itl_p95_ms"]:
        vals = [r[key] for r in ok if r[key] is not None]
        if vals:
            print(f"  {key:12} p50={pct(vals, 50):8.3f}  p95={pct(vals, 95):8.3f}")
    wrong_len = [r for r in ok if r["completion_tokens"] not in (None, max_tokens)]
    if wrong_len:
        print(f"  WARNING: {len(wrong_len)} requests did not return exactly "
              f"{max_tokens} tokens (ignore_eos not honoured?)")
    print(f"  prompt_tokens seen: {sorted({r['prompt_tokens'] for r in ok}, key=str)}")
    for r in rows:
        if r["error"]:
            print(f"  ERROR req {r['request_idx']}: status={r['status']} {r['error']}")


async def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, help="label written to the CSV")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True, help="model name the server expects")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--requests", type=int, default=20, help="requests per level")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=2, help="discarded requests")
    ap.add_argument("--out", default="benchmarks/engine_comparison.csv")
    args = ap.parse_args()

    run_started = datetime.now().isoformat(timespec="seconds")
    limits = httpx.Limits(max_connections=max(args.concurrency) + 2)
    timeout = httpx.Timeout(300.0)
    all_rows = []

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        print(f"[{args.engine}] warm-up: {args.warmup} requests (discarded)")
        await run_level(client, args, 1, args.warmup, "warmup-" + uuid.uuid4().hex[:6])

        for c in args.concurrency:
            run_id = uuid.uuid4().hex[:8]          # fresh tags per level -> no cache reuse
            rows, wall = await run_level(client, args, c, args.requests, run_id)
            for r in rows:
                r["run_started"] = run_started
                r["level_wall_s"] = round(wall, 3)
            summarize(rows, wall, c, args.max_tokens)
            all_rows.extend(rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    with out.open("a", newline="") as f:           # append: both engines, one file
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        w.writerows(all_rows)
    print(f"\nappended {len(all_rows)} rows to {out}")


if __name__ == "__main__":
    asyncio.run(main())
