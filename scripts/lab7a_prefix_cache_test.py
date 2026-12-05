#!/usr/bin/env python3
"""
Lab 7A: Shared-Prefix Caching Benchmark (llama.cpp / llama-server)
Compares TTFT and prompt processing cost across:
  1. Unrelated long prompts (~1,200 tokens each, no shared prefix)
  2. Shared-prefix prompts (~1,200-token common system context + varying user questions)
Tested with prompt caching ENABLED (--cache-prompt) vs DISABLED (--no-cache-prompt).

Deliverable: benchmarks/prefix_cache.csv (feeds notes/KV_AND_PREFIX_CACHING.md)
"""

import argparse
import asyncio
import csv
import json
import os
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx

DEFAULT_MODEL = "models/qwen3-1.7b-base.gguf"
DEFAULT_PORT = 8086
DEFAULT_CTX = 4096
DEFAULT_MAX_TOKENS = 64
CSV_OUT = "benchmarks/prefix_cache.csv"


def make_long_document(topic: str, sections: List[str], target_repeats: int = 10) -> str:
    """Builds a deterministic ~1,100-1,300 token technical context block."""
    paragraphs = []
    for idx in range(target_repeats):
        sec = sections[idx % len(sections)]
        paragraphs.append(
            f"[Section {idx + 1}: {topic} - {sec}] "
            f"Operational specification {idx + 1}.4 defines latency budgets, memory boundaries, "
            f"observability hooks, and failure recovery invariants for {sec.lower()}. "
            f"All worker nodes must validate configuration checksums, enforce strict timeout "
            f"propagation, emit structured telemetry counters every 100ms, and isolate tenant "
            f"state across boundary transitions without spilling transient buffers to swap."
        )
    return "\n\n".join(paragraphs)


SHARED_SYSTEM_CONTEXT = make_long_document(
    "Enterprise Inference Gateway Policy",
    [
        "Admission Control and Queue Budgets",
        "KV Cache Partitioning and Eviction",
        "Tenant Isolation and Audit Logging",
        "Circuit Breaking and Graceful Shedding",
        "Streaming Cancellation Propagation",
    ],
    target_repeats=16,
)

SHARED_PREFIX_QUESTIONS = [
    "Summarize the admission control and queue budget requirements in two sentences.",
    "What must every worker node validate before accepting tenant traffic?",
    "How frequently should structured telemetry counters be emitted according to the spec?",
    "Explain why transient buffers must not spill to swap under memory pressure.",
    "List the core policy areas covered in the inference gateway specification.",
]

UNRELATED_DOCS = [
    (
        make_long_document(
            "Deep Ocean Hydrothermal Ecology",
            ["Chemosynthetic Bacteria", "Vent Chimney Mineralogy", "Thermal Gradient Adaptation"],
            target_repeats=16,
        ),
        "Summarize how organisms derive energy near deep ocean vents in two sentences.",
    ),
    (
        make_long_document(
            "Medieval Gothic Cathedral Engineering",
            ["Flying Buttress Load Paths", "Ribbed Vault Geometry", "Limestone Mortar Curing"],
            target_repeats=16,
        ),
        "Explain the structural role of flying buttresses in two sentences.",
    ),
    (
        make_long_document(
            "Planetary Magnetosphere Dynamics",
            ["Solar Wind Bow Shock", "Van Allen Radiation Belts", "Geomagnetic Reconnection"],
            target_repeats=16,
        ),
        "Describe how a planetary magnetosphere deflects solar wind in two sentences.",
    ),
    (
        make_long_document(
            "Fermentation Microbiology in Sourdough",
            ["Wild Yeast Glycolysis", "Lactic Acid Ratios", "Gluten Proteolysis"],
            target_repeats=16,
        ),
        "Explain the symbiosis between wild yeast and lactic acid bacteria in two sentences.",
    ),
    (
        make_long_document(
            "High-Voltage DC Grid Transmission",
            ["Thyristor Converter Stations", "Corona Loss Mitigation", "Subsea Cable Insulation"],
            target_repeats=16,
        ),
        "Why is HVDC preferred over AC for long subsea power cables? Answer in two sentences.",
    ),
]


def get_vram_mb() -> Tuple[float, float]:
    """Query current VRAM used and total in MB via nvidia-smi."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
        used, total = [float(x.strip()) for x in res.stdout.strip().split(",")]
        return used, total
    except Exception:
        return 0.0, 0.0


class LlamaServerRunner:
    """Manages llama-server lifecycle for prefix caching experiments."""

    def __init__(self, model_path: str, port: int, ctx_size: int, cache_enabled: bool):
        self.model_path = model_path
        self.port = port
        self.ctx_size = ctx_size
        self.cache_enabled = cache_enabled
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: Optional[subprocess.Popen] = None

    def start(self):
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"/usr/lib/wsl/lib:{env.get('LD_LIBRARY_PATH', '')}"

        cmd = [
            os.path.expanduser("~/.local/bin/llama-server"),
            "-m", self.model_path,
            "-ngl", "999",
            "--ctx-size", str(self.ctx_size),
            "-np", "1",
            "--port", str(self.port),
            "--flash-attn", "on",
            "--cache-type-k", "q8_0",
            "--metrics",
            "-lv", "1",
        ]
        if self.cache_enabled:
            cmd.extend(["--cache-prompt", "-sps", "0.10", "--cache-reuse", "256"])
        else:
            cmd.extend(["--no-cache-prompt", "-sps", "0.0", "--cache-reuse", "0"])

        mode_label = "cache_enabled" if self.cache_enabled else "cache_disabled"
        print(f"\n[Server] Starting llama-server ({mode_label}) on port {self.port}...")
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )

        for _ in range(30):
            time.sleep(0.5)
            try:
                if httpx.get(f"{self.base_url}/health", timeout=1.0).status_code == 200:
                    print(f"[Server] Ready ({mode_label})")
                    return
            except Exception:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {self.proc.returncode}")
        raise TimeoutError("Timed out waiting for llama-server health check")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=5)
            except Exception:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            print("[Server] Stopped.")


async def send_streaming_request(
    client: httpx.AsyncClient,
    base_url: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
) -> Dict:
    """Sends a streaming chat completion request and extracts TTFT and server timings."""
    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }

    t_start = time.perf_counter()
    t_first: Optional[float] = None
    output_tokens = 0
    timings: Dict = {}

    async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, timeout=60.0) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            raw = line[6:].strip()
            if raw == "[DONE]":
                break
            try:
                chunk = json.loads(raw)
            except Exception:
                continue

            if "timings" in chunk:
                timings = chunk["timings"]

            choices = chunk.get("choices", [])
            if choices:
                delta = choices[0].get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    if t_first is None:
                        t_first = time.perf_counter()
                    output_tokens += 1

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end

    cache_n = int(timings.get("cache_n", 0))
    prompt_n = int(timings.get("prompt_n", 0))
    prompt_ms = float(timings.get("prompt_ms", 0.0))
    predicted_n = int(timings.get("predicted_n", output_tokens))
    decode_tps = float(timings.get("predicted_per_second", 0.0))

    return {
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "total_prompt_tokens": cache_n + prompt_n,
        "completion_tokens": predicted_n,
        "ttft_ms": round((t_first - t_start) * 1000.0, 2),
        "prompt_ms": round(prompt_ms, 2),
        "e2e_ms": round((t_end - t_start) * 1000.0, 2),
        "decode_tps": round(decode_tps, 2),
    }


async def run_workload(
    base_url: str,
    mode: str,
    workload_name: str,
    items: List[Tuple[str, str]],
    max_tokens: int,
) -> List[Dict]:
    """Executes sequential requests for a workload and collects per-request records."""
    records = []
    async with httpx.AsyncClient() as client:
        # Tiny warmup request to ensure CUDA graphs are initialized and clear prior state
        await send_streaming_request(client, base_url, "Warmup.", "Say OK.", 4)

        for idx, (sys_msg, user_msg) in enumerate(items):
            metrics = await send_streaming_request(client, base_url, sys_msg, user_msg, max_tokens)
            vram_used, _ = get_vram_mb()
            total_p = metrics["total_prompt_tokens"]
            hit_rate = (metrics["cache_n"] / total_p * 100.0) if total_p > 0 else 0.0
            rec = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "mode": mode,
                "workload": workload_name,
                "req_id": idx,
                "is_cold_req": idx == 0,
                "cache_n": metrics["cache_n"],
                "prompt_n": metrics["prompt_n"],
                "total_prompt_tokens": total_p,
                "prefix_hit_pct": round(hit_rate, 1),
                "completion_tokens": metrics["completion_tokens"],
                "ttft_ms": metrics["ttft_ms"],
                "prompt_ms": metrics["prompt_ms"],
                "e2e_ms": metrics["e2e_ms"],
                "decode_tps": metrics["decode_tps"],
                "vram_used_mb": round(vram_used, 1),
            }
            records.append(rec)
            print(
                f"  [{mode} | {workload_name} | req={idx}] "
                f"cached={rec['cache_n']}/{rec['total_prompt_tokens']} ({rec['prefix_hit_pct']}%) | "
                f"prompt_eval={rec['prompt_n']} tok ({rec['prompt_ms']:.1f} ms) | "
                f"TTFT={rec['ttft_ms']:.1f} ms | E2E={rec['e2e_ms']:.1f} ms"
            )
    return records


async def main():
    parser = argparse.ArgumentParser(description="Lab 7A: Shared-Prefix Caching Benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--ctx-size", type=int, default=DEFAULT_CTX)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--output", default=CSV_OUT)
    args = parser.parse_args()

    shared_items = [(SHARED_SYSTEM_CONTEXT, q) for q in SHARED_PREFIX_QUESTIONS]
    all_records: List[Dict] = []

    for cache_enabled in (False, True):
        mode = "cache_enabled" if cache_enabled else "cache_disabled"
        server = LlamaServerRunner(args.model, args.port, args.ctx_size, cache_enabled)
        server.start()
        try:
            print(f"\n--- Workload 1: Unrelated Prompts ({mode}) ---")
            all_records.extend(
                await run_workload(server.base_url, mode, "unrelated_prompts", UNRELATED_DOCS, args.max_tokens)
            )
            print(f"\n--- Workload 2: Shared Prefix ({mode}) ---")
            all_records.extend(
                await run_workload(server.base_url, mode, "shared_prefix", shared_items, args.max_tokens)
            )
        finally:
            server.stop()
            time.sleep(1)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "timestamp", "mode", "workload", "req_id", "is_cold_req",
        "cache_n", "prompt_n", "total_prompt_tokens", "prefix_hit_pct",
        "completion_tokens", "ttft_ms", "prompt_ms", "e2e_ms", "decode_tps", "vram_used_mb",
    ]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_records)

    print(f"\n[Saved] {len(all_records)} rows written to {out_path}")

    print("\n" + "=" * 95)
    print(" LAB 7A SUMMARY (Warm requests req_id >= 1 vs Cold req_id == 0)")
    print("=" * 95)
    print(f"{'Mode':<16}{'Workload':<20}{'Subset':<10}{'Avg Cached':<12}{'Avg Eval':<10}{'Avg TTFT (ms)':<15}{'Avg Prompt (ms)':<16}")
    print("=" * 95)
    for mode in ("cache_disabled", "cache_enabled"):
        for wk in ("unrelated_prompts", "shared_prefix"):
            for subset_label, pred in [("cold (0)", lambda r: r["req_id"] == 0), ("warm (1-4)", lambda r: r["req_id"] >= 1)]:
                sub = [r for r in all_records if r["mode"] == mode and r["workload"] == wk and pred(r)]
                avg_c = sum(r["cache_n"] for r in sub) / len(sub)
                avg_p = sum(r["prompt_n"] for r in sub) / len(sub)
                avg_ttft = sum(r["ttft_ms"] for r in sub) / len(sub)
                avg_pms = sum(r["prompt_ms"] for r in sub) / len(sub)
                print(f"{mode:<16}{wk:<20}{subset_label:<10}{avg_c:<12.1f}{avg_p:<10.1f}{avg_ttft:<15.1f}{avg_pms:<16.1f}")
    print("=" * 95)


if __name__ == "__main__":
    asyncio.run(main())
