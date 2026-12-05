#!/usr/bin/env python3
"""
Lab 7B: Speculative Decoding Benchmark (llama.cpp / llama-server)
Tests target model (Qwen3-1.7B Q4_K_M) across:
  1. Baseline (target only, C=1)
  2. Draft model (Qwen3-0.6B, same tokenizer) with --spec-draft-n-max in {2, 4, 8} at C=1
  3. N-gram prompt-lookup (--spec-type ngram-simple, zero extra VRAM) at C=1
  4. High-batch contention check (C=4): Baseline vs Draft (n_max=4)

Workloads:
  - summarisation (natural prose compression)
  - code_completion (structured Python syntax)
  - extractive_repetitive (repetitive JSON-to-Markdown field extraction)

Deliverable: benchmarks/speculative_decoding.csv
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

TARGET_MODEL = "models/qwen3-1.7b-base.gguf"
DRAFT_MODEL = "models/qwen3-0.6b-base.gguf"
DEFAULT_PORT = 8087
DEFAULT_CTX = 4096
DEFAULT_MAX_TOKENS = 160
CSV_OUT = "benchmarks/speculative_decoding.csv"

TASK_PROMPTS: Dict[str, str] = {
    "summarisation": (
        "Summarize the following systems engineering passage into concise bullet points "
        "highlighting the root causes and trade-offs:\n\n"
        "Modern distributed storage engines separate the control plane from the data plane so "
        "metadata consensus via Raft does not contend with bulk block replication. Under heavy "
        "write amplification, LSM-tree compaction storms saturate NVMe queue depths, causing tail "
        "latency spikes for foreground point lookups. Engineers mitigate this by rate-limiting "
        "background compaction I/O, sizing bloom filters to fit in page cache, and partitioning "
        "hot shards across independent failure domains. However, aggressive rate-limiting risks "
        "falling behind incoming write bursts, increasing space amplification and read fan-out."
    ),
    "code_completion": (
        "Complete the following Python class cleanly with full type annotations, docstrings, "
        "and edge-case checks. Output only Python code:\n\n"
        "```python\n"
        "from collections import OrderedDict\n"
        "from typing import Generic, Optional, TypeVar\n\n"
        "K = TypeVar('K')\n"
        "V = TypeVar('V')\n\n"
        "class LRUCache(Generic[K, V]):\n"
        "    def __init__(self, capacity: int) -> None:\n"
        "        if capacity <= 0:\n"
        "            raise ValueError('capacity must be positive')\n"
        "        self.capacity = capacity\n"
        "        self._store: OrderedDict[K, V] = OrderedDict()\n\n"
        "    def get(self, key: K) -> Optional[V]:\n"
        "        # TODO: return value and mark recently used\n"
    ),
    "extractive_repetitive": (
        "Convert every service entry in the JSON inventory below verbatim into a Markdown table "
        "with columns: Service Name | Region | Endpoint URL | Max Connections | Timeout (ms).\n\n"
        "```json\n"
        "[\n"
        "  {\"service_name\": \"auth-gateway-prod-v2\", \"region\": \"us-east-1\", \"endpoint_url\": \"https://auth-gateway-prod-v2.internal/v1\", \"max_connections\": 4096, \"timeout_ms\": 1500},\n"
        "  {\"service_name\": \"billing-ledger-prod-v2\", \"region\": \"us-east-1\", \"endpoint_url\": \"https://billing-ledger-prod-v2.internal/v1\", \"max_connections\": 2048, \"timeout_ms\": 2000},\n"
        "  {\"service_name\": \"inference-router-prod-v2\", \"region\": \"us-west-2\", \"endpoint_url\": \"https://inference-router-prod-v2.internal/v1\", \"max_connections\": 8192, \"timeout_ms\": 3000},\n"
        "  {\"service_name\": \"telemetry-ingest-prod-v2\", \"region\": \"eu-central-1\", \"endpoint_url\": \"https://telemetry-ingest-prod-v2.internal/v1\", \"max_connections\": 16384, \"timeout_ms\": 1000}\n"
        "]\n"
        "```"
    ),
}


def get_vram_mb() -> Tuple[float, float]:
    """Query VRAM used and total in MB via nvidia-smi."""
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


class SpecServerRunner:
    """Manages llama-server lifecycle across baseline, draft-model, and n-gram configurations."""

    def __init__(
        self,
        target_model: str,
        draft_model: str,
        port: int,
        ctx_size: int,
        n_slots: int,
        spec_type: str,
        draft_n_max: int,
    ):
        self.target_model = target_model
        self.draft_model = draft_model
        self.port = port
        self.ctx_size = ctx_size
        self.n_slots = n_slots
        self.spec_type = spec_type
        self.draft_n_max = draft_n_max
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: Optional[subprocess.Popen] = None

    def start(self):
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"/usr/lib/wsl/lib:{env.get('LD_LIBRARY_PATH', '')}"

        cmd = [
            os.path.expanduser("~/.local/bin/llama-server"),
            "-m", self.target_model,
            "-ngl", "999",
            "--ctx-size", str(self.ctx_size),
            "-np", str(self.n_slots),
            "--port", str(self.port),
            "--flash-attn", "on",
            "--cache-type-k", "q8_0",
            "--no-cache-prompt",
            "-sps", "0.0",
            "--metrics",
            "-lv", "1",
        ]

        if self.spec_type == "draft-simple":
            cmd.extend([
                "-md", self.draft_model,
                "-ngld", "999",
                "--cache-type-k-draft", "q8_0",
                "--spec-type", "draft-simple",
                "--spec-draft-n-max", str(self.draft_n_max),
            ])
        elif self.spec_type == "ngram-simple":
            cmd.extend([
                "--spec-type", "ngram-simple",
                "--spec-ngram-simple-size-n", "6",
                "--spec-ngram-simple-size-m", "24",
                "--spec-ngram-simple-min-hits", "1",
            ])
        else:
            cmd.extend(["--spec-type", "none"])

        print(f"\n[Server] Starting spec_type={self.spec_type}, draft_n_max={self.draft_n_max}, slots={self.n_slots}...")
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )

        for _ in range(40):
            time.sleep(0.5)
            try:
                if httpx.get(f"{self.base_url}/health", timeout=1.0).status_code == 200:
                    print(f"[Server] Ready at {self.base_url}")
                    return
            except Exception:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}")
        raise TimeoutError("Timed out waiting for llama-server")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=5)
            except Exception:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            print("[Server] Stopped.")


async def run_single_request(
    client: httpx.AsyncClient,
    base_url: str,
    prompt: str,
    max_tokens: int,
) -> Dict:
    """Runs a streaming chat completion request and extracts TTFT, decode TPS, and draft acceptance."""
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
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

    prompt_n = int(timings.get("prompt_n", 0))
    predicted_n = int(timings.get("predicted_n", output_tokens))
    predicted_ms = float(timings.get("predicted_ms", 0.0))
    decode_tps = float(timings.get("predicted_per_second", 0.0))
    draft_n = int(timings.get("draft_n", 0))
    draft_accepted = int(timings.get("draft_n_accepted", 0))
    accept_pct = (draft_accepted / draft_n * 100.0) if draft_n > 0 else 0.0

    return {
        "prompt_tokens": prompt_n,
        "completion_tokens": predicted_n,
        "ttft_ms": round((t_first - t_start) * 1000.0, 2),
        "e2e_ms": round((t_end - t_start) * 1000.0, 2),
        "decode_ms": round(predicted_ms, 2),
        "decode_tps": round(decode_tps, 2),
        "draft_tokens": draft_n,
        "accepted_tokens": draft_accepted,
        "acceptance_rate_pct": round(accept_pct, 2),
    }


async def benchmark_config(
    config_name: str,
    spec_type: str,
    draft_n_max: int,
    concurrency: int,
    tasks: List[str],
    trials: int,
    args: argparse.Namespace,
) -> List[Dict]:
    """Starts server for a config, runs warmup, and benchmarks all specified tasks."""
    ctx_size = args.ctx_size if concurrency == 1 else max(args.ctx_size, concurrency * 2048)
    server = SpecServerRunner(
        args.target, args.draft, args.port, ctx_size, concurrency, spec_type, draft_n_max
    )
    server.start()
    records: List[Dict] = []

    try:
        async with httpx.AsyncClient() as client:
            # Warmup request to populate CUDA graphs before timed trials
            await run_single_request(client, server.base_url, "Count from 1 to 10.", 16)
            vram_used, vram_total = get_vram_mb()
            vram_pct = (vram_used / vram_total * 100.0) if vram_total > 0 else 0.0

            for task_name in tasks:
                prompt = TASK_PROMPTS[task_name]
                if concurrency == 1:
                    for trial in range(trials):
                        m = await run_single_request(client, server.base_url, prompt, args.max_tokens)
                        rec = {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "config_name": config_name,
                            "spec_type": spec_type,
                            "draft_n_max": draft_n_max,
                            "concurrency": concurrency,
                            "task": task_name,
                            "req_id": trial,
                            **m,
                            "aggregate_tps": m["decode_tps"],
                            "vram_used_mb": round(vram_used, 1),
                            "vram_util_pct": round(vram_pct, 1),
                        }
                        records.append(rec)
                        print(
                            f"  [{config_name} | C={concurrency} | {task_name} #{trial}] "
                            f"TPS={rec['decode_tps']:.1f} | TTFT={rec['ttft_ms']:.1f}ms | "
                            f"accept={rec['accepted_tokens']}/{rec['draft_tokens']} ({rec['acceptance_rate_pct']:.1f}%) | "
                            f"VRAM={rec['vram_used_mb']:.0f}MB"
                        )
                else:
                    t_batch_start = time.perf_counter()
                    coros = [
                        run_single_request(client, server.base_url, prompt, args.max_tokens)
                        for _ in range(concurrency)
                    ]
                    batch_res = await asyncio.gather(*coros)
                    batch_wall_s = time.perf_counter() - t_batch_start
                    total_comp = sum(r["completion_tokens"] for r in batch_res)
                    agg_tps = round(total_comp / batch_wall_s, 2) if batch_wall_s > 0 else 0.0

                    for idx, m in enumerate(batch_res):
                        rec = {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "config_name": config_name,
                            "spec_type": spec_type,
                            "draft_n_max": draft_n_max,
                            "concurrency": concurrency,
                            "task": task_name,
                            "req_id": idx,
                            **m,
                            "aggregate_tps": agg_tps,
                            "vram_used_mb": round(vram_used, 1),
                            "vram_util_pct": round(vram_pct, 1),
                        }
                        records.append(rec)
                    avg_tps = sum(r["decode_tps"] for r in batch_res) / len(batch_res)
                    avg_acc = sum(r["acceptance_rate_pct"] for r in batch_res) / len(batch_res)
                    print(
                        f"  [{config_name} | C={concurrency} | {task_name}] "
                        f"AggTPS={agg_tps:.1f} | AvgReqTPS={avg_tps:.1f} | "
                        f"AvgAccept={avg_acc:.1f}% | VRAM={vram_used:.0f}MB"
                    )
    finally:
        server.stop()
        time.sleep(1)

    return records


async def main():
    parser = argparse.ArgumentParser(description="Lab 7B: Speculative Decoding Benchmark")
    parser.add_argument("--target", default=TARGET_MODEL)
    parser.add_argument("--draft", default=DRAFT_MODEL)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--ctx-size", type=int, default=DEFAULT_CTX)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--output", default=CSV_OUT)
    args = parser.parse_args()

    all_tasks = ["summarisation", "code_completion", "extractive_repetitive"]
    configs = [
        ("baseline_c1", "none", 0, 1, all_tasks),
        ("draft_n2_c1", "draft-simple", 2, 1, all_tasks),
        ("draft_n4_c1", "draft-simple", 4, 1, all_tasks),
        ("draft_n8_c1", "draft-simple", 8, 1, all_tasks),
        ("ngram_simple_c1", "ngram-simple", 0, 1, all_tasks),
        ("baseline_c4", "none", 0, 4, ["code_completion"]),
        ("draft_n4_c4", "draft-simple", 4, 4, ["code_completion"]),
    ]

    all_records: List[Dict] = []
    for cfg_name, s_type, n_max, conc, task_list in configs:
        recs = await benchmark_config(cfg_name, s_type, n_max, conc, task_list, args.trials, args)
        all_records.extend(recs)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "timestamp", "config_name", "spec_type", "draft_n_max", "concurrency", "task", "req_id",
        "prompt_tokens", "completion_tokens", "ttft_ms", "e2e_ms", "decode_ms", "decode_tps",
        "aggregate_tps", "draft_tokens", "accepted_tokens", "acceptance_rate_pct",
        "vram_used_mb", "vram_util_pct",
    ]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_records)

    print(f"\n[Saved] {len(all_records)} rows written to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
