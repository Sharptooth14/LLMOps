#!/usr/bin/env python3
"""
Lab 8C + Module S1: Structured Output & Constrained Decoding Benchmark
Evaluates unconstrained JSON vs. simple schema vs. complex schema (nested + enums
+ arrays + regex) + reasoning-first schema pattern across llama.cpp and vLLM.

Measures first-request TTFT (grammar compilation) vs. subsequent-request TTFT,
decode TPS, JSON/schema validity rate, and multi-step task accuracy.

Deliverable: benchmarks/structured_output.csv
"""

import argparse
import asyncio
import csv
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

CSV_OUT = "benchmarks/structured_output.csv"

SIMPLE_SCHEMA = {
    "type": "object",
    "properties": {
        "service": {"type": "string"},
        "healthy": {"type": "boolean"},
        "latency_ms": {"type": "integer"},
        "error_rate": {"type": "number"},
    },
    "required": ["service", "healthy", "latency_ms", "error_rate"],
    "additionalProperties": False,
}

COMPLEX_SCHEMA = {
    "type": "object",
    "properties": {
        "incident_id": {"type": "string", "pattern": "^INC-[0-9]{4}$"},
        "severity": {"type": "string", "enum": ["SEV1", "SEV2", "SEV3", "SEV4"]},
        "cluster_host": {"type": "string", "pattern": "^[a-z0-9-]+\\.(us|eu)-prod$"},
        "affected_services": {
            "type": "array",
            "minItems": 1,
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "region": {"type": "string", "enum": ["us-east", "us-west", "eu-central"]},
                    "degraded": {"type": "boolean"},
                },
                "required": ["name", "region", "degraded"],
                "additionalProperties": False,
            },
        },
        "mitigation": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["rollback", "scale_out", "failover", "throttle"]},
                "owner_team": {"type": "string"},
            },
            "required": ["action", "owner_team"],
            "additionalProperties": False,
        },
    },
    "required": ["incident_id", "severity", "cluster_host", "affected_services", "mitigation"],
    "additionalProperties": False,
}

DIRECT_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "integer"},
        "verdict": {"type": "string", "enum": ["fits", "oom"]},
    },
    "required": ["answer", "verdict"],
    "additionalProperties": False,
}

REASONING_FIRST_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "answer": {"type": "integer"},
        "verdict": {"type": "string", "enum": ["fits", "oom"]},
    },
    "required": ["reasoning", "answer", "verdict"],
    "additionalProperties": False,
}

SERVICE_PROMPTS = [
    "Extract service status as JSON: auth-api is healthy with 42 ms latency and 0.01 error rate.",
    "Extract service status as JSON: billing-worker is down (unhealthy), latency 1850 ms, error rate 0.45.",
    "Extract service status as JSON: search-edge is healthy, 18 ms latency, 0.002 error rate.",
    "Extract service status as JSON: vector-db is unhealthy, 920 ms latency, 0.12 error rate.",
    "Extract service status as JSON: gateway-proxy is healthy, 9 ms latency, 0.0 error rate.",
    "Extract service status as JSON: stream-ingest is unhealthy, 3100 ms latency, 0.67 error rate.",
]

INCIDENT_PROMPTS = [
    "Create an incident record for INC-4012 (SEV1) on host gpu-node-01.us-prod: auth-api in us-east is degraded, mitigation is rollback by platform-sre.",
    "Create an incident record for INC-8831 (SEV2) on host infer-a10.eu-prod: rag-retriever and reranker in eu-central are degraded, mitigation is scale_out by ml-infra.",
    "Create an incident record for INC-1094 (SEV3) on host cache-04.us-prod: redis-session in us-west is degraded, mitigation is failover by core-eng.",
    "Create an incident record for INC-5520 (SEV1) on host vllm-gw-02.us-prod: chat-router in us-east is degraded, mitigation is throttle by edge-ops.",
    "Create an incident record for INC-7749 (SEV4) on host batch-09.eu-prod: metrics-export in eu-central is not degraded (false), mitigation is rollback by observability.",
]

# Multi-step arithmetic + classification tasks (ground truth: answer, verdict)
REASONING_TASKS = [
    (
        "A GPU has 6144 MB VRAM. Model weights use 1800 MB, CUDA overhead uses 500 MB, "
        "and each sequence uses 224 MB KV cache. If 12 sequences run concurrently, what is the "
        "total VRAM used in MB, and does it fit or oom?",
        4988,
        "fits",
    ),
    (
        "A GPU has 6144 MB VRAM. Model weights use 2400 MB, CUDA overhead uses 600 MB, "
        "and each sequence uses 450 MB KV cache. If 8 sequences run concurrently, what is the "
        "total VRAM used in MB, and does it fit or oom?",
        6600,
        "oom",
    ),
    (
        "A GPU has 6144 MB VRAM. Model weights use 1650 MB, CUDA overhead uses 450 MB, "
        "and each sequence uses 112 MB KV cache. If 16 sequences run concurrently, what is the "
        "total VRAM used in MB, and does it fit or oom?",
        3892,
        "fits",
    ),
    (
        "A GPU has 6144 MB VRAM. Model weights use 3100 MB, CUDA overhead uses 550 MB, "
        "and each sequence uses 320 MB KV cache. If 9 sequences run concurrently, what is the "
        "total VRAM used in MB, and does it fit or oom?",
        6530,
        "oom",
    ),
    (
        "A GPU has 6144 MB VRAM. Model weights use 1950 MB, CUDA overhead uses 500 MB, "
        "and each sequence uses 250 MB KV cache. If 14 sequences run concurrently, what is the "
        "total VRAM used in MB, and does it fit or oom?",
        5950,
        "fits",
    ),
]


def validate_simple(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    req = {"service", "healthy", "latency_ms", "error_rate"}
    if set(obj.keys()) != req:
        return False
    return (
        isinstance(obj["service"], str)
        and isinstance(obj["healthy"], bool)
        and isinstance(obj["latency_ms"], int)
        and not isinstance(obj["latency_ms"], bool)
        and isinstance(obj["error_rate"], (int, float))
        and not isinstance(obj["error_rate"], bool)
    )


def validate_complex(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    req = {"incident_id", "severity", "cluster_host", "affected_services", "mitigation"}
    if set(obj.keys()) != req:
        return False
    if not isinstance(obj["incident_id"], str) or not re.match(r"^INC-[0-9]{4}$", obj["incident_id"]):
        return False
    if obj["severity"] not in {"SEV1", "SEV2", "SEV3", "SEV4"}:
        return False
    if not isinstance(obj["cluster_host"], str) or not re.match(r"^[a-z0-9-]+\.(us|eu)-prod$", obj["cluster_host"]):
        return False
    svcs = obj["affected_services"]
    if not isinstance(svcs, list) or not (1 <= len(svcs) <= 4):
        return False
    for s in svcs:
        if not isinstance(s, dict) or set(s.keys()) != {"name", "region", "degraded"}:
            return False
        if not isinstance(s["name"], str) or s["region"] not in {"us-east", "us-west", "eu-central"} or not isinstance(s["degraded"], bool):
            return False
    mit = obj["mitigation"]
    if not isinstance(mit, dict) or set(mit.keys()) != {"action", "owner_team"}:
        return False
    if mit["action"] not in {"rollback", "scale_out", "failover", "throttle"} or not isinstance(mit["owner_team"], str):
        return False
    return True


def strip_markdown_fences(text: str) -> str:
    """Extracts JSON candidate from markdown code fences if present (for unconstrained baseline)."""
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m:
        return m.group(1)
    return s


async def run_request(
    client: httpx.AsyncClient,
    base_url: str,
    model_name: str,
    prompt: str,
    schema: Optional[Dict],
    schema_name: str,
    max_tokens: int,
) -> Tuple[Dict, str]:
    """Sends a streaming chat request with optional json_schema constraint."""
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": schema,
            },
        }

    t_start = time.perf_counter()
    t_first: Optional[float] = None
    chunks: List[str] = []
    chunk_count = 0
    prompt_tokens = 0
    completion_tokens = 0

    async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, timeout=120.0) as resp:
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
                tok = delta.get("content")
                if tok:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(tok)
                    chunk_count += 1
                elif delta.get("reasoning_content") and t_first is None:
                    t_first = time.perf_counter()

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end

    eff_tokens = completion_tokens if completion_tokens > 0 else chunk_count
    ttft_ms = (t_first - t_start) * 1000.0
    e2e_ms = (t_end - t_start) * 1000.0
    decode_ms = max(0.001, (t_end - t_first) * 1000.0)
    decode_tps = eff_tokens / (decode_ms / 1000.0) if eff_tokens > 0 else 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": eff_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "e2e_ms": round(e2e_ms, 2),
        "decode_tps": round(decode_tps, 2),
    }, "".join(chunks)


async def main():
    parser = argparse.ArgumentParser(description="Lab 8C: Structured Output Cost Benchmark")
    parser.add_argument("--engine", required=True, choices=["llamacpp", "vllm"])
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default=CSV_OUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    records: List[Dict] = []
    iso_now = datetime.now(timezone.utc).isoformat()

    async with httpx.AsyncClient() as client:
        # Warmup unconstrained inference so CUDA / JIT init does not pollute request 0
        await run_request(client, args.url, args.model, "Reply with: OK", None, "warmup", 8)

        # 1. Unconstrained JSON baseline
        for idx, p in enumerate(SERVICE_PROMPTS):
            prompt = (
                f"{p} Return ONLY a raw JSON object with keys: "
                "service (string), healthy (boolean), latency_ms (integer), error_rate (number)."
            )
            m, text = await run_request(client, args.url, args.model, prompt, None, "unconstrained", 160)
            raw_json_valid = False
            fenced_json_valid = False
            schema_valid = False
            try:
                obj = json.loads(text.strip())
                raw_json_valid = True
                fenced_json_valid = True
                schema_valid = validate_simple(obj)
            except Exception:
                try:
                    obj = json.loads(strip_markdown_fences(text))
                    fenced_json_valid = True
                    schema_valid = validate_simple(obj)
                except Exception:
                    pass

            records.append({
                "timestamp": iso_now,
                "engine": args.engine,
                "scenario": "unconstrained_json",
                "req_id": idx,
                "is_first_schema_req": False,
                "json_valid": raw_json_valid,
                "fenced_json_valid": fenced_json_valid,
                "schema_valid": schema_valid,
                "task_correct": schema_valid,
                **m,
            })

        # 2. Constrained Simple Schema (first request vs subsequent)
        for idx, p in enumerate(SERVICE_PROMPTS):
            m, text = await run_request(
                client, args.url, args.model, p, SIMPLE_SCHEMA, "service_status_v1", 160
            )
            json_ok = False
            schema_ok = False
            try:
                obj = json.loads(text.strip())
                json_ok = True
                schema_ok = validate_simple(obj)
            except Exception:
                pass

            records.append({
                "timestamp": iso_now,
                "engine": args.engine,
                "scenario": "simple_schema",
                "req_id": idx,
                "is_first_schema_req": idx == 0,
                "json_valid": json_ok,
                "fenced_json_valid": json_ok,
                "schema_valid": schema_ok,
                "task_correct": schema_ok,
                **m,
            })

        # 3. Constrained Complex Schema (nested + enums + arrays + regex)
        for idx, p in enumerate(INCIDENT_PROMPTS):
            m, text = await run_request(
                client, args.url, args.model, p, COMPLEX_SCHEMA, "incident_record_v1", 256
            )
            json_ok = False
            schema_ok = False
            try:
                obj = json.loads(text.strip())
                json_ok = True
                schema_ok = validate_complex(obj)
            except Exception:
                pass

            records.append({
                "timestamp": iso_now,
                "engine": args.engine,
                "scenario": "complex_schema",
                "req_id": idx,
                "is_first_schema_req": idx == 0,
                "json_valid": json_ok,
                "fenced_json_valid": json_ok,
                "schema_valid": schema_ok,
                "task_correct": schema_ok,
                **m,
            })

        # 4. Module S1: Reasoning-first vs Direct Constrained on multi-step math/triage
        for scenario, schema, s_name in [
            ("reasoning_direct", DIRECT_ANSWER_SCHEMA, "direct_answer_v1"),
            ("reasoning_first", REASONING_FIRST_SCHEMA, "reasoning_first_v1"),
        ]:
            for idx, (prompt, exp_ans, exp_verdict) in enumerate(REASONING_TASKS):
                m, text = await run_request(client, args.url, args.model, prompt, schema, s_name, 256)
                json_ok = False
                correct = False
                try:
                    obj = json.loads(text.strip())
                    json_ok = True
                    correct = obj.get("answer") == exp_ans and obj.get("verdict") == exp_verdict
                except Exception:
                    pass

                records.append({
                    "timestamp": iso_now,
                    "engine": args.engine,
                    "scenario": scenario,
                    "req_id": idx,
                    "is_first_schema_req": idx == 0,
                    "json_valid": json_ok,
                    "fenced_json_valid": json_ok,
                    "schema_valid": json_ok,
                    "task_correct": correct,
                    **m,
                })

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "timestamp", "engine", "scenario", "req_id", "is_first_schema_req",
        "json_valid", "fenced_json_valid", "schema_valid", "task_correct",
        "prompt_tokens", "completion_tokens", "ttft_ms", "e2e_ms", "decode_tps",
    ]
    write_header = args.overwrite or not out_path.exists()
    mode = "w" if args.overwrite else "a"
    with open(out_path, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerows(records)

    print(f"\n=== Lab 8C Summary ({args.engine}) ===")
    for sc in ["unconstrained_json", "simple_schema", "complex_schema", "reasoning_direct", "reasoning_first"]:
        sub = [r for r in records if r["scenario"] == sc]
        first_ttft = sub[0]["ttft_ms"]
        warm_ttft = sum(r["ttft_ms"] for r in sub[1:]) / max(1, len(sub) - 1)
        avg_tps = sum(r["decode_tps"] for r in sub) / len(sub)
        raw_v = sum(1 for r in sub if r["json_valid"]) / len(sub) * 100
        sch_v = sum(1 for r in sub if r["schema_valid"]) / len(sub) * 100
        acc = sum(1 for r in sub if r["task_correct"]) / len(sub) * 100
        print(
            f"  {sc:<20} | 1st_TTFT={first_ttft:7.1f}ms | warm_TTFT={warm_ttft:6.1f}ms | "
            f"TPS={avg_tps:6.1f} | rawJSON={raw_v:5.1f}% | schemaOK={sch_v:5.1f}% | correct={acc:5.1f}%"
        )


if __name__ == "__main__":
    asyncio.run(main())
