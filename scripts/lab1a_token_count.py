#!/usr/bin/env python3
"""
Lab 1A — Token Counting Experiment
====================================
Demonstrates why character/word count is a poor capacity metric for LLM infrastructure.
Measures token counts across different prompt types using the model's actual tokenizer
via Ollama's /api/tokenize endpoint.

Usage:
    python scripts/lab1a_token_count.py
    python scripts/lab1a_token_count.py --model qwen3:1.7b --output benchmarks/week1_token_counts.csv

Deliverable: benchmarks/week1_token_counts.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Five representative prompt types (Lab 1A syllabus requirement)
# ---------------------------------------------------------------------------

PROMPTS = {}

PROMPTS["50_word_plain"] = (
    "Explain what a GPU is in simple terms. Focus on how it differs from a CPU, "
    "why it is used for machine learning, and what makes it well-suited for matrix "
    "operations. Keep the explanation accessible to a software engineer who has "
    "never studied hardware architecture before."
)

PROMPTS["200_word_plain"] = (
    "Kubernetes is a container orchestration platform that automates the deployment, "
    "scaling, and management of containerized applications. Originally developed by "
    "Google, it is now maintained by the Cloud Native Computing Foundation (CNCF). "
    "At its core, Kubernetes abstracts away the underlying infrastructure, allowing "
    "developers to describe the desired state of their applications declaratively "
    "through YAML or JSON manifests.\n\n"
    "The key building block of Kubernetes is the Pod, which is the smallest "
    "deployable unit and encapsulates one or more containers that share storage and "
    "network resources. Pods are managed by higher-level controllers like Deployments, "
    "StatefulSets, and DaemonSets, each suited for different workload patterns.\n\n"
    "Kubernetes provides built-in mechanisms for service discovery and load balancing, "
    "self-healing (automatically restarting failed containers), horizontal scaling, "
    "rolling updates, and secret management. The control plane components — including "
    "the API server, scheduler, and controller manager — work together to maintain "
    "the declared state of the cluster. For ML workloads, Kubernetes can schedule "
    "GPU resources and manage inference services at scale."
)

PROMPTS["1000_word_plain"] = (
    "The history of artificial intelligence stretches back further than most people "
    "realize. While the term itself was coined in 1956 at the Dartmouth Conference, "
    "the intellectual foundations were laid decades earlier by mathematicians, "
    "logicians, and early computer scientists who dared to ask whether machines could "
    "think. Alan Turing, writing in 1950, proposed what he called the imitation game "
    "— a test in which a human interrogator attempts to distinguish between a human "
    "and a machine based solely on text-based conversation.\n\n"
    "The early decades of AI research were characterized by unbounded optimism. "
    "Researchers predicted that within a generation, machines would be capable of "
    "performing any intellectual task that a human could. These promises led to "
    "substantial government funding, particularly from defense agencies in the United "
    "States and the United Kingdom, who hoped that AI could automate intelligence "
    "analysis, translation, and strategic planning.\n\n"
    "The symbolic AI paradigm dominated this early era. Systems like the General "
    "Problem Solver attempted to represent knowledge as symbolic rules and apply "
    "logical inference to solve problems. Expert systems encoded the knowledge of "
    "human experts in domain-specific rule bases. They showed genuine utility in "
    "narrow applications like medical diagnosis and geological survey, but they were "
    "brittle. They could not handle ambiguity, uncertainty, or situations outside "
    "their explicitly programmed rule space.\n\n"
    "The AI winters that followed periods of overpromising were not merely funding "
    "crises; they were epistemological reckonings. Each winter forced the community "
    "to confront the gap between what machines could do and what intelligence "
    "actually requires. Language, perception, common sense reasoning, and the ability "
    "to generalize from limited examples all proved dramatically harder than they "
    "initially appeared.\n\n"
    "The connectionist revolution, which gained momentum through the 1980s and "
    "accelerated in the 2010s, offered a different paradigm. Rather than encoding "
    "knowledge symbolically, neural networks learned representations directly from "
    "data through gradient-based optimization. The key insight was that with enough "
    "data, compute, and the right architecture, statistical patterns in data could "
    "give rise to surprisingly powerful behaviors.\n\n"
    "The 2012 ImageNet moment is often cited as the turning point. A deep "
    "convolutional neural network trained by Krizhevsky, Sutskever, and Hinton on "
    "two GPUs dramatically outperformed all previous approaches on a large-scale "
    "image recognition benchmark. The result was not marginal; it was so large that "
    "it changed the field's assumptions about what was possible.\n\n"
    "The scaling hypothesis — the observation that increasing model size, data, and "
    "compute consistently improves performance across diverse tasks — gave rise to "
    "the large language model era. Models like GPT-3, trained on hundreds of billions "
    "of tokens with hundreds of billions of parameters, demonstrated emergent "
    "capabilities: multi-step reasoning, code generation, analogical inference, and "
    "apparent understanding of context spanning thousands of tokens.\n\n"
    "The practical consequences of this shift have been profound. Inference has "
    "become a major engineering discipline in its own right. Running a large language "
    "model at scale is not merely a software problem; it is a systems problem that "
    "touches GPU architecture, memory hierarchy, networking, distributed systems, "
    "reliability engineering, and economics. The gap between training a model and "
    "deploying it productively in production has spawned the entire field of LLMOps."
)

PROMPTS["json_payload"] = json.dumps({
    "request_id": "req_7f3a9b2c",
    "timestamp": "2026-09-09T17:00:00Z",
    "model": "qwen3:1.7b",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant specializing in infrastructure."},
        {"role": "user", "content": "What is the difference between KV cache and model weights in LLM inference?"},
        {"role": "assistant", "content": "Model weights are the learned parameters — fixed after training and read repeatedly. The KV cache is dynamic: it stores key/value tensors for each context token so they need not be recomputed. Weights are constant across requests; the KV cache grows with context length."},
        {"role": "user", "content": "How does GQA reduce memory consumption compared to MHA?"},
    ],
    "parameters": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 256, "stream": True, "seed": 42},
    "metadata": {"client_version": "1.0.0", "session_id": "sess_abc123", "tags": ["benchmark", "lab1a"]},
}, indent=2)

PROMPTS["code_heavy"] = '''\
#!/usr/bin/env python3
"""Streaming benchmark client for LLM inference endpoints."""

import asyncio, csv, time, uuid
from dataclasses import dataclass
from typing import Optional
import httpx

@dataclass
class RequestResult:
    request_id: str
    prompt_token_estimate: int
    max_new_tokens: int
    start_time: float
    first_token_time: Optional[float]
    finish_time: Optional[float]
    status_code: int
    ttft: Optional[float]
    e2e_latency: Optional[float]
    output_tokens: int
    output_tps: Optional[float]
    error: Optional[str] = None

async def send_streaming_request(
    client: httpx.AsyncClient,
    endpoint: str,
    model: str,
    prompt: str,
    max_tokens: int = 128,
    seed: int = 42,
) -> RequestResult:
    """Send a streaming request and record TTFT + throughput metrics."""
    request_id = str(uuid.uuid4())[:8]
    start_time = time.perf_counter()
    first_token_time = None
    output_tokens = 0
    payload = {
        "model": model, "prompt": prompt, "stream": True,
        "options": {"seed": seed, "temperature": 0.0, "num_predict": max_tokens},
    }
    try:
        async with client.stream("POST", endpoint, json=payload, timeout=120.0) as resp:
            if resp.status_code != 200:
                return RequestResult(request_id, len(prompt.split()), max_tokens,
                    start_time, None, None, resp.status_code, None, None, 0, None,
                    f"HTTP {resp.status_code}")
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                import json as _json
                chunk = _json.loads(line)
                if first_token_time is None and chunk.get("response"):
                    first_token_time = time.perf_counter()
                if chunk.get("response"):
                    output_tokens += 1
                if chunk.get("done"):
                    break
    except Exception as exc:
        ft = time.perf_counter()
        return RequestResult(request_id, len(prompt.split()), max_tokens,
            start_time, None, ft, 0, None, ft - start_time, 0, None, str(exc))
    finish_time = time.perf_counter()
    ttft = (first_token_time - start_time) if first_token_time else None
    e2e = finish_time - start_time
    dt = (finish_time - first_token_time) if first_token_time else None
    tps = (output_tokens / dt) if dt and dt > 0 else None
    return RequestResult(request_id, len(prompt.split()), max_tokens,
        start_time, first_token_time, finish_time, 200, ttft, e2e, output_tokens, tps)

async def main():
    async with httpx.AsyncClient() as client:
        result = await send_streaming_request(
            client, "http://localhost:11434/api/generate",
            "qwen3:1.7b", "Hello, world!", max_tokens=32)
        print(f"TTFT={result.ttft:.3f}s  TPS={result.output_tps:.1f}")

if __name__ == "__main__":
    asyncio.run(main())
'''


# ---------------------------------------------------------------------------
# Token counting via Ollama /api/tokenize
# ---------------------------------------------------------------------------

def count_tokens(text: str, model: str, base_url: str) -> dict:
    """
    Count tokens using Ollama's /api/generate endpoint with num_predict=0.
    This causes Ollama to prefill the prompt and return prompt_eval_count
    without generating any output tokens — the correct way to get token
    counts in Ollama 0.33+ (which does not have /api/tokenize).
    """
    import urllib.request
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
            count = data.get("prompt_eval_count", -1)
            return {"count": count, "first_10": []}  # token IDs not exposed this way
    except Exception as e:
        print(f"  [WARN] Token count failed: {e}", file=sys.stderr)
        return {"count": -1, "first_10": []}


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def print_table(results: list) -> None:
    print("\n" + "=" * 82)
    print("Lab 1A — Token Counting Results")
    print("=" * 82)
    print(f"{'Prompt Type':<25} {'Chars':>8} {'Words':>8} {'Tokens':>8} {'Tok/Word':>10} {'Tok/Char':>10}")
    print("-" * 82)
    for r in results:
        tpw = r["token_count"] / r["word_count"] if r["word_count"] > 0 else 0
        tpc = r["token_count"] / r["char_count"] if r["char_count"] > 0 else 0
        print(f"{r['prompt_type']:<25} {r['char_count']:>8,} {r['word_count']:>8,} "
              f"{r['token_count']:>8,} {tpw:>10.2f} {tpc:>10.4f}")
    print("=" * 82)
    print("\nObservation: tokens/word and tokens/char vary significantly by prompt type.")
    print("Character count is NOT a reliable LLM capacity metric.\n")
    print("Key insight: Infrastructure must be sized and rate-limited in TOKENS, not characters.")
    print("  - A 500-char JSON payload may tokenize very differently from 500 chars of prose.")
    print("  - One HTTP request can carry vastly different compute loads (10 vs 10,000 tokens).")
    print("  - Context limits, pricing, and SLOs are all expressed in tokens.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Lab 1A — Token Counting Experiment")
    parser.add_argument("--model", default="qwen3:1.7b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--output", default="benchmarks/week1_token_counts.csv")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    print(f"\nLab 1A — Token Counting Experiment")
    print(f"Model : {args.model}  |  Server : {args.base_url}")
    print(f"Output: {args.output}\n")

    results = []
    for prompt_type, text in PROMPTS.items():
        char_count = len(text)
        word_count = len(text.split())
        print(f"  [{prompt_type}] {char_count:,} chars, {word_count:,} words ...", end="", flush=True)
        tok = count_tokens(text, args.model, args.base_url)
        print(f" → {tok['count']:,} tokens  (first 10 ids: {tok['first_10']})")
        results.append({
            "prompt_type": prompt_type,
            "char_count": char_count,
            "word_count": word_count,
            "token_count": tok["count"],
            "tokens_per_word": round(tok["count"] / word_count, 4) if word_count else 0,
            "tokens_per_char": round(tok["count"] / char_count, 6) if char_count else 0,
            "first_10_token_ids": json.dumps(tok["first_10"]),
            "model": args.model,
        })

    fields = ["prompt_type", "char_count", "word_count", "token_count",
              "tokens_per_word", "tokens_per_char", "first_10_token_ids", "model"]
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print(f"\n✓ Results saved to: {args.output}")
    print_table(results)


if __name__ == "__main__":
    main()
