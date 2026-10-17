#!/usr/bin/env python3
"""
Lab 6B: Cancellation Behavior Test Harness
Investigates GPU work, slot release, and wasted token generation upon client disconnects.
Tests:
  1. Direct Streaming Disconnect (Client drops SSE connection mid-generation)
  2. Direct Non-Streaming Disconnect (Client aborts HTTP connection mid-generation)
  3. Reverse Proxy with Disconnect Propagation (Client -> Proxy -> Engine)
  4. Reverse Proxy without Disconnect Propagation (Buffering / Naive Proxy)

Deliverables: notes/CANCELLATION.md runbook entry
"""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from typing import Dict, Optional, Tuple

import httpx

DEFAULT_MODEL = "models/qwen3-1.7b-base.gguf"
SERVER_PORT = 8085
PROXY_PORT = 8090
DEFAULT_CTX = 8192
DEFAULT_SLOTS = 4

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

        print(f"[Server] Launching llama-server on port {self.port}...")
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

async def get_metrics_tokens(base_url: str) -> int:
    """Fetch current cumulative tokens_predicted_total from Prometheus endpoint."""
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{base_url}/metrics", timeout=2.0)
        for line in resp.text.splitlines():
            if line.startswith("llamacpp:tokens_predicted_total "):
                return int(line.split()[1])
    return 0

async def get_active_slots(base_url: str) -> List[int]:
    """Fetch list of slot IDs currently processing requests."""
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{base_url}/slots", timeout=2.0)
        return [s["id"] for s in resp.json() if s.get("is_processing")]

async def monitor_until_idle(base_url: str, baseline_tokens: int, max_wait_s: float = 5.0) -> Tuple[int, float]:
    """Monitors server slots until idle and returns total tokens generated and release latency."""
    t_start = time.perf_counter()
    last_tokens = baseline_tokens
    while (time.perf_counter() - t_start) < max_wait_s:
        await asyncio.sleep(0.1)
        slots = await get_active_slots(base_url)
        curr_tokens = await get_metrics_tokens(base_url)
        last_tokens = curr_tokens
        if not slots and (time.perf_counter() - t_start) > 0.3:
            return (curr_tokens - baseline_tokens), (time.perf_counter() - t_start)
    return (last_tokens - baseline_tokens), (time.perf_counter() - t_start)

# -----------------------------------------------------------------------------
# Test 1: Direct Streaming Disconnect
# -----------------------------------------------------------------------------
async def test_direct_streaming_disconnect(base_url: str, max_tokens: int = 300) -> Dict:
    print("\n-------------------------------------------------------------")
    print(" [Test 1] Direct Streaming Disconnect (Client drops SSE mid-stream)")
    print("-------------------------------------------------------------")

    tok_base = await get_metrics_tokens(base_url)
    tokens_received = 0
    t_start = time.perf_counter()
    disconnect_t = 0.0

    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": "Write a long, detailed history of computer networking from ARPANET to modern 5G."}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload) as resp:
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    if line[6:].strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(line[6:])
                        choices = chunk.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})
                            tok = delta.get("content") or delta.get("reasoning_content")
                            if tok:
                                tokens_received += 1
                                if tokens_received >= 15:
                                    print(f"  Client disconnecting abruptly after receiving {tokens_received} tokens.")
                                    disconnect_t = time.perf_counter()
                                    break
                    except Exception:
                        continue
    except Exception as e:
        print(f"  Client disconnect error: {e}")

    # Monitor engine until slot released
    wasted_tokens, release_time = await monitor_until_idle(base_url, tok_base)
    extra_tokens_after_disconnect = max(0, wasted_tokens - tokens_received)

    print(f"  Tokens received by client : {tokens_received}")
    print(f"  Total tokens generated    : {wasted_tokens}")
    print(f"  Unconsumed/Wasted tokens  : {extra_tokens_after_disconnect}")
    print(f"  Slot release latency      : {release_time * 1000:.1f} ms")
    print(f"  Engine aborted generation : {'YES (Cancellation Successful)' if wasted_tokens < max_tokens else 'NO (Full Run)'}")

    return {
        "test": "Direct Streaming Disconnect",
        "requested_max_tokens": max_tokens,
        "tokens_received": tokens_received,
        "total_generated": wasted_tokens,
        "wasted_tokens": extra_tokens_after_disconnect,
        "slot_release_ms": round(release_time * 1000, 1),
        "aborted_early": wasted_tokens < max_tokens
    }

# -----------------------------------------------------------------------------
# Test 2: Direct Non-Streaming Disconnect
# -----------------------------------------------------------------------------
async def test_direct_nonstreaming_disconnect(base_url: str, max_tokens: int = 300) -> Dict:
    print("\n-------------------------------------------------------------")
    print(" [Test 2] Direct Non-Streaming Disconnect (Client aborts HTTP before response)")
    print("-------------------------------------------------------------")

    tok_base = await get_metrics_tokens(base_url)
    tokens_received = 0

    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": "Write a long, detailed history of computer networking from ARPANET to modern 5G."}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": False
    }

    try:
        # Abort after 150ms
        async with httpx.AsyncClient(timeout=0.15) as client:
            await client.post(f"{base_url}/v1/chat/completions", json=payload)
    except httpx.TimeoutException:
        print("  Client aborted connection after 150ms timeout.")
    except Exception as e:
        print(f"  Client error: {e}")

    # Monitor engine until slot released
    wasted_tokens, release_time = await monitor_until_idle(base_url, tok_base, max_wait_s=8.0)

    print(f"  Tokens received by client : {tokens_received}")
    print(f"  Total tokens generated    : {wasted_tokens}")
    print(f"  Unconsumed/Wasted tokens  : {wasted_tokens}")
    print(f"  Slot release latency      : {release_time * 1000:.1f} ms")
    print(f"  Engine aborted generation : {'YES' if wasted_tokens < max_tokens else 'NO (Full Work Wasted)'}")

    return {
        "test": "Direct Non-Streaming Disconnect",
        "requested_max_tokens": max_tokens,
        "tokens_received": tokens_received,
        "total_generated": wasted_tokens,
        "wasted_tokens": wasted_tokens,
        "slot_release_ms": round(release_time * 1000, 1),
        "aborted_early": wasted_tokens < max_tokens
    }

# -----------------------------------------------------------------------------
# Test 3 & 4: Reverse Proxy Disconnect Propagation
# -----------------------------------------------------------------------------
class MockProxy:
    """A lightweight async TCP reverse proxy for testing disconnect propagation."""
    def __init__(self, listen_port: int, upstream_port: int, propagate_disconnect: bool):
        self.listen_port = listen_port
        self.upstream_port = upstream_port
        self.propagate_disconnect = propagate_disconnect
        self.server: Optional[asyncio.Server] = None

    async def handle_client(self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter):
        upstream_reader, upstream_writer = await asyncio.open_connection("127.0.0.1", self.upstream_port)

        async def client_to_upstream():
            try:
                while True:
                    data = await client_reader.read(4096)
                    if not data:
                        break
                    upstream_writer.write(data)
                    await upstream_writer.drain()
            except Exception:
                pass
            finally:
                if self.propagate_disconnect:
                    upstream_writer.close()
                    try:
                        await upstream_writer.wait_closed()
                    except Exception:
                        pass

        async def upstream_to_client():
            try:
                while True:
                    data = await upstream_reader.read(4096)
                    if not data:
                        break
                    client_writer.write(data)
                    await client_writer.drain()
            except Exception:
                # Client disconnected mid-stream
                if self.propagate_disconnect:
                    # Propagate abort to upstream engine
                    upstream_writer.close()
                    try:
                        await upstream_writer.wait_closed()
                    except Exception:
                        pass
                else:
                    # Naive proxy: keep draining upstream and discard
                    try:
                        while True:
                            discard = await upstream_reader.read(4096)
                            if not discard:
                                break
                    except Exception:
                        pass
            finally:
                client_writer.close()
                try:
                    await client_writer.wait_closed()
                except Exception:
                    pass

        await asyncio.gather(client_to_upstream(), upstream_to_client())

    async def start(self):
        self.server = await asyncio.start_server(self.handle_client, "127.0.0.1", self.listen_port)

    async def stop(self):
        if self.server:
            self.server.close()
            await self.server.wait_closed()

async def test_proxy_disconnect(
    base_url: str,
    proxy_port: int,
    upstream_port: int,
    propagate: bool,
    max_tokens: int = 300
) -> Dict:
    mode_name = "Propagating Proxy" if propagate else "Non-Propagating (Buffering) Proxy"
    print("\n-------------------------------------------------------------")
    print(f" [Test] Client -> {mode_name} -> Engine Disconnect")
    print("-------------------------------------------------------------")

    proxy = MockProxy(proxy_port, upstream_port, propagate_disconnect=propagate)
    await proxy.start()

    tok_base = await get_metrics_tokens(base_url)
    tokens_received = 0

    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": "Write a long, detailed history of computer networking from ARPANET to modern 5G."}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream("POST", f"http://127.0.0.1:{proxy_port}/v1/chat/completions", json=payload) as resp:
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    if line[6:].strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(line[6:])
                        choices = chunk.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})
                            tok = delta.get("content") or delta.get("reasoning_content")
                            if tok:
                                tokens_received += 1
                                if tokens_received >= 15:
                                    print(f"  Client dropped connection to proxy after {tokens_received} tokens.")
                                    break
                    except Exception:
                        continue
    except Exception as e:
        print(f"  Client disconnect error: {e}")

    wasted_tokens, release_time = await monitor_until_idle(base_url, tok_base, max_wait_s=6.0)
    await proxy.stop()

    extra_tokens = max(0, wasted_tokens - tokens_received)
    print(f"  Tokens received by client : {tokens_received}")
    print(f"  Total tokens generated    : {wasted_tokens}")
    print(f"  Unconsumed/Wasted tokens  : {extra_tokens}")
    print(f"  Slot release latency      : {release_time * 1000:.1f} ms")
    print(f"  Engine aborted generation : {'YES (Cancellation Propagated)' if wasted_tokens < max_tokens else 'NO (Capacity Leaked)'}")

    return {
        "test": f"Proxy ({mode_name})",
        "requested_max_tokens": max_tokens,
        "tokens_received": tokens_received,
        "total_generated": wasted_tokens,
        "wasted_tokens": extra_tokens,
        "slot_release_ms": round(release_time * 1000, 1),
        "aborted_early": wasted_tokens < max_tokens
    }

async def main():
    parser = argparse.ArgumentParser(description="Lab 6B: Cancellation Behavior Test Harness")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model GGUF path")
    parser.add_argument("--port", type=int, default=SERVER_PORT, help="Server port")
    parser.add_argument("--proxy-port", type=int, default=PROXY_PORT, help="Mock Proxy port")
    parser.add_argument("--ctx-size", type=int, default=DEFAULT_CTX, help="Total context size")
    parser.add_argument("--slots", type=int, default=DEFAULT_SLOTS, help="Number of slots (-np)")
    parser.add_argument("--external-server", action="store_true", help="Do not manage llama-server lifecycle")
    args = parser.parse_args()

    server = ServerManager(args.model, args.port, args.ctx_size, args.slots)
    if not args.external_server:
        server.start()

    time.sleep(2)

    results = []
    try:
        # Run Test 1: Direct streaming
        r1 = await test_direct_streaming_disconnect(server.base_url)
        results.append(r1)
        await asyncio.sleep(1)

        # Run Test 2: Direct non-streaming
        r2 = await test_direct_nonstreaming_disconnect(server.base_url)
        results.append(r2)
        await asyncio.sleep(1)

        # Run Test 3: Propagating proxy
        r3 = await test_proxy_disconnect(server.base_url, args.proxy_port, args.port, propagate=True)
        results.append(r3)
        await asyncio.sleep(1)

        # Run Test 4: Non-propagating proxy
        r4 = await test_proxy_disconnect(server.base_url, args.proxy_port, args.port, propagate=False)
        results.append(r4)

    finally:
        if not args.external_server:
            server.stop()

    print("\n" + "=" * 100)
    print(" LAB 6B CANCELLATION SUMMARY TABLE")
    print("=" * 100)
    print(f"{'Scenario':<38}{'Req Tokens':<12}{'Client Recv':<14}{'Generated':<12}{'Wasted':<10}{'Slot Free (ms)':<16}")
    print("=" * 100)
    for r in results:
        print(f"{r['test']:<38}{r['requested_max_tokens']:<12}{r['tokens_received']:<14}{r['total_generated']:<12}{r['wasted_tokens']:<10}{r['slot_release_ms']:<16.1f}")
    print("=" * 100)

if __name__ == "__main__":
    asyncio.run(main())
