# Runbook: Inference Engine Client Cancellation & Capacity Leakage Prevention

**Document ID:** RB-INFRA-06B  
**Author:** LLM Infrastructure Engineering Team  
**Scope:** Production LLM Serving Engines (`llama-server`, vLLM, TGI, SGLang) & Reverse Proxies (Envoy, Nginx, FastAPI)  
**Status:** Active Production Runbook  

---

## 1. Executive Summary & Incident Risk

In multi-user LLM serving, clients frequently abandon requests before generation finishes (e.g., end-user navigation away from UI, mobile app backgrounding, automated timeout triggers, or downstream pipeline drops).

If the inference engine fails to detect client disconnection mid-stream, it enters **Ghost Generation**:
- **GPU Slot Hijacking:** A hardware slot remains allocated and actively executing matrix multiplications for a dead client.
- **Queue Starvation:** Legitimate waiting requests in the admission control queue suffer ballooning Time To First Token (TTFT) and unnecessary latency degradation.
- **Compute & Power Waste:** GPU Tensor Cores burn power generating tokens that are immediately discarded by the network layer.

This runbook presents empirical data from Lab 6B benchmarks, diagnoses engine- and proxy-level failure modes, and specifies standard reverse proxy configurations to prevent capacity leakage.

---

## 2. Empirical Benchmark Data (Lab 6B)

The following controlled experiments were conducted against `llama-server` (Qwen3-1.7B, 4 parallel slots, 8K context, FP16/Q8_0 KV cache) under identical workloads requesting `max_tokens=300`. The client disconnected after receiving 15 tokens (or after 150 ms in non-streaming mode).

| Scenario | Mode | Client Received | Engine Generated | Wasted Tokens | Slot Lockup Duration | Engine Abort Result |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Direct Connection** | Streaming (SSE) | 15 tokens | 19 tokens | **4 tokens** (1.3%) | 375.4 ms | **Aborted immediately** |
| **Direct Connection** | Non-Streaming | 0 tokens | 300 tokens | **300 tokens** (100.0%) | 2,081.0 ms | **Full execution wasted** |
| **Via Proxy** | Propagating (TCP FIN forwarded) | 15 tokens | 19 tokens | **4 tokens** (1.3%) | 346.8 ms | **Aborted immediately** |
| **Via Proxy** | Non-Propagating (Buffering / Naive) | 15 tokens | 300 tokens | **285 tokens** (95.0%) | 2,058.6 ms | **Full execution wasted** |

### Key Observations:
1. **Streaming is naturally defensive:** In streaming mode, `llama-server` writes chunked HTTP payloads back to the socket every token. When the client closes the TCP connection, the next OS write emits `EPIPE` / `SIGPIPE`, triggering `cancel task, id_task = X` in the engine within ~100–300 ms (wasting only ~4 tokens).
2. **Non-Streaming is a critical blind spot:** During non-streaming requests, the engine reads the HTTP request header/body and enters a synchronous C++ decoding loop. Because it does not write to the socket until generation completes, and does not poll the socket file descriptor for `POLLHUP` or `POLLIN` with 0 bytes (TCP FIN), it computes all 300 tokens blindly.
3. **Naive proxies decouple client state from engine state:** When an intermediary reverse proxy buffers responses or fails to propagate socket closures, the engine believes the proxy is still listening. The slot remains 100% occupied until full generation completes.

---

## 3. Root Cause Analysis

### 3.1 Socket Failure Detection Mechanics
- In `llama-server` (and similar HTTP C++ engines), cancellation relies on socket write failure:
  ```
  Client closes TCP connection -> Client sends TCP FIN/RST
  Engine executes llama_decode() -> Generates token chunk
  Engine attempts write() to client socket -> Kernel returns EPIPE / ECONNRESET
  Engine catches write error -> marks task cancelled -> frees slot in next iteration
  ```
- If no write is attempted (as in non-streaming mode), the kernel socket buffer simply records the received `FIN`. Without an explicit `epoll()`, `poll()`, or non-blocking `recv(fd, buf, 1, MSG_PEEK)` check in the engine's per-step loop, the C++ scheduler is unaware of the disconnect.

### 3.2 The Proxy Decoupling Problem
In microservice architectures, clients never talk directly to inference servers; they route through an API gateway (e.g., Envoy, Traefik, Nginx, Cloudflare, or custom FastAPI middleware).
- If the proxy maintains connection pooling or buffers chunks in memory, dropping the downstream client does not terminate the upstream TCP socket to `llama-server`.
- The proxy continues receiving tokens from `llama-server` into a local buffer and quietly discards them, keeping the GPU slot saturated.

---

## 4. Production Proxy Configuration Checklist

To guarantee cancellation propagation across the network topology, all edge and internal proxies must be configured to pass socket termination events upstream.

### 4.1 Nginx Reverse Proxy Configuration
Ensure `proxy_ignore_client_abort` is explicitly turned **off** (Nginx default is `off`, but many configs erroneously enable it) and buffering is disabled:

```nginx
# /etc/nginx/conf.d/llm_upstream.conf

upstream llama_backend {
    server 127.0.0.1:8085;
    keepalive 32;
}

server {
    listen 80;
    server_name llm.internal;

    location /v1/chat/completions {
        proxy_pass http://llama_backend;
        
        # CRITICAL: Close upstream connection when client disconnects
        proxy_ignore_client_abort off;
        
        # CRITICAL: Disable response buffering for SSE streaming
        proxy_buffering off;
        proxy_cache off;
        
        # Immediate chunk delivery
        proxy_set_header Connection '';
        proxy_http_version 1.1;
        chunked_transfer_encoding on;
        
        # Prevent TCP buffer bloat
        tcp_nodelay on;
        
        # Timeouts for dead connections
        proxy_read_timeout 60s;
        proxy_send_timeout 10s;
    }
}
```

### 4.2 Envoy Gateway Configuration
Configure the HTTP connection manager to propagate downstream resets to the upstream cluster:

```yaml
# envoy.yaml snippet
route_config:
  name: llm_route
  virtual_hosts:
    - name: llm_service
      domains: ["*"]
      routes:
        - match:
            prefix: "/v1/"
          route:
            cluster: llama_cpp_engine
            timeout: 0s # Disable default 15s timeout for long generations
            idle_timeout: 30s
            # Reset upstream stream if downstream client terminates
            auto_host_rewrite: true
clusters:
  - name: llama_cpp_engine
    connect_timeout: 0.25s
    type: STRICT_DNS
    lb_policy: ROUND_ROBIN
    load_assignment:
      cluster_name: llama_cpp_engine
      endpoints:
        - lb_endpoints:
            - endpoint:
                address:
                  socket_address:
                    address: 127.0.0.1
                    port_value: 8085
```

### 4.3 FastAPI / Starlette Custom Gateway
If using Python API gateways, explicitly track client disconnection in the streaming generator and cancel background inference tasks:

```python
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
import httpx
import asyncio

app = FastAPI()

@app.post("/v1/chat/completions")
async def proxy_chat(request: Request):
    body = await request.json()
    upstream_url = "http://127.0.0.1:8085/v1/chat/completions"

    async def stream_generator():
        client = httpx.AsyncClient(timeout=120.0)
        try:
            async with client.stream("POST", upstream_url, json=body) as resp:
                async for chunk in resp.aiter_raw():
                    # Check if client disconnected before forwarding chunk
                    if await request.is_disconnected():
                        print("[Gateway] Client disconnected! Aborting upstream connection...")
                        break
                    yield chunk
        finally:
            # Force closing the client immediately closes upstream TCP connection
            await client.aclose()

    return StreamingResponse(stream_generator(), media_type="text/event-stream")
```

---

## 5. Inference Engine Best Practices

1. **Enforce Streaming for Interactive Endpoints:** Non-streaming requests cannot reliably detect socket drops during long generations. For production workloads with large `max_tokens` (>128), enforce streaming at the gateway or wrap non-streaming requests in an internal streaming handler that aggregates chunks while monitoring socket health.
2. **Cap `max_tokens` Budget:** Never allow arbitrary `max_tokens` without authentication or tier-based quota. If an abandoned non-streaming request has `max_tokens=4096`, it will lock a GPU slot for over 30 seconds on 7B+ models.
3. **Monitor Queue Latency & Deferred Slots:** If `llamacpp:requests_deferred` remains high while active slots are pinned at 100%, check for zombie requests using `/slots`.
4. **Implement Socket Peeking in Engine Core:** Engines should ideally perform non-blocking socket status checks (`recv(fd, &buf, 1, MSG_PEEK | MSG_DONTWAIT)`) inside the iteration-level scheduling loop before executing decode steps.

---

## 6. Incident Troubleshooting & Triage Checklist

When GPU saturation occurs with elevated TTFT and suspected ghost generation:
- [ ] **Step 1: Check Active Slots.** Query `GET /slots`. Inspect `is_processing: true` slots and compare their token progress against request start timestamps.
- [ ] **Step 2: Check Client TCP Connections.** Run `ss -t state established '( sport = :8085 )'`. Look for sockets in `CLOSE_WAIT` or missing peer sockets corresponding to active processing tasks.
- [ ] **Step 3: Verify Proxy Buffering.** Check if proxy memory usage is elevated and ensure `proxy_buffering off` is applied on all reverse proxy instances.
- [ ] **Step 4: Drain Zombie Slots.** If slots are permanently hung due to an unhandled proxy pipe, send a cancellation request via API or restart the worker instance gracefully.
