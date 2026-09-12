# Week 3: Performance Engineering Fundamentals

## The Bandwidth Ceiling
Decode is memory-bandwidth bound at batch size 1. The maximum possible throughput is simply the GPU memory bandwidth divided by the bytes read per token (which is roughly the size of the model weights).
For Qwen3:1.7B, weights are ~1.7 GB. Assume ~300 GB/s bandwidth on RTX 3060 Laptop.
Ceiling = 300 / 1.7 = 176.5 tokens/second.

## Little's Law
`concurrency = arrival_rate × average_latency`. If 10 requests/sec arrive and take 2 seconds each, the system must hold 20 sequences in memory simultaneously.

## Utilization Knee
As a server approaches full utilization, queue time grows exponentially. Systems should be provisioned with headroom; running at 95% utilization guarantees latency spikes during bursts.

## Week 3 Predictions & Results

### 1. Partial Offload (25% layers to CPU)
- **Prediction:** TPS will drop significantly (by >50%), because moving layers to CPU means those weights must be read over system RAM bandwidth (e.g., 50 GB/s) and PCIe, which is much slower than VRAM bandwidth (300 GB/s).
- **Result:** See `benchmarks/roofline.csv`.
- **Explanation:** The slowest layer sets the pace for the entire sequential decode step.

### 2. Double Context Length (4096 vs 2048)
- **Prediction:** TPS will drop slightly. The KV cache size doubles, so there are more KV cache bytes to read during the attention step, slightly increasing the memory bandwidth per token.
- **Result:** See `benchmarks/roofline.csv`.
