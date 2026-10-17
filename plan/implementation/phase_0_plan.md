# Phase 0: Environment and Systems Foundations

## Timeline: Week 0

## Focus
Understand what Windows, WSL2, Linux, CUDA, the GPU driver, and containers are each responsible for. Establish the repository and record the machine baseline.

---

## Status: ✅ COMPLETE

> [!NOTE]
> Phase 0 is verified complete. All deliverables are present and all Lab 0A telemetry was observed live.

---

## Deliverables Checklist

### Lab 0A — Validate the Machine
- [x] `uname -a`, `lsb_release -a`, `nvidia-smi` run and outputs recorded
- [x] GPU stats captured: `name=NVIDIA GeForce RTX 3060 Laptop GPU`, `total=6144 MiB`, `used=0 MiB at idle`, `temp=44°C`, `power=28.58 W / 85 W limit`
- [x] Host memory confirmed: `Mem=11 GiB total`, `Swap=8 GiB` (matches `.wslconfig`)
- [x] 6 CPUs visible (`nproc`)
- [x] Disk: 1007 GiB, 38 GiB used, 918 GiB free
- [x] No OOM events in `dmesg`
- [x] `notes/versions.env` written with:
  - kernel: `6.6.87.2-microsoft-standard-WSL2`
  - driver: `616.56`
  - python: `Python 3.14.4`
  - docker/runtime: `podman 5.7.0`
  - ⚠️ `cuda_runtime=` is empty — CUDA toolkit (`nvcc`) not installed (acceptable for Ollama-first; needed for Week 5+ llama.cpp CUDA build and vLLM)

### Lab 0B — Establish Repository
- [x] `~/projects/llm-infra-lab` initialized as git repo
- [x] Directories created: `notes/`, `benchmarks/`, `scripts/`, `configs/`, `dashboards/`
- [x] `SYSTEM_BASELINE.md` present with GPU model, VRAM, RAM, WSL version, Ubuntu, driver, Podman version

---

## Known Gaps / TODOs Before Phase 1

| Gap | Impact | Action |
|-----|--------|--------|
| `cuda_runtime` blank in `versions.env` | Low for Week 1-2 (Ollama handles CUDA), High for Week 5+ | Install CUDA toolkit or note Ollama abstracts it |
| `SYSTEM_BASELINE.md` uses `date=...` format instead of prose | Minor | Optionally reformat for readability |
| Checkpoint questions not answered in `notes/` | Learning gap | Write answers before Phase 1 theory |
| `analysis/`, `observability/`, `runbooks/`, `k8s/` dirs missing | Low now | Create as needed in later phases |

---

## Checkpoint Questions (Answer Before Phase 1)

1. Why can a process OOM on GPU while system RAM is mostly unused?
2. What happens when layers are offloaded from VRAM to system RAM?
3. Why does PCIe bandwidth matter in partial-offload inference?
4. What is the difference between CUDA driver availability and installing a CUDA toolkit?
5. Why does `nvidia-smi` report memory in use before you load any model?
6. Why can the same model load in 4 seconds on the second attempt and 40 on the first?
7. Why is GPU utilization percentage a poor measure of decode efficiency?
8. What does your `.wslconfig` memory setting have to do with an 8B partial-offload experiment?

---

## System Snapshot (at Phase 0 completion)

| Component | Value |
|-----------|-------|
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU |
| VRAM | 6144 MiB (5994 MiB free at idle) |
| System RAM | 11 GiB (WSL2 limit) |
| Swap | 8 GiB |
| CPUs | 6 |
| Disk | 1007 GiB total, 918 GiB free |
| GPU Temp (idle) | 44°C |
| GPU Power (idle) | 28.58 W / 85 W cap |
| NVIDIA Driver | 616.56 |
| CUDA Runtime | Not installed (nvcc absent) |
| Python | 3.14.4 |
| Container Runtime | Podman 5.7.0 |
| OS | Ubuntu 26.04 LTS (resolute) |
| WSL Kernel | 6.6.87.2-microsoft-standard-WSL2 |


> **Note:** When executing this plan, please strictly adhere to the guidelines outlined in [/home/shreyash/projects/llm-infra-lab/plan/practice.md](/home/shreyash/projects/llm-infra-lab/plan/practice.md).
