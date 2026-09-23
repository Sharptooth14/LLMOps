# LLM Infra Lab - Session Resume

## What We Did Today (Week 5 Complete)

### Lab 5D (MoE Expert Offload):
- Downloaded `Qwen1.5-MoE-A2.7B-Chat.Q4_0.gguf` (8.15 GB) via authenticated HuggingFace token
- Ran the offload benchmark comparing:
  - **Baseline** (layer-split `-ngl 14`): 4,595 MB VRAM, 890ms TTFT, 23.62 TPS
  - **MoE-Aware** (`-ngl 999 --n-cpu-moe 999`): 1,375 MB VRAM, 1,340ms TTFT, 20.83 TPS
- Saved to `benchmarks/moe_offload.csv`

### Lab 5E (Cold Start Decomposition):
- Measured load time and TTFT for `qwen3:1.7b` under 4 load scenarios
- Fixed WSL2 timing bug (`date +%s%3N` unreliable — switched to `python3` timestamps)
- Fixed `--no-mmap` → correct flag is `--load-mode none` in llama-server b11074
- Results: mmap default is fastest (127ms first TTFT); mlock adds 23% load overhead but guarantees no page-outs
- Saved to `benchmarks/cold_start.csv`

### Final Deliverable:
- Wrote `notes/LOCAL_ENGINE_COMPARISON.md` — full Ollama vs llama-server breakdown with architecture diagram, comparison table, and decision framework

## Week 5 Status: ✅ ALL LABS COMPLETE

All deliverables checked off:
- [x] benchmarks/gpu_offload.csv
- [x] benchmarks/moe_offload.csv
- [x] benchmarks/cold_start.csv
- [x] notes/LOCAL_ENGINE_COMPARISON.md
- [x] Model C (gemma2:9b) in VERSIONS.md

## Next Steps (Next Session)
1. **Answer Week 5 Checkpoint Questions** (in phase_2_plan.md lines 191-197)
2. **Phase 2 wrap-up:** Confirm all Phase 2 criteria are met (see phase_2_plan.md lines 217-221)
3. **Begin Phase 3:** vLLM and batching labs