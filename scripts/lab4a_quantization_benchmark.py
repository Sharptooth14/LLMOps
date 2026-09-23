#!/usr/bin/env python3
"""
Lab 4A: Quantization Comparison Benchmark Script
Week 4 - Quantization Deep Dive

This script compares different quantizations of the same model using Ollama.
Since Ollama doesn't expose multiple quantization variants easily, we'll:
1. Use the existing qwen3:1.7b model (likely Q4_K_M based on size)
2. Download additional GGUF variants from Hugging Face
3. Load them via Ollama or llama.cpp for comparison

Measurements:
- Model file size
- VRAM usage (from nvidia-smi)
- RAM usage (from system stats)
- TTFT (time to first token)
- Decode tokens/sec
- Quality on evaluation set
"""

import json
import subprocess
import time
import requests
import psutil
import statistics
from pathlib import Path
from typing import Dict, List, Optional
import csv
from datetime import datetime

class QuantizationBenchmark:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.api_base = "http://localhost:11434"

    def get_gpu_memory(self) -> Dict[str, float]:
        """Get current GPU memory usage in MB"""
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=True
            )
            used, total = map(float, result.stdout.strip().split(','))
            return {"used_mb": used, "total_mb": total, "free_mb": total - used}
        except Exception as e:
            print(f"Warning: Could not get GPU memory: {e}")
            return {"used_mb": 0, "total_mb": 0, "free_mb": 0}

    def get_system_memory(self) -> Dict[str, float]:
        """Get current system RAM usage in MB"""
        mem = psutil.virtual_memory()
        return {
            "used_mb": mem.used / (1024 * 1024),
            "total_mb": mem.total / (1024 * 1024),
            "percent": mem.percent
        }

    def get_model_file_size(self, model_name: str) -> Optional[float]:
        """Get model file size in MB from Ollama"""
        try:
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                check=True
            )
            for line in result.stdout.split('\n'):
                if model_name in line:
                    # Parse size from output (e.g., "1.4 GB")
                    parts = line.split()
                    for i, part in enumerate(parts):
                        if 'GB' in part:
                            size_gb = float(parts[i-1])
                            return size_gb * 1024
                        elif 'MB' in part:
                            return float(parts[i-1])
        except Exception as e:
            print(f"Warning: Could not get model size: {e}")
        return None

    def load_model(self, model_name: str, wait_time: int = 5) -> bool:
        """Load model into Ollama and wait for it to be ready"""
        try:
            # Trigger model load with a simple request
            response = requests.post(
                f"{self.api_base}/api/generate",
                json={
                    "model": model_name,
                    "prompt": "Hello",
                    "stream": False,
                    "options": {"num_predict": 1}
                },
                timeout=60
            )
            if response.status_code == 200:
                time.sleep(wait_time)  # Wait for model to fully load
                return True
        except Exception as e:
            print(f"Error loading model {model_name}: {e}")
        return False

    def measure_generation(
        self,
        model_name: str,
        prompt: str,
        max_tokens: int = 128,
        num_runs: int = 3
    ) -> Dict[str, float]:
        """Measure TTFT and decode speed"""

        ttfts = []
        decode_speeds = []
        e2e_latencies = []

        for run in range(num_runs):
            try:
                start_time = time.time()
                first_token_time = None
                output_tokens = 0

                response = requests.post(
                    f"{self.api_base}/api/generate",
                    json={
                        "model": model_name,
                        "prompt": prompt,
                        "stream": True,
                        "options": {
                            "num_predict": max_tokens,
                            "temperature": 0,  # Greedy for reproducibility
                            "seed": 42,
                            "top_k": 1
                        }
                    },
                    stream=True,
                    timeout=120
                )

                for line in response.iter_lines():
                    if line:
                        data = json.loads(line)
                        # Handle both 'response' and 'thinking' fields (Qwen3 uses thinking mode)
                        token_content = data.get('response', '') or data.get('thinking', '')

                        if first_token_time is None and token_content:
                            first_token_time = time.time()

                        if token_content:
                            output_tokens += 1

                        if data.get('done', False):
                            break

                end_time = time.time()

                if first_token_time is not None:
                    ttft = first_token_time - start_time
                    ttfts.append(ttft)

                    e2e = end_time - start_time
                    e2e_latencies.append(e2e)

                    decode_time = end_time - first_token_time
                    if decode_time > 0 and output_tokens > 1:
                        decode_speed = (output_tokens - 1) / decode_time
                        decode_speeds.append(decode_speed)

                # Small delay between runs
                time.sleep(2)

            except Exception as e:
                print(f"Error in run {run + 1}: {e}")
                continue

        return {
            "ttft_mean": statistics.mean(ttfts) if ttfts else 0,
            "ttft_stdev": statistics.stdev(ttfts) if len(ttfts) > 1 else 0,
            "decode_tps_mean": statistics.mean(decode_speeds) if decode_speeds else 0,
            "decode_tps_stdev": statistics.stdev(decode_speeds) if len(decode_speeds) > 1 else 0,
            "e2e_mean": statistics.mean(e2e_latencies) if e2e_latencies else 0,
            "num_successful_runs": len(ttfts)
        }

    def benchmark_model(
        self,
        model_name: str,
        test_prompt: str = "Explain the concept of quantization in neural networks in 100 words."
    ) -> Dict:
        """Run complete benchmark for a model"""

        print(f"\n{'='*60}")
        print(f"Benchmarking: {model_name}")
        print(f"{'='*60}")

        # Get baseline memory
        baseline_gpu = self.get_gpu_memory()
        baseline_ram = self.get_system_memory()

        # Load model
        print("Loading model...")
        if not self.load_model(model_name):
            print(f"Failed to load {model_name}")
            return None

        # Get memory after load
        loaded_gpu = self.get_gpu_memory()
        loaded_ram = self.get_system_memory()

        # Get model file size
        file_size = self.get_model_file_size(model_name)

        # Measure generation performance
        print("Measuring generation performance (3 runs)...")
        perf_metrics = self.measure_generation(model_name, test_prompt)

        results = {
            "model": model_name,
            "timestamp": datetime.now().isoformat(),
            "file_size_mb": file_size,
            "vram_baseline_mb": baseline_gpu["used_mb"],
            "vram_loaded_mb": loaded_gpu["used_mb"],
            "vram_delta_mb": loaded_gpu["used_mb"] - baseline_gpu["used_mb"],
            "ram_baseline_mb": baseline_ram["used_mb"],
            "ram_loaded_mb": loaded_ram["used_mb"],
            "ram_delta_mb": loaded_ram["used_mb"] - baseline_ram["used_mb"],
            **perf_metrics
        }

        print(f"\nResults:")
        print(f"  File size: {file_size:.1f} MB")
        print(f"  VRAM delta: {results['vram_delta_mb']:.1f} MB")
        print(f"  TTFT: {results['ttft_mean']:.3f}s (±{results['ttft_stdev']:.3f}s)")
        print(f"  Decode: {results['decode_tps_mean']:.1f} tokens/s (±{results['decode_tps_stdev']:.1f})")

        return results

    def save_results(self, results: List[Dict], filename: str = "quantization_comparison.csv"):
        """Save results to CSV"""
        output_path = self.output_dir / filename

        if not results:
            print("No results to save")
            return

        fieldnames = results[0].keys()

        with open(output_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

        print(f"\n✓ Results saved to: {output_path}")


def main():
    """Main benchmark execution"""

    benchmark = QuantizationBenchmark(
        output_dir=Path("/home/shreyash/projects/llm-infra-lab/benchmarks")
    )

    # Models to benchmark - all quantization variants
    models_to_test = [
        "qwen3:1.7b",        # Q4_K_M (base model from Ollama)
        "qwen3-q5km:1.7b",   # Q5_K_M (custom quantization)
        "qwen3-q6k:1.7b",    # Q6_K (custom quantization)
    ]

    results = []

    print("="*60)
    print("Week 4 Lab 4A: Quantization Comparison Benchmark")
    print("="*60)
    print(f"Testing {len(models_to_test)} model(s)")
    print(f"Output: {benchmark.output_dir}")
    print()

    for model in models_to_test:
        result = benchmark.benchmark_model(model)
        if result:
            results.append(result)

    # Save results
    if results:
        benchmark.save_results(results)

        print("\n" + "="*60)
        print("Summary")
        print("="*60)
        for r in results:
            print(f"\n{r['model']}:")
            print(f"  Size: {r['file_size_mb']:.0f} MB")
            print(f"  VRAM: {r['vram_delta_mb']:.0f} MB")
            print(f"  TTFT: {r['ttft_mean']:.3f}s")
            print(f"  Decode: {r['decode_tps_mean']:.1f} tok/s")


if __name__ == "__main__":
    main()
