#!/usr/bin/env python3
"""
Lab 4B: Quantization Damage Measurement Script
Week 4 - Quantization Deep Dive

This script measures quality degradation across different quantizations by:
1. Running 50 test prompts through each quantization
2. Using greedy decoding (temp=0, fixed seed) for reproducibility
3. Comparing outputs against a reference model
4. Computing structured output validity rates
5. Calculating quality scores with confidence intervals

Metrics:
- top1_agreement_rate: Token-level agreement with reference
- json_valid_rate: Percentage of valid JSON outputs
- structured_output_valid_rate: Percentage of valid structured outputs
- task_quality_score: Human-like quality assessment
- quality_ci_low / quality_ci_high: 95% confidence intervals
"""

import json
import requests
import statistics
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import csv

class DamageMeasurement:
    def __init__(self, prompts_file: Path, output_dir: Path, reference_model: str = "qwen3-q6k:1.7b"):
        self.prompts_file = prompts_file
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reference_model = reference_model
        self.api_base = "http://localhost:11434"

        # Load prompts
        with open(prompts_file) as f:
            self.prompts = json.load(f)

        # Storage for outputs
        self.reference_outputs = {}
        self.model_outputs = {}

    def generate_text(self, model: str, prompt: str, max_tokens: int = 256) -> str:
        """Generate text with greedy decoding for reproducibility"""
        try:
            response = requests.post(
                f"{self.api_base}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "num_predict": max_tokens,
                        "temperature": 0,  # Greedy decoding
                        "seed": 42,
                        "top_k": 1,
                        "top_p": 1.0
                    }
                },
                timeout=60
            )

            if response.status_code == 200:
                data = response.json()
                return data.get('response', '') or data.get('thinking', '')
            else:
                print(f"Error: {response.status_code}")
                return ""

        except Exception as e:
            print(f"Generation error: {e}")
            return ""

    def collect_reference_outputs(self):
        """Collect outputs from reference model (Q6_K - highest quality)"""
        print(f"\n{'='*60}")
        print(f"Collecting reference outputs from: {self.reference_model}")
        print(f"{'='*60}")

        all_prompts = []
        for category in self.prompts.values():
            all_prompts.extend(category)

        for i, item in enumerate(all_prompts, 1):
            prompt_id = item['id']
            prompt = item['prompt']

            print(f"[{i}/{len(all_prompts)}] {prompt_id}", end=" ... ")

            output = self.generate_text(self.reference_model, prompt)
            self.reference_outputs[prompt_id] = {
                'prompt': prompt,
                'output': output,
                'category': item['category']
            }

            print("✓")

        print(f"\n✓ Collected {len(self.reference_outputs)} reference outputs")

    def collect_model_outputs(self, model: str):
        """Collect outputs from a test model"""
        print(f"\n{'='*60}")
        print(f"Collecting outputs from: {model}")
        print(f"{'='*60}")

        outputs = {}
        all_prompts = []
        for category in self.prompts.values():
            all_prompts.extend(category)

        for i, item in enumerate(all_prompts, 1):
            prompt_id = item['id']
            prompt = item['prompt']

            print(f"[{i}/{len(all_prompts)}] {prompt_id}", end=" ... ")

            output = self.generate_text(model, prompt)
            outputs[prompt_id] = {
                'prompt': prompt,
                'output': output,
                'category': item['category']
            }

            print("✓")

        print(f"\n✓ Collected {len(outputs)} outputs")
        return outputs

    def compute_token_agreement(self, text1: str, text2: str) -> float:
        """Compute token-level agreement between two texts"""
        # Simple whitespace tokenization
        tokens1 = text1.lower().split()
        tokens2 = text2.lower().split()

        if not tokens1 or not tokens2:
            return 0.0

        # Compute agreement on overlapping positions
        min_len = min(len(tokens1), len(tokens2))
        if min_len == 0:
            return 0.0

        matches = sum(1 for i in range(min_len) if tokens1[i] == tokens2[i])
        return matches / min_len

    def is_valid_json(self, text: str) -> bool:
        """Check if text contains valid JSON"""
        # Try to find JSON in the text
        json_pattern = r'\{[^{}]*\}|\[[^\[\]]*\]'
        matches = re.findall(json_pattern, text, re.DOTALL)

        for match in matches:
            try:
                json.loads(match)
                return True
            except:
                continue

        return False

    def is_structured_valid(self, text: str, category: str) -> bool:
        """Check if structured output is valid based on category"""
        if category == 'json':
            return self.is_valid_json(text)
        elif category == 'structured':
            # Check for common structured formats
            has_list = bool(re.search(r'^\d+\.|\-|\*', text, re.MULTILINE))
            has_table = '|' in text or 'Name' in text and 'Age' in text
            has_html = '<' in text and '>' in text
            has_code = bool(re.search(r'(def|function|SELECT|FROM|\{|\})', text))
            return any([has_list, has_table, has_html, has_code])
        elif category == 'code':
            # Check for code-like patterns
            return bool(re.search(r'(def|function|SELECT|import|for|if|return)', text))
        else:
            return True  # Chat and reasoning don't have strict structure

    def assess_quality(self, output: str, reference: str, category: str) -> int:
        """Assess quality on a 0-3 scale"""
        # 0 = broken, 1 = poor, 2 = acceptable, 3 = good

        if not output or len(output.strip()) < 5:
            return 0  # Empty or trivial output

        token_agreement = self.compute_token_agreement(output, reference)

        if category in ['json', 'structured', 'code']:
            if not self.is_structured_valid(output, category):
                return 0  # Broken structure
            elif token_agreement < 0.3:
                return 1  # Poor quality
            elif token_agreement < 0.6:
                return 2  # Acceptable
            else:
                return 3  # Good
        else:
            # For chat and reasoning
            if len(output) < len(reference) * 0.3:
                return 1  # Too short
            elif token_agreement < 0.4:
                return 1  # Poor agreement
            elif token_agreement < 0.7:
                return 2  # Acceptable
            else:
                return 3  # Good

    def compute_confidence_interval(self, scores: List[int]) -> Tuple[float, float]:
        """Compute 95% confidence interval for quality scores"""
        if len(scores) < 2:
            mean = scores[0] if scores else 0
            return mean, mean

        mean = statistics.mean(scores)
        stdev = statistics.stdev(scores)
        n = len(scores)

        # 95% CI using t-distribution approximation (z=1.96 for large n)
        margin = 1.96 * (stdev / (n ** 0.5))

        return max(0, mean - margin), min(3, mean + margin)

    def analyze_model(self, model: str, outputs: Dict) -> Dict:
        """Analyze a model's outputs against reference"""
        print(f"\n{'='*60}")
        print(f"Analyzing: {model}")
        print(f"{'='*60}")

        token_agreements = []
        json_valid_count = 0
        json_total = 0
        structured_valid_count = 0
        structured_total = 0
        quality_scores = []

        for prompt_id, ref_data in self.reference_outputs.items():
            if prompt_id not in outputs:
                continue

            ref_output = ref_data['output']
            test_output = outputs[prompt_id]['output']
            category = ref_data['category']

            # Token agreement
            agreement = self.compute_token_agreement(test_output, ref_output)
            token_agreements.append(agreement)

            # JSON validity
            if category == 'json':
                json_total += 1
                if self.is_valid_json(test_output):
                    json_valid_count += 1

            # Structured validity
            if category in ['json', 'structured', 'code']:
                structured_total += 1
                if self.is_structured_valid(test_output, category):
                    structured_valid_count += 1

            # Quality score
            score = self.assess_quality(test_output, ref_output, category)
            quality_scores.append(score)

        # Compute metrics
        top1_agreement = statistics.mean(token_agreements) if token_agreements else 0
        json_valid_rate = json_valid_count / json_total if json_total > 0 else 1.0
        structured_valid_rate = structured_valid_count / structured_total if structured_total > 0 else 1.0
        quality_mean = statistics.mean(quality_scores) if quality_scores else 0
        quality_ci_low, quality_ci_high = self.compute_confidence_interval(quality_scores)

        results = {
            'model': model,
            'timestamp': datetime.now().isoformat(),
            'top1_agreement_rate': top1_agreement,
            'json_valid_rate': json_valid_rate,
            'structured_output_valid_rate': structured_valid_rate,
            'task_quality_score': quality_mean,
            'quality_ci_low': quality_ci_low,
            'quality_ci_high': quality_ci_high,
            'num_samples': len(quality_scores)
        }

        print(f"\nResults:")
        print(f"  Token Agreement: {top1_agreement:.1%}")
        print(f"  JSON Valid Rate: {json_valid_rate:.1%}")
        print(f"  Structured Valid Rate: {structured_valid_rate:.1%}")
        print(f"  Quality Score: {quality_mean:.2f}/3.0 (CI: {quality_ci_low:.2f}-{quality_ci_high:.2f})")

        return results

    def save_results(self, results: List[Dict], filename: str = "quantization_damage.csv"):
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
    """Main execution"""

    prompts_file = Path("/home/shreyash/projects/llm-infra-lab/configs/eval_prompts.json")
    output_dir = Path("/home/shreyash/projects/llm-infra-lab/benchmarks")

    # Models to test
    models_to_test = [
        "qwen3:1.7b",        # Q4_K_M
        "qwen3-q5km:1.7b",   # Q5_K_M
        "qwen3-q6k:1.7b",    # Q6_K (reference)
    ]

    print("="*60)
    print("Week 4 Lab 4B: Quantization Damage Measurement")
    print("="*60)
    print(f"Evaluation prompts: {prompts_file}")
    print(f"Reference model: qwen3-q6k:1.7b (Q6_K)")
    print(f"Test models: {len(models_to_test)}")
    print()

    damage = DamageMeasurement(prompts_file, output_dir)

    # Step 1: Collect reference outputs
    damage.collect_reference_outputs()

    # Step 2: Test each model
    results = []

    for model in models_to_test:
        outputs = damage.collect_model_outputs(model)
        damage.model_outputs[model] = outputs

        analysis = damage.analyze_model(model, outputs)
        results.append(analysis)

    # Step 3: Save results
    damage.save_results(results)

    # Summary
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    for r in results:
        print(f"\n{r['model']}:")
        print(f"  Token Agreement: {r['top1_agreement_rate']:.1%}")
        print(f"  JSON Valid: {r['json_valid_rate']:.1%}")
        print(f"  Structured Valid: {r['structured_output_valid_rate']:.1%}")
        print(f"  Quality: {r['task_quality_score']:.2f}/3.0")


if __name__ == "__main__":
    main()
