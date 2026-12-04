#!/usr/bin/env python3
"""
Model Evaluation CLI & Comparison Runner for MedReport AI.
Executes base-versus-finetuned model comparison and prints comparative benchmark table.
"""

import sys
import json
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="MedReport AI Evaluation Runner")
    parser.add_argument("--mode", choices=["base", "finetuned", "compare"], default="compare", help="Evaluation mode")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    metrics_dir = base_dir / "artifacts" / "metrics"

    base_eval_path = metrics_dir / "base_model_evaluation.json"
    ft_eval_path = metrics_dir / "finetuned_model_evaluation.json"

    if args.mode in ["base", "compare"] and not base_eval_path.exists():
        print("[•] Running Base Model Evaluation...")
        from ai.llm.evaluation.evaluate_base import main as run_base
        try:
            run_base()
        except Exception as e:
            print(f"[!] Base evaluation halted: {e}")

    if args.mode in ["finetuned", "compare"] and not ft_eval_path.exists():
        print("[•] Checking for Fine-Tuned Model...")
        adapter_path = base_dir / "artifacts" / "checkpoints" / "medreport-qwen3-4b" / "final_adapter"
        if adapter_path.exists():
            from ai.llm.evaluation.evaluate_finetuned import main as run_ft
            try:
                run_ft()
            except Exception as e:
                print(f"[!] Fine-tuned evaluation halted: {e}")
        else:
            print("[!] Notice: No fine-tuned adapter found yet. Complete training on Colab first.")

    # Comparative table if both exist
    if base_eval_path.exists() and ft_eval_path.exists():
        with open(base_eval_path, "r", encoding="utf-8") as f:
            base_data = json.load(f)["metrics"]
        with open(ft_eval_path, "r", encoding="utf-8") as f:
            ft_data = json.load(f)["metrics"]

        print("\n" + "=" * 70)
        print(" MedReport AI — Comparative Clinical Benchmarks (Base vs Fine-Tuned)")
        print("=" * 70)
        print(f"{'Metric':<32} | {'Base Model':<16} | {'Fine-Tuned Adapter':<16}")
        print("-" * 70)
        for k in ["json_validity_rate", "field_completeness_rate", "evidence_grounding_rate", "hallucination_rate", "uncertainty_compliance_rate"]:
            label = k.replace("_", " ").title()
            b_val = f"{base_data.get(k, 0.0) * 100:.1f}%"
            ft_val = f"{ft_data.get(k, 0.0) * 100:.1f}%"
            print(f"{label:<32} | {b_val:<16} | {ft_val:<16}")
        print("=" * 70)

if __name__ == "__main__":
    main()

