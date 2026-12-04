#!/usr/bin/env python3
"""
Fine-Tuned Model Clinical Evaluation Suite for MedReport AI.
Runs fine-tuned Qwen3-4B + MedReport LoRA adapter against test_cases.jsonl.
Compares performance directly against pre-tuning baseline metrics.
"""

import sys
import json
from pathlib import Path
from datetime import datetime, timezone

from ai.llm.inference.generate_report import generate_preliminary_report
from ai.llm.evaluation.evaluation_metrics import evaluate_single_prediction, calculate_aggregate_metrics

def main():
    base_dir = Path(__file__).resolve().parent.parent
    test_cases_file = base_dir / "evaluation" / "test_cases.jsonl"
    adapter_dir = base_dir / "artifacts" / "checkpoints" / "medreport-qwen3-4b" / "final_adapter"
    results_dir = base_dir / "artifacts" / "metrics"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print(" MedReport AI — Fine-Tuned Model Evaluation Suite")
    print("=" * 65)

    if not adapter_dir.exists():
        print(f"[!] Fine-tuned adapter not found at: {adapter_dir}")
        print("    Run QLoRA training first before running fine-tuned evaluation.")
        sys.exit(1)

    eval_records = []
    case_results = []

    with open(test_cases_file, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if not line_str:
                continue
            case = json.loads(line_str)
            case_id = case.get("id")
            name = case.get("name")
            inp = case.get("input")

            print(f"• Evaluating [{case_id}] {name}...")
            pred = generate_preliminary_report(inp, adapter_path=str(adapter_dir))
            eval_res = evaluate_single_prediction(pred, {}, inp)
            eval_records.append(eval_res)

            case_results.append({
                "case_id": case_id,
                "name": name,
                "input": inp,
                "prediction": pred,
                "evaluation": eval_res
            })

    metrics = calculate_aggregate_metrics(eval_records)
    metrics["model_evaluated"] = "Qwen/Qwen3-4B + MedReport LoRA Adapter (v1.0)"
    metrics["timestamp"] = datetime.now(timezone.utc).isoformat()

    out_file = results_dir / "finetuned_model_evaluation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "cases": case_results}, f, indent=2)

    print("\n" + "=" * 65)
    print("• Fine-Tuned Model Evaluation Summary:")
    print(f"  - Total Test Cases:          {metrics['total_evaluated']}")
    print(f"  - JSON Validity Rate:        {metrics['json_validity_rate'] * 100}%")
    print(f"  - Field Completeness:        {metrics['field_completeness_rate'] * 100}%")
    print(f"  - Evidence Grounding Rate:   {metrics['evidence_grounding_rate'] * 100}%")
    print(f"  - Hallucination Rate:        {metrics['hallucination_rate'] * 100}%")
    print(f"  - Uncertainty Compliance:    {metrics['uncertainty_compliance_rate'] * 100}%")
    print(f"✓ Results saved to: {out_file}")
    print("=" * 65)

if __name__ == "__main__":
    main()

