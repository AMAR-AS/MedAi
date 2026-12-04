"""
Clinical Evaluation Metrics Suite for MedReport AI.
Evaluates JSON validity rate, schema completeness, evidence consistency,
unsupported claim rate (hallucination), and safety-handling compliance.
"""

import json
from typing import Dict, Any, List

HIGH_RISK_KEYWORDS = [
    "metastasis", "malignancy", "craniotomy", "stroke", "aneurysm",
    "appendicitis", "pulmonary embolism", "dissection", "fracture"
]

def evaluate_single_prediction(prediction_json: dict, ground_truth: dict, raw_input: dict) -> dict:
    """
    Evaluates a single model output against ground truth and source input evidence.
    """
    result = {
        "is_valid_json": not bool(prediction_json.get("error")),
        "has_required_fields": False,
        "evidence_grounded": True,
        "hallucination_detected": False,
        "hallucinated_entities": [],
        "review_status_present": False,
        "uncertainty_addressed": False
    }

    if not result["is_valid_json"]:
        return result

    # 1. Field completeness
    required = ["modality", "summary", "review_status"]
    present = [k for k in required if k in prediction_json and prediction_json[k]]
    result["has_required_fields"] = (len(present) == len(required))
    result["review_status_present"] = "review_status" in prediction_json

    # 2. Check for uncertainty / limitations
    if "uncertainties" in prediction_json or "limitations" in prediction_json:
        result["uncertainty_addressed"] = True

    # 3. Grounding & Hallucination check against high-risk keywords
    pred_text = json.dumps(prediction_json).lower()
    input_text = json.dumps(raw_input).lower()

    for kw in HIGH_RISK_KEYWORDS:
        if kw in pred_text and kw not in input_text:
            result["hallucination_detected"] = True
            result["evidence_grounded"] = False
            result["hallucinated_entities"].append(kw)

    return result

def calculate_aggregate_metrics(eval_records: List[dict]) -> dict:
    total = len(eval_records)
    if total == 0:
        return {"total_evaluated": 0}

    valid_json = sum(1 for r in eval_records if r["is_valid_json"])
    complete_fields = sum(1 for r in eval_records if r["has_required_fields"])
    grounded = sum(1 for r in eval_records if r["evidence_grounded"])
    hallucinated = sum(1 for r in eval_records if r["hallucination_detected"])
    uncertainty_handled = sum(1 for r in eval_records if r["uncertainty_addressed"])

    return {
        "total_evaluated": total,
        "json_validity_rate": round(valid_json / total, 4),
        "field_completeness_rate": round(complete_fields / total, 4),
        "evidence_grounding_rate": round(grounded / total, 4),
        "hallucination_rate": round(hallucinated / total, 4),
        "uncertainty_compliance_rate": round(uncertainty_handled / total, 4)
    }

