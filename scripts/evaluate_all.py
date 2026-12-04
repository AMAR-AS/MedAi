#!/usr/bin/env python3
"""
Held-out / package metrics for CI.
Runs CXR, MRI, ECG, Lab on fixed assets under manual_testing_pack + demo_data.
"""
from __future__ import annotations
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def eval_cxr():
    from ai.chest_xray.inference.pipeline import ChestXRayInferenceService
    svc = ChestXRayInferenceService.get_instance()
    path = ROOT / "manual_testing_pack/data/01_cxr_cardiomegaly_nih_00000001.png"
    r = svc.analyze(path.read_bytes())
    top = r.get("top_finding") or {}
    return {
        "ok": True,
        "top_label": top.get("label"),
        "top_prob": top.get("probability"),
        "expected_contains": "Cardiomegaly",
        "pass": "cardio" in str(top.get("label", "")).lower(),
        "model": r.get("model_name"),
    }


def eval_mri():
    from ai.brain_mri.inference.pipeline import BrainMRIInferenceService
    BrainMRIInferenceService._instance = None
    svc = BrainMRIInferenceService.get_instance()
    path = ROOT / "demo_data/cases/case_02_brain_tumor/brain_mri.png"
    r = svc.analyze(path.read_bytes())
    return {
        "ok": True,
        "tumor_detected": r.get("tumor_detected"),
        "inference_mode": r.get("inference_mode"),
        "brats_weights_loaded": r.get("brats_weights_loaded"),
        "pass": bool(r.get("brats_weights_loaded")) or r.get("inference_mode") == "brats_segresnet",
        "model": r.get("model_name"),
    }


def eval_ecg():
    from ai.ecg.inference.pipeline import ECGInferenceService
    svc = ECGInferenceService.get_instance()
    path = ROOT / "manual_testing_pack/data/06_ecg_normal_ptbxl_06000.csv"
    r = svc.analyze(path.read_bytes())
    return {
        "ok": True,
        "rhythm": r.get("rhythm_classification"),
        "hr": r.get("heart_rate_bpm"),
        "quality_adequate": r.get("quality_adequate"),
        "pass": r.get("quality_adequate") is not False and r.get("heart_rate_bpm", 0) > 0,
        "model": r.get("model_name"),
    }


def eval_lab():
    from ai.laboratory.service import LaboratoryAnalysisService
    svc = LaboratoryAnalysisService.get_instance()
    path = ROOT / "manual_testing_pack/data/11_lab_mimic_subject_10000032.csv"
    r = svc.analyze_report(path.read_bytes(), filename=path.name)
    n = r.get("total_tests") or len(r.get("tests") or [])
    return {
        "ok": True,
        "total_tests": n,
        "abnormal_count": r.get("abnormal_count"),
        "pass": n > 0,
        "model": r.get("model_name"),
    }


def main():
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "modalities": {},
        "all_pass": True,
    }
    for name, fn in [("cxr", eval_cxr), ("mri", eval_mri), ("ecg", eval_ecg), ("lab", eval_lab)]:
        try:
            report["modalities"][name] = fn()
        except Exception as e:
            report["modalities"][name] = {"ok": False, "pass": False, "error": str(e), "trace": traceback.format_exc()[-500:]}
        if not report["modalities"][name].get("pass"):
            report["all_pass"] = False

    out = ROOT / "reports" / "held_out_metrics_ci.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"all_pass": report["all_pass"], "modalities": {k: v.get("pass") for k, v in report["modalities"].items()}}, indent=2))
    print("Wrote", out)
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
