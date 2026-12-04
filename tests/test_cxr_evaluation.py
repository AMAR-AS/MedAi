"""
Test Suite for Chest X-Ray AI Model, Grad-CAM Attribution, and Evaluation Pipeline
"""

import pytest
import numpy as np
from pathlib import Path
from ai.chest_xray.inference.pipeline import ChestXRayInferenceService
from ai.chest_xray.evaluation.evaluator import ChestXRayEvaluator

def test_cxr_real_model_inference():
    service = ChestXRayInferenceService.get_instance()
    sample_path = Path("demo_data/cases/case_01_pneumonia/chest_xray.png")
    assert sample_path.exists(), "Sample CXR fixture must exist"

    with open(sample_path, "rb") as f:
        res = service.analyze(f.read())

    assert "model_name" in res
    assert "DenseNet" in res["model_name"]
    assert "findings" in res
    assert len(res["findings"]) > 0
    assert "heatmap_base64" in res
    assert res["heatmap_base64"].startswith("data:image/png;base64,")

    # Verify Grad-CAM target and coverage
    metrics = res.get("metrics", {})
    assert "gradcam_target_class" in metrics
    assert "estimated_opacity_coverage_pct" in metrics
    assert isinstance(metrics["estimated_opacity_coverage_pct"], float)

def test_cxr_evaluation_pipeline():
    service = ChestXRayInferenceService.get_instance()
    evaluator = ChestXRayEvaluator(service, output_dir="reports")

    # Prefer authentic NIH ChestX-ray14 images from downloaded benchmark, fallback to manual test pack
    sample1 = Path("datasets/real/chest_xray/NIH_ChestXray14/00000001_000.png")
    sample2 = Path("datasets/real/chest_xray/NIH_ChestXray14/00000089_000.png")
    if not sample1.exists():
        sample1 = Path("manual_testing_pack/data/01_cxr_cardiomegaly_nih_00000001.png")
        sample2 = Path("manual_testing_pack/data/04_cxr_emphysema_nih_00000001_001.png")
    
    if not sample1.exists():
        pytest.skip("Authentic CXR benchmark samples not downloaded. Run `python scripts/acquire_authentic_datasets.py`.")

    eval_samples = [
        {
            "image_path": str(sample1),
            "ground_truth": {"Cardiomegaly": 1, "Pneumonia": 0, "Infiltration": 0}
        },
        {
            "image_path": str(sample2),
            "ground_truth": {"Infiltration": 1, "Pneumonia": 0, "Cardiomegaly": 0}
        }
    ]

    report = evaluator.evaluate_dataset(eval_samples)
    assert "macro_metrics" in report
    assert "per_class_metrics" in report
    assert report["total_evaluated_samples"] >= 2
    assert Path("reports/chest_xray_evaluation_report.json").exists()

def test_cxr_authentic_nih_metadata_and_taxonomy():
    import pandas as pd
    csv_path = Path("datasets/real/chest_xray/NIH_ChestXray14/Data_Entry_2017_v2020.csv")
    if not csv_path.exists():
        pytest.skip("NIH ChestX-ray14 official metadata CSV not downloaded. Run `python scripts/acquire_authentic_datasets.py`.")

    df = pd.read_csv(csv_path, nrows=50)
    assert len(df) == 50
    assert "Finding Labels" in df.columns
    assert "Patient ID" in df.columns

    service = ChestXRayInferenceService.get_instance()
    # Ensure all primary NIH findings are supported by the model
    nih_14_pathologies = [
        "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
        "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
        "Emphysema", "Fibrosis"
    ]
    for path_name in nih_14_pathologies:
        assert path_name in service.pathologies, f"Model must support NIH finding {path_name}"


