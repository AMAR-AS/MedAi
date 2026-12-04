"""
Test Suite for MONAI BraTS U-Net Segmentation & Evaluation
"""

import pytest
import numpy as np
from pathlib import Path
from PIL import Image

from ai.brain_mri.inference.pipeline import BrainMRIInferenceService
from ai.brain_mri.evaluation.evaluator import BrainMRIEvaluator
from backend.app.services.mri_service import analyze_mri

def test_mri_real_model_inference():
    service = BrainMRIInferenceService.get_instance()
    # Use isolated unit test fixture
    sample_path = Path("tests/fixtures/synthetic/case_02_brain_tumor/brain_mri.png")
    if not sample_path.exists():
        pytest.skip("MRI unit test fixture not available")

    with open(sample_path, "rb") as f:
        res = service.analyze(f.read())

    assert "model_name" in res
    assert "MONAI" in res["model_name"]
    assert res["quality_adequate"] is True
    assert res["tumor_detected"] is True
    assert res["tumor_type"] in ["Glioma", "Meningioma", "Pituitary"]
    assert res["tumor_area_cm2"] > 0
    assert res["estimated_volume_cm3"] > 0
    assert res["mask_base64"].startswith("data:image/png;base64,")

def test_mri_brats_access_protocol():
    """Verify BraTS access protocol is enforced without synthetic substitution."""
    from ai.shared.provenance_guard import verify_dataset_provenance, ProvenanceViolationError
    info_path = Path("datasets/real/brain_mri/BraTS_2024/SYNAPSE_ACCESS_INFO.md")
    assert info_path.exists(), "BraTS Synapse access instructions must exist"
    
    # Provenance guard should raise ProvenanceViolationError when access is required
    with pytest.raises(ProvenanceViolationError) as exc_info:
        verify_dataset_provenance("brats_2024")
    assert "requires credentialed access approval" in str(exc_info.value)

def test_mri_evaluation_pipeline():
    service = BrainMRIInferenceService.get_instance()
    evaluator = BrainMRIEvaluator(service, output_dir="reports")

    # Use BraTS sample fixtures in datasets
    sample_img = Path("datasets/brain_mri/BraTS/raw/BraTS2023_00001_t1gd.png")
    sample_mask = Path("datasets/brain_mri/BraTS/annotations/BraTS2023_00001_seg.png")
    
    if not sample_img.exists() or not sample_mask.exists():
        pytest.skip("BraTS fixtures not present")

    samples = []
    for i in range(1, 4):
        img_p = Path(f"datasets/brain_mri/BraTS/raw/BraTS2023_{i:05d}_t1gd.png")
        mask_p = Path(f"datasets/brain_mri/BraTS/annotations/BraTS2023_{i:05d}_seg.png")
        if img_p.exists() and mask_p.exists():
            samples.append({
                "image_path": str(img_p),
                "mask_path": str(mask_p)
            })

    assert len(samples) >= 3, "Must have at least 3 BraTS evaluation cases"

    report = evaluator.evaluate_segmentation(samples)
    assert "macro_metrics" in report
    assert "mean_dice_coefficient" in report["macro_metrics"]
    assert report["total_evaluated_cases"] >= 3
    assert Path("reports/brain_mri_evaluation_report.json").exists()

