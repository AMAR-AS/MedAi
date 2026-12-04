"""
Automated Robustness, Error Handling, and Patient Leakage Validation Tests
Tests corrupted inputs, out-of-distribution data, size limits, and patient-level splitting.
"""

import io
import pytest
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from backend.app.main import app
from ai.chest_xray.inference.pipeline import ChestXRayInferenceService
from ai.brain_mri.inference.pipeline import BrainMRIInferenceService
from ai.ecg.inference.pipeline import ECGInferenceService
from ai.laboratory.service import LaboratoryAnalysisService
from ai.shared.splitting import patient_level_split, verify_zero_data_leakage

client = TestClient(app)

def test_cxr_robustness_corrupted_bytes():
    """Verifies CXR inference returns structured error metrics when passed unreadable bytes."""
    service = ChestXRayInferenceService.get_instance()
    corrupt_bytes = b"CORRUPTED_NOT_AN_IMAGE_HEADER_DATA_12345"
    result = service.analyze(corrupt_bytes)
    
    assert result["quality_adequate"] is False
    assert result["uncertainty_flag"] is True
    assert "error" in result
    assert "Failed to decode" in result["error"]
    assert result["top_finding"]["label"] == "Unreadable Image"

def test_cxr_robustness_low_resolution():
    """Verifies CXR service detects low resolution and flags uncertainty."""
    service = ChestXRayInferenceService.get_instance()
    # Create 32x32 tiny image
    tiny_img = Image.fromarray((np.random.rand(32, 32) * 255).astype(np.uint8), mode="L")
    buf = io.BytesIO()
    tiny_img.save(buf, format="PNG")
    
    result = service.analyze(buf.getvalue())
    assert result["uncertainty_flag"] is True
    assert result["quality_adequate"] is False
    assert "Low resolution input" in result.get("quality_warning", "")

def test_ecg_robustness_nan_and_inf_handling():
    """Verifies ECG service cleanly handles signals contaminated with NaNs or Infs."""
    service = ECGInferenceService.get_instance()
    # 1250 samples with NaNs and Infs
    corrupt_signal = np.sin(np.linspace(0, 10 * np.pi, 1250))
    corrupt_signal[100:110] = np.nan
    corrupt_signal[200:205] = np.inf
    corrupt_signal[300:305] = -np.inf
    
    result = service.analyze(corrupt_signal)
    assert "rhythm_classification" in result
    assert isinstance(result["heart_rate_bpm"], (int, float))
    assert not np.isnan(result["heart_rate_bpm"])

def test_ecg_robustness_insufficient_samples():
    """Verifies ECG service flags recordings under 1.0 second."""
    service = ECGInferenceService.get_instance()
    short_signal = np.array([0.1, 0.2, 0.3, 0.4, 0.5])  # only 5 samples
    result = service.analyze(short_signal, sampling_rate=250)
    
    assert result["uncertainty_flag"] is True
    assert result["quality_adequate"] is False
    assert "too short" in result["error"].lower()

def test_mri_robustness_corrupted_file():
    """Verifies Brain MRI service cleanly catches corrupt files."""
    service = BrainMRIInferenceService.get_instance()
    corrupt_bytes = b"NOT_A_NIFTI_OR_DICOM_BINARY_DATA"
    result = service.analyze(corrupt_bytes)
    
    assert result["quality_adequate"] is False
    assert result["uncertainty_flag"] is True
    assert result["tumor_detected"] is False
    assert "error" in result

def test_lab_robustness_empty_document():
    """Verifies Laboratory OCR flags empty or non-text document."""
    service = LaboratoryAnalysisService.get_instance()
    blank_img = Image.new("RGB", (300, 300), color=(255, 255, 255))
    buf = io.BytesIO()
    blank_img.save(buf, format="PNG")
    
    result = service.analyze_report(buf.getvalue(), filename="blank.png")
    assert result["uncertainty_flag"] is True
    assert result["quality_adequate"] is False
    assert len(result["tests"]) == 0

def test_patient_level_splitting_prevents_leakage():
    """
    Verifies that patient-level splitting guarantees zero patient overlap across
    train, validation, and test splits.
    """
    records = []
    # 30 unique patients, each having 3 studies (90 records total)
    for p_idx in range(1, 31):
        pid = f"PATIENT_{p_idx:03d}"
        for s_idx in range(1, 4):
            records.append({
                "patient_key": pid,
                "sample_id": f"{pid}_study_{s_idx}",
                "modality": "xray",
                "label": "Pneumonia" if p_idx % 2 == 0 else "Normal"
            })
            
    train, val, test = patient_level_split(records, patient_key="patient_key", train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
    
    assert len(train) + len(val) + len(test) == len(records)
    leakage_audit = verify_zero_data_leakage(train, val, test, patient_key="patient_key")
    
    assert leakage_audit["zero_leakage_verified"] is True
    assert len(leakage_audit["train_val_overlap"]) == 0
    assert len(leakage_audit["train_test_overlap"]) == 0
    assert len(leakage_audit["val_test_overlap"]) == 0

def test_api_security_rejects_executable_upload():
    """Verifies backend API blocks executable files with 400 Bad Request."""
    exam_resp = client.post("/api/examinations/", json={"patient_id": "test_patient", "clinical_indication": "Safety check"})
    assert exam_resp.status_code == 200
    exam_id = exam_resp.json()["id"]

    fake_payload = b"#!/bin/bash\necho attack"
    files = {"file": ("malicious.sh", fake_payload, "application/x-sh")}
    data = {"modality": "xray"}
    
    resp = client.post(f"/api/examinations/{exam_id}/upload-modality", data=data, files=files)
    assert resp.status_code == 400
    assert "Security alert" in resp.json()["detail"] or "Unsupported file format" in resp.json()["detail"]

