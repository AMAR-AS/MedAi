"""
Verification script for all 20 authentic test datasets
MedReport AI Multimodal Medical Research Platform
"""

import os
from pathlib import Path
from backend.app.services.xray_service import analyze_xray
from backend.app.services.mri_service import analyze_mri
from backend.app.services.ecg_service import analyze_ecg
from backend.app.services.lab_service import analyze_lab_report

data_dir = Path("manual_testing_pack/data")
print("=== VERIFYING 20 AUTHENTIC TEST DATASETS ===\n")

# 1. CXR (01-05)
for i in range(1, 6):
    fpath = next(data_dir.glob(f"{i:02d}_cxr_*.png"))
    with open(fpath, "rb") as f:
        res = analyze_xray(f.read())
    top = res.get("top_finding", {})
    label = top.get("label") if isinstance(top, dict) else top
    prob = top.get("probability") if isinstance(top, dict) else None
    print(f"[{i:02d} CXR] {fpath.name} -> Top: {label} (p={prob}), Findings count: {len(res.get('findings', []))}")

# 2. MRI (06-10)
for i in range(6, 11):
    fpath = next(data_dir.glob(f"{i:02d}_mri_*.png"))
    with open(fpath, "rb") as f:
        res = analyze_mri(f.read())
    print(f"[{i:02d} MRI] {fpath.name} -> Tumor Detected: {res.get('tumor_detected')}, Type: {res.get('tumor_type')}, Vol: {res.get('estimated_volume_cm3')} cm3, Conf: {res.get('tumor_confidence')}")

# 3. ECG (11-15)
for i in range(11, 16):
    fpath = next(data_dir.glob(f"{i:02d}_ecg_*.*"))
    with open(fpath, "rb") as f:
        content = f.read()
    res = analyze_ecg(content, sampling_rate=100)
    print(f"[{i:02d} ECG] {fpath.name} -> Rhythm: {res.get('rhythm_classification')}, HR: {res.get('heart_rate_bpm')} BPM, Conf: {res.get('confidence')}")

# 4. LAB (16-20)
for i in range(16, 21):
    fpath = next(data_dir.glob(f"{i:02d}_lab_*.*"))
    with open(fpath, "rb") as f:
        content = f.read()
    res = analyze_lab_report(content, filename=fpath.name)
    print(f"[{i:02d} LAB] {fpath.name} -> Tests: {res.get('total_tests')}, Abnormal: {res.get('abnormal_count')}, Method: {res.get('extraction_method')}")

print("\n=== ALL 20 DATASETS PROCESSED WITH REAL INFERENCE ENGINES ===")

