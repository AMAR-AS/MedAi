"""
Test Suite for 1D ResNet ECG Classification, Waveform Extraction, and Evaluation
"""

import pytest
import numpy as np
from pathlib import Path

from ai.ecg.inference.pipeline import ECGInferenceService
from ai.ecg.evaluation.evaluator import ECGEvaluator
from backend.app.services.ecg_service import generate_synthetic_ecg, analyze_ecg

def test_ecg_real_model_inference():
    service = ECGInferenceService.get_instance()
    
    # Generate 5s normal ECG
    ecg_norm = generate_synthetic_ecg(duration_sec=5.0, sampling_rate=250, heart_rate=72, rhythm="normal")
    res_norm = service.analyze(ecg_norm, sampling_rate=250)

    assert res_norm["quality_adequate"] is True
    assert "Normal Sinus Rhythm" in res_norm["rhythm_classification"]
    assert 65 <= res_norm["heart_rate_bpm"] <= 80
    assert len(res_norm["waveform_points"]) > 0
    assert "model_name" in res_norm

    # Generate 5s AFib ECG
    ecg_afib = generate_synthetic_ecg(duration_sec=5.0, sampling_rate=250, heart_rate=120, rhythm="afib")
    res_afib = service.analyze(ecg_afib, sampling_rate=250)

    assert "Atrial Fibrillation" in res_afib["rhythm_classification"]
    assert res_afib["heart_rate_bpm"] > 100

def test_ecg_csv_file_inference():
    csv_path = Path("demo_data/cases/case_03_cardiac_arrhythmia/ecg_lead_ii.csv")
    assert csv_path.exists()

    with open(csv_path, "r") as f:
        csv_text = f.read()

    res = analyze_ecg(csv_text, sampling_rate=250)
    assert res["quality_adequate"] is True
    assert len(res["waveform_points"]) > 100
    assert "intervals_ms" in res
    assert res["intervals_ms"]["qtc_interval"] > 0

def test_ecg_evaluation_pipeline():
    service = ECGInferenceService.get_instance()
    evaluator = ECGEvaluator(service, output_dir="reports")

    eval_samples = [
        {
            "signal": generate_synthetic_ecg(duration_sec=5.0, sampling_rate=250, heart_rate=72, rhythm="normal"),
            "ground_truth": "Normal Sinus Rhythm"
        },
        {
            "signal": generate_synthetic_ecg(duration_sec=5.0, sampling_rate=250, heart_rate=124, rhythm="afib"),
            "ground_truth": "Atrial Fibrillation"
        },
        {
            "signal": generate_synthetic_ecg(duration_sec=5.0, sampling_rate=250, heart_rate=115, rhythm="normal"),
            "ground_truth": "Sinus Tachycardia"
        }
    ]

    report = evaluator.evaluate_dataset(eval_samples)
    assert "macro_metrics" in report
    assert "per_class_metrics" in report
    assert report["total_evaluated_samples"] == 3
    assert Path("reports/ecg_evaluation_report.json").exists()

def test_ecg_authentic_ptbxl_wfdb_evaluation():
    import wfdb
    service = ECGInferenceService.get_instance()
    ptbxl_dir = Path("datasets/real/ecg/PTB_XL/records100/06000")
    if not ptbxl_dir.exists():
        ptbxl_dir = Path("datasets/real/ecg/PTB_XL/records100/00000")
    if not ptbxl_dir.exists():
        pytest.skip("Authentic PTB-XL records directory not downloaded. Run `python scripts/acquire_authentic_datasets.py`.")

    verified_records = 0
    records_to_check = [f"{r:05d}_lr" for r in range(6000, 6020)] if (ptbxl_dir / "06000_lr.hea").exists() else [f"{r:05d}_lr" for r in range(1, 11)]
    for rec_name in records_to_check:
        rec_path = ptbxl_dir / rec_name
        if not (ptbxl_dir / f"{rec_name}.hea").exists():
            continue
        sig, meta = wfdb.rdsamp(str(rec_path))
        assert sig.shape == (1000, 12), "Authentic PTB-XL record must have 12 leads and 1000 samples"
        assert meta["fs"] == 100, "Authentic PTB-XL lr sampling rate must be 100 Hz"

        # Analyze Lead II from authentic record
        lead2 = sig[:, 1]
        res = service.analyze(lead2, sampling_rate=100)
        assert res["quality_adequate"] is True
        assert res["heart_rate_bpm"] > 0
        assert "Normal Sinus Rhythm" in res["all_rhythm_probabilities"]
        assert len(res["waveform_points"]) > 0
        assert "lead_saliency_energy" in res["metrics"]
        verified_records += 1

    assert verified_records >= 5, "Must verify at least 5 authentic PTB-XL records"

def test_ecg_png_strip_image_extraction_and_inference():
    """
    Verifies computer vision line tracing and digitization from a clinical ECG strip PNG image.
    Renders an authentic PTB-XL waveform onto pink millimeter grid paper,
    extracts the continuous waveform, and runs 1D ResNet inference.
    """
    import cv2
    import wfdb

    rec_path = "datasets/real/ecg/PTB_XL/records100/00000/00001_lr"
    if not Path(f"{rec_path}.hea").exists():
        strip_path = Path("manual_testing_pack/data/14_ecg_normal_strip_grid.png")
        if strip_path.exists():
            with open(strip_path, "rb") as f:
                raw_png = f.read()
            res = analyze_ecg(raw_png, sampling_rate=100)
            assert res["quality_adequate"] is True
            assert res["heart_rate_bpm"] > 50
            return
        pytest.skip("PTB-XL record 00001_lr not downloaded. Run `python scripts/acquire_authentic_datasets.py`.")

    rec = wfdb.rdrecord(rec_path)
    lead_ii = rec.p_signal[:500, 1]  # 5 seconds at 100Hz

    W, H = 800, 250
    img = np.ones((H, W, 3), dtype=np.uint8) * 255
    # Render pink grid paper
    for y in range(0, H, 5): img[y, :, :] = [235, 235, 252]
    for x in range(0, W, 5): img[:, x, :] = [235, 235, 252]
    for y in range(0, H, 25): img[y, :, :] = [210, 210, 248]
    for x in range(0, W, 25): img[:, x, :] = [210, 210, 248]

    # Draw dark ECG tracing line
    xs = np.linspace(0, W - 1, len(lead_ii)).astype(int)
    baseline_y = H // 2
    ys = np.clip((baseline_y - lead_ii * 55).astype(int), 5, H - 5)
    for i in range(len(xs) - 1):
        cv2.line(img, (xs[i], ys[i]), (xs[i+1], ys[i+1]), (25, 25, 25), 2, cv2.LINE_AA)

    _, png_bytes = cv2.imencode(".png", img)
    raw_png = png_bytes.tobytes()

    # Pass PNG bytes directly to analyze_ecg
    res = analyze_ecg(raw_png, sampling_rate=100)
    assert res["quality_adequate"] is True
    assert res["heart_rate_bpm"] > 50
    assert "Normal Sinus Rhythm" in res["rhythm_classification"]
    assert len(res["waveform_points"]) > 50
    assert res["intervals_ms"]["qtc_interval"] > 0



