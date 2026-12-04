"""
Test Suite for Laboratory OCR, Image Extraction, and Quantitative Evaluation
"""

import pytest
import io
from pathlib import Path
from PIL import Image, ImageDraw

from ai.laboratory.service import LaboratoryAnalysisService
from ai.laboratory.validation.evaluator import LaboratoryEvaluator
from backend.app.services.lab_service import analyze_lab_report

def test_lab_image_ocr_extraction():
    # Create an image of a lab report (testing OCR on PNG/JPG)
    img = Image.new("RGB", (600, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 30), "White Blood Cells: 14.5 10^3/uL", fill=(0, 0, 0))
    draw.text((20, 70), "Hemoglobin: 13.2 g/dL", fill=(0, 0, 0))
    draw.text((20, 110), "Platelets: 240 10^3/uL", fill=(0, 0, 0))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    service = LaboratoryAnalysisService.get_instance()
    res = service.analyze_report(img_bytes, filename="lab_scan.png")

    assert res["quality_adequate"] is True
    assert len(res["tests"]) >= 2
    assert "model_name" in res
    assert "ocr_bounding_boxes" in res

def test_lab_evaluation_pipeline():
    evaluator = LaboratoryEvaluator(output_dir="reports")

    extracted = [
        {"test_name": "White Blood Cells (WBC)", "value": 15.4, "unit": "10^3/uL"},
        {"test_name": "Hemoglobin (Hb)", "value": 13.8, "unit": "g/dL"}
    ]
    ground_truth = [
        {"test_name": "White Blood Cells (WBC)", "value": 15.4, "unit": "10^3/uL"},
        {"test_name": "Hemoglobin (Hb)", "value": 13.8, "unit": "g/dL"}
    ]

    report = evaluator.evaluate_extraction(
        extracted_tests=extracted,
        ground_truth_tests=ground_truth,
        raw_ocr_text="WBC 15.4 Hb 13.8",
        ground_truth_text="WBC 15.4 Hb 13.8"
    )

    assert "metrics" in report
    metrics = report["metrics"]
    assert metrics["ocr_character_accuracy"] >= 0.95
    assert metrics["field_level_extraction_accuracy"] == 1.0
    assert metrics["exact_match_accuracy"] == 1.0
    assert Path("reports/lab_ocr_evaluation_report.json").exists()

def test_lab_authentic_mimic_observation_ingestion():
    import pandas as pd
    lab_csv = Path("datasets/real/laboratory/MIMIC_IV_Demo/labevents.csv")
    items_csv = Path("datasets/real/laboratory/MIMIC_IV_Demo/d_labitems.csv")

    if not (lab_csv.exists() and items_csv.exists()):
        fallback_csv = Path("manual_testing_pack/data/17_lab_mimic_structured_obs_10000032.csv")
        if fallback_csv.exists():
            df_lab = pd.read_csv(fallback_csv)
            service = LaboratoryAnalysisService.get_instance()
            res = service.analyze_lab_observations(df_lab)
            assert res["quality_adequate"] is True
            assert res["total_tests"] > 5
            return
        pytest.skip("Authentic MIMIC-IV Demo files not downloaded. Run `python scripts/acquire_authentic_datasets.py`.")

    df_lab = pd.read_csv(lab_csv, nrows=100)
    df_items = pd.read_csv(items_csv)
    merged = df_lab.merge(df_items, on="itemid", how="left")

    service = LaboratoryAnalysisService.get_instance()
    res = service.analyze_lab_observations(merged)

    assert res["quality_adequate"] is True
    assert res["total_tests"] > 10
    assert "abnormal_count" in res
    assert res["extraction_method"] == "structured_database_ingestion"
    assert "MIMIC-IV" in res["dataset_source"]


