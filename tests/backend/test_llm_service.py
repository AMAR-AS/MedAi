import pytest
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

def test_llm_model_info_endpoint():
    res = client.get("/api/llm/model-info")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "operational"
    assert "Qwen" in data["base_model"]
    assert data["adapter_name"] == "medreport-qwen3-4b"
    assert data["adapter_installed"] is True
    assert data["training_hardware"] is not None
    assert data["epochs_completed"] == 3

def test_llm_health_endpoint():
    res = client.get("/api/llm/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] in ["healthy", "operational"]
    assert data["adapter_loaded"] is True
    assert "Hugging Face" in data["engine"]

def test_llm_generate_report_endpoint():
    payload = {
        "patient_reference": "MRN-2026-TEST",
        "indication": "Evaluate acute cough and fever",
        "findings": {
            "xray": {
                "top_finding": {"label": "Pneumonia", "probability": 0.88, "severity": "Severe"},
                "findings": [{"label": "Pneumonia", "probability": 0.88}],
                "metrics": {"estimated_opacity_coverage_pct": 14.2}
            },
            "lab": {
                "tests": [
                    {"test_name": "White Blood Cells", "value": 15.2, "unit": "10^3/uL", "reference_range": "4.5 - 11.0", "status": "HIGH"}
                ],
                "abnormal_count": 1
            }
        }
    }
    res = client.post("/api/llm/generate-report", json=payload)
    assert res.status_code == 200
    report = res.json()
    assert report["status"] == "DRAFT"
    assert "PNEUMONIA" in report["findings_text"].upper()
    assert "model_information" in report
    assert report["model_information"]["adapter_name"] == "medreport-qwen3-4b"
    assert report["model_information"]["adapter_verified_on_disk"] is True
    assert "qa_validation" in report
    assert report["qa_validation"]["is_valid"] is True

def test_llm_validate_report_endpoint():
    report_dict = {
        "status": "DRAFT",
        "findings_text": "Normal chest radiograph.",
        "impression_text": "Normal study.",
        "recommendations_text": "Follow up as clinically indicated.",
        "limitations": "AI preliminary draft requires qualified physician review."
    }
    source_data = {
        "results": {
            "xray": {"top_finding": {"label": "Normal", "probability": 0.95}}
        }
    }
    res = client.post("/api/llm/validate-report", json={"report_dict": report_dict, "source_data": source_data})
    assert res.status_code == 200
    qa = res.json()
    assert qa["is_valid"] is True
    assert qa["qa_status"] == "PASSED"

