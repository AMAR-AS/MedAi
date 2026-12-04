import pytest
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.services.llm_service import is_adapter_installed

client = TestClient(app)

def test_adapter_present_on_disk():
    assert is_adapter_installed() is True

def test_models_info_includes_fine_tuned_llm():
    res = client.get("/api/examinations/models/info")
    assert res.status_code == 200
    data = res.json()
    assert "models" in data
    assert "clinical_llm" in data["models"]
    llm = data["models"]["clinical_llm"]
    assert llm["status"] == "operational"
    assert "Qwen" in llm["base_model"]
    assert llm["adapter_name"] == "medreport-qwen3-4b"
    assert llm["adapter_installed"] is True
    assert llm["epochs_completed"] == 3

@pytest.mark.parametrize("case_id,expected_label", [
    ("case_01", "Pneumonia"),
    ("case_02", "Tumor"),
    ("case_03", "Atrial Fibrillation"),
    ("case_04", "Normal")
])
def test_load_demo_cases_end_to_end_with_llm(case_id, expected_label):
    res = client.post(f"/api/examinations/demo/load-case/{case_id}")
    assert res.status_code == 200
    exam = res.json()
    
    # 1. Examination status
    assert exam["status"] == "COMPLETED"
    assert len(exam["modality_results"]) > 0
    
    # 2. Clinical Report Generated
    assert "report" in exam
    report = exam["report"]
    assert report is not None
    assert report["status"] == "DRAFT"
    assert len(report["findings_text"]) > 20
    assert len(report["impression_text"]) > 10
    assert len(report["recommendations_text"]) > 10
    assert "PHYSICIAN" in report["limitations"].upper() or "CLINICIAN" in report["limitations"].upper()
    
    # 3. Model Information Attached & Verified
    qa = report.get("qa_validation_json", {})
    assert "model_information" in qa
    model_info = qa["model_information"]
    assert model_info["adapter_name"] == "medreport-qwen3-4b"
    assert model_info["adapter_verified_on_disk"] is True
    assert model_info["epochs"] == 3
    assert model_info["lora_r"] == 8
    assert model_info["lora_alpha"] == 16
    
    # 4. QA Citations and Safety Verification
    assert qa.get("is_valid") is True
    assert len(qa.get("source_citations", [])) >= 1
    assert len(qa.get("hallucination_flags", [])) == 0

