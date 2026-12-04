import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.db.database import Base, engine

@pytest.fixture
def client():
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as test_client:
        yield test_client

def test_full_multimodal_clinical_workflow(client):
    # 1. Register Patient
    p_resp = client.post("/api/patients/", json={
        "mrn": "MRN-2026-004",
        "full_name": "Helena Rostova",
        "age": 54,
        "gender": "F",
        "medical_history": "Hypertension, recurrent respiratory symptoms"
    })
    assert p_resp.status_code == 200
    patient_id = p_resp.json()["id"]

    # 2. Create Multimodal Examination
    e_resp = client.post("/api/examinations/", json={
        "patient_id": patient_id,
        "modality_types": ["xray", "mri", "ecg", "lab"],
        "clinical_indication": "Multisystem diagnostic staging and respiratory evaluation"
    })
    assert e_resp.status_code == 200
    exam_id = e_resp.json()["id"]

    # 3. Upload Modality 1: Chest X-Ray
    with open("demo_data/cases/case_04_full_multimodal/chest_xray.png", "rb") as f:
        res_xray = client.post(
            f"/api/examinations/{exam_id}/upload-modality",
            data={"modality": "xray"},
            files={"file": ("chest_xray.png", f.read(), "image/png")}
        )
    assert res_xray.status_code == 200
    assert "heatmap_base64" in res_xray.json()["findings_json"]

    # 4. Upload Modality 2: Brain MRI
    with open("demo_data/cases/case_04_full_multimodal/brain_mri.png", "rb") as f:
        res_mri = client.post(
            f"/api/examinations/{exam_id}/upload-modality",
            data={"modality": "mri"},
            files={"file": ("brain_mri.png", f.read(), "image/png")}
        )
    assert res_mri.status_code == 200
    assert "tumor_detected" in res_mri.json()["findings_json"]

    # 5. Upload Modality 3: 12-Lead ECG
    with open("demo_data/cases/case_04_full_multimodal/ecg_lead_ii.csv", "rb") as f:
        res_ecg = client.post(
            f"/api/examinations/{exam_id}/upload-modality",
            data={"modality": "ecg"},
            files={"file": ("ecg_lead_ii.csv", f.read(), "text/csv")}
        )
    assert res_ecg.status_code == 200
    assert "heart_rate_bpm" in res_ecg.json()["findings_json"]

    # 6. Upload Modality 4: Clinical Lab PDF
    with open("demo_data/cases/case_04_full_multimodal/lab_report.pdf", "rb") as f:
        res_lab = client.post(
            f"/api/examinations/{exam_id}/upload-modality",
            data={"modality": "lab"},
            files={"file": ("lab_report.pdf", f.read(), "application/pdf")}
        )
    assert res_lab.status_code == 200
    assert "tests" in res_lab.json()["findings_json"]

    # 7. Generate Generative AI Clinical Report Draft
    res_rep = client.post(f"/api/examinations/{exam_id}/generate-report")
    assert res_rep.status_code == 200
    report = res_rep.json()
    assert report["status"] == "DRAFT"
    assert "CHEST RADIOGRAPHY" in report["findings_text"]
    assert "BRAIN MRI" in report["findings_text"]
    assert "ELECTROCARDIOGRAM" in report["findings_text"]
    assert "CLINICAL LABORATORY" in report["findings_text"]
    
    # QA Check
    qa = report["qa_validation_json"]
    assert qa["is_valid"] is True
    assert len(qa["source_citations"]) >= 4

    # 8. Doctor Review & Sign-Off
    report_id = report["id"]
    approval_resp = client.post(f"/api/reports/{report_id}/approve", json={
        "approved_by": "Dr. Sarah Lin, MD (Chief Medical Officer)",
        "doctor_notes": "All 4 modality findings reviewed and correlated with patient vitals. Inpatient care plan initiated."
    })
    assert approval_resp.status_code == 200
    assert approval_resp.json()["status"] == "APPROVED"

    # 9. Download Official Sealed PDF
    pdf_resp = client.get(f"/api/reports/{report_id}/export-pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF")

