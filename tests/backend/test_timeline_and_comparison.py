import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.db.database import Base, engine
from backend.app.services.patient_service import create_patient
from backend.app.services.examination_service import create_examination
from backend.app.schemas.patient import PatientCreate
from backend.app.schemas.examination import ExaminationCreate
from backend.app.db.models import ModalityResult, ClinicalReport

@pytest.fixture
def client():
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as test_client:
        yield test_client

def test_patient_medical_timeline_and_comparison(client):
    # 1. Create Patient
    p_res = client.post("/api/patients/", json={
        "mrn": "MRN-TIMELINE-001",
        "full_name": "Catherine Morland",
        "age": 42,
        "gender": "F",
        "medical_history": "Asthma, seasonal allergies"
    })
    assert p_res.status_code == 200
    patient_id = p_res.json()["id"]

    # 2. Create Baseline Examination (Exam 1)
    e1_res = client.post("/api/examinations/", json={
        "patient_id": patient_id,
        "modality_types": ["xray", "lab"],
        "clinical_indication": "Baseline admission for pneumonia"
    })
    exam1_id = e1_res.json()["id"]

    # Upload X-ray for Exam 1 (Pneumonia)
    with open("demo_data/cases/case_01_pneumonia/chest_xray.png", "rb") as f:
        client.post(
            f"/api/examinations/{exam1_id}/upload-modality",
            data={"modality": "xray"},
            files={"file": ("cxr_base.png", f.read(), "image/png")}
        )
    # Generate Exam 1 report
    client.post(f"/api/examinations/{exam1_id}/generate-report")

    # 3. Create Follow-up Examination (Exam 2)
    e2_res = client.post("/api/examinations/", json={
        "patient_id": patient_id,
        "modality_types": ["xray", "lab"],
        "clinical_indication": "Post-antibiotic 14-day follow-up"
    })
    exam2_id = e2_res.json()["id"]

    # Upload normal X-ray for Exam 2
    followup_xray = Path("datasets/real/chest_xray/NIH_ChestXray14/00000001_000.png")
    if not followup_xray.exists():
        followup_xray = Path("manual_testing_pack/data/chest_xray/nih_00000001_000.png")
    with open(followup_xray, "rb") as f:
        client.post(
            f"/api/examinations/{exam2_id}/upload-modality",
            data={"modality": "xray"},
            files={"file": ("cxr_followup.png", f.read(), "image/png")}
        )
    client.post(f"/api/examinations/{exam2_id}/generate-report")

    # 4. Fetch Patient Timeline
    timeline_res = client.get(f"/api/patients/{patient_id}/timeline")
    assert timeline_res.status_code == 200
    timeline = timeline_res.json()
    assert timeline["patient_id"] == patient_id
    assert len(timeline["timeline_events"]) >= 2
    assert timeline["total_examinations"] >= 2

    # 5. Fetch Examination Comparison (Exam 2 vs Exam 1)
    compare_res = client.get(f"/api/examinations/{exam2_id}/compare/{exam1_id}")
    assert compare_res.status_code == 200
    comparison = compare_res.json()
    assert "modality_comparisons" in comparison
    assert "xray" in comparison["modality_comparisons"]
    assert "interval_days" in comparison
    assert comparison["current_exam_id"] == exam2_id
    assert comparison["previous_exam_id"] == exam1_id
