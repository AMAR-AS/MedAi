import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app.main import app
from backend.app.db.database import Base, engine, SessionLocal

@pytest.fixture
def client():
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as test_client:
        yield test_client

def test_patient_and_examination_flow(client):
    # 1. Create Patient
    patient_payload = {
        "mrn": "MRN-API-001",
        "full_name": "Marcus Kane",
        "age": 62,
        "gender": "M",
        "medical_history": "Type 2 Diabetes, Mild Emphysema"
    }
    res = client.post("/api/patients/", json=patient_payload)
    assert res.status_code == 200, res.text
    patient_id = res.json()["id"]

    # 2. Create Examination
    exam_payload = {
        "patient_id": patient_id,
        "modality_types": ["xray", "ecg"],
        "clinical_indication": "Exertional chest discomfort and cough",
        "notes": "Patient admitted to ED Observation"
    }
    res = client.post("/api/examinations/", json=exam_payload)
    assert res.status_code == 200, res.text
    exam_id = res.json()["id"]

    # 3. Upload X-Ray
    img = Image.new("RGB", (224, 224), color=(40, 40, 40))
    draw = ImageDraw.Draw(img)
    draw.ellipse([30, 40, 95, 180], fill=(70, 70, 70))
    draw.ellipse([125, 40, 190, 180], fill=(80, 80, 80))
    draw.ellipse([140, 120, 180, 160], fill=(200, 200, 200)) # opacity
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    xray_bytes = buf.getvalue()

    res = client.post(
        f"/api/examinations/{exam_id}/upload-modality",
        data={"modality": "xray"},
        files={"file": ("chest_xray.png", xray_bytes, "image/png")}
    )
    assert res.status_code == 200, res.text
    assert res.json()["modality"] == "xray"

    # 4. Generate Clinical Report
    res = client.post(f"/api/examinations/{exam_id}/generate-report")
    assert res.status_code == 200, res.text
    report = res.json()
    assert report["status"] == "DRAFT"
    report_id = report["id"]

    # 5. Doctor Review & Sign-off
    approval_payload = {
        "doctor_notes": "Reviewed and concurred with focal infiltrate. Antibiotic therapy initiated.",
        "approved_by": "Dr. Sarah Lin, MD (Chief Radiologist)"
    }
    res = client.post(f"/api/reports/{report_id}/approve", json=approval_payload)
    assert res.status_code == 200, res.text
    assert res.json()["status"] == "APPROVED"
    assert res.json()["approved_by"] == "Dr. Sarah Lin, MD (Chief Radiologist)"

    # 6. Export PDF
    res = client.get(f"/api/reports/{report_id}/export-pdf")
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.content.startswith(b"%PDF")

