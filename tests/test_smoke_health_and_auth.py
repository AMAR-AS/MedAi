"""Lightweight smoke tests — no GPU/heavy model weights required."""
from __future__ import annotations
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["DATABASE_URL"] = "sqlite:////tmp/medreport_pytest_smoke.db"
os.environ.setdefault("AUTH_ENFORCE", "false")
os.environ.setdefault("SECRET_KEY", "test-secret-key")

from fastapi.testclient import TestClient


def test_health_endpoint():
    from backend.app.main import app
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data.get("status") == "online"


def test_login_and_me():
    from backend.app.main import app
    client = TestClient(app)
    r = client.post("/api/auth/login", json={"username": "dr_smith", "password": "Radiology2026!"})
    assert r.status_code == 200, r.text
    token = r.json()["access_token"]
    r2 = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r2.status_code == 200
    assert r2.json()["user"]["role"] == "RADIOLOGIST"


def test_pdf_requires_approval():
    from backend.app.main import app
    from backend.app.db.database import SessionLocal, Base, engine
    from backend.app.db.models import Patient, Examination, ClinicalReport

    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        p = Patient(mrn="SMOKE-MRN-1", full_name="Smoke Test", age=40, gender="F")
        db.add(p)
        db.commit()
        db.refresh(p)
        e = Examination(patient_id=p.id, modality_types=["xray"], status="COMPLETED")
        db.add(e)
        db.commit()
        db.refresh(e)
        rep = ClinicalReport(
            examination_id=e.id,
            status="DRAFT",
            findings_text="Test findings",
            impression_text="Test impression",
        )
        db.add(rep)
        db.commit()
        db.refresh(rep)
        report_id = rep.id
    finally:
        db.close()

    client = TestClient(app)
    r = client.get(f"/api/reports/{report_id}/export-pdf")
    assert r.status_code == 403, r.text
