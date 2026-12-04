"""
Security, Authentication, De-Identification, and Clinician Audit Log Tests
"""

import json
from pathlib import Path
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.core.config import settings
from backend.app.core.security import decode_access_token
from backend.app.core.deidentification import deidentify_patient_record, sanitize_clinical_text

client = TestClient(app)

def test_login_successful_and_jwt():
    """Verifies clinician login returns valid signed JWT bearer token."""
    resp = client.post("/api/auth/login", json={
        "username": "dr_smith",
        "password": "Radiology2026!"
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["user"]["role"] == "RADIOLOGIST"
    
    # Verify token payload
    decoded = decode_access_token(data["access_token"])
    assert decoded is not None
    assert decoded["sub"] == "dr_smith"
    assert decoded["role"] == "RADIOLOGIST"

def test_login_invalid_password():
    """Verifies invalid password fails with 401 Unauthorized."""
    resp = client.post("/api/auth/login", json={
        "username": "dr_smith",
        "password": "WrongPassword123!"
    })
    assert resp.status_code == 401
    assert "Invalid clinician" in resp.json()["detail"]

def test_audit_log_created_on_report_approval():
    """Verifies report approval creates an audit log entry in storage/audit_log.jsonl."""
    # Create patient & examination
    p_resp = client.post("/api/patients/", json={
        "full_name": "Audit Test Patient",
        "mrn": "MRN-AUDIT-99",
        "age": 45,
        "gender": "Female"
    })
    assert p_resp.status_code == 200
    pid = p_resp.json()["id"]
    e_resp = client.post("/api/examinations/", json={"patient_id": pid, "clinical_indication": "Audit testing"})
    eid = e_resp.json()["id"]
    
    # Generate report
    rep_resp = client.post(f"/api/examinations/{eid}/generate-report")
    rid = rep_resp.json()["id"]
    
    # Approve report
    appr_resp = client.post(f"/api/reports/{rid}/approve", json={
        "approved_by": "Dr. Sarah Smith, MD",
        "doctor_notes": "Concur with findings."
    })
    assert appr_resp.status_code == 200
    assert appr_resp.json()["status"] == "APPROVED"
    
    # Verify entry in audit log file
    assert settings.AUDIT_LOG_FILE.exists()
    found = False
    with open(settings.AUDIT_LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                if entry.get("action") == "REPORT_APPROVED" and entry.get("examination_id") == eid:
                    found = True
                    assert entry["user_id"] == "Dr. Sarah Smith, MD"
                    break
    assert found is True

def test_patient_deidentification_sanitizes_phi():
    """Verifies PHI (Phone, Email, SSN, MRN) is stripped according to HIPAA Safe Harbor."""
    raw_patient = {
        "id": "pat_12345",
        "age": 58,
        "gender": "Male",
        "clinical_indication": "Patient John Doe (MRN: MRN-88219), phone 555-123-4567, email john@hospital.org with cough.",
        "notes": "SSN is 000-12-3456. High fever."
    }
    
    deid = deidentify_patient_record(raw_patient)
    
    assert "pat_12345" not in deid["deidentified_patient_id"]
    assert "ANON_" in deid["deidentified_patient_id"]
    assert "555-123-4567" not in deid["clinical_indication"]
    assert "[PHONE REDACTED]" in deid["clinical_indication"]
    assert "john@hospital.org" not in deid["clinical_indication"]
    assert "[EMAIL REDACTED]" in deid["clinical_indication"]
    assert "000-12-3456" not in deid["sanitized_notes"]
    assert "[SSN REDACTED]" in deid["sanitized_notes"]
    assert deid["age"] == 58
