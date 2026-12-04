import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["DATABASE_URL"] = "sqlite:////tmp/medreport_pytest_review.db"
os.environ.setdefault("AUTH_ENFORCE", "false")
os.environ.setdefault("SECRET_KEY", "test-secret-key")

from fastapi.testclient import TestClient

def test_checklist_and_complete():
    from backend.app.main import app
    c = TestClient(app)
    r = c.get("/api/review-protocol/checklist")
    assert r.status_code == 200
    assert len(r.json()["items"]) >= 4
    # login for approver role
    tok = c.post("/api/auth/login", json={"username": "dr_smith", "password": "Radiology2026!"}).json()["access_token"]
    r2 = c.post(
        "/api/review-protocol/complete",
        headers={"Authorization": f"Bearer {tok}"},
        json={
            "examination_id": "exam-demo",
            "checked_ids": ["quality", "ai_reviewed", "not_device", "signoff"],
            "recommendation": "approve",
        },
    )
    assert r2.status_code == 200
    assert r2.json()["complete"] is True
