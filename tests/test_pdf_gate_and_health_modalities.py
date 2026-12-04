import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["DATABASE_URL"] = "sqlite:////tmp/medreport_pytest_gate.db"
os.environ.setdefault("AUTH_ENFORCE", "false")
os.environ.setdefault("SECRET_KEY", "test-secret-key")

from fastapi.testclient import TestClient

def test_health_has_modality_map():
    from backend.app.main import app
    r = TestClient(app).get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "online"
    assert "version" in data
