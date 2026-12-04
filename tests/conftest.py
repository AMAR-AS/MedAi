"""
Pytest configuration for MedReport AI.
Ensures project root is on sys.path and uses a temp SQLite DB for isolation.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Force sqlite for tests unless explicitly overridden
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("AUTH_ENFORCE", "false")
os.environ.setdefault("SECRET_KEY", "test-secret-key-not-for-production")

import pytest


@pytest.fixture(scope="session")
def project_root():
    return ROOT
