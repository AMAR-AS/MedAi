"""
Authentication, Role-Based Access Control, Audit Logging, and Rate Limiting helpers.
Research prototype with production-oriented controls enabled by AUTH_ENFORCE=true.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Optional, Dict, Any, Deque, Tuple

import bcrypt
import jwt
from fastapi import HTTPException, Security, status, Depends, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from backend.app.core.config import settings

security_bearer = HTTPBearer(auto_error=False)

# Roles
ROLE_RADIOLOGIST = "RADIOLOGIST"
ROLE_CARDIOLOGIST = "CARDIOLOGIST"
ROLE_RESEARCHER = "CLINICAL_RESEARCHER"
ROLE_ATTENDING = "ATTENDING_PHYSICIAN"
ROLE_CMO = "CHIEF_MEDICAL_OFFICER"

APPROVER_ROLES = {ROLE_RADIOLOGIST, ROLE_CARDIOLOGIST, ROLE_ATTENDING, ROLE_CMO}
WRITE_ROLES = APPROVER_ROLES | {ROLE_RESEARCHER}
ALL_ROLES = WRITE_ROLES

# Seed accounts — passwords only for local research; override via CLINICIAN_* env in production
def _hash(pw: str) -> str:
    return bcrypt.hashpw(pw.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

CLINICIANS_DB: Dict[str, Dict[str, Any]] = {
    "dr_smith": {
        "username": "dr_smith",
        "full_name": "Dr. Sarah Smith, MD",
        "role": ROLE_RADIOLOGIST,
        "department": "Diagnostic Radiology",
        "password_hash": _hash(os.getenv("CLINICIAN_DR_SMITH_PASSWORD", "Radiology2026!")),
    },
    "dr_chen": {
        "username": "dr_chen",
        "full_name": "Dr. Michael Chen, MD, FACC",
        "role": ROLE_CARDIOLOGIST,
        "department": "Cardiovascular Medicine",
        "password_hash": _hash(os.getenv("CLINICIAN_DR_CHEN_PASSWORD", "Cardiology2026!")),
    },
    "researcher_jane": {
        "username": "researcher_jane",
        "full_name": "Jane Doe, MSc",
        "role": ROLE_RESEARCHER,
        "department": "Medical AI Lab",
        "password_hash": _hash(os.getenv("CLINICIAN_RESEARCHER_PASSWORD", "Research2026!")),
    },
}

# AUTH_ENFORCE=true → no anonymous demo fallback
AUTH_ENFORCE = os.getenv("AUTH_ENFORCE", "false").lower() in ("1", "true", "yes")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))


def create_access_token(data: Dict[str, Any], expires_delta_sec: Optional[int] = None) -> str:
    to_encode = data.copy()
    expire_sec = expires_delta_sec or (settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60)
    to_encode.update({
        "exp": int(time.time()) + expire_sec,
        "iat": int(time.time()),
        "iss": "medreport-ai",
    })
    return jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def decode_access_token(token: str) -> Optional[Dict[str, Any]]:
    try:
        return jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
    except jwt.PyJWTError:
        return None


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Security(security_bearer),
) -> Dict[str, Any]:
    """Authenticated clinician. If AUTH_ENFORCE, token is mandatory."""
    if credentials:
        payload = decode_access_token(credentials.credentials)
        if payload and "sub" in payload:
            user_data = CLINICIANS_DB.get(payload["sub"])
            if user_data:
                return user_data
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if AUTH_ENFORCE:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required (AUTH_ENFORCE=true)",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Research demo fallback only when AUTH_ENFORCE is false
    return {
        "username": "dr_smith",
        "full_name": "Dr. Sarah Smith, MD",
        "role": ROLE_RADIOLOGIST,
        "department": "Diagnostic Radiology",
    }


def require_authenticated(current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    return current_user


def require_write_role(current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    if current_user.get("role") not in WRITE_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Role '{current_user.get('role')}' cannot create or modify clinical data.",
        )
    return current_user


def require_clinician_approval_role(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    if current_user.get("role") not in APPROVER_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Role '{current_user.get('role')}' is not authorized to sign and approve "
                "clinical diagnostic reports."
            ),
        )
    return current_user


def log_audit_event(
    action: str,
    user_id: str,
    examination_id: Optional[str] = None,
    patient_id: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
):
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "user_id": user_id,
        "examination_id": examination_id,
        "patient_id": patient_id,
        "details": details or {},
    }
    settings.AUDIT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(settings.AUDIT_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# --- Simple in-process rate limiter (per IP) ---
_RATE_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "120"))
RATE_LIMIT_WINDOW_SEC = int(os.getenv("RATE_LIMIT_WINDOW_SEC", "60"))


def check_rate_limit(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    now = time.time()
    bucket = _RATE_BUCKETS[client]
    while bucket and bucket[0] < now - RATE_LIMIT_WINDOW_SEC:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_REQUESTS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded ({RATE_LIMIT_REQUESTS}/{RATE_LIMIT_WINDOW_SEC}s)",
        )
    bucket.append(now)
