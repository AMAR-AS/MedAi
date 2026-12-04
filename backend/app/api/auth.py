"""
Clinician Authentication & Audit Logging Endpoints
"""

from typing import Dict, Any, List
from pydantic import BaseModel
from fastapi import APIRouter, HTTPException, status, Depends

from backend.app.core.security import (
    CLINICIANS_DB,
    verify_password,
    create_access_token,
    get_current_user,
    require_clinician_approval_role,
    log_audit_event
)
from backend.app.core.config import settings

router = APIRouter(prefix="/auth", tags=["Authentication & Security"])

class LoginRequest(BaseModel):
    username: str
    password: str

class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: Dict[str, Any]

@router.post("/login", response_model=LoginResponse)
def login(creds: LoginRequest):
    user = CLINICIANS_DB.get(creds.username)
    if not user or not verify_password(creds.password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid clinician username or password"
        )
    
    token = create_access_token({"sub": user["username"], "role": user["role"]})
    log_audit_event(
        action="USER_LOGIN",
        user_id=user["username"],
        details={"department": user["department"]}
    )
    
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "username": user["username"],
            "full_name": user["full_name"],
            "role": user["role"],
            "department": user["department"]
        }
    }

@router.get("/me")
def get_authenticated_profile(current_user: Dict[str, Any] = Depends(get_current_user)):
    return {
        "user": {
            "username": current_user.get("username"),
            "full_name": current_user.get("full_name"),
            "role": current_user.get("role"),
            "department": current_user.get("department")
        }
    }

@router.get("/audit-logs")
def view_audit_logs(current_user: Dict[str, Any] = Depends(require_clinician_approval_role), limit: int = 50):
    """Returns the most recent security and clinical approval audit log entries."""
    if not settings.AUDIT_LOG_FILE.exists():
        return {"entries": []}
    
    import json
    entries = []
    with open(settings.AUDIT_LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    entries.append(json.loads(line))
                except Exception:
                    continue
                    
    return {"entries": entries[-limit:]}

