"""Physician review protocol — checklist for research case sign-off."""
from __future__ import annotations
from datetime import datetime, timezone
from typing import List, Optional
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from backend.app.core.security import require_clinician_approval_role, log_audit_event

router = APIRouter(prefix="/review-protocol", tags=["Physician Review Protocol"])

DEFAULT_CHECKLIST = [
    {"id": "quality", "label": "Image/signal quality is adequate for interpretation"},
    {"id": "ai_reviewed", "label": "AI findings reviewed against source data"},
    {"id": "uncertainty", "label": "Uncertainty / limitations acknowledged"},
    {"id": "patient_context", "label": "Clinical context / indication considered"},
    {"id": "not_device", "label": "Understood: research tool only, not a medical device"},
    {"id": "signoff", "label": "Ready to approve or request revision"},
]

class ReviewSubmission(BaseModel):
    examination_id: str
    report_id: Optional[str] = None
    checked_ids: List[str] = Field(default_factory=list)
    notes: Optional[str] = None
    recommendation: str = "approve"  # approve | revise | reject


@router.get("/checklist")
def get_checklist():
    return {
        "title": "Physician Review Protocol (Research)",
        "items": DEFAULT_CHECKLIST,
        "min_required": ["quality", "ai_reviewed", "not_device", "signoff"],
    }


@router.post("/complete")
def complete_review(
    body: ReviewSubmission,
    current_user=Depends(require_clinician_approval_role),
):
    required = {"quality", "ai_reviewed", "not_device", "signoff"}
    missing = sorted(required - set(body.checked_ids))
    complete = len(missing) == 0
    log_audit_event(
        action="PHYSICIAN_REVIEW_PROTOCOL",
        user_id=current_user.get("username", "unknown"),
        examination_id=body.examination_id,
        details={
            "report_id": body.report_id,
            "checked_ids": body.checked_ids,
            "missing_required": missing,
            "complete": complete,
            "recommendation": body.recommendation,
            "notes": body.notes,
            "at": datetime.now(timezone.utc).isoformat(),
        },
    )
    return {
        "complete": complete,
        "missing_required": missing,
        "recommendation": body.recommendation,
        "message": "Review protocol recorded" if complete else "Complete required checklist items before approval",
    }
