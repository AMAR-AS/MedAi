"""
Clinical report update, approval, and PDF export.
PDF export requires status == APPROVED (hard gate).
Mutations require authenticated write/approver roles when AUTH_ENFORCE is on.
"""

from datetime import datetime, timezone
from typing import Optional, Dict, Any

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.app.db.database import get_db
from backend.app.db.models import ClinicalReport
from backend.app.schemas.examination import ClinicalReportResponse
from backend.app.services.pdf_export_service import generate_pdf_report
from backend.app.core.security import (
    log_audit_event,
    require_write_role,
    require_clinician_approval_role,
    require_authenticated,
)

router = APIRouter(prefix="/reports", tags=["Reports"])


class ReportUpdate(BaseModel):
    findings_text: Optional[str] = None
    impression_text: Optional[str] = None
    recommendations_text: Optional[str] = None
    doctor_notes: Optional[str] = None


class ReportApproval(BaseModel):
    approved_by: str
    doctor_notes: Optional[str] = None


@router.get("/{report_id}", response_model=ClinicalReportResponse)
def api_get_report(
    report_id: str,
    db: Session = Depends(get_db),
    current_user: Dict[str, Any] = Depends(require_authenticated),
):
    report = db.query(ClinicalReport).filter(ClinicalReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Clinical report not found")
    return report


@router.put("/{report_id}", response_model=ClinicalReportResponse)
def api_update_report(
    report_id: str,
    update_in: ReportUpdate,
    db: Session = Depends(get_db),
    current_user: Dict[str, Any] = Depends(require_write_role),
):
    report = db.query(ClinicalReport).filter(ClinicalReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Clinical report not found")

    if report.status == "APPROVED":
        report.version += 1
        report.status = "REVISED"
        report.approved_by = None
        report.approved_at = None

    if update_in.findings_text is not None:
        report.findings_text = update_in.findings_text
    if update_in.impression_text is not None:
        report.impression_text = update_in.impression_text
    if update_in.recommendations_text is not None:
        report.recommendations_text = update_in.recommendations_text
    if update_in.doctor_notes is not None:
        report.doctor_notes = update_in.doctor_notes

    db.commit()
    db.refresh(report)

    log_audit_event(
        action="REPORT_EDITED",
        user_id=current_user.get("username", "unknown"),
        examination_id=report.examination_id,
        patient_id=report.examination.patient_id if report.examination else None,
        details={"version": report.version, "status": report.status},
    )
    return report


@router.post("/{report_id}/approve", response_model=ClinicalReportResponse)
def api_approve_report(
    report_id: str,
    approval_in: ReportApproval,
    db: Session = Depends(get_db),
    current_user: Dict[str, Any] = Depends(require_clinician_approval_role),
):
    report = db.query(ClinicalReport).filter(ClinicalReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Clinical report not found")

    report.status = "APPROVED"
    report.approved_by = approval_in.approved_by or current_user.get("full_name")
    report.approved_at = datetime.now(timezone.utc)
    if approval_in.doctor_notes:
        report.doctor_notes = approval_in.doctor_notes
    # Immutable snapshot semantics: bump version on re-approval after revise
    if report.version < 1:
        report.version = 1

    db.commit()
    db.refresh(report)

    log_audit_event(
        action="REPORT_APPROVED",
        user_id=current_user.get("username", approval_in.approved_by),
        examination_id=report.examination_id,
        patient_id=report.examination.patient_id if report.examination else None,
        details={"version": report.version, "status": "APPROVED", "role": current_user.get("role")},
    )
    return report


@router.get("/{report_id}/export-pdf")
def api_export_pdf(
    report_id: str,
    db: Session = Depends(get_db),
    current_user: Dict[str, Any] = Depends(require_authenticated),
):
    """
    HARD GATE: only APPROVED reports may be exported as PDF.
    """
    report = db.query(ClinicalReport).filter(ClinicalReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Clinical report not found")

    if report.status != "APPROVED":
        raise HTTPException(
            status_code=403,
            detail=(
                f"PDF export blocked: report status is '{report.status}'. "
                "Only APPROVED reports can be exported. Obtain clinician approval first."
            ),
        )

    exam = report.examination
    if not exam:
        raise HTTPException(status_code=404, detail="Examination linked to this report was not found")

    patient = exam.patient

    report_dict = {
        "status": report.status,
        "findings_text": report.findings_text or "",
        "impression_text": report.impression_text or "",
        "recommendations_text": report.recommendations_text or "",
        "limitations": report.limitations
        or "PRELIMINARY AI-GENERATED REPORT — RESEARCH USE ONLY — REQUIRES QUALIFIED CLINICIAN REVIEW.",
        "approved_by": report.approved_by,
        "approved_at": report.approved_at.strftime("%Y-%m-%d %H:%M UTC") if report.approved_at else None,
        "doctor_notes": report.doctor_notes or "",
        "version": report.version,
    }

    if patient is not None:
        patient_dict = {
            "full_name": patient.full_name or "Unknown Patient",
            "mrn": patient.mrn or "N/A",
            "age": patient.age,
            "gender": patient.gender or "N/A",
        }
        mrn_for_filename = patient.mrn or "unknown"
        patient_id = patient.id
    else:
        patient_dict = {
            "full_name": "Unknown Patient",
            "mrn": "N/A",
            "age": None,
            "gender": "N/A",
        }
        mrn_for_filename = "unknown"
        patient_id = None

    exam_dict = {
        "id": exam.id,
        "clinical_indication": exam.clinical_indication or "",
    }

    pdf_bytes = generate_pdf_report(report_dict, patient_dict, exam_dict)

    log_audit_event(
        action="REPORT_PDF_EXPORTED",
        user_id=current_user.get("username", "unknown"),
        examination_id=exam.id,
        patient_id=patient_id,
        details={"report_id": report_id, "version": report.version, "status": report.status},
    )

    filename = f"MedReport_{mrn_for_filename}_v{report.version}_{report.status}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
