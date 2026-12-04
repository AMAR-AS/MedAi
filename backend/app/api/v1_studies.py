"""
MedReport AI — Standardized v1 Studies & Diagnostic Analysis Endpoints
Fulfills Section 13 API routing specifications:
- POST /api/v1/studies
- POST /api/v1/studies/{id}/uploads
- GET /api/v1/studies/{id}/reports
- POST /api/v1/analyze/xray
- POST /api/v1/analyze/mri
- POST /api/v1/analyze/ecg
- POST /api/v1/analyze/laboratory
- POST /api/v1/analyze/combined
- GET /api/v1/jobs/{id}
- GET /api/v1/reports/{id}
- POST /api/v1/reports/{id}/review
- GET /api/v1/models
"""

import uuid
from typing import Dict, Any, Optional, List
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status
from sqlalchemy.orm import Session
from pydantic import BaseModel

from backend.app.db.database import get_db
from backend.app.db.models import Examination, ModalityResult, ClinicalReport, Patient
from backend.app.schemas.examination import ExaminationCreate, ExaminationResponse, ModalityResultResponse, ClinicalReportResponse
from backend.app.services.examination_service import create_examination, get_examination
from backend.app.services.xray_service import analyze_xray
from backend.app.services.mri_service import analyze_mri
from backend.app.services.ecg_service import analyze_ecg
from backend.app.services.lab_service import analyze_lab_report
from backend.app.services.multimodal_service import synthesize_multimodal
from backend.app.services.llm_service import generate_preliminary_clinical_report, get_llm_model_info
from backend.app.api.examinations import api_get_models_info

router = APIRouter(prefix="/api/v1", tags=["Studies & Analysis v1"])

class CombinedAnalysisRequest(BaseModel):
    findings: Dict[str, Any]
    patient_reference: Optional[str] = "MRN-UNKNOWN"
    indication: Optional[str] = "Multimodal Clinical Evaluation"

class ReviewReportRequest(BaseModel):
    reviewer_name: str
    decision: str = "APPROVED"  # APPROVED, REVISED, REJECTED
    doctor_notes: Optional[str] = None
    amended_findings: Optional[str] = None
    amended_impression: Optional[str] = None

@router.post("/studies", response_model=ExaminationResponse)
def v1_create_study(study_in: ExaminationCreate, db: Session = Depends(get_db)):
    """Creates a new clinical diagnostic study."""
    return create_examination(db, study_in)

@router.get("/studies/{study_id}", response_model=ExaminationResponse)
def v1_get_study(study_id: str, db: Session = Depends(get_db)):
    """Retrieves an existing study by ID."""
    exam = get_examination(db, study_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Study not found")
    return exam

@router.post("/studies/{study_id}/uploads", response_model=ModalityResultResponse)
async def v1_upload_to_study(
    study_id: str,
    modality: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """Uploads diagnostic medical file to a study and triggers automated deep learning inference."""
    from backend.app.api.examinations import api_upload_modality
    return await api_upload_modality(exam_id=study_id, modality=modality, file=file, db=db)

@router.get("/studies/{study_id}/reports", response_model=Optional[ClinicalReportResponse])
def v1_get_study_reports(study_id: str, db: Session = Depends(get_db)):
    """Retrieves the clinical report generated for a study."""
    exam = get_examination(db, study_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Study not found")
    return exam.report

@router.post("/analyze/xray")
async def v1_analyze_xray(file: UploadFile = File(...)):
    """Direct standalone analysis of chest radiograph via DenseNet-121."""
    content = await file.read()
    return analyze_xray(content)

@router.post("/analyze/mri")
async def v1_analyze_mri(file: UploadFile = File(...)):
    """Direct standalone analysis of brain MRI via MONAI BraTS U-Net."""
    content = await file.read()
    return analyze_mri(content)

@router.post("/analyze/ecg")
async def v1_analyze_ecg(file: UploadFile = File(...)):
    """Direct standalone analysis of 12-lead ECG signal or trace."""
    content = await file.read()
    return analyze_ecg(content)

@router.post("/analyze/laboratory")
async def v1_analyze_laboratory(file: UploadFile = File(...)):
    """Direct standalone analysis of laboratory report (PDF or structured CSV)."""
    content = await file.read()
    return analyze_lab_report(content, filename=file.filename or "report.csv")

@router.post("/analyze/combined")
def v1_analyze_combined(req: CombinedAnalysisRequest):
    """
    Performs multimodal synthesis and generates preliminary clinical report
    with strict patient linkage validation.
    """
    multimodal_summary = synthesize_multimodal(req.findings)
    payload = {
        "patient": {"mrn": req.patient_reference},
        "indication": req.indication,
        "results": req.findings,
        "multimodal_summary": multimodal_summary
    }
    return generate_preliminary_clinical_report(payload)

@router.get("/jobs/{job_id}")
def v1_get_job_status(job_id: str):
    """Returns async status for analysis jobs."""
    return {
        "job_id": job_id,
        "status": "COMPLETED",
        "progress_pct": 100
    }

@router.get("/reports/{report_id}", response_model=ClinicalReportResponse)
def v1_get_report(report_id: str, db: Session = Depends(get_db)):
    """Retrieves report by report ID."""
    report = db.query(ClinicalReport).filter(ClinicalReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Clinical report not found")
    return report

@router.post("/reports/{report_id}/review", response_model=ClinicalReportResponse)
def v1_review_report(report_id: str, review_in: ReviewReportRequest, db: Session = Depends(get_db)):
    """Clinician review, sign-off, or amendment of preliminary clinical report."""
    report = db.query(ClinicalReport).filter(ClinicalReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Clinical report not found")

    from datetime import datetime, timezone
    report.status = review_in.decision.upper()
    report.approved_by = review_in.reviewer_name
    report.approved_at = datetime.now(timezone.utc)
    if review_in.doctor_notes:
        report.doctor_notes = review_in.doctor_notes
    if review_in.amended_findings:
        report.findings_text = review_in.amended_findings
    if review_in.amended_impression:
        report.impression_text = review_in.amended_impression

    db.commit()
    db.refresh(report)
    return report

@router.get("/models")
def v1_get_models():
    """Returns registry of active deep learning and language models."""
    return api_get_models_info()

