"""
FastAPI Route Handlers for MedReport AI Large Language Model Subsystem.
Provides endpoints for fine-tuned report generation, validation, and model inspection.
"""

from typing import Dict, Any
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.db.database import get_db
from backend.app.db.models import Examination, ClinicalReport
from backend.app.schemas.ai_report import (
    ModelInformationResponse,
    GenerateReportRequest,
    ReportValidationRequest,
    ReportValidationResponse,
    LLMHealthResponse
)
from backend.app.services.llm_service import (
    get_llm_model_info,
    generate_preliminary_clinical_report,
    is_adapter_installed,
    get_adapter_metadata
)
from backend.app.services.report_qa_agent import validate_clinical_report
from backend.app.services.multimodal_service import synthesize_multimodal
from backend.app.core.security import log_audit_event

router = APIRouter(prefix="/llm", tags=["LLM Services"])

@router.get("/model-info", response_model=ModelInformationResponse)
def api_get_llm_model_info():
    """
    Returns base model ID, PEFT adapter version, training metrics, and device hardware.
    """
    return get_llm_model_info()

@router.get("/health", response_model=LLMHealthResponse)
def api_get_llm_health():
    """
    Diagnostic health check for the Hugging Face inference subsystem.
    """
    import torch
    cuda_available = torch.cuda.is_available()
    device = "CUDA (" + torch.cuda.get_device_name(0) + ")" if cuda_available else "CPU"
    installed = is_adapter_installed()

    return {
        "status": "healthy" if installed else "degraded",
        "engine": "Hugging Face Transformers / PEFT QLoRA",
        "adapter_loaded": installed,
        "hardware_accelerator": device,
        "active_memory_mb": round(torch.cuda.memory_allocated(0) / (1024**2), 2) if cuda_available else 0.0
    }

@router.post("/generate-report")
def api_generate_llm_report(req: GenerateReportRequest, db: Session = Depends(get_db)):
    """
    Generates a preliminary clinical report draft from validated diagnostic findings
    using the fine-tuned Qwen3-4B adapter.
    """
    results_dict = req.findings

    # If examination_id was provided, load verified examination findings from database
    if req.examination_id:
        exam = db.query(Examination).filter(Examination.id == req.examination_id).first()
        if not exam:
            raise HTTPException(status_code=404, detail=f"Examination '{req.examination_id}' not found")
        
        results_dict = {}
        for r in exam.modality_results:
            results_dict[r.modality] = r.findings_json

        patient_ref = exam.patient.mrn if exam.patient else req.patient_reference
        indication = exam.clinical_indication or req.indication
    else:
        patient_ref = req.patient_reference
        indication = req.indication

    if not results_dict:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot synthesize report: No diagnostic modality findings were provided."
        )

    # 1. Synthesize cross-modality correlations
    multimodal_summary = synthesize_multimodal(results_dict)

    # 2. Package normalized evidence payload
    payload = {
        "patient": {"mrn": patient_ref},
        "indication": indication,
        "results": results_dict,
        "multimodal_summary": multimodal_summary
    }

    # 3. Generate evidence-grounded report with fine-tuned adapter
    report_draft = generate_preliminary_clinical_report(payload)

    log_audit_event(
        action="LLM_REPORT_GENERATED",
        user_id="clinician",
        examination_id=req.examination_id or "adhoc",
        patient_id=patient_ref,
        details={
            "adapter": report_draft.get("model_information", {}).get("adapter_name"),
            "qa_status": report_draft.get("qa_validation", {}).get("qa_status")
        }
    )

    return report_draft

@router.post("/validate-report", response_model=ReportValidationResponse)
def api_validate_llm_report(req: ReportValidationRequest):
    """
    Clinical Quality Assurance verification endpoint:
    Checks report draft against hallucination of unsupported entities and missing sections.
    """
    qa_result = validate_clinical_report(req.report_dict, req.source_data)
    return qa_result

