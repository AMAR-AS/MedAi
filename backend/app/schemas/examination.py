from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, ConfigDict

class ExaminationBase(BaseModel):
    patient_id: str
    modality_types: List[str] = Field(default_factory=list)
    clinical_indication: Optional[str] = None
    notes: Optional[str] = None

class ExaminationCreate(ExaminationBase):
    pass

class ModalityResultResponse(BaseModel):
    id: str
    examination_id: str
    modality: str
    findings_json: Dict[str, Any]
    metrics_json: Dict[str, Any]
    artifact_path: Optional[str] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

class ClinicalReportResponse(BaseModel):
    id: str
    examination_id: str
    status: str
    indication: Optional[str] = None
    findings_text: Optional[str] = None
    impression_text: Optional[str] = None
    recommendations_text: Optional[str] = None
    limitations: Optional[str] = None
    qa_validation_json: Dict[str, Any] = Field(default_factory=dict)
    doctor_notes: Optional[str] = None
    approved_by: Optional[str] = None
    approved_at: Optional[datetime] = None
    version: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

class ExaminationResponse(ExaminationBase):
    id: str
    status: str
    created_at: datetime
    modality_results: List[ModalityResultResponse] = []
    report: Optional[ClinicalReportResponse] = None

    model_config = ConfigDict(from_attributes=True)
