from typing import List, Dict, Any
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.db.database import get_db
from backend.app.core.security import require_write_role, require_authenticated, log_audit_event
from backend.app.schemas.patient import PatientCreate, PatientResponse
from backend.app.services.patient_service import create_patient, get_patient, get_patients, get_patient_by_mrn
from backend.app.services.timeline_service import build_patient_timeline

router = APIRouter(prefix="/patients", tags=["Patients"])

@router.post("/", response_model=PatientResponse)
def api_create_patient(patient_in: PatientCreate, db: Session = Depends(get_db), current_user = Depends(require_write_role)):
    existing = get_patient_by_mrn(db, patient_in.mrn)
    if existing:
        return existing
    return create_patient(db, patient_in)

@router.get("/", response_model=List[PatientResponse])
def api_list_patients(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    return get_patients(db, skip=skip, limit=limit)

@router.get("/{patient_id}", response_model=PatientResponse)
def api_get_patient(patient_id: str, db: Session = Depends(get_db)):
    patient = get_patient(db, patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    return patient

@router.get("/{patient_id}/timeline")
def api_get_patient_timeline(patient_id: str, db: Session = Depends(get_db)):
    patient = get_patient(db, patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    return build_patient_timeline(patient, patient.examinations)
