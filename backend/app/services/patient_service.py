from typing import List, Optional
from sqlalchemy.orm import Session
from backend.app.db.models import Patient
from backend.app.schemas.patient import PatientCreate

def create_patient(db: Session, patient_in: PatientCreate) -> Patient:
    patient = Patient(
        mrn=patient_in.mrn,
        full_name=patient_in.full_name,
        age=patient_in.age,
        gender=patient_in.gender,
        medical_history=patient_in.medical_history
    )
    db.add(patient)
    db.commit()
    db.refresh(patient)
    return patient

def get_patient(db: Session, patient_id: str) -> Optional[Patient]:
    return db.query(Patient).filter(Patient.id == patient_id).first()

def get_patient_by_mrn(db: Session, mrn: str) -> Optional[Patient]:
    return db.query(Patient).filter(Patient.mrn == mrn).first()

def get_patients(db: Session, skip: int = 0, limit: int = 100) -> List[Patient]:
    return db.query(Patient).offset(skip).limit(limit).all()

