from typing import List, Optional
from sqlalchemy.orm import Session
from backend.app.db.models import Examination
from backend.app.schemas.examination import ExaminationCreate

def create_examination(db: Session, exam_in: ExaminationCreate) -> Examination:
    exam = Examination(
        patient_id=exam_in.patient_id,
        modality_types=exam_in.modality_types,
        clinical_indication=exam_in.clinical_indication,
        notes=exam_in.notes,
        status="PENDING"
    )
    db.add(exam)
    db.commit()
    db.refresh(exam)
    return exam

def get_examination(db: Session, exam_id: str) -> Optional[Examination]:
    return db.query(Examination).filter(Examination.id == exam_id).first()

def get_examinations_for_patient(db: Session, patient_id: str) -> List[Examination]:
    return db.query(Examination).filter(Examination.patient_id == patient_id).all()

def list_examinations(db: Session, skip: int = 0, limit: int = 100) -> List[Examination]:
    return db.query(Examination).order_by(Examination.created_at.desc()).offset(skip).limit(limit).all()

