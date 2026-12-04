import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, String, Integer, DateTime, ForeignKey, JSON, Text
from sqlalchemy.orm import relationship
from backend.app.db.database import Base

def generate_uuid():
    return str(uuid.uuid4())

def utc_now():
    return datetime.now(timezone.utc)

class Patient(Base):
    __tablename__ = "patients"

    id = Column(String, primary_key=True, default=generate_uuid)
    mrn = Column(String, unique=True, index=True, nullable=False)
    full_name = Column(String, nullable=False)
    age = Column(Integer, nullable=False)
    gender = Column(String, nullable=False)
    medical_history = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    examinations = relationship("Examination", back_populates="patient", cascade="all, delete-orphan")

class Examination(Base):
    __tablename__ = "examinations"

    id = Column(String, primary_key=True, default=generate_uuid)
    patient_id = Column(String, ForeignKey("patients.id", ondelete="CASCADE"), nullable=False, index=True)
    status = Column(String, default="PENDING")  # PENDING, ANALYZING, COMPLETED, ERROR
    modality_types = Column(JSON, default=list)  # e.g. ["xray", "mri", "ecg", "lab"]
    clinical_indication = Column(Text, nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    patient = relationship("Patient", back_populates="examinations")
    modality_results = relationship("ModalityResult", back_populates="examination", cascade="all, delete-orphan")
    report = relationship("ClinicalReport", back_populates="examination", uselist=False, cascade="all, delete-orphan")

class ModalityResult(Base):
    __tablename__ = "modality_results"

    id = Column(String, primary_key=True, default=generate_uuid)
    examination_id = Column(String, ForeignKey("examinations.id", ondelete="CASCADE"), nullable=False, index=True)
    modality = Column(String, nullable=False)  # "xray", "mri", "ecg", "lab"
    findings_json = Column(JSON, default=dict)
    metrics_json = Column(JSON, default=dict)
    artifact_path = Column(String, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    examination = relationship("Examination", back_populates="modality_results")

class ClinicalReport(Base):
    __tablename__ = "clinical_reports"

    id = Column(String, primary_key=True, default=generate_uuid)
    examination_id = Column(String, ForeignKey("examinations.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    status = Column(String, default="DRAFT")  # DRAFT, APPROVED, REVISED, REJECTED
    indication = Column(Text, nullable=True)
    findings_text = Column(Text, nullable=True)
    impression_text = Column(Text, nullable=True)
    recommendations_text = Column(Text, nullable=True)
    limitations = Column(Text, default="PRELIMINARY AI-GENERATED REPORT — REQUIRES QUALIFIED CLINICIAN REVIEW.")
    qa_validation_json = Column(JSON, default=dict)
    doctor_notes = Column(Text, nullable=True)
    approved_by = Column(String, nullable=True)
    approved_at = Column(DateTime, nullable=True)
    version = Column(Integer, default=1)
    created_at = Column(DateTime, default=utc_now)

    examination = relationship("Examination", back_populates="report")
