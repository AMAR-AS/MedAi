import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.db.database import Base
from backend.app.db.models import Patient, Examination, ModalityResult, ClinicalReport
from backend.app.schemas.patient import PatientCreate
from backend.app.schemas.examination import ExaminationCreate
from backend.app.services.patient_service import create_patient, get_patient_by_mrn
from backend.app.services.examination_service import create_examination, get_examination

@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()

def test_create_patient_and_examination(db_session):
    patient_data = PatientCreate(
        mrn="MRN-2026-001",
        full_name="Eleanor Vance",
        age=58,
        gender="F",
        medical_history="Hypertension, chronic dry cough"
    )
    patient = create_patient(db_session, patient_data)
    assert patient.id is not None
    assert patient.mrn == "MRN-2026-001"
    assert patient.full_name == "Eleanor Vance"

    exam_data = ExaminationCreate(
        patient_id=patient.id,
        modality_types=["xray", "ecg", "lab"],
        clinical_indication="Evaluate dyspnea and persistent cough"
    )
    exam = create_examination(db_session, exam_data)
    assert exam.id is not None
    assert exam.patient_id == patient.id
    assert exam.status == "PENDING"
    assert "xray" in exam.modality_types

def test_modality_result_and_report_relations(db_session):
    patient = create_patient(
        db_session,
        PatientCreate(mrn="MRN-TEST-02", full_name="John Radiologist", age=45, gender="M")
    )
    exam = create_examination(
        db_session,
        ExaminationCreate(patient_id=patient.id, modality_types=["xray"], clinical_indication="Routine pre-op")
    )
    
    # Add modality result
    mod_result = ModalityResult(
        examination_id=exam.id,
        modality="xray",
        findings_json={"findings": [{"label": "Normal", "probability": 0.94}]},
        metrics_json={"quality": "Adequate", "uncertainty_flag": False}
    )
    db_session.add(mod_result)
    db_session.commit()

    # Add clinical report draft
    report = ClinicalReport(
        examination_id=exam.id,
        status="DRAFT",
        indication="Routine pre-op",
        findings_text="No active pulmonary infiltrates identified.",
        impression_text="Normal chest radiograph.",
        recommendations_text="Routine clinical correlation.",
        version=1
    )
    db_session.add(report)
    db_session.commit()

    retrieved_exam = get_examination(db_session, exam.id)
    assert len(retrieved_exam.modality_results) == 1
    assert retrieved_exam.modality_results[0].modality == "xray"
    assert retrieved_exam.report.status == "DRAFT"

