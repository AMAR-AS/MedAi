from backend.app.core.security import log_audit_event, require_write_role, require_authenticated
import os
import asyncio
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.database import get_db
from backend.app.db.models import Examination, ModalityResult, ClinicalReport
from backend.app.schemas.examination import ExaminationCreate, ExaminationResponse, ModalityResultResponse, ClinicalReportResponse
from backend.app.services.examination_service import create_examination, get_examination, list_examinations
from backend.app.services.xray_service import analyze_xray
from backend.app.services.mri_service import analyze_mri
from backend.app.services.ecg_service import analyze_ecg
from backend.app.services.lab_service import analyze_lab_report
from backend.app.services.multimodal_service import synthesize_multimodal
from backend.app.services.llm_service import generate_preliminary_clinical_report, get_llm_model_info
from backend.app.services.timeline_service import compare_examinations

router = APIRouter(prefix="/examinations", tags=["Examinations"])

MAX_UPLOAD_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB maximum upload limit

@router.post("/", response_model=ExaminationResponse)
def api_create_examination(exam_in: ExaminationCreate, db: Session = Depends(get_db), current_user=Depends(require_write_role)):
    return create_examination(db, exam_in)

@router.get("/", response_model=List[ExaminationResponse])
def api_list_examinations(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    return list_examinations(db, skip=skip, limit=limit)

@router.get("/models/info")
def api_get_models_info():
    """Returns metadata and hardware configuration for active AI models."""
    return {
        "status": "operational",
        "models": {
            "chest_xray": {
                "name": "DenseNet121-res224-all",
                "version": "1.5.7-xrv",
                "framework": "PyTorch / TorchXRayVision",
                "dataset": "NIH ChestX-ray14 + CheXpert + PadChest + MIMIC-CXR",
                "supported_modalities": ["PNG", "JPEG", "DICOM"]
            },
            "brain_mri": {
                "name": "MONAI-SegResNet-BraTS2018",
                "version": "0.4.8-bundle",
                "framework": "MONAI SegResNet / PyTorch",
                "dataset": "BraTS 2018 (official MONAI bundle, val mean Dice ~0.85)",
                "supported_modalities": ["PNG", "JPEG", "DICOM", "NIfTI (.nii, .nii.gz)"],
                "notes": "Official pretrained weights. Single-slice inputs expanded to 4-channel pseudo-volume."
            },
            "ecg": {
                "name": "ResNet1D-PTBXL",
                "version": "1.0.0",
                "framework": "PyTorch / SciPy / Pan-Tompkins",
                "dataset": "PTB-XL v1.0.3",
                "supported_modalities": ["CSV", "12-Lead", "Lead II", "PNG", "JPEG Trace"]
            },
            "laboratory": {
                "name": "EasyOCR-CRNN / MIMIC-IV Ingestion",
                "version": "1.7.2",
                "framework": "EasyOCR / PyPDF / Pandas",
                "dataset": "PhysioNet MIMIC-IV v2.2",
                "supported_modalities": ["PDF", "PNG", "JPEG", "CSV"]
            },
            "clinical_llm": get_llm_model_info()
        }
    }

@router.get("/{exam_id}", response_model=ExaminationResponse)
def api_get_examination(exam_id: str, db: Session = Depends(get_db)):
    exam = get_examination(db, exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Examination not found")
    return exam

@router.post("/{exam_id}/upload-modality", response_model=ModalityResultResponse)
async def api_upload_modality(
    exam_id: str,
    modality: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    exam = get_examination(db, exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Examination not found")

    file_bytes = await file.read()
    if len(file_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum permissible size of {MAX_UPLOAD_SIZE_BYTES // (1024*1024)} MB"
        )

    modality = modality.lower().strip()
    filename = file.filename or f"modality_{modality}.dat"
    file_ext = Path(filename).suffix.lower()

    # Medical file extension & security validation
    DISALLOWED_EXTENSIONS = {".exe", ".bat", ".cmd", ".sh", ".py", ".js", ".vbs", ".msi", ".dll", ".so"}
    if file_ext in DISALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Security alert: Executable file upload rejected ({file_ext})"
        )

    ALLOWED_EXTENSIONS = {
        "xray": {".png", ".jpg", ".jpeg", ".dcm", ".dicom"},
        "mri": {".png", ".jpg", ".jpeg", ".dcm", ".dicom", ".nii", ".gz"},
        "ecg": {".csv", ".txt", ".dat", ".hea", ".png", ".jpg", ".jpeg"},
        "lab": {".pdf", ".png", ".jpg", ".jpeg", ".txt", ".csv"}
    }
    if modality in ALLOWED_EXTENSIONS and file_ext and file_ext not in ALLOWED_EXTENSIONS[modality]:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{file_ext}' for modality '{modality}'. Permitted: {sorted(list(ALLOWED_EXTENSIONS[modality]))}"
        )

    # Persist uploaded artifact securely to storage/uploads/
    upload_dest = settings.UPLOAD_DIR / f"{exam_id}_{modality}_{Path(filename).name}"
    upload_dest.parent.mkdir(parents=True, exist_ok=True)
    with open(upload_dest, "wb") as f:
        f.write(file_bytes)

    # Offload CPU-intensive deep learning inference to thread pool to preserve async responsiveness
    if modality == "xray":
        analysis = await asyncio.to_thread(analyze_xray, file_bytes)
    elif modality == "mri":
        analysis = await asyncio.to_thread(analyze_mri, file_bytes)
    elif modality == "ecg":
        analysis = await asyncio.to_thread(analyze_ecg, file_bytes)
    elif modality == "lab":
        analysis = await asyncio.to_thread(analyze_lab_report, file_bytes, filename=filename)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported modality: {modality}")

    # Standardize structured response
    findings = {k: v for k, v in analysis.items() if k not in ["metrics"]}
    metrics = analysis.get("metrics", {})
    metrics["artifact_storage_path"] = str(upload_dest)
    metrics["processing_status"] = "SUCCESS" if not analysis.get("error") else "ERROR"

    mod_result = db.query(ModalityResult).filter(
        ModalityResult.examination_id == exam_id,
        ModalityResult.modality == modality
    ).first()

    if not mod_result:
        mod_result = ModalityResult(
            examination_id=exam_id,
            modality=modality,
            findings_json=findings,
            metrics_json=metrics,
            artifact_path=str(upload_dest)
        )
        db.add(mod_result)
    else:
        mod_result.findings_json = findings
        mod_result.metrics_json = metrics
        mod_result.artifact_path = str(upload_dest)

    if modality not in exam.modality_types:
        types = list(exam.modality_types)
        types.append(modality)
        exam.modality_types = types

    exam.status = "ANALYZING"
    db.commit()
    db.refresh(mod_result)
    return mod_result



@router.post("/{exam_id}/upload-mri-multimodal", response_model=ModalityResultResponse)
async def api_upload_mri_multimodal(
    exam_id: str,
    t1c: UploadFile = File(None),
    t1: UploadFile = File(None),
    t2: UploadFile = File(None),
    flair: UploadFile = File(None),
    file: UploadFile = File(None),
    db: Session = Depends(get_db),
    current_user=Depends(require_write_role),
):
    """
    Upload true multi-modal BraTS-style MRI.
    Provide any of t1c, t1, t2, flair (recommended all four), or a single `file` fallback.
    """
    exam = get_examination(db, exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Examination not found")

    channels = {}
    for name, up in (("t1c", t1c), ("t1", t1), ("t2", t2), ("flair", flair)):
        if up is not None and up.filename:
            channels[name] = await up.read()
    single = None
    if file is not None and file.filename:
        single = await file.read()

    if not channels and not single:
        raise HTTPException(status_code=400, detail="Provide t1c/t1/t2/flair files and/or file")

    analysis = await asyncio.to_thread(analyze_mri, single, channels if channels else None)
    findings = {k: v for k, v in analysis.items() if k not in ["metrics"]}
    metrics = analysis.get("metrics", {})

    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    upload_dest = settings.UPLOAD_DIR / f"{exam_id}_mri_multimodal.meta"
    upload_dest.write_text(",".join(channels.keys()) or "single")

    mod_result = db.query(ModalityResult).filter(
        ModalityResult.examination_id == exam_id,
        ModalityResult.modality == "mri",
    ).first()
    if not mod_result:
        mod_result = ModalityResult(
            examination_id=exam_id,
            modality="mri",
            findings_json=findings,
            metrics_json=metrics,
            artifact_path=str(upload_dest),
        )
        db.add(mod_result)
    else:
        mod_result.findings_json = findings
        mod_result.metrics_json = metrics
        mod_result.artifact_path = str(upload_dest)

    if "mri" not in (exam.modality_types or []):
        types = list(exam.modality_types or [])
        types.append("mri")
        exam.modality_types = types
    exam.status = "ANALYZING"
    db.commit()
    db.refresh(mod_result)
    return mod_result

@router.post("/{exam_id}/generate-report", response_model=ClinicalReportResponse)
def api_generate_report(exam_id: str, db: Session = Depends(get_db), current_user=Depends(require_write_role)):
    exam = get_examination(db, exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Examination not found")

    results_dict = {}
    for r in exam.modality_results:
        results_dict[r.modality] = r.findings_json

    # 1. Synthesize Multimodal findings
    multimodal_summary = synthesize_multimodal(results_dict)

    # 2. Draft clinical report with RAG grounding
    payload = {
        "patient": {
            "mrn": exam.patient.mrn if exam.patient else "MRN-UNKNOWN",
            "full_name": exam.patient.full_name if exam.patient else "Anonymous Patient",
            "age": exam.patient.age if exam.patient else 50,
            "gender": exam.patient.gender if exam.patient else "Unknown",
            "medical_history": exam.patient.medical_history if exam.patient else "None noted"
        },
        "indication": exam.clinical_indication or "Multimodal medical analysis",
        "results": results_dict,
        "multimodal_summary": multimodal_summary
    }

    draft = generate_preliminary_clinical_report(payload)

    # 3. Store report in DB
    report = db.query(ClinicalReport).filter(ClinicalReport.examination_id == exam_id).first()
    if not report:
        report = ClinicalReport(
            examination_id=exam_id,
            status="DRAFT",
            indication=draft["indication"],
            findings_text=draft["findings_text"],
            impression_text=draft["impression_text"],
            recommendations_text=draft["recommendations_text"],
            limitations=draft["limitations"],
            qa_validation_json=draft["qa_validation"],
            version=1
        )
        db.add(report)
    else:
        report.findings_text = draft["findings_text"]
        report.impression_text = draft["impression_text"]
        report.recommendations_text = draft["recommendations_text"]
        report.limitations = draft["limitations"]
        report.qa_validation_json = draft["qa_validation"]

    exam.status = "COMPLETED"
    db.commit()
    db.refresh(report)
    return report

@router.get("/{exam_id}/compare/{previous_exam_id}")
def api_compare_examinations(exam_id: str, previous_exam_id: str, db: Session = Depends(get_db)):
    curr_exam = get_examination(db, exam_id)
    if not curr_exam:
        raise HTTPException(status_code=404, detail="Current examination not found")
    prev_exam = get_examination(db, previous_exam_id)
    if not prev_exam:
        raise HTTPException(status_code=404, detail="Previous examination not found")

    return compare_examinations(curr_exam, prev_exam)

@router.post("/demo/load-case/{case_id}", response_model=ExaminationResponse)
async def api_load_demo_case(case_id: str, db: Session = Depends(get_db)):
    """
    Loads authentic clinical demonstration cases using real diagnostic files from disk,
    executes real deep learning inference pipelines, and returns fully processed examination.
    """
    from backend.app.db.models import Patient
    case_configs = {
        "case_01": {
            "name": "NIH Research Cohort (Patient 27426)", "mrn": "NIH-00027426", "age": 58, "gender": "F",
            "history": "Authentic de-identified thoracic radiograph from NIH Clinical Center (ChestX-ray14)",
            "indication": "Radiographic thoracic evaluation & automated pathology screening",
            "modalities": ["xray"],
            "files": {
                "xray": Path("demo_data/cases/case_01_pneumonia/chest_xray.png")
            }
        },
        "case_02": {
            "name": "Neuro-Oncology Demo (Subject 10002428)", "mrn": "MIMIC-10002428", "age": 49, "gender": "M",
            "history": "Brain MRI research case with laboratory correlation (demo assets)",
            "indication": "Suspected intracranial mass — MRI + lab correlation",
            "modalities": ["mri", "lab"],
            "files": {
                "mri": Path("demo_data/cases/case_02_brain_tumor/brain_mri.png"),
                "lab": Path("demo_data/cases/case_02_brain_tumor/lab_observations.csv")
            }
        },
        "case_03": {
            "name": "PhysioNet PTB-XL Cohort (Record 06000)", "mrn": "PTBXL-06000", "age": 64, "gender": "M",
            "history": "Authentic 12-lead ECG waveform from PhysioNet PTB-XL v1.0.3 (Record 06000, 100 Hz WFDB)",
            "indication": "Cardiology electrophysiology analysis & rhythm characterization",
            "modalities": ["ecg"],
            "files": {
                "ecg": Path("demo_data/cases/case_03_cardiac_arrhythmia/ecg_lead_ii.csv")
            }
        },
        "case_04": {
            "name": "Full Multimodal Demo (Patient 00000001)", "mrn": "NIH-00000001", "age": 58, "gender": "M",
            "history": "Multimodal research case: CXR + Brain MRI + Lab",
            "indication": "Multimodal clinical correlation (CXR, MRI, laboratory)",
            "modalities": ["xray", "mri", "lab"],
            "files": {
                "xray": Path("demo_data/cases/case_04_full_multimodal/chest_xray.png"),
                "mri": Path("demo_data/cases/case_04_full_multimodal/brain_mri.png"),
                "lab": Path("demo_data/cases/case_04_full_multimodal/lab_report.pdf")
            }
        }
    }

    config = case_configs.get(case_id.lower())
    if not config:
        raise HTTPException(status_code=404, detail=f"Case configuration '{case_id}' not found")

    # 1. Create or get patient
    patient = db.query(Patient).filter(Patient.mrn == config["mrn"]).first()
    if not patient:
        patient = Patient(
            mrn=config["mrn"],
            full_name=config["name"],
            age=config["age"],
            gender=config["gender"],
            medical_history=config["history"]
        )
        db.add(patient)
        db.commit()
        db.refresh(patient)

    # 2. Create Examination
    exam = Examination(
        patient_id=patient.id,
        modality_types=config["modalities"],
        clinical_indication=config["indication"],
        notes=f"Clinical Demo Case: {config['name']}",
        status="ANALYZING"
    )
    db.add(exam)
    db.commit()
    db.refresh(exam)

    # 3. Execute deep learning pipelines on genuine files from disk
    results_dict = {}
    for mod, file_path in config["files"].items():
        if not file_path.exists():
            continue
        with open(file_path, "rb") as f:
            file_bytes = f.read()

        if mod == "xray":
            analysis = await asyncio.to_thread(analyze_xray, file_bytes)
        elif mod == "mri":
            analysis = await asyncio.to_thread(analyze_mri, file_bytes)
        elif mod == "ecg":
            analysis = await asyncio.to_thread(analyze_ecg, file_bytes)
        elif mod == "lab":
            analysis = await asyncio.to_thread(analyze_lab_report, file_bytes, filename=file_path.name)
        else:
            continue

        findings = {k: v for k, v in analysis.items() if k not in ["metrics"]}
        metrics = analysis.get("metrics", {})
        results_dict[mod] = findings

        mod_res = ModalityResult(
            examination_id=exam.id,
            modality=mod,
            findings_json=findings,
            metrics_json=metrics,
            artifact_path=str(file_path)
        )
        db.add(mod_res)

    db.commit()

    # 4. Synthesize Multimodal Findings & Draft Report
    multimodal_summary = synthesize_multimodal(results_dict)
    report_payload = {
        "patient": {
            "mrn": patient.mrn,
            "full_name": patient.full_name,
            "age": patient.age,
            "gender": patient.gender,
            "medical_history": patient.medical_history
        },
        "indication": exam.clinical_indication,
        "results": results_dict,
        "multimodal_summary": multimodal_summary
    }
    draft = generate_preliminary_clinical_report(report_payload)

    report = ClinicalReport(
        examination_id=exam.id,
        status="DRAFT",
        indication=draft["indication"],
        findings_text=draft["findings_text"],
        impression_text=draft["impression_text"],
        recommendations_text=draft["recommendations_text"],
        limitations=draft["limitations"],
        qa_validation_json=draft["qa_validation"],
        version=1
    )
    db.add(report)

    exam.status = "COMPLETED"
    db.commit()
    db.refresh(exam)
    return exam

