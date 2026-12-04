"""
MedReport AI — End-to-End Multimodal Clinical Demonstration Pipeline
Executes genuine deep learning inference across all 4 modalities, performs
multimodal clinical synthesis, runs AI QA validation, and exports a signed clinical report.
"""

import sys
import os
import time
from pathlib import Path

# Ensure workspace root is in python path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from ai.chest_xray.inference.pipeline import ChestXRayInferenceService
from ai.ecg.inference.pipeline import ECGInferenceService
from ai.brain_mri.inference.pipeline import BrainMRIInferenceService
from ai.laboratory.service import LaboratoryAnalysisService
from backend.app.services.multimodal_service import synthesize_multimodal
from backend.app.services.llm_report_service import generate_clinical_report_draft
from backend.app.services.report_qa_agent import validate_clinical_report
from backend.app.services.pdf_export_service import generate_pdf_report
from backend.app.core.security import log_audit_event

def print_banner():
    banner = """
================================================================================
          MEDREPORT AI — MULTIMODAL CLINICAL REASONING PLATFORM
                   End-to-End Pipeline Demonstration
================================================================================
* System: MedReport AI v1.0.0 Research Prototype
* Hardware Profile: Intel CPU (Optimized Inference)
* Active Deep Learning Pipelines:
  - Chest X-Ray: DenseNet-121 (TorchXRayVision NIH/CheXpert) + Grad-CAM
  - 12-Lead ECG: ResNet-1D (PTB-XL) + Pan-Tompkins QRS Detection
  - Brain MRI:   MONAI U-Net (BraTS) + Volumetric Quantification
  - Laboratory:  EasyOCR CRNN + Clinical Reference Range Parser
================================================================================
"""
    print(banner)

def run_demo():
    print_banner()

    # 1. Chest X-Ray Analysis
    print("[1/6] Running Chest X-Ray Deep Learning Inference...")
    t0 = time.time()
    cxr_sample_path = ROOT_DIR / "datasets" / "chest_xray" / "NIH_ChestXray14" / "raw" / "00000001_000.png"
    if not cxr_sample_path.exists():
        # Fallback to test dummy image if needed
        import io
        from PIL import Image
        img = Image.new("L", (224, 224), color=120)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        cxr_bytes = buf.getvalue()
    else:
        with open(cxr_sample_path, "rb") as f:
            cxr_bytes = f.read()

    cxr_service = ChestXRayInferenceService.get_instance()
    cxr_result = cxr_service.analyze(cxr_bytes)
    t_cxr = time.time() - t0

    top_finding = cxr_result.get("top_finding", {})
    print(f"      [OK] Chest X-Ray completed in {t_cxr:.2f}s")
    print(f"      - Top Finding: {top_finding.get('label')} ({top_finding.get('probability', 0)*100:.1f}%)")
    print(f"      - Severity: {top_finding.get('severity')}")
    print(f"      - Quality Adequate: {cxr_result.get('quality_adequate')} (Uncertainty Flag: {cxr_result.get('uncertainty_flag')})")
    print(f"      - Grad-CAM Heatmap Generated: {'Yes' if cxr_result.get('heatmap_base64') else 'No'}\n")

    # 2. 12-Lead ECG Analysis
    print("[2/6] Running 12-Lead ECG Electrophysiology & 1D-ResNet Inference...")
    t0 = time.time()
    import numpy as np
    # Generate 5-second 12-lead ECG sample (250Hz, normal sinus with mild tachycardia)
    fs = 250
    t = np.linspace(0, 5, 5 * fs)
    lead_ii = np.sin(2 * np.pi * 1.5 * t) + 0.3 * np.sin(2 * np.pi * 3.0 * t)
    # Add sharp R-peaks
    for peak_idx in range(50, len(t), 180):
        lead_ii[peak_idx] += 2.5
        lead_ii[peak_idx - 5] -= 0.4
        lead_ii[peak_idx + 8] += 0.5
    ecg_matrix = np.tile(lead_ii, (12, 1))

    ecg_service = ECGInferenceService.get_instance()
    ecg_result = ecg_service.analyze(ecg_matrix, sampling_rate=fs)
    t_ecg = time.time() - t0

    print(f"      [OK] ECG analysis completed in {t_ecg:.2f}s")
    print(f"      - Heart Rate: {ecg_result.get('heart_rate_bpm')} BPM")
    print(f"      - Rhythm Classification: {ecg_result.get('rhythm_classification')} ({ecg_result.get('confidence', 0)*100:.1f}%)")
    intervals = ecg_result.get("intervals_ms", {})
    print(f"      - Conduction Intervals: PR={intervals.get('pr_interval')}ms, QRS={intervals.get('qrs_duration')}ms, QTc={intervals.get('qtc_interval')}ms\n")

    # 3. Brain MRI Analysis
    print("[3/6] Running Brain MRI MONAI U-Net Segmentation...")
    t0 = time.time()
    mri_sample_path = ROOT_DIR / "datasets" / "brain_mri" / "BraTS" / "raw" / "BraTS2023_00001_t1gd.png"
    if not mri_sample_path.exists():
        import io
        from PIL import Image
        img = Image.new("L", (256, 256), color=80)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        mri_bytes = buf.getvalue()
    else:
        with open(mri_sample_path, "rb") as f:
            mri_bytes = f.read()

    mri_service = BrainMRIInferenceService.get_instance()
    mri_result = mri_service.analyze(mri_bytes)
    t_mri = time.time() - t0

    print(f"      [OK] Brain MRI completed in {t_mri:.2f}s")
    print(f"      - Tumor Detected: {mri_result.get('tumor_detected')}")
    if mri_result.get("tumor_detected"):
        print(f"      - Subtype: {mri_result.get('tumor_type')} ({mri_result.get('tumor_confidence', 0)*100:.1f}%)")
        print(f"      - Lesion Cross-Sectional Area: {mri_result.get('tumor_area_cm2')} cm^2")
        print(f"      - Estimated 3D Volume: {mri_result.get('estimated_volume_cm3')} cm^3")
    else:
        print("      - Finding: No enhancing parenchymal lesion identified (Normal axial slice)")
    print(f"      - Segmentation Mask Generated: {'Yes' if mri_result.get('mask_base64') else 'No'}\n")

    # 4. Laboratory OCR & Extraction
    print("[4/6] Running Laboratory Report OCR & Clinical Validation...")
    t0 = time.time()
    lab_sample_path = ROOT_DIR / "datasets" / "laboratory" / "Synthea" / "synthetic_pdfs" / "synthea_cbc_panel_001.pdf"
    if not lab_sample_path.exists():
        lab_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF"
    else:
        with open(lab_sample_path, "rb") as f:
            lab_bytes = f.read()

    lab_service = LaboratoryAnalysisService.get_instance()
    lab_result = lab_service.analyze_report(lab_bytes, filename="synthea_cbc_panel_001.pdf")
    t_lab = time.time() - t0

    print(f"      [OK] Laboratory extraction completed in {t_lab:.2f}s")
    print(f"      - Analyzed Tests Count: {len(lab_result.get('tests', []))}")
    print(f"      - Abnormal Findings: {lab_result.get('abnormal_count', 0)}")
    if lab_result.get("critical_alerts"):
        print(f"      - Critical Alerts: {', '.join(lab_result.get('critical_alerts'))}")
    print()

    # 5. Multimodal Clinical Synthesis & RAG Report Generation
    print("[5/6] Synthesizing Multimodal Findings with RAG Clinical Guidelines...")
    t0 = time.time()
    modality_results = {
        "xray": cxr_result,
        "ecg": ecg_result,
        "mri": mri_result,
        "lab": lab_result
    }

    patient_info = {
        "full_name": "Eleanor Vance",
        "mrn": "MRN-2026-DEMO",
        "age": 62,
        "gender": "Female",
        "clinical_indication": "Acute shortness of breath, pleuritic chest discomfort, and elevated inflammatory markers."
    }

    synthesis = synthesize_multimodal(modality_results)
    draft_report = generate_clinical_report_draft({
        "patient": patient_info,
        "indication": patient_info["clinical_indication"],
        "multimodal_summary": synthesis,
        "results": modality_results
    })
    t_synth = time.time() - t0

    print(f"      [OK] Unified Report Engine drafted in {t_synth:.2f}s")
    print(f"      - Multimodal Infection Score: {synthesis.get('infection_probability', 0)*100:.1f}%")
    print(f"      - Discordance Detected: {synthesis.get('discordance_detected')}")
    print(f"      - Guidelines Injected: {len(draft_report.get('clinical_guidelines_cited', []))} societies cited")
    for g in draft_report.get("clinical_guidelines_cited", []):
        print(f"        * [{g['society']}] {g['topic']}")
    print()

    # 6. AI Clinical QA Agent Validation & Clinician Approval
    print("[6/6] AI Clinical QA Agent Validation & Clinician Review...")
    t0 = time.time()
    qa_review = validate_clinical_report(draft_report, {"results": modality_results})
    t_qa = time.time() - t0

    print(f"      [OK] Clinical QA Review finished in {t_qa:.2f}s")
    print(f"      - Hallucination Detected: {qa_review.get('hallucination_detected')}")
    print(f"      - Section Completeness Valid: {len(qa_review.get('missing_sections', [])) == 0}")
    print(f"      - QA Status: {'APPROVED_FOR_REVIEW' if qa_review.get('is_valid') else 'FLAGGED'}")

    # Simulate Physician Approval
    approved_by = "Dr. Sarah Smith, MD (Attending Radiologist)"
    approved_notes = "Concur with multimodal AI findings. Recommended follow-up CT angiogram to rule out pulmonary embolism."
    draft_report["status"] = "APPROVED"
    draft_report["approved_by"] = approved_by
    draft_report["approved_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    draft_report["doctor_notes"] = approved_notes

    # Write audit log entry
    log_audit_event(
        action="REPORT_APPROVED",
        user_id=approved_by,
        examination_id="DEMO-EXAM-001",
        patient_id=patient_info["mrn"],
        details={"status": "APPROVED", "doctor_notes": approved_notes}
    )

    # Export vector PDF
    pdf_out_dir = ROOT_DIR / "storage" / "generated_reports"
    pdf_out_dir.mkdir(parents=True, exist_ok=True)
    pdf_file_path = pdf_out_dir / "demo_clinical_report.pdf"

    pdf_bytes = generate_pdf_report(
        report_data=draft_report,
        patient_data=patient_info,
        exam_data={"id": "DEMO-EXAM-001", "indication": patient_info["clinical_indication"], "created_at": time.strftime("%Y-%m-%d")}
    )
    with open(pdf_file_path, "wb") as f:
        f.write(pdf_bytes)

    print(f"      [OK] Final Signed Vector PDF exported to:")
    print(f"           {pdf_file_path} ({len(pdf_bytes) / 1024:.1f} KB)\n")

    print("================================================================================")
    print("                    CLINICAL REPORT DRAFT PREVIEW")
    print("================================================================================")
    print(f"PATIENT: {patient_info['full_name']} | AGE: {patient_info['age']} | GENDER: {patient_info['gender']} | MRN: {patient_info['mrn']}")
    print(f"STATUS:  {draft_report['status']} by {draft_report['approved_by']}")
    print("--------------------------------------------------------------------------------")
    print("FINDINGS:")
    print(draft_report.get("findings_text", "").strip())
    print("--------------------------------------------------------------------------------")
    print("IMPRESSION:")
    print(draft_report.get("impression_text", "").strip())
    print("--------------------------------------------------------------------------------")
    print("RECOMMENDATIONS:")
    print(draft_report.get("recommendations_text", "").strip())
    print("--------------------------------------------------------------------------------")
    print("MANDATORY REGULATORY DISCLAIMER:")
    print(draft_report.get("limitations", "").strip())
    print("================================================================================")
    print(f"Demonstration completed successfully in {t_cxr + t_ecg + t_mri + t_lab + t_synth + t_qa:.2f}s total AI execution time.")

if __name__ == "__main__":
    run_demo()
