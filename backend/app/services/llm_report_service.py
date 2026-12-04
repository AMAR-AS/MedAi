"""
Unified Multimodal AI Clinical Report Generation Engine
Combines structured Deep Learning predictions, RAG Clinical Guidelines, and automated QA verification.
"""

import os
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from backend.app.services.report_qa_agent import validate_clinical_report
from ai.report_engine.rag_guidelines import retrieve_relevant_guidelines
from backend.app.core.config import settings

def normalize_multimodal_evidence(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalizes findings across all 4 modalities into a uniform clinical schema
    preserving model names, versions, dataset sources, confidence levels, and uncertainty flags.
    """
    results = data.get("results", {})
    xray = results.get("xray", {})
    mri = results.get("mri", {})
    ecg = results.get("ecg", {})
    lab = results.get("lab", {})

    evidence: Dict[str, Any] = {
        "modalities_present": [k for k in ["xray", "mri", "ecg", "lab"] if k in results and results[k]],
        "items": []
    }

    # 1. Radiology (CXR)
    if xray:
        top_f = xray.get("top_finding", {})
        evidence["items"].append({
            "modality": "Chest Radiography (CXR)",
            "primary_finding": top_f.get("label", "Normal"),
            "confidence_pct": int(top_f.get("probability", 0.0) * 100),
            "severity": top_f.get("severity", "Normal"),
            "measurements": {
                "estimated_opacity_coverage_pct": xray.get("metrics", {}).get("estimated_opacity_coverage_pct", 0.0),
                "resolution": xray.get("metrics", {}).get("image_dimensions", "N/A")
            },
            "model_metadata": {
                "name": xray.get("model_name", "DenseNet121-ChestXRay"),
                "version": xray.get("model_version", "1.5.7-xrv"),
                "source": xray.get("dataset_source", "NIH ChestX-ray14 / CheXpert")
            },
            "quality_adequate": xray.get("quality_adequate", True),
            "uncertainty_flag": xray.get("uncertainty_flag", False)
        })

    # 2. Neuro-Oncology (Brain MRI)
    if mri:
        tumor_detected = mri.get("tumor_detected", False)
        evidence["items"].append({
            "modality": "Brain MRI (Axial)",
            "tumor_detected": tumor_detected,
            "primary_finding": mri.get("tumor_type", "No Space-Occupying Lesion") if tumor_detected else "Normal Parenchyma",
            "confidence_pct": int(mri.get("tumor_confidence", 0.95) * 100),
            "measurements": {
                "cross_sectional_area_cm2": mri.get("tumor_area_cm2", 0.0),
                "estimated_volume_cm3": mri.get("estimated_volume_cm3", 0.0),
                "slice_plane": mri.get("metrics", {}).get("slice_plane", "Axial")
            },
            "model_metadata": {
                "name": mri.get("model_name", "MONAI-BraTS-UNet"),
                "version": mri.get("model_version", "1.0.0"),
                "source": mri.get("dataset_source", "BraTS Continuous Release")
            },
            "quality_adequate": mri.get("quality_adequate", True),
            "uncertainty_flag": mri.get("uncertainty_flag", False)
        })

    # 3. Cardiology (ECG)
    if ecg:
        rhythm = ecg.get("rhythm_classification", "Normal Sinus Rhythm")
        evidence["items"].append({
            "modality": "12-Lead Electrocardiogram (ECG)",
            "primary_finding": rhythm,
            "confidence_pct": int(ecg.get("confidence", 0.90) * 100),
            "measurements": {
                "heart_rate_bpm": ecg.get("heart_rate_bpm", 0),
                "intervals_ms": ecg.get("intervals_ms", {})
            },
            "model_metadata": {
                "name": ecg.get("model_name", "ResNet1D-PTBXL"),
                "version": ecg.get("model_version", "1.0.0"),
                "source": ecg.get("dataset_source", "PTB-XL v1.0.3")
            },
            "quality_adequate": ecg.get("quality_adequate", True),
            "uncertainty_flag": ecg.get("uncertainty_flag", False)
        })

    # 4. Clinical Laboratory
    if lab:
        tests = lab.get("tests", [])
        abnormal = [t for t in tests if t.get("status") in ["HIGH", "LOW", "CRITICAL_HIGH", "CRITICAL_LOW"]]
        evidence["items"].append({
            "modality": "Clinical Laboratory Analysis",
            "primary_finding": f"{len(abnormal)} Abnormal Analyte(s)" if abnormal else "All Analytes Within Reference Limits",
            "confidence_pct": 100,
            "measurements": {
                "total_tests": lab.get("total_tests", len(tests)),
                "abnormal_count": len(abnormal),
                "critical_alerts": lab.get("critical_alerts", [])
            },
            "abnormal_tests": abnormal,
            "model_metadata": {
                "name": lab.get("model_name", "EasyOCR-CRNN"),
                "version": lab.get("model_version", "1.7.2"),
                "source": lab.get("dataset_source", "Synthea Clinical Lab Standard")
            },
            "quality_adequate": lab.get("quality_adequate", True),
            "uncertainty_flag": lab.get("uncertainty_flag", False)
        })

    return evidence

def generate_clinical_report_draft(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Synthesizes normalized multimodal evidence, retrieves RAG clinical guidelines,
    and formats an evidence-grounded preliminary medical report draft.
    """
    patient = data.get("patient", {})
    indication = data.get("indication", "Routine Clinical Diagnostic Evaluation")
    multimodal_summary = data.get("multimodal_summary", {})
    results = data.get("results", {})

    evidence = normalize_multimodal_evidence(data)

    # 1. Build Observations Section
    obs_lines: List[str] = []
    findings_for_rag: List[str] = []

    for item in evidence["items"]:
        mod = item["modality"]
        finding = item["primary_finding"]
        conf = item["confidence_pct"]
        model = item["model_metadata"]["name"]
        source = item["model_metadata"]["source"]
        
        obs_lines.append(f"• {mod.upper()}:")
        obs_lines.append(f"  - Model: {model} [Grounded in {source}] | Model Confidence: {conf}%")
        
        if "Chest Radiography" in mod:
            cov = item["measurements"].get("estimated_opacity_coverage_pct", 0.0)
            if finding == "Normal":
                obs_lines.append("  - Radiographic Interpretation: Clear lung fields bilaterally without acute focal airspace consolidation or pleural effusion.")
            else:
                obs_lines.append(f"  - Radiographic Finding: Features consistent with {finding.upper()}.")
                obs_lines.append(f"  - Grad-CAM Attribution: Saliency map demonstrates localized opacity covering ~{cov}% of pulmonary field.")
                findings_for_rag.append(finding)

        elif "Brain MRI" in mod:
            if item.get("tumor_detected"):
                area = item["measurements"].get("cross_sectional_area_cm2", 0.0)
                vol = item["measurements"].get("estimated_volume_cm3", 0.0)
                obs_lines.append(f"  - Neuro-Oncologic Finding: Focal hyperintense mass lesion identified with morphology consistent with {finding.upper()}.")
                obs_lines.append(f"  - MONAI Quantitative Volumetrics: Cross-sectional area = {area} cm²; Estimated 3D volume = {vol} cm³.")
                findings_for_rag.append(f"Intracranial Lesion / {finding}")
            else:
                obs_lines.append("  - Neuro-Oncologic Finding: Symmetrical intracranial parenchyma without space-occupying lesion or abnormal mass effect.")

        elif "ECG" in mod:
            hr = item["measurements"].get("heart_rate_bpm", 0)
            intervals = item["measurements"].get("intervals_ms", {})
            obs_lines.append(f"  - Cardiac Rhythm Classification: {finding.upper()} (Ventricular Rate: {hr} BPM).")
            if intervals:
                obs_lines.append(f"  - Measured Intervals: PR {intervals.get('pr_interval', 160)} ms | QRS {intervals.get('qrs_duration', 85)} ms | QTc {intervals.get('qtc_interval', 400)} ms.")
            if finding != "Normal Sinus Rhythm":
                findings_for_rag.append(finding)

        elif "Laboratory" in mod:
            abnormal = item.get("abnormal_tests", [])
            if abnormal:
                obs_lines.append(f"  - Laboratory Findings: Flagged {len(abnormal)} abnormal analyte(s):")
                for a in abnormal:
                    obs_lines.append(f"    * {a['test_name']}: {a['value']} {a.get('unit', '')} [{a.get('status', 'HIGH')}] (Reference: {a.get('reference_range', 'N/A')})")
                    findings_for_rag.append(a["test_name"])
            else:
                obs_lines.append("  - Laboratory Findings: All evaluated clinical chemistry and hematologic analytes fall within established institutional reference intervals.")

        if item.get("uncertainty_flag"):
            obs_lines.append("  - [!] UNCERTAINTY NOTICE: Scan/signal quality borderline; manual clinical correlation advised.")

    findings_text = "CLINICAL DIAGNOSTIC OBSERVATIONS (EVIDENCE-GROUNDED):\n" + "\n".join(obs_lines)

    # 2. Build Multimodal Impression Section
    impression_lines: List[str] = []
    correlations = multimodal_summary.get("correlations", [])
    if correlations:
        impression_lines.append("MULTIMODAL CLINICAL SYNTHESIS:")
        for idx, c in enumerate(correlations, 1):
            impression_lines.append(f"{idx}. [{c.get('category')}]: {c.get('observation')}")
    else:
        # Generate impressions based on primary findings
        counter = 1
        for item in evidence["items"]:
            if item["primary_finding"] not in ["Normal", "Normal Parenchyma", "Normal Sinus Rhythm", "All Analytes Within Reference Limits"]:
                impression_lines.append(f"{counter}. Diagnostic evidence of {item['primary_finding']} identified on {item['modality']}.")
                counter += 1
        if not impression_lines:
            impression_lines.append("1. No acute abnormal findings identified across evaluated diagnostic modalities.")

    impression_text = "\n".join(impression_lines)

    # 3. Retrieve RAG Clinical Practice Guidelines
    rag_guidelines = retrieve_relevant_guidelines(findings_for_rag)

    # 4. Build Recommendations Section
    rec_lines: List[str] = []
    discordances = multimodal_summary.get("discordances", [])
    if discordances:
        rec_lines.append("• CLINICAL DISCORDANCE NOTICES:")
        for d in discordances:
            rec_lines.append(f"  - {d.get('description')}")
            rec_lines.append(f"    Recommended Action: {d.get('action_recommended')}")

    if rag_guidelines:
        rec_lines.append("• CLINICAL PRACTICE GUIDELINES (EVIDENCE-BASED NEXT STEPS):")
        for g in rag_guidelines:
            rec_lines.append(f"  - Guideline: {g['guideline']} ({g['citation']})")
            for r in g["recommendations"]:
                rec_lines.append(f"    * {r}")

    missing = multimodal_summary.get("missing_examinations", [])
    if missing:
        rec_lines.append(f"• SUGGESTED COMPLEMENTARY EXAMINATIONS: {', '.join(m.upper() for m in missing)}.")

    rec_lines.append("• MANDATORY PHYSICIAN ACTION: Correlate all AI findings with patient presenting symptoms, physical examination, and serial vitals.")
    rec_lines.append("• Clinician review, amendment, and electronic sign-off required prior to therapeutic decisions.")

    recommendations_text = "RECOMMENDATIONS & CLINICAL MANAGEMENT GUIDANCE:\n" + "\n".join(rec_lines)

    limitations = (
        "PRELIMINARY AI-GENERATED REPORT — REQUIRES QUALIFIED CLINICIAN REVIEW. "
        "This document is algorithmically synthesized from structured diagnostic findings. "
        "It provides preliminary clinical decision support and is NOT an autonomous or definitive diagnosis. "
        "Mandatory evaluation, editing, and sign-off by a qualified licensed physician is required prior to clinical action."
    )

    draft_report = {
        "status": "DRAFT",
        "indication": indication,
        "findings_text": findings_text,
        "impression_text": impression_text,
        "recommendations_text": recommendations_text,
        "limitations": limitations,
        "rag_guidelines": rag_guidelines,
        "normalized_evidence": evidence,
        "generated_at": datetime.now(timezone.utc).isoformat()
    }

    # 5. Run Enhanced AI Quality Assurance Agent
    qa_result = validate_clinical_report(draft_report, data)
    draft_report["qa_validation"] = qa_result

    return draft_report
