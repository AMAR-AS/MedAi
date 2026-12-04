from datetime import datetime, timezone
import re
from typing import Dict, Any, List

HIGH_RISK_CLINICAL_KEYWORDS = [
    "metastasis",
    "metastatic",
    "malignancy",
    "craniotomy",
    "stroke",
    "aneurysm",
    "appendicitis",
    "pulmonary embolism",
    "dissection"
]

def validate_clinical_report(report_dict: Dict[str, Any], source_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    AI Clinical Quality Assurance Agent:
    Validates report grounding, checks against hallucination of unsupported clinical entities,
    verifies section completeness and mandatory limitations disclaimers.
    """
    hallucination_flags: List[str] = []
    missing_sections: List[str] = []
    consistency_warnings: List[str] = []
    source_citations: List[Dict[str, Any]] = []

    findings_text = str(report_dict.get("findings_text", ""))
    impression_text = str(report_dict.get("impression_text", ""))
    recommendations_text = str(report_dict.get("recommendations_text", ""))
    limitations = str(report_dict.get("limitations", ""))

    combined_text = f"{findings_text} {impression_text} {recommendations_text}".lower()

    # 1. Section completeness check
    if not findings_text.strip():
        missing_sections.append("findings_text")
    if not impression_text.strip():
        missing_sections.append("impression_text")
    if not recommendations_text.strip():
        missing_sections.append("recommendations_text")
    if not limitations.strip():
        missing_sections.append("limitations")

    # 2. Extract allowed grounded vocabulary from source_data
    results = source_data.get("results", {})
    xray = results.get("xray", {})
    mri = results.get("mri", {})
    ecg = results.get("ecg", {})
    lab = results.get("lab", {})

    allowed_context = ""

    if xray:
        top_lbl = xray.get("top_finding", {}).get("label", "")
        allowed_context += f" xray chest radiograph {top_lbl.lower()} opacity consolidation infiltration cardiomegaly normal effusion edema pneumonia atelectasis fracture "
        for f in xray.get("findings", []):
            allowed_context += f" {f.get('label', '').lower()} "
        if top_lbl:
            source_citations.append({
                "source": xray.get("model_name", "Chest X-Ray DenseNet121"),
                "finding": top_lbl,
                "confidence": xray.get("top_finding", {}).get("probability")
            })

    if mri:
        tumor_detected = mri.get("tumor_detected", False)
        tumor_type = str(mri.get("tumor_type", "")).lower()
        allowed_context += f" mri brain brain tumor intracranial lesion {tumor_type} glioma meningioma pituitary "
        if tumor_detected:
            source_citations.append({
                "source": mri.get("model_name", "Brain MRI MONAI U-Net"),
                "finding": f"{mri.get('tumor_type')} ({mri.get('tumor_area_cm2')} cm²)",
                "confidence": mri.get("tumor_confidence")
            })

    if ecg:
        rhythm = str(ecg.get("rhythm_classification", "")).lower()
        hr = ecg.get("heart_rate_bpm")
        allowed_context += f" ecg electrocardiogram rhythm sinus {rhythm} arrhythmia tachycardia bradycardia heart rate {hr} "
        source_citations.append({
            "source": ecg.get("model_name", "1D ECG ResNet"),
            "finding": f"{ecg.get('rhythm_classification')} (HR {hr} bpm)",
            "confidence": ecg.get("confidence")
        })

    if lab:
        for t in lab.get("tests", []):
            name = str(t.get("test_name", "")).lower()
            val = t.get("value")
            unit = str(t.get("unit", "")).lower()
            allowed_context += f" {name} {val} {unit} wbc white blood crp protein hemoglobin platelets glucose creatinine "
            if t.get("status") in ["HIGH", "LOW", "CRITICAL_HIGH", "CRITICAL_LOW"]:
                source_citations.append({
                    "source": lab.get("model_name", "Laboratory Analysis"),
                    "finding": f"{t.get('test_name')} {val} {t.get('unit', '')} ({t.get('status')})",
                    "confidence": 1.0
                })

    # 3. Hallucination check against high-risk clinical keywords (Review Focus #1)
    for kw in HIGH_RISK_CLINICAL_KEYWORDS:
        if kw in combined_text and kw not in allowed_context:
            hallucination_flags.append(
                f"Unsupported clinical entity: '{kw}' is mentioned in the report text without supporting diagnostic source data."
            )

    # 4. Mandatory limitations & disclaimer check
    limitations_lower = limitations.lower()
    if "physician" not in limitations_lower and "clinical" not in limitations_lower and "interpretation" not in limitations_lower and "qualified" not in limitations_lower:
        consistency_warnings.append(
            "Limitations disclaimer does not explicitly state that physician clinical review is mandatory."
        )

    is_valid = (len(hallucination_flags) == 0) and (len(missing_sections) == 0)

    return {
        "is_valid": is_valid,
        "qa_status": "PASSED" if is_valid else "FAILED",
        "hallucination_flags": hallucination_flags,
        "missing_sections": missing_sections,
        "consistency_warnings": consistency_warnings,
        "source_citations": source_citations,
        "validation_timestamp": datetime.now(timezone.utc).isoformat()
    }
