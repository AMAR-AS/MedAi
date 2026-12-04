from typing import Dict, Any, List, Optional

def synthesize_multimodal(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fuses findings across multiple diagnostic modalities, identifies clinical correlations,
    detects discordances, and evaluates patient-level clinical risk.
    """
    xray = results.get("xray", {})
    mri = results.get("mri", {})
    ecg = results.get("ecg", {})
    lab = results.get("lab", {})

    correlations: List[Dict[str, Any]] = []
    discordances: List[Dict[str, Any]] = []
    missing_examinations: List[str] = []
    unified_findings: List[Dict[str, Any]] = []

    # 1. Inspect X-Ray
    xray_top = xray.get("top_finding", {})
    xray_label = xray_top.get("label", "Normal")
    xray_prob = xray_top.get("probability", 0.0)
    
    if xray_label != "Normal" and xray_prob >= 0.60:
        unified_findings.append({
            "modality": "xray",
            "finding": f"Radiographic {xray_label}",
            "confidence": xray_prob,
            "evidence": "Chest Radiograph CNN + Grad-CAM localized opacity"
        })

    # 2. Inspect Lab
    lab_tests = lab.get("tests", [])
    high_wbc = next((t for t in lab_tests if "WBC" in t.get("test_name", "").upper() and t.get("status") in ["HIGH", "CRITICAL_HIGH"]), None)
    high_crp = next((t for t in lab_tests if "CRP" in t.get("test_name", "").upper() and t.get("status") in ["HIGH", "CRITICAL_HIGH"]), None)
    abnormal_labs = [t for t in lab_tests if t.get("status") in ["HIGH", "LOW", "CRITICAL_HIGH", "CRITICAL_LOW"]]

    for ab in abnormal_labs:
        unified_findings.append({
            "modality": "lab",
            "finding": f"{ab['test_name']} ({ab['status']}): {ab['value']} {ab.get('unit', '')}",
            "confidence": 1.0,
            "evidence": f"Standard clinical chemistry (Ref: {ab.get('reference_range', 'N/A')})"
        })

    # 3. Inspect ECG
    ecg_rhythm = ecg.get("rhythm_classification", "")
    ecg_hr = ecg.get("heart_rate_bpm", 0)
    if ecg_rhythm and ecg_rhythm != "Normal Sinus Rhythm":
        unified_findings.append({
            "modality": "ecg",
            "finding": f"Cardiology: {ecg_rhythm} (HR: {ecg_hr} bpm)",
            "confidence": ecg.get("confidence", 0.90),
            "evidence": "1D-CNN Rhythm Classifier and RR Interval Variance"
        })

    # 4. Inspect MRI
    mri_tumor = mri.get("tumor_detected", False)
    mri_type = mri.get("tumor_type")
    mri_area = mri.get("tumor_area_cm2", 0.0)
    mri_vol = mri.get("estimated_volume_cm3", 0.0)
    if mri_tumor:
        unified_findings.append({
            "modality": "mri",
            "finding": f"Neuro-oncology: {mri_type or 'Intracranial Lesion'} ({mri_area} cm², est. vol {mri_vol} cm³)",
            "confidence": mri.get("tumor_confidence", 0.90),
            "evidence": "Brain MRI U-Net Segmentation Contour"
        })

    # --- Cross-Modality Correlation Rules ---

    # Rule A: Pulmonary Infection Correlation (CXR Infiltration/Pneumonia + Lab High WBC/CRP)
    if xray_label in ["Pneumonia", "Infiltration"] and (high_wbc or high_crp):
        markers = []
        if high_wbc:
            markers.append(f"Leukocytosis (WBC {high_wbc['value']})")
        if high_crp:
            markers.append(f"Elevated CRP ({high_crp['value']})")
        marker_str = " and ".join(markers)

        correlations.append({
            "modalities": ["xray", "lab"],
            "category": "Infectious Pneumonitis",
            "confidence": "High",
            "observation": f"Elevated systemic inflammatory markers ({marker_str}) corroborate focal pulmonary opacities observed on chest radiograph, strongly favoring an active lower respiratory tract infection / pneumonia."
        })

    # Rule B: Cardiopulmonary Correlation vs Discordance
    if xray_label == "Cardiomegaly":
        if ecg_rhythm in ["Atrial Fibrillation", "Sinus Tachycardia"]:
            correlations.append({
                "modalities": ["xray", "ecg"],
                "category": "Cardiomegaly with Arrhythmia",
                "confidence": "High",
                "observation": f"Radiographic cardiomegaly coincides with electrophysiologic {ecg_rhythm} (HR {ecg_hr} bpm), indicating combined structural cardiac dilation and rhythm instability."
            })
        elif ecg_rhythm == "Normal Sinus Rhythm":
            # Review Focus #4: Discordance between CXR cardiomegaly and normal ECG
            discordances.append({
                "category": "Structural vs Electrophysiological Discordance",
                "modalities": ["xray", "ecg"],
                "description": "Chest radiograph indicates enlarged cardiac silhouette (Cardiomegaly), whereas 12-lead ECG shows normal sinus rhythm without standard voltage criteria for left ventricular hypertrophy.",
                "action_recommended": "Recommend formal transthoracic echocardiogram (TTE) to evaluate chamber dimensions, pericardial effusion, and left ventricular ejection fraction."
            })

    # Rule C: Neuro-Oncology Synthesis
    if mri_tumor:
        correlations.append({
            "modalities": ["mri"],
            "category": "Intracranial Space-Occupying Mass",
            "confidence": "High",
            "observation": f"Axial MRI demonstrates localized hyperintense lesion consistent with {mri_type} (segmented area: {mri_area} cm², estimated volume: {mri_vol} cm³)."
        })
        if not ecg:
            missing_examinations.append("ecg")
        if not lab:
            missing_examinations.append("lab")

    # Suggested follow-up checks
    if xray and not lab:
        missing_examinations.append("lab")
    if xray_label == "Cardiomegaly" and "echocardiogram" not in missing_examinations:
        missing_examinations.append("echocardiogram")

    # Deduplicate missing exams
    missing_examinations = list(dict.fromkeys(missing_examinations))

    # Calculate overall clinical risk tier
    if mri_tumor or (ecg_rhythm == "Atrial Fibrillation" and ecg_hr > 120) or any(t.get("status") in ["CRITICAL_HIGH", "CRITICAL_LOW"] for t in lab_tests):
        risk_level = "High"
    elif xray_label in ["Pneumonia", "Cardiomegaly"] or len(abnormal_labs) >= 2 or ecg_rhythm != "Normal Sinus Rhythm":
        risk_level = "Moderate"
    else:
        risk_level = "Low"

    # Patient & Encounter Linkage Verification (Section 9 Compliance)
    patient_ids = set()
    for mod_key in ["xray", "mri", "ecg", "lab"]:
        mod_dict = results.get(mod_key, {})
        if isinstance(mod_dict, dict):
            pid = mod_dict.get("patient_id")
            if pid:
                patient_ids.add(str(pid))

    if len(patient_ids) > 1:
        linkage_status = "UNLINKED_DISPARATE_DATASETS"
        correlations = [{
            "category": "Cross-Modal Correlation Unavailable",
            "modalities": list(results.keys()),
            "confidence": "N/A",
            "observation": "Cross-modal clinical correlation is unavailable: Modalities originate from disparate clinical cohorts without authentic patient or encounter linkage. Analyzed as independent single-modality evaluations."
        }]
        discordances = []
    elif len(patient_ids) == 1:
        linkage_status = "VERIFIED_SAME_PATIENT"
    else:
        linkage_status = "ENCOUNTER_LINKED"

    return {
        "unified_findings": unified_findings,
        "correlations": correlations,
        "discordances": discordances,
        "missing_examinations": missing_examinations,
        "risk_level": risk_level,
        "encounter_linkage_status": linkage_status,
        "total_modalities_analyzed": len([k for k in ["xray", "mri", "ecg", "lab"] if k in results and results[k]]),
        "multimodal_disclaimer": "PRELIMINARY MULTIMODAL SYNTHESIS — Requires qualified clinician evaluation. Does not replace autonomous diagnosis."
    }

