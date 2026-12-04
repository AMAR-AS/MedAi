from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

def build_patient_timeline(patient, examinations: List[Any]) -> Dict[str, Any]:
    """
    Constructs a chronological medical timeline of all examinations, diagnostic tests,
    and approved clinical reports for a patient.
    """
    sorted_exams = sorted(examinations, key=lambda e: e.created_at)
    timeline_events = []

    for exam in sorted_exams:
        modalities_data = []
        for r in exam.modality_results:
            findings = r.findings_json or {}
            metrics = r.metrics_json or {}
            mod_summary = {
                "modality": r.modality,
                "created_at": r.created_at.isoformat() if r.created_at else None
            }
            if r.modality == "xray":
                top = findings.get("top_finding", {})
                mod_summary["highlight"] = f"{top.get('label', 'Normal')} ({int(top.get('probability', 0)*100)}%)"
            elif r.modality == "mri":
                detected = findings.get("tumor_detected", False)
                if detected:
                    mod_summary["highlight"] = f"{findings.get('tumor_type')} ({findings.get('tumor_area_cm2')} cm²)"
                else:
                    mod_summary["highlight"] = "No Intracranial Mass"
            elif r.modality == "ecg":
                mod_summary["highlight"] = f"{findings.get('rhythm_classification')} ({findings.get('heart_rate_bpm')} BPM)"
            elif r.modality == "lab":
                mod_summary["highlight"] = f"{findings.get('total_tests', 0)} tests ({findings.get('abnormal_count', 0)} abnormal)"
            modalities_data.append(mod_summary)

        rep = exam.report
        report_summary = None
        if rep:
            report_summary = {
                "status": rep.status,
                "version": rep.version,
                "approved_by": rep.approved_by,
                "approved_at": rep.approved_at.isoformat() if rep.approved_at else None,
                "summary": rep.impression_text[:120] + "..." if rep.impression_text and len(rep.impression_text) > 120 else rep.impression_text
            }

        event = {
            "examination_id": exam.id,
            "created_at": exam.created_at.isoformat() if exam.created_at else None,
            "clinical_indication": exam.clinical_indication,
            "status": exam.status,
            "modalities": exam.modality_types,
            "modality_highlights": modalities_data,
            "report": report_summary
        }
        timeline_events.append(event)

    return {
        "patient_id": patient.id,
        "mrn": patient.mrn,
        "full_name": patient.full_name,
        "age": patient.age,
        "gender": patient.gender,
        "total_examinations": len(examinations),
        "timeline_events": timeline_events
    }

def compare_examinations(current_exam, previous_exam) -> Dict[str, Any]:
    """
    Performs longitudinal quantitative and qualitative comparison between
    current and previous patient diagnostic examinations.
    """
    interval_days = 0
    if current_exam.created_at and previous_exam.created_at:
        delta = current_exam.created_at - previous_exam.created_at
        interval_days = abs(delta.days)

    curr_results = {r.modality: r.findings_json for r in current_exam.modality_results}
    prev_results = {r.modality: r.findings_json for r in previous_exam.modality_results}

    modality_comparisons = {}
    clinical_trajectory = "STABLE"

    # Compare X-Ray
    if "xray" in curr_results or "xray" in prev_results:
        curr_x = curr_results.get("xray", {})
        prev_x = prev_results.get("xray", {})
        curr_top = curr_x.get("top_finding", {}).get("label", "Normal")
        prev_top = prev_x.get("top_finding", {}).get("label", "Normal")
        curr_cov = curr_x.get("metrics", {}).get("estimated_opacity_coverage_pct", 0.0)
        prev_cov = prev_x.get("metrics", {}).get("estimated_opacity_coverage_pct", 0.0)
        cov_delta = round(curr_cov - prev_cov, 1)

        change_status = "STABLE"
        if prev_top != "Normal" and curr_top == "Normal":
            change_status = "RESOLVED"
            clinical_trajectory = "IMPROVING"
        elif curr_top != "Normal" and prev_top == "Normal":
            change_status = "NEW_FINDING"
            clinical_trajectory = "DETERIORATING"
        elif cov_delta < -3.0:
            change_status = "IMPROVED"
            clinical_trajectory = "IMPROVING"
        elif cov_delta > 3.0:
            change_status = "WORSENED"
            clinical_trajectory = "DETERIORATING"

        modality_comparisons["xray"] = {
            "previous_finding": prev_top,
            "current_finding": curr_top,
            "previous_coverage_pct": prev_cov,
            "current_coverage_pct": curr_cov,
            "coverage_delta_pct": cov_delta,
            "change_status": change_status,
            "clinical_significance": f"Radiographic findings changed from {prev_top} to {curr_top} ({change_status})."
        }

    # Compare MRI
    if "mri" in curr_results or "mri" in prev_results:
        curr_m = curr_results.get("mri", {})
        prev_m = prev_results.get("mri", {})
        curr_area = curr_m.get("tumor_area_cm2", 0.0)
        prev_area = prev_m.get("tumor_area_cm2", 0.0)
        curr_vol = curr_m.get("estimated_volume_cm3", 0.0)
        prev_vol = prev_m.get("estimated_volume_cm3", 0.0)
        area_delta = round(curr_area - prev_area, 2)
        vol_delta = round(curr_vol - prev_vol, 2)

        if area_delta < -0.5:
            mri_status = "REGRESSION"
            clinical_trajectory = "IMPROVING"
        elif area_delta > 0.5:
            mri_status = "PROGRESSION"
            clinical_trajectory = "DETERIORATING"
        else:
            mri_status = "STABLE"

        modality_comparisons["mri"] = {
            "previous_tumor_area_cm2": prev_area,
            "current_tumor_area_cm2": curr_area,
            "area_delta_cm2": area_delta,
            "volume_delta_cm3": vol_delta,
            "change_status": mri_status,
            "clinical_significance": f"Tumor cross-sectional area changed by {area_delta:+0.2f} cm² ({mri_status})."
        }

    # Compare ECG
    if "ecg" in curr_results or "ecg" in prev_results:
        curr_e = curr_results.get("ecg", {})
        prev_e = prev_results.get("ecg", {})
        curr_hr = curr_e.get("heart_rate_bpm", 0)
        prev_hr = prev_e.get("heart_rate_bpm", 0)
        curr_rhythm = curr_e.get("rhythm_classification", "Normal Sinus Rhythm")
        prev_rhythm = prev_e.get("rhythm_classification", "Normal Sinus Rhythm")
        hr_delta = curr_hr - prev_hr

        modality_comparisons["ecg"] = {
            "previous_rhythm": prev_rhythm,
            "current_rhythm": curr_rhythm,
            "previous_hr_bpm": prev_hr,
            "current_hr_bpm": curr_hr,
            "hr_delta_bpm": hr_delta,
            "clinical_significance": f"Rhythm: {prev_rhythm} -> {curr_rhythm} | Heart rate change: {hr_delta:+d} BPM."
        }

    # Compare Lab
    if "lab" in curr_results or "lab" in prev_results:
        curr_l = curr_results.get("lab", {})
        prev_l = prev_results.get("lab", {})
        curr_ab = curr_l.get("abnormal_count", 0)
        prev_ab = prev_l.get("abnormal_count", 0)

        modality_comparisons["lab"] = {
            "previous_abnormal_count": prev_ab,
            "current_abnormal_count": curr_ab,
            "abnormal_count_delta": curr_ab - prev_ab,
            "clinical_significance": f"Abnormal laboratory parameters changed from {prev_ab} to {curr_ab}."
        }

    return {
        "current_exam_id": current_exam.id,
        "previous_exam_id": previous_exam.id,
        "interval_days": interval_days,
        "clinical_trajectory": clinical_trajectory,
        "modality_comparisons": modality_comparisons,
        "comparison_timestamp": datetime.now(timezone.utc).isoformat()
    }
