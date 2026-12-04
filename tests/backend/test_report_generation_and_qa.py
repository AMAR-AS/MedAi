import pytest
from backend.app.services.llm_report_service import generate_clinical_report_draft
from backend.app.services.report_qa_agent import validate_clinical_report

@pytest.fixture
def sample_case_multimodal_data():
    return {
        "patient": {
            "mrn": "MRN-2026-001",
            "full_name": "Eleanor Vance",
            "age": 58,
            "gender": "F",
            "medical_history": "Hypertension, chronic dry cough"
        },
        "indication": "Evaluate productive cough, fever, and shortness of breath",
        "results": {
            "xray": {
                "top_finding": {"label": "Pneumonia", "probability": 0.88, "severity": "Severe"},
                "findings": [{"label": "Pneumonia", "probability": 0.88}],
                "metrics": {"gradcam_target_class": "Pneumonia", "estimated_opacity_coverage_pct": 14.5}
            },
            "lab": {
                "tests": [
                    {"test_name": "White Blood Cells (WBC)", "value": 15.4, "unit": "10^3/uL", "reference_range": "4.5 - 11.0", "status": "HIGH"},
                    {"test_name": "C-Reactive Protein (CRP)", "value": 48.2, "unit": "mg/L", "reference_range": "0.0 - 5.0", "status": "HIGH"}
                ],
                "abnormal_count": 2,
                "critical_alerts": ["Elevated WBC: 15.4 10^3/uL"]
            },
            "ecg": {
                "rhythm_classification": "Normal Sinus Rhythm",
                "heart_rate_bpm": 76,
                "confidence": 0.94,
                "intervals_ms": {"pr_interval": 160, "qrs_duration": 82, "qt_interval": 385}
            }
        },
        "multimodal_summary": {
            "correlations": [
                {
                    "modalities": ["xray", "lab"],
                    "observation": "Elevated inflammatory markers (WBC 15.4, CRP 48.2) corroborate radiographic focal consolidation."
                }
            ],
            "risk_level": "Moderate"
        }
    }

def test_report_generation_includes_required_sections_and_grounding(sample_case_multimodal_data):
    report = generate_clinical_report_draft(sample_case_multimodal_data)
    assert report["indication"] is not None
    assert "OBSERVATIONS" in report["findings_text"].upper()
    assert "IMPRESSION" in report["impression_text"].upper() or len(report["impression_text"]) > 20
    assert "DRAFT" in report["status"].upper()
    assert "LIMITATIONS" in report["limitations"].upper() or "QUALIFIED" in report["limitations"].upper()
    
    # Assert QA validation ran
    qa = report["qa_validation"]
    assert qa["is_valid"] is True
    assert len(qa["source_citations"]) >= 2
    assert len(qa["hallucination_flags"]) == 0

def test_qa_agent_flags_unsupported_hallucinations(sample_case_multimodal_data):
    # Review Focus #1: Inject an unsupported diagnosis (e.g. Brain Metastasis or Bone Fracture)
    # when MRI/orthopedic data was never uploaded
    hallucinated_report = {
        "status": "DRAFT",
        "findings_text": "Chest radiograph opacity. Patient also exhibits large intracranial frontal metastasis and rib fractures.",
        "impression_text": "Metastatic brain malignancy and acute traumatic fracture.",
        "recommendations_text": "Immediate craniotomy and neurosurgical intervention.",
        "limitations": "Preliminary draft."
    }
    qa = validate_clinical_report(hallucinated_report, sample_case_multimodal_data)
    assert qa["is_valid"] is False or len(qa["hallucination_flags"]) > 0
    assert any("metastasis" in f.lower() or "fracture" in f.lower() or "craniotomy" in f.lower() for f in qa["hallucination_flags"])

