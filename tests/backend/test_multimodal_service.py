import pytest
from backend.app.services.multimodal_service import synthesize_multimodal

def test_multimodal_synthesis_identifies_infection_correlation():
    results = {
        "xray": {
            "top_finding": {"label": "Pneumonia", "probability": 0.88},
            "findings": [{"label": "Pneumonia", "probability": 0.88}, {"label": "Infiltration", "probability": 0.74}]
        },
        "lab": {
            "tests": [
                {"test_name": "White Blood Cells (WBC)", "value": 15.4, "status": "HIGH"},
                {"test_name": "C-Reactive Protein (CRP)", "value": 48.2, "status": "HIGH"}
            ],
            "critical_alerts": ["Elevated WBC: 15.4 10^3/uL"]
        }
    }
    summary = synthesize_multimodal(results)
    assert len(summary["correlations"]) >= 1
    
    # Infection correlation check
    infection_corr = next((c for c in summary["correlations"] if "infection" in c["observation"].lower() or "pneumonia" in c["observation"].lower()), None)
    assert infection_corr is not None
    assert "xray" in infection_corr["modalities"]
    assert "lab" in infection_corr["modalities"]
    assert summary["risk_level"] in ["Moderate", "High", "Critical"]

def test_multimodal_synthesis_detects_discordance():
    # Review Focus #4: CXR cardiomegaly while ECG shows normal rhythm -> surfaces discordance
    results = {
        "xray": {
            "top_finding": {"label": "Cardiomegaly", "probability": 0.82},
            "findings": [{"label": "Cardiomegaly", "probability": 0.82}]
        },
        "ecg": {
            "rhythm_classification": "Normal Sinus Rhythm",
            "heart_rate_bpm": 68,
            "confidence": 0.94
        }
    }
    summary = synthesize_multimodal(results)
    assert len(summary["discordances"]) >= 1
    disc = summary["discordances"][0]
    assert "cardiomegaly" in disc["description"].lower() or "cardiac" in disc["description"].lower()
    assert disc["action_recommended"] is not None

def test_multimodal_synthesis_recommends_missing_tests():
    # Only MRI provided for patient with intracranial lesion -> recommends baseline labs and pre-op ECG
    results = {
        "mri": {
            "tumor_detected": True,
            "tumor_type": "Glioma",
            "tumor_area_cm2": 4.5
        }
    }
    summary = synthesize_multimodal(results)
    assert "ecg" in summary["missing_examinations"] or "lab" in summary["missing_examinations"]

