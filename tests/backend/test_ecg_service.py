import io
import math
import pytest
from backend.app.services.ecg_service import analyze_ecg, generate_synthetic_ecg

@pytest.fixture
def sample_normal_ecg_signal():
    # Generate 5 seconds of 250 Hz Normal Sinus Rhythm (~72 bpm)
    return generate_synthetic_ecg(duration_sec=5.0, sampling_rate=250, heart_rate=72, rhythm="normal")

@pytest.fixture
def sample_afib_ecg_csv():
    # Generate CSV formatted ECG data
    signal = generate_synthetic_ecg(duration_sec=5.0, sampling_rate=250, heart_rate=125, rhythm="afib")
    csv_lines = ["time_ms,voltage_mv"]
    for i, v in enumerate(signal):
        t_ms = round(i * (1000.0 / 250), 1)
        csv_lines.append(f"{t_ms},{round(v, 4)}")
    return "\n".join(csv_lines).encode("utf-8")

def test_ecg_analysis_normal_sinus_rhythm(sample_normal_ecg_signal):
    result = analyze_ecg(sample_normal_ecg_signal)
    assert 60 <= result["heart_rate_bpm"] <= 85
    assert result["rhythm_classification"] == "Normal Sinus Rhythm"
    assert result["confidence"] >= 0.80
    assert len(result["waveform_points"]) > 100
    assert "intervals_ms" in result
    assert result["intervals_ms"]["qrs_duration"] > 0
    assert result["quality_adequate"] is True

def test_ecg_analysis_from_csv_afib(sample_afib_ecg_csv):
    result = analyze_ecg(sample_afib_ecg_csv)
    assert result["heart_rate_bpm"] >= 100
    assert result["rhythm_classification"] in ["Atrial Fibrillation", "Sinus Tachycardia"]
    assert len(result["waveform_points"]) > 0
    assert result["quality_adequate"] is True

