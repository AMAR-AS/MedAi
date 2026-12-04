"""
12-Lead ECG Cardiology Pipeline Configuration & Diagnostic Categories
"""

from typing import List, Dict

# Standard PTB-XL / AHA diagnostic rhythm and morphology categories
DIAGNOSTIC_CATEGORIES: List[str] = [
    "Normal Sinus Rhythm",
    "Atrial Fibrillation",
    "Sinus Tachycardia",
    "Sinus Bradycardia",
    "Myocardial Infarction / Ischemia",
    "Conduction Disturbance",
    "Ventricular Arrhythmia"
]

# Standard 12 Leads in clinical order
STANDARD_12_LEADS: List[str] = [
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6"
]

DEFAULT_SAMPLING_RATE_HZ = 250
STANDARD_DURATION_SEC = 5.0
DEFAULT_SAMPLE_COUNT = int(DEFAULT_SAMPLING_RATE_HZ * STANDARD_DURATION_SEC)  # 1250 samples

# Butterworth Bandpass Filter Specs
FILTER_LOW_HZ = 0.5
FILTER_HIGH_HZ = 45.0
FILTER_ORDER = 2

# Normal Physiological Range Limits
PHYSIOLOGICAL_LIMITS = {
    "heart_rate_bpm": (60, 100),
    "pr_interval_ms": (120, 200),
    "qrs_duration_ms": (70, 110),
    "qtc_interval_ms": (360, 440)
}

MODEL_NAME = "ResNet1D-PTBXL"
MODEL_VERSION = "1.0.0"
DATASET_SOURCE = "PTB-XL v1.0.3 (PhysioNet)"

