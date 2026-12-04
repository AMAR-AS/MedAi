"""
Clinical Laboratory OCR & Extraction Configuration & Medical Dictionary
"""

from typing import Dict, Any, Optional

STANDARD_LAB_RANGES: Dict[str, Dict[str, Any]] = {
    "WBC": {"name": "White Blood Cells (WBC)", "low": 4.5, "high": 11.0, "unit": "10^3/uL", "critical_high": 20.0, "critical_low": 2.0},
    "RBC": {"name": "Red Blood Cells (RBC)", "low": 4.0, "high": 5.9, "unit": "10^6/uL", "critical_low": 2.5},
    "CRP": {"name": "C-Reactive Protein (CRP)", "low": 0.0, "high": 5.0, "unit": "mg/L", "critical_high": 30.0},
    "HEMOGLOBIN": {"name": "Hemoglobin (Hb)", "low": 12.0, "high": 16.5, "unit": "g/dL", "critical_low": 7.0, "critical_high": 20.0},
    "HEMATOCRIT": {"name": "Hematocrit", "low": 36.0, "high": 50.0, "unit": "%", "critical_low": 20.0},
    "PLATELETS": {"name": "Platelets", "low": 150.0, "high": 450.0, "unit": "10^3/uL", "critical_low": 50.0},
    "GLUCOSE": {"name": "Fasting Blood Glucose", "low": 70.0, "high": 99.0, "unit": "mg/dL", "critical_high": 300.0, "critical_low": 50.0},
    "CREATININE": {"name": "Serum Creatinine", "low": 0.6, "high": 1.2, "unit": "mg/dL", "critical_high": 4.0},
    "BUN": {"name": "Blood Urea Nitrogen (BUN)", "low": 7.0, "high": 20.0, "unit": "mg/dL", "critical_high": 60.0},
    "POTASSIUM": {"name": "Potassium", "low": 3.5, "high": 5.1, "unit": "mEq/L", "critical_high": 6.0, "critical_low": 2.8},
    "SODIUM": {"name": "Sodium", "low": 135.0, "high": 145.0, "unit": "mEq/L", "critical_high": 155.0, "critical_low": 125.0},
    "TROPONIN": {"name": "Cardiac Troponin I", "low": 0.0, "high": 0.04, "unit": "ng/mL", "critical_high": 0.10},
    "ALT": {"name": "Alanine Aminotransferase (ALT)", "low": 7.0, "high": 56.0, "unit": "U/L", "critical_high": 200.0},
    "AST": {"name": "Aspartate Aminotransferase (AST)", "low": 10.0, "high": 40.0, "unit": "U/L", "critical_high": 200.0},
    "ALBUMIN": {"name": "Albumin", "low": 3.5, "high": 5.5, "unit": "g/dL", "critical_low": 2.0},
    "CALCIUM": {"name": "Serum Calcium", "low": 8.5, "high": 10.2, "unit": "mg/dL", "critical_low": 6.5, "critical_high": 13.0},
    "CHLORIDE": {"name": "Chloride", "low": 96.0, "high": 106.0, "unit": "mEq/L", "critical_low": 80.0, "critical_high": 120.0}
}

# Alias dictionary adapting OneHealth-AI & MIMIC-IV LOINC concepts
ANALYTE_ALIASES: Dict[str, str] = {
    "WHITE BLOOD CELLS": "WBC",
    "LEUKOCYTES": "WBC",
    "WBC COUNT": "WBC",
    "WBC": "WBC",
    "RED BLOOD CELLS": "RBC",
    "ERYTHROCYTES": "RBC",
    "RBC COUNT": "RBC",
    "RBC": "RBC",
    "HEMOGLOBIN": "HEMOGLOBIN",
    "HGB": "HEMOGLOBIN",
    "HB": "HEMOGLOBIN",
    "HEMATOCRIT": "HEMATOCRIT",
    "HCT": "HEMATOCRIT",
    "PCV": "HEMATOCRIT",
    "PLATELET COUNT": "PLATELETS",
    "PLT": "PLATELETS",
    "PLATELETS": "PLATELETS",
    "C-REACTIVE PROTEIN": "CRP",
    "HS-CRP": "CRP",
    "CRP": "CRP",
    "GLUCOSE": "GLUCOSE",
    "BLOOD SUGAR": "GLUCOSE",
    "FASTING GLUCOSE": "GLUCOSE",
    "CREATININE": "CREATININE",
    "SERUM CREATININE": "CREATININE",
    "UREA NITROGEN": "BUN",
    "BLOOD UREA NITROGEN": "BUN",
    "BUN": "BUN",
    "POTASSIUM": "POTASSIUM",
    "K": "POTASSIUM",
    "SODIUM": "SODIUM",
    "NA": "SODIUM",
    "CHLORIDE": "CHLORIDE",
    "CL": "CHLORIDE",
    "TROPONIN": "TROPONIN",
    "TROPONIN I": "TROPONIN",
    "TROPONIN T": "TROPONIN",
    "ALANINE AMINOTRANSFERASE": "ALT",
    "SGPT": "ALT",
    "ALT": "ALT",
    "ASPARTATE AMINOTRANSFERASE": "AST",
    "SGOT": "AST",
    "AST": "AST",
    "ALBUMIN": "ALBUMIN",
    "CALCIUM": "CALCIUM"
}

def lookup_clinical_range(test_name: str) -> Optional[Dict[str, Any]]:
    """Normalized dictionary lookup for standard clinical test parameters using alias mapping."""
    upper = test_name.upper().strip()
    # 1. Exact alias match
    if upper in ANALYTE_ALIASES:
        canonical_key = ANALYTE_ALIASES[upper]
        return STANDARD_LAB_RANGES.get(canonical_key)
    
    # 2. Substring match against aliases
    for alias, canon in ANALYTE_ALIASES.items():
        if alias in upper or upper in alias:
            return STANDARD_LAB_RANGES.get(canon)

    # 3. Direct standard key match
    for key, val in STANDARD_LAB_RANGES.items():
        if key in upper or upper in val["name"].upper():
            return val
    return None

OCR_CONFIDENCE_THRESHOLD = 0.40
MODEL_NAME = "EasyOCR-CRNN"
MODEL_VERSION = "1.7.2"
DATASET_SOURCE = "PhysioNet MIMIC-IV v2.2 Clinical Database"

