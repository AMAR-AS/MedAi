from typing import Dict, Any, Optional

STANDARD_LAB_RANGES: Dict[str, Dict[str, Any]] = {
    "WBC": {"name": "White Blood Cells (WBC)", "low": 4.5, "high": 11.0, "unit": "10^3/uL", "critical_high": 20.0, "critical_low": 2.0},
    "CRP": {"name": "C-Reactive Protein (CRP)", "low": 0.0, "high": 5.0, "unit": "mg/L", "critical_high": 30.0},
    "HEMOGLOBIN": {"name": "Hemoglobin (Hb)", "low": 12.0, "high": 16.5, "unit": "g/dL", "critical_low": 7.0, "critical_high": 20.0},
    "PLATELETS": {"name": "Platelets", "low": 150.0, "high": 450.0, "unit": "10^3/uL", "critical_low": 50.0},
    "GLUCOSE": {"name": "Fasting Blood Glucose", "low": 70.0, "high": 99.0, "unit": "mg/dL", "critical_high": 300.0, "critical_low": 50.0},
    "CREATININE": {"name": "Serum Creatinine", "low": 0.6, "high": 1.2, "unit": "mg/dL", "critical_high": 4.0},
    "BUN": {"name": "Blood Urea Nitrogen (BUN)", "low": 7.0, "high": 20.0, "unit": "mg/dL"},
    "POTASSIUM": {"name": "Potassium", "low": 3.5, "high": 5.1, "unit": "mEq/L", "critical_high": 6.0, "critical_low": 2.8},
    "SODIUM": {"name": "Sodium", "low": 135.0, "high": 145.0, "unit": "mEq/L", "critical_high": 155.0, "critical_low": 125.0},
    "TROPONIN": {"name": "Cardiac Troponin I", "low": 0.0, "high": 0.04, "unit": "ng/mL", "critical_high": 0.10},
    "ALT": {"name": "Alanine Aminotransferase (ALT)", "low": 7.0, "high": 56.0, "unit": "U/L"},
    "AST": {"name": "Aspartate Aminotransferase (AST)", "low": 10.0, "high": 40.0, "unit": "U/L"},
}

def lookup_standard_range(test_name: str) -> Optional[Dict[str, Any]]:
    upper = test_name.upper()
    for key, val in STANDARD_LAB_RANGES.items():
        if key in upper or upper in val["name"].upper():
            return val
    return None

