"""
Structured Clinical Laboratory Observation Parser & Range Validator
"""

import re
from typing import List, Dict, Any, Optional

from ai.laboratory.configs.config import lookup_clinical_range

def parse_clinical_lab_line(line: str) -> Optional[Dict[str, Any]]:
    """
    Parses a single line of laboratory report text into test parameter, numeric value,
    reference range, and unit.
    Supports tabular, colon-separated, and spaced formats.
    """
    line = line.strip()
    if not line or len(line) < 4:
        return None

    # Skip document headers, dates, and non-test metadata
    lower_line = line.lower()
    header_keywords = [
        "test parameter", "reference range", "clinical laboratory", "page 1",
        "patient:", "date:", "hospital", "laboratory report", "physician:",
        "specimen:", "collected:", "mrn:"
    ]
    if any(h in lower_line for h in header_keywords):
        return None

    # 1. Colon separated: "White Blood Cells (WBC): 15.4 10^3/uL (Ref: 4.5 - 11.0)"
    colon_match = re.match(r"^([^:]+):\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z0-9\^/%\._\-]+)?(?:\s*(?:Ref|Range|Reference)?[:\s]*([0-9]+(?:\.[0-9]+)?\s*-\s*[0-9]+(?:\.[0-9]+)?|<[0-9]+(?:\.[0-9]+)?|>[0-9]+(?:\.[0-9]+)?))?", line, re.IGNORECASE)
    if colon_match:
        test_name = colon_match.group(1).strip()
        val = float(colon_match.group(2))
        unit = colon_match.group(3).strip() if colon_match.group(3) else ""
        ref_range = colon_match.group(4).strip() if colon_match.group(4) else None
        return {
            "test_name": test_name,
            "value": val,
            "unit": unit,
            "reference_range": ref_range,
            "raw_line": line
        }

    # 2. Tabular layout with explicit range: "White Blood Cells (WBC) 15.4 4.5 - 11.0 10^3/uL"
    tab_match = re.search(r"^(.*?)\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?\s*-\s*[0-9]+(?:\.[0-9]+)?|<[0-9]+(?:\.[0-9]+)?|>[0-9]+(?:\.[0-9]+)?)\s*(.*)$", line)
    if tab_match:
        test_name = tab_match.group(1).strip()
        val = float(tab_match.group(2))
        ref_range = tab_match.group(3).strip()
        unit = tab_match.group(4).strip()
        return {
            "test_name": test_name,
            "value": val,
            "unit": unit,
            "reference_range": ref_range,
            "raw_line": line
        }

    # 3. Tabular with unit followed by bracketed range: "Hemoglobin 13.8 g/dL [12.0 - 16.0]"
    bracket_match = re.search(r"^(.*?)\s+([0-9]+(?:\.[0-9]+)?)\s+([a-zA-Z0-9\^/%\._\-]+)?\s*(?:\[|\(|Ref:|Range:)?\s*([0-9]+(?:\.[0-9]+)?\s*-\s*[0-9]+(?:\.[0-9]+)?|<[0-9]+(?:\.[0-9]+)?|>[0-9]+(?:\.[0-9]+)?)(?:\]|\))?$", line, re.IGNORECASE)
    if bracket_match:
        test_name = bracket_match.group(1).strip()
        val = float(bracket_match.group(2))
        unit = bracket_match.group(3).strip() if bracket_match.group(3) else ""
        ref_range = bracket_match.group(4).strip()
        return {
            "test_name": test_name,
            "value": val,
            "unit": unit,
            "reference_range": ref_range,
            "raw_line": line
        }

    # 3. Tabular layout without explicit range: "White Blood Cells (WBC) 15.4 10^3/uL"
    simple_match = re.search(r"^(.*?)\s+([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z0-9\^/%\._\-]+)?$", line)
    if simple_match:
        test_name = simple_match.group(1).strip()
        val = float(simple_match.group(2))
        unit = simple_match.group(3).strip() if simple_match.group(3) else ""
        return {
            "test_name": test_name,
            "value": val,
            "unit": unit,
            "reference_range": None,
            "raw_line": line
        }

    return None

def validate_and_classify_test(parsed_item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validates parsed parameters against standard clinical ranges,
    flags HIGH/LOW/CRITICAL, and preserves unreferenced values without guessing.
    """
    test_name = parsed_item["test_name"]
    val = parsed_item["value"]
    unit = parsed_item.get("unit", "")
    ref_str = parsed_item.get("reference_range")

    std_ref = lookup_clinical_range(test_name)
    low_val = None
    high_val = None
    critical_high = None
    critical_low = None

    if ref_str:
        range_parts = re.findall(r"([0-9]+(?:\.[0-9]+)?)", ref_str)
        if len(range_parts) == 2:
            low_val = float(range_parts[0])
            high_val = float(range_parts[1])
        elif len(range_parts) == 1 and "<" in ref_str:
            low_val = 0.0
            high_val = float(range_parts[0])

    if low_val is None and std_ref:
        low_val = std_ref.get("low")
        high_val = std_ref.get("high")
        if not ref_str:
            ref_str = f"{low_val} - {high_val}"
        if not unit:
            unit = std_ref.get("unit", "")
        critical_high = std_ref.get("critical_high")
        critical_low = std_ref.get("critical_low")

    critical_alert = None
    if low_val is not None and high_val is not None:
        if critical_high and val >= critical_high:
            status = "HIGH"
            clinical_flag = "Critical High"
            critical_alert = f"Critical High {test_name}: {val} {unit} (Ref: {ref_str})"
        elif critical_low and val <= critical_low:
            status = "LOW"
            clinical_flag = "Critical Low"
            critical_alert = f"Critical Low {test_name}: {val} {unit} (Ref: {ref_str})"
        elif val > high_val:
            status = "HIGH"
            clinical_flag = "Above Normal"
            if any(k in test_name.upper() for k in ["WBC", "CRP", "GLUCOSE", "TROPONIN"]):
                critical_alert = f"Elevated {test_name}: {val} {unit}"
        elif val < low_val:
            status = "LOW"
            clinical_flag = "Below Normal"
        else:
            status = "NORMAL"
            clinical_flag = "Within Normal Limits"
        range_missing = False
    else:
        # Missing reference range: preserved without guessing abnormality
        status = "RECORDED"
        clinical_flag = "No Reference Range Available"
        range_missing = True
        ref_str = "N/A"

    return {
        "test_name": test_name,
        "value": val,
        "unit": unit,
        "reference_range": ref_str,
        "status": status,
        "clinical_flag": clinical_flag,
        "reference_range_missing": range_missing,
        "critical_alert": critical_alert,
        "raw_line": parsed_item.get("raw_line", "")
    }
