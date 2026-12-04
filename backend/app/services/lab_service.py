"""Lab service — lazy-loads EasyOCR path."""
from typing import Dict, Any, Optional

def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    from ai.laboratory.ocr.ocr_engine import LaboratoryOCREngine
    res = LaboratoryOCREngine.get_instance().extract_from_bytes(pdf_bytes, filename="report.pdf")
    return res.get("raw_text", "")

def parse_lab_line(line: str) -> Optional[Dict[str, Any]]:
    from ai.laboratory.extraction.parser import parse_clinical_lab_line
    return parse_clinical_lab_line(line)

def analyze_lab_report(file_bytes: bytes, filename: str = "report.pdf") -> Dict[str, Any]:
    from ai.laboratory.service import LaboratoryAnalysisService
    return LaboratoryAnalysisService.get_instance().analyze_report(file_bytes, filename=filename)
