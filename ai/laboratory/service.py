"""
Laboratory Report Extraction & Diagnostic Service
Integrates Optical Character Recognition, Line Parsing, and Reference Range Validation.
"""

from typing import Dict, Any, List
from ai.laboratory.ocr.ocr_engine import LaboratoryOCREngine
from ai.laboratory.extraction.parser import parse_clinical_lab_line, validate_and_classify_test
from ai.laboratory.configs.config import MODEL_NAME, MODEL_VERSION, DATASET_SOURCE

class LaboratoryAnalysisService:
    """
    Independent service for laboratory report OCR, table extraction, and clinical range checking.
    """
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.ocr_engine = LaboratoryOCREngine.get_instance()

    def analyze_report(self, file_bytes: bytes, filename: str = "report.pdf") -> Dict[str, Any]:
        """
        Ingests PDF, image, or structured CSV bytes.
        Runs OCR for PDFs/images, and structured ingestion for tabular CSVs.
        Validates all findings against clinical reference ranges.
        """
        import io
        import pandas as pd

        # Check if input is a structured CSV file
        is_csv = filename.lower().endswith(".csv")
        if not is_csv and len(file_bytes) > 0:
            header_sample = file_bytes[:500].decode("utf-8", errors="ignore")
            if "," in header_sample and any(col in header_sample.lower() for col in ["subject_id", "valuenum", "test_name", "itemid", "label"]):
                is_csv = True

        if is_csv:
            try:
                df = pd.read_csv(io.BytesIO(file_bytes))
                return self.analyze_lab_observations(df)
            except Exception as e:
                print(f"[Lab Service] CSV parsing warning: {e}. Falling back to text parser.")

        ocr_result = self.ocr_engine.extract_from_bytes(file_bytes, filename=filename)
        raw_lines = ocr_result["raw_lines"]
        raw_text = ocr_result["raw_text"]
        tokens_with_boxes = ocr_result.get("tokens_with_boxes", [])
        extraction_method = ocr_result.get("extraction_method", "ocr")

        parsed_tests: List[Dict[str, Any]] = []
        critical_alerts: List[str] = []

        for line in raw_lines:
            parsed = parse_clinical_lab_line(line)
            if not parsed:
                continue

            validated = validate_and_classify_test(parsed)
            if validated.get("critical_alert"):
                critical_alerts.append(validated["critical_alert"])

            # Clean output
            alert = validated.pop("critical_alert", None)
            parsed_tests.append(validated)

        abnormal_count = sum(1 for t in parsed_tests if t["status"] in ["HIGH", "LOW", "CRITICAL_HIGH", "CRITICAL_LOW"])
        quality_adequate = len(parsed_tests) > 0
        uncertainty_flag = (len(parsed_tests) == 0)

        # Deduplicate critical alerts
        critical_alerts = list(dict.fromkeys(critical_alerts))

        return {
            "tests": parsed_tests,
            "abnormal_count": abnormal_count,
            "total_tests": len(parsed_tests),
            "critical_alerts": critical_alerts,
            "quality_adequate": quality_adequate,
            "uncertainty_flag": uncertainty_flag,
            "raw_text_length": len(raw_text),
            "raw_text": raw_text,
            "ocr_bounding_boxes": tokens_with_boxes[:100],  # Bounding boxes for side-by-side comparison
            "extraction_method": extraction_method,
            "summary": f"{len(parsed_tests)} laboratory tests parsed. {abnormal_count} abnormal parameters flagged.",
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "dataset_source": DATASET_SOURCE
        }

    def analyze_lab_observations(self, observations: Any) -> Dict[str, Any]:
        """
        Direct structured observation ingestion for authentic MIMIC-IV tabular records.
        Supports pandas DataFrame or list of dicts.
        """
        if hasattr(observations, "to_dict"):
            obs_list = observations.to_dict(orient="records")
        elif isinstance(observations, list):
            obs_list = observations
        else:
            obs_list = []

        parsed_tests: List[Dict[str, Any]] = []
        critical_alerts: List[str] = []

        for item in obs_list:
            test_name = item.get("label") or item.get("test_name") or item.get("name")
            if not test_name:
                continue
            try:
                val = float(item.get("valuenum") if item.get("valuenum") is not None else item.get("value", 0))
            except (ValueError, TypeError):
                continue

            unit = item.get("valueuom") or item.get("unit") or ""
            ref_low = item.get("ref_range_lower")
            ref_high = item.get("ref_range_upper")
            ref_str = f"{ref_low} - {ref_high}" if (ref_low is not None and ref_high is not None) else item.get("reference_range")

            raw_line = f"{test_name} {val} {unit} {ref_str or ''}".strip()
            parsed_item = {
                "test_name": str(test_name),
                "value": val,
                "unit": str(unit),
                "reference_range": ref_str,
                "raw_line": raw_line
            }
            validated = validate_and_classify_test(parsed_item)
            if validated.get("critical_alert"):
                critical_alerts.append(validated["critical_alert"])
            validated.pop("critical_alert", None)
            parsed_tests.append(validated)

        abnormal_count = sum(1 for t in parsed_tests if t["status"] in ["HIGH", "LOW", "CRITICAL_HIGH", "CRITICAL_LOW"])
        critical_alerts = list(dict.fromkeys(critical_alerts))

        return {
            "tests": parsed_tests,
            "abnormal_count": abnormal_count,
            "total_tests": len(parsed_tests),
            "critical_alerts": critical_alerts,
            "quality_adequate": len(parsed_tests) > 0,
            "uncertainty_flag": (len(parsed_tests) == 0),
            "raw_text_length": len(parsed_tests),
            "raw_text": "\n".join(t["raw_line"] for t in parsed_tests),
            "ocr_bounding_boxes": [],
            "extraction_method": "structured_database_ingestion",
            "summary": f"{len(parsed_tests)} structured laboratory observations ingested from MIMIC-IV. {abnormal_count} abnormal parameters flagged.",
            "model_name": "MIMIC-IV-LOINC-Ingestion",
            "model_version": MODEL_VERSION,
            "dataset_source": "PhysioNet MIMIC-IV v2.2"
        }

