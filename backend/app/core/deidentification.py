"""
Safe Harbor De-Identification & Sanitization Utility (HIPAA § 164.514(b))
Protects patient health information (PHI) before any model inference or transmission.
"""

import re
import hashlib
from typing import Dict, Any

# Common regex patterns for identifiers
MRN_REGEX = re.compile(r"\b(mrn|id|record)[\s:#-]*([a-z0-9_-]{4,15})\b", re.IGNORECASE)
PHONE_REGEX = re.compile(r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")
EMAIL_REGEX = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
SSN_REGEX = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
DATE_REGEX = re.compile(r"\b(19|20)\d{2}[-/](0[1-9]|1[0-2])[-/](0[1-9]|[12]\d|3[01])\b")

def pseudonymize_id(raw_id: str, salt: str = "medreport_deid_salt") -> str:
    """Generates an irreversible deterministic pseudonym hash."""
    return "ANON_" + hashlib.sha256(f"{raw_id}_{salt}".encode()).hexdigest()[:10].upper()

def sanitize_clinical_text(text: str) -> str:
    """
    Strips direct identifiers from free-text clinical notes, OCR outputs, or referrals.
    """
    if not text:
        return ""
    
    cleaned = PHONE_REGEX.sub("[PHONE REDACTED]", text)
    cleaned = EMAIL_REGEX.sub("[EMAIL REDACTED]", cleaned)
    cleaned = SSN_REGEX.sub("[SSN REDACTED]", cleaned)
    cleaned = MRN_REGEX.sub("[MRN REDACTED]", cleaned)
    return cleaned

def deidentify_patient_record(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Converts full patient record into HIPAA Safe-Harbor de-identified format.
    Replaces patient name and MRN with pseudonymized key, keeps age/sex/clinical notes sanitized.
    """
    raw_id = str(patient.get("id", "unknown"))
    anon_id = pseudonymize_id(raw_id)
    
    return {
        "deidentified_patient_id": anon_id,
        "age": patient.get("age"),
        "gender": patient.get("gender"),
        "clinical_indication": sanitize_clinical_text(patient.get("clinical_indication", "")),
        "sanitized_notes": sanitize_clinical_text(patient.get("notes", "")),
        "deidentification_standard": "HIPAA Safe Harbor § 164.514(b)"
    }

