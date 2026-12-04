import csv
import hashlib
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, Field

class DatasetManifestItem(BaseModel):
    """
    Standardized dataset manifest schema complying with MedReport AI Reference Appendix B.
    """
    sample_id: str = Field(..., description="Internal unique sample key, e.g. cxr_0001")
    source_dataset: str = Field(..., description="Dataset name and release, e.g. NIH_ChestXray14")
    source_id: str = Field(..., description="Original image / record / study identifier")
    patient_key: str = Field(..., description="Pseudonymous patient-level key for leakage-free splitting")
    relative_path: str = Field(..., description="Path relative to dataset root")
    modality: str = Field(..., description="xray, mri, ecg, laboratory, or multimodal")
    label_annotation_ref: str = Field(..., description="Label or relative path to annotation mask")
    split: str = Field(..., description="train, validation, or test")
    license_terms: str = Field(..., description="Reference to dataset license and citation terms")
    preprocess_version: str = Field(default="v1.0", description="Version of transformation pipeline")
    sha256_checksum: Optional[str] = Field(default=None, description="SHA-256 hash of raw file")

def compute_sha256(file_path: Path) -> str:
    """Computes SHA-256 checksum for data integrity verification."""
    if not file_path.exists():
        return ""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def export_manifest_csv(items: List[DatasetManifestItem], output_csv_path: Path):
    """Exports list of manifest items to canonical CSV."""
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "source_dataset",
        "source_id",
        "patient_key",
        "relative_path",
        "modality",
        "label_annotation_ref",
        "split",
        "license_terms",
        "preprocess_version",
        "sha256_checksum"
    ]
    with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            writer.writerow(item.model_dump())

