"""
MedReport AI — Dataset Provenance & Clinical Integrity Guard
Enforces strict provenance verification prior to model evaluation,
prohibits ingestion of synthetic data into clinical workflows,
and enforces zero cross-dataset patient conflation.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = PROJECT_ROOT / "datasets" / "manifests" / "dataset_manifest.json"
VERIFICATION_REPORT_PATH = PROJECT_ROOT / "datasets" / "manifests" / "verification_report.json"

class ProvenanceViolationError(RuntimeError):
    """Raised when an unverified or synthetic dataset is loaded into the active clinical pipeline."""
    pass

class CrossModalLinkageViolationError(RuntimeError):
    """Raised when unrelated patients across disparate datasets are inappropriately conflated."""
    pass


def verify_dataset_provenance(modality_or_dataset_key: Union[str, Path]) -> Dict[str, Any]:
    """
    Checks that the dataset for a given modality has passed official verification.
    Raises ProvenanceViolationError if the dataset is unverified, restricted, or failed.
    """
    key_mapping = {
        "xray": "nih_chest_xray",
        "chest_xray": "nih_chest_xray",
        "nih_chest_xray": "nih_chest_xray",
        "ecg": "ptb_xl",
        "ptb_xl": "ptb_xl",
        "lab": "mimic_iv_demo",
        "laboratory": "mimic_iv_demo",
        "mimic_iv_demo": "mimic_iv_demo",
        "mri": "brats_2024",
        "brain_mri": "brats_2024",
        "brats_2024": "brats_2024"
    }

    if isinstance(modality_or_dataset_key, Path):
        key_str = modality_or_dataset_key.name.lower()
    else:
        key_str = str(modality_or_dataset_key).lower()

    canon_key = key_mapping.get(key_str)
    if not canon_key:
        raise ProvenanceViolationError(f"Unknown dataset or modality key: '{modality_or_dataset_key}'")

    if not MANIFEST_PATH.exists():
        raise ProvenanceViolationError(
            f"Cannot evaluate '{modality_or_dataset_key}': Master manifest {MANIFEST_PATH.name} not found. "
            f"Run python scripts/datasets/verify_all_datasets.py first."
        )

    try:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception as e:
        raise ProvenanceViolationError(f"Corrupt manifest: {e}")

    dataset_info = manifest.get("datasets", {}).get(canon_key, {})
    status = dataset_info.get("status")

    if status != "VERIFIED":
        if status == "ACCESS_REQUIRED":
            raise ProvenanceViolationError(
                f"Modality '{modality_or_dataset_key}' ({canon_key}) requires credentialed access approval: "
                f"{dataset_info.get('access_conditions')}. Cannot proceed with evaluation until access is approved."
            )
        raise ProvenanceViolationError(
            f"Modality '{modality_or_dataset_key}' ({canon_key}) status is '{status}'. "
            f"Only strictly VERIFIED authentic datasets may be loaded into active evaluation."
        )

    return dataset_info


def assert_patient_linkage_permitted(
    patient_ids: Dict[str, str],
    allow_unlinked: bool = False
) -> bool:
    """
    Validates multimodal linkage rules:
    NIH, BraTS, PTB-XL, and MIMIC originate from different clinical centers and patients.
    Never combine unrelated subjects into an invented single patient case.
    """
    if len(patient_ids) <= 1:
        return True

    # If distinct source datasets are present
    distinct_sources = set(patient_ids.values())
    if len(distinct_sources) > 1 and not allow_unlinked:
        raise CrossModalLinkageViolationError(
            f"PROHIBITED CROSS-MODAL PATIENT CONFLATION: Detected disparate source datasets {distinct_sources} "
            f"assigned to a single patient encounter. Cross-modal correlation is strictly prohibited unless "
            f"an authentic encounter linkage (e.g. MIMIC-CXR + MIMIC-IV) is established."
        )

    return True
