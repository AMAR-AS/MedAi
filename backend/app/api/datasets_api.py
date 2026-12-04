"""
MedReport AI — Dataset Provenance & Management REST API
Provides endpoints for dataset inspection, verification status, and storage metrics:
- GET /api/datasets & GET /api/v1/datasets
- GET /api/v1/datasets/{dataset_id}
- POST /api/v1/datasets/{dataset_id}/verify
"""

import json
from pathlib import Path
from typing import Dict, Any, List
from fastapi import APIRouter, HTTPException, BackgroundTasks

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
MANIFEST_PATH = PROJECT_ROOT / "datasets" / "manifests" / "dataset_manifest.json"
VERIFICATION_REPORT_PATH = PROJECT_ROOT / "datasets" / "manifests" / "verification_report.json"

router = APIRouter(tags=["Dataset Management"])

def load_manifest_data() -> Dict[str, Any]:
    if not MANIFEST_PATH.exists():
        # Trigger manifest generation if missing
        from scripts.datasets.generate_dataset_manifest import build_manifest
        return build_manifest()
    try:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        from scripts.datasets.generate_dataset_manifest import build_manifest
        return build_manifest()

@router.get("/api/datasets")
@router.get("/api/v1/datasets")
def get_all_datasets():
    """
    Returns authentic medical dataset repository inventory, provenance,
    verification statuses, and disk metrics.
    """
    manifest = load_manifest_data()
    datasets_list = []
    
    for d_id, meta in manifest.get("datasets", {}).items():
        v_details = meta.get("verification_details", {})
        datasets_list.append({
            "id": d_id,
            "name": meta.get("dataset_name"),
            "modality": meta.get("modality"),
            "version": meta.get("version"),
            "official_source": meta.get("official_source"),
            "license": meta.get("license"),
            "citation": meta.get("citation"),
            "access_conditions": meta.get("access_conditions"),
            "status": meta.get("status", "NOT_DOWNLOADED"),
            "records_count": meta.get("records_count") or meta.get("radiographs_count") or meta.get("total_observations") or 0,
            "total_files": meta.get("total_files", 0),
            "storage_size_mb": meta.get("total_size_mb", 0.0),
            "last_verification_utc": v_details.get("verification_timestamp_utc"),
            "verification_status": v_details.get("status", "UNCHECKED")
        })

    return {
        "status": "operational",
        "total_datasets": len(datasets_list),
        "manifest_version": manifest.get("manifest_version", "2.0.0"),
        "last_updated_utc": manifest.get("last_updated_utc"),
        "datasets": datasets_list
    }

@router.get("/api/v1/datasets/{dataset_id}")
def get_dataset_details(dataset_id: str):
    """
    Returns comprehensive provenance and verification details for a single dataset.
    """
    manifest = load_manifest_data()
    dataset = manifest.get("datasets", {}).get(dataset_id.lower())
    if not dataset:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    return dataset

@router.post("/api/v1/datasets/{dataset_id}/verify")
def trigger_dataset_verification(dataset_id: str):
    """
    Executes programmatic verification suite for specified authentic medical dataset.
    """
    d_id = dataset_id.lower()
    if d_id in ["ptb_xl", "ecg"]:
        from scripts.datasets.verify_ptbxl import verify_ptbxl
        res = verify_ptbxl()
    elif d_id in ["mimic_iv_demo", "mimic", "lab", "laboratory"]:
        from scripts.datasets.verify_mimic_demo import verify_mimic_demo
        res = verify_mimic_demo()
    elif d_id in ["nih_chest_xray", "nih", "xray"]:
        from scripts.datasets.verify_nih_xray import verify_nih_xray
        res = verify_nih_xray()
    elif d_id in ["brats_2024", "brats", "mri"]:
        from scripts.datasets.verify_brats import verify_brats
        res = verify_brats()
    else:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset_id}'")

    from scripts.datasets.generate_dataset_manifest import main as refresh_manifest
    refresh_manifest()

    return {
        "dataset_id": dataset_id,
        "verification_result": res
    }

