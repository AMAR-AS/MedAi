"""
MedReport AI — Master Dataset Manifest Generator
Generates datasets/manifests/dataset_manifest.json with complete metadata,
provenance tracking, cryptographic hashes, verification statuses, and license citations.
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.datasets.common import (
    REAL_DATASETS_DIR,
    MANIFESTS_DIR,
    MANIFEST_PATH,
    ROOT_MANIFEST_PATH,
    VERIFICATION_REPORT_PATH,
    calculate_sha256,
    save_dataset_manifest
)

DATASET_DEFINITIONS = {
    "ptb_xl": {
        "dataset_name": "PTB-XL: A Large Publicly Available Electrocardiography Dataset",
        "modality": "12-Lead Electrocardiography (ECG)",
        "version": "1.0.3",
        "official_source": "https://physionet.org/content/ptb-xl/1.0.3/",
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "citation": "Wagner, P., Strodthoff, N., Bousseljot, R. D., et al. PTB-XL, a large publicly available electrocardiography dataset. Scientific Data 7, 154 (2020). DOI: 10.1038/s41597-020-0386-4",
        "access_conditions": "Open research access under PhysioNet DUA / CC BY 4.0",
        "expected_format": "WFDB 16-bit format (.hea header + .dat binary signal)"
    },
    "mimic_iv_demo": {
        "dataset_name": "MIMIC-IV Clinical Database Demo",
        "modality": "Clinical Laboratory Observations & Hospital Admissions",
        "version": "2.2",
        "official_source": "https://physionet.org/content/mimic-iv-demo/2.2/",
        "license": "PhysioNet Credentialed Data Use Agreement / Open Access Demo Subset",
        "citation": "Johnson, A. E. W., Bulgarelli, L., Shen, L., et al. MIMIC-IV, a freely accessible electronic health record dataset. Scientific Data 10, 1 (2023). DOI: 10.1038/s41597-022-01899-x",
        "access_conditions": "PhysioNet Demo Open Data (No HIPAA credentialing required for 100-patient demo)",
        "expected_format": "GZIP compressed CSV (.csv.gz)"
    },
    "nih_chest_xray": {
        "dataset_name": "NIH ChestX-ray14",
        "modality": "Chest Radiography (CXR)",
        "version": "v2020",
        "official_source": "https://nihcc.app.box.com/v/ChestXray-NIHCC",
        "license": "Public Domain / U.S. Government Work (CC0 1.0)",
        "citation": "Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks. IEEE CVPR 2017, pp. 2097-2106.",
        "access_conditions": "Open access with proper attribution and non-clinical diagnosis disclaimer",
        "expected_format": "Lossless 8-bit / 16-bit PNG radiographs"
    },
    "brats_2024": {
        "dataset_name": "RSNA-ASNR-MICCAI BraTS 2024 Adult Glioma Post-Treatment & Subtyping Benchmark",
        "modality": "Multi-parametric Brain MRI & Segmentation Masks",
        "version": "2024 Adult Glioma Challenge",
        "official_source": "https://www.synapse.org/Synapse:syn53708249",
        "license": "Synapse Data Use Agreement / Non-commercial academic research (CC BY-NC-SA 4.0)",
        "citation": "Baid, U., et al. The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification. Nature Communications (2021 / 2024 update).",
        "access_conditions": "Synapse Account Registration & Terms Acceptance Required (syn53708249)",
        "expected_format": "NIfTI-1 3D Volumes (.nii.gz)"
    }
}


def build_manifest() -> Dict[str, Any]:
    verification_reports = {}
    if VERIFICATION_REPORT_PATH.exists():
        try:
            with open(VERIFICATION_REPORT_PATH, "r", encoding="utf-8") as f:
                verification_reports = json.load(f)
        except Exception:
            verification_reports = {}

    manifest: Dict[str, Any] = {
        "manifest_version": "2.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "storage_root": "datasets/real",
        "datasets": {}
    }

    # 1. PTB-XL ECG
    ptb_dir = REAL_DATASETS_DIR / "ecg" / "PTB_XL"
    ptb_def = DATASET_DEFINITIONS["ptb_xl"].copy()
    ptb_files = list(ptb_dir.rglob("*")) if ptb_dir.exists() else []
    ptb_file_records = [f for f in ptb_files if f.is_file() and not f.name.endswith(".part")]
    ptb_v_report = verification_reports.get("ptb_xl", {})

    status = "NOT_DOWNLOADED"
    if ptb_file_records:
        hea_count = len([f for f in ptb_file_records if f.name.endswith(".hea")])
        dat_count = len([f for f in ptb_file_records if f.name.endswith(".dat")])
        if ptb_v_report.get("status") == "VERIFIED":
            status = "VERIFIED"
        elif ptb_v_report.get("status") == "VERIFICATION_FAILED":
            status = "VERIFICATION_FAILED"
        elif hea_count >= 20 and dat_count >= 20:
            status = "DOWNLOADED"
        else:
            status = "PARTIALLY_DOWNLOADED"

    ptb_files_dict = {}
    total_ptb_bytes = 0
    for f in ptb_file_records:
        sz = f.stat().st_size
        total_ptb_bytes += sz
        if f.name.endswith(".csv") or f.name.endswith(".txt") or len(ptb_files_dict) < 45:
            ptb_files_dict[f.name] = {
                "relative_path": f.relative_to(PROJECT_ROOT).as_posix(),
                "size_bytes": sz,
                "sha256": calculate_sha256(f)
            }

    ptb_def.update({
        "status": status,
        "total_files": len(ptb_file_records),
        "total_size_bytes": total_ptb_bytes,
        "total_size_mb": round(total_ptb_bytes / (1024 * 1024), 2),
        "records_count": len([f for f in ptb_file_records if f.name.endswith(".hea")]),
        "sampling_rate_hz": 100,
        "leads_count": 12,
        "verification_details": ptb_v_report,
        "files_sample": ptb_files_dict
    })
    manifest["datasets"]["ptb_xl"] = ptb_def

    # 2. MIMIC-IV Demo Laboratory
    mimic_dir = REAL_DATASETS_DIR / "laboratory" / "MIMIC_IV_Demo"
    mimic_def = DATASET_DEFINITIONS["mimic_iv_demo"].copy()
    mimic_files = list(mimic_dir.rglob("*")) if mimic_dir.exists() else []
    mimic_file_records = [f for f in mimic_files if f.is_file() and not f.name.endswith(".part")]
    mimic_v_report = verification_reports.get("mimic_iv_demo", {})

    status = "NOT_DOWNLOADED"
    if mimic_file_records:
        if mimic_v_report.get("status") == "VERIFIED":
            status = "VERIFIED"
        elif mimic_v_report.get("status") == "VERIFICATION_FAILED":
            status = "VERIFICATION_FAILED"
        elif any("labevents" in f.name for f in mimic_file_records):
            status = "DOWNLOADED"
        else:
            status = "PARTIALLY_DOWNLOADED"

    total_mimic_bytes = sum(f.stat().st_size for f in mimic_file_records)
    mimic_files_dict = {
        f.name: {
            "relative_path": f.relative_to(PROJECT_ROOT).as_posix(),
            "size_bytes": f.stat().st_size,
            "sha256": calculate_sha256(f)
        }
        for f in mimic_file_records
    }

    mimic_def.update({
        "status": status,
        "total_files": len(mimic_file_records),
        "total_size_bytes": total_mimic_bytes,
        "total_size_mb": round(total_mimic_bytes / (1024 * 1024), 2),
        "total_observations": mimic_v_report.get("total_observations", 0),
        "distinct_patients": mimic_v_report.get("distinct_patients", 0),
        "verification_details": mimic_v_report,
        "files": mimic_files_dict
    })
    manifest["datasets"]["mimic_iv_demo"] = mimic_def

    # 3. NIH ChestX-ray14
    nih_dir = REAL_DATASETS_DIR / "chest_xray" / "NIH_ChestXray14"
    nih_def = DATASET_DEFINITIONS["nih_chest_xray"].copy()
    nih_files = list(nih_dir.rglob("*")) if nih_dir.exists() else []
    nih_file_records = [f for f in nih_files if f.is_file() and not f.name.endswith(".part")]
    nih_v_report = verification_reports.get("nih_chest_xray", {})

    status = "NOT_DOWNLOADED"
    if nih_file_records:
        png_count = len([f for f in nih_file_records if f.name.endswith(".png")])
        if nih_v_report.get("status") == "VERIFIED":
            status = "VERIFIED"
        elif nih_v_report.get("status") == "VERIFICATION_FAILED":
            status = "VERIFICATION_FAILED"
        elif png_count >= 10:
            status = "DOWNLOADED"
        else:
            status = "PARTIALLY_DOWNLOADED"

    total_nih_bytes = sum(f.stat().st_size for f in nih_file_records)
    nih_files_dict = {
        f.name: {
            "relative_path": f.relative_to(PROJECT_ROOT).as_posix(),
            "size_bytes": f.stat().st_size,
            "sha256": calculate_sha256(f)
        }
        for f in nih_file_records
    }

    nih_def.update({
        "status": status,
        "total_files": len(nih_file_records),
        "total_size_bytes": total_nih_bytes,
        "total_size_mb": round(total_nih_bytes / (1024 * 1024), 2),
        "radiographs_count": len([f for f in nih_file_records if f.name.endswith(".png")]),
        "verification_details": nih_v_report,
        "files": nih_files_dict
    })
    manifest["datasets"]["nih_chest_xray"] = nih_def

    # 4. BraTS 2024
    brats_dir = REAL_DATASETS_DIR / "brain_mri" / "BraTS_2024"
    brats_def = DATASET_DEFINITIONS["brats_2024"].copy()
    brats_files = list(brats_dir.rglob("*")) if brats_dir.exists() else []
    brats_file_records = [f for f in brats_files if f.is_file() and not f.name.endswith(".part")]
    brats_v_report = verification_reports.get("brats_2024", {})

    nii_files = [f for f in brats_file_records if ".nii" in f.name]
    status = "ACCESS_REQUIRED"
    if nii_files:
        if brats_v_report.get("status") == "VERIFIED":
            status = "VERIFIED"
        elif brats_v_report.get("status") == "VERIFICATION_FAILED":
            status = "VERIFICATION_FAILED"
        else:
            status = "DOWNLOADED"

    total_brats_bytes = sum(f.stat().st_size for f in brats_file_records)
    brats_files_dict = {
        f.name: {
            "relative_path": f.relative_to(PROJECT_ROOT).as_posix(),
            "size_bytes": f.stat().st_size,
            "sha256": calculate_sha256(f)
        }
        for f in brats_file_records
    }

    brats_def.update({
        "status": status,
        "total_files": len(brats_file_records),
        "total_size_bytes": total_brats_bytes,
        "total_size_mb": round(total_brats_bytes / (1024 * 1024), 2),
        "nifti_volumes_count": len(nii_files),
        "verification_details": brats_v_report,
        "files": brats_files_dict
    })
    manifest["datasets"]["brats_2024"] = brats_def

    return manifest


def main():
    print("=" * 70)
    print("MEDREPORT AI — DATASET MASTER MANIFEST REFRESH")
    print("=" * 70)

    manifest = build_manifest()
    save_dataset_manifest(manifest)

    print(f"[+] Master manifest saved to: {MANIFEST_PATH.relative_to(PROJECT_ROOT)}")
    print(f"[+] Root manifest synced: {ROOT_MANIFEST_PATH.relative_to(PROJECT_ROOT)}")
    for key, data in manifest["datasets"].items():
        print(f"  • {key.upper()}: Status={data.get('status')}, Files={data.get('total_files')}, Size={data.get('total_size_mb')} MB")
    print("=" * 70)

if __name__ == "__main__":
    main()

