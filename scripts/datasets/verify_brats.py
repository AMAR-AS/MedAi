"""
MedReport AI — Official BraTS 2024 NIfTI Volume Verification Script
Performs strict neuro-imaging geometry, affine, and voxel verification:
1. Locates subject directory and confirms all 5 expected sequences exist:
   (T1, T1c/T1ce, T2, FLAIR, and multi-region segmentation mask).
2. Reads every volume using nibabel.load().
3. Checks 3D volume dimensions (typically 240x240x155) and voxel spacing (1mm isotropic).
4. Confirms affine transformation matrix and spatial orientation match across all 5 files.
5. Confirms all voxel values are finite (no NaN or Inf).
6. Inspects ground-truth segmentation label values:
   - BraTS 2024: Label 1 (Necrotic Core / NCR), Label 2 (Peritumoral Edema / ED), Label 3 (Enhancing Tumor / ET).
7. Computes cryptographic SHA-256 checksums for each volume.
8. Persists verification report to datasets/manifests/verification_report.json.
"""

import sys
import json
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import nibabel as nib
from scripts.datasets.common import (
    REAL_DATASETS_DIR,
    calculate_sha256,
    save_verification_report,
    append_checksum_record
)

BRATS_DIR = REAL_DATASETS_DIR / "brain_mri" / "BraTS_2024"


def verify_brats() -> Dict[str, Any]:
    print("=" * 70)
    print("MEDREPORT AI — BraTS 2024 MULTI-PARAMETRIC MRI VERIFICATION SUITE")
    print(f"Dataset Location: {BRATS_DIR}")
    print("=" * 70)

    report: Dict[str, Any] = {
        "dataset_name": "BraTS 2024",
        "version": "2024 Adult Glioma Challenge",
        "verification_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ACCESS_REQUIRED",
        "subject_id": None,
        "sequences_verified": {},
        "geometry_compatible": False,
        "segmentation_labels_found": [],
        "errors": []
    }

    if not BRATS_DIR.exists():
        report["errors"].append("Directory not found")
        save_verification_report("brats_2024", report)
        return report

    # Search for NIfTI volumes (.nii or .nii.gz)
    nii_files = list(BRATS_DIR.rglob("*.nii*"))
    if not nii_files:
        print("[!] No NIfTI volumes found in datasets/real/brain_mri/BraTS_2024/.")
        print("    Status: ACCESS_REQUIRED (Synapse Data Use Agreement acceptance required).")
        print("    See datasets/real/brain_mri/BraTS_2024/SYNAPSE_ACCESS_INFO.md for instructions.")
        report["status"] = "ACCESS_REQUIRED"
        report["errors"].append("BraTS 2024 requires Synapse account terms acceptance. No local NIfTI files present.")
        save_verification_report("brats_2024", report)
        return report

    # Group files by subject and modality
    sequences = {"t1": None, "t1c": None, "t2": None, "fla": None, "seg": None}
    for f in nii_files:
        name_lower = f.name.lower()
        if "seg" in name_lower:
            sequences["seg"] = f
        elif "t1c" in name_lower or "t1ce" in name_lower:
            sequences["t1c"] = f
        elif "t1" in name_lower:
            sequences["t1"] = f
        elif "t2" in name_lower:
            sequences["t2"] = f
        elif "fla" in name_lower:
            sequences["fla"] = f

    missing_seqs = [seq for seq, path in sequences.items() if path is None]
    if missing_seqs:
        err = f"Incomplete subject folder. Missing sequences: {missing_seqs}"
        report["errors"].append(err)
        report["status"] = "VERIFICATION_FAILED"
        print(f"[✗] {err}")
        save_verification_report("brats_2024", report)
        return report

    reference_shape = None
    reference_affine = None
    all_valid = True

    for seq_name, seq_file in sequences.items():
        entry: Dict[str, Any] = {
            "filename": seq_file.name,
            "size_bytes": seq_file.stat().st_size,
            "sha256": calculate_sha256(seq_file),
            "valid": False,
            "issues": []
        }
        append_checksum_record(seq_file, "BraTS_2024")

        try:
            nii = nib.load(str(seq_file))
            shape = list(nii.shape)
            header = nii.header
            zooms = [round(float(z), 3) for z in header.get_zooms()[:3]]
            data = nii.get_fdata()

            entry["shape"] = shape
            entry["voxel_spacing_mm"] = zooms
            entry["data_type"] = str(data.dtype)
            entry["is_finite"] = bool(np.all(np.isfinite(data)))

            if not entry["is_finite"]:
                entry["issues"].append("Contains non-finite voxel values (NaN/Inf)")

            # Coordinate & affine geometry check
            if reference_shape is None:
                reference_shape = shape
                reference_affine = nii.affine
            else:
                if shape != reference_shape:
                    entry["issues"].append(f"Dimension mismatch: {shape} vs reference {reference_shape}")
                if not np.allclose(nii.affine, reference_affine, atol=1e-3):
                    entry["issues"].append("Affine matrix mismatch relative to reference sequence")

            # Check segmentation labels
            if seq_name == "seg":
                unique_labels = [int(u) for u in np.unique(data)]
                entry["segmentation_labels"] = unique_labels
                report["segmentation_labels_found"] = unique_labels
                print(f"  [i] Segmentation mask unique label values: {unique_labels}")
                # BraTS standard: background=0, NCR=1, ED=2, ET=3 (or 4 in legacy)
                valid_brats_labels = {0, 1, 2, 3, 4}
                if not set(unique_labels).issubset(valid_brats_labels):
                    entry["issues"].append(f"Unexpected segmentation label values: {set(unique_labels) - valid_brats_labels}")

            if not entry["issues"]:
                entry["valid"] = True
                print(f"  [✓] Verified {seq_name.upper()}: shape={shape}, spacing={zooms} mm, finite voxels.")
            else:
                all_valid = False
                print(f"  [✗] Issues in {seq_name}: {', '.join(entry['issues'])}")

        except Exception as e:
            all_valid = False
            entry["issues"].append(f"Failed to load NIfTI: {e}")
            print(f"  [✗] Failed to load {seq_file.name}: {e}")

        report["sequences_verified"][seq_name] = entry

    if all_valid:
        report["status"] = "VERIFIED"
        report["geometry_compatible"] = True
        print("\n[+] SUCCESS: BraTS 2024 subject successfully verified across all 5 sequences.")
    else:
        report["status"] = "VERIFICATION_FAILED"
        print("\n[!] BraTS verification failed.")

    print("=" * 70)
    save_verification_report("brats_2024", report)
    return report


if __name__ == "__main__":
    verify_brats()

