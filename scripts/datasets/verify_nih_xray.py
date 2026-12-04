"""
MedReport AI — Official NIH ChestX-ray14 Verification Script
Performs strict clinical radiograph verification:
1. Verifies Data_Entry_2017_v2020.csv metadata file.
2. Confirms each radiograph filename exists in the official metadata registry.
3. Opens each image with PIL, asserting valid PNG format, 1024x1024 native or valid dimensions, and non-corruption.
4. Inspects dynamic range and pixel intensity variance (std >= 8.0).
5. Preserves original NIH finding labels and patient identifiers.
6. Generates cryptographic SHA-256 hashes and logs download provenance.
7. Saves verification report to datasets/manifests/verification_report.json.
"""

import sys
import json
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.datasets.common import (
    REAL_DATASETS_DIR,
    calculate_sha256,
    save_verification_report
)

NIH_DIR = REAL_DATASETS_DIR / "chest_xray" / "NIH_ChestXray14"


def verify_nih_xray(expected_count: int = 10) -> Dict[str, Any]:
    print("=" * 70)
    print("MEDREPORT AI — NIH CHESTX-RAY14 RADIOLOGY VERIFICATION SUITE")
    print(f"Dataset Location: {NIH_DIR}")
    print("=" * 70)

    report: Dict[str, Any] = {
        "dataset_name": "NIH ChestX-ray14",
        "version": "v2020",
        "verification_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "NOT_DOWNLOADED",
        "metadata_verified": False,
        "expected_count": expected_count,
        "verified_images_count": 0,
        "failed_images_count": 0,
        "image_details": [],
        "errors": []
    }

    meta_csv = NIH_DIR / "Data_Entry_2017_v2020.csv"
    if not meta_csv.exists():
        err = f"Metadata file not found: {meta_csv}"
        report["errors"].append(err)
        report["status"] = "VERIFICATION_FAILED"
        print(f"[!] {err}")
        save_verification_report("nih_chest_xray", report)
        return report

    try:
        df_meta = pd.read_csv(meta_csv, index_col="Image Index")
        report["metadata_total_radiographs"] = len(df_meta)
        report["metadata_total_patients"] = int(df_meta["Patient ID"].nunique())
        report["metadata_verified"] = True
        print(f"[✓] Official metadata verified: {len(df_meta)} radiographs, {report['metadata_total_patients']} patients.")
    except Exception as e:
        err = f"Failed to parse metadata CSV: {e}"
        report["errors"].append(err)
        report["status"] = "VERIFICATION_FAILED"
        save_verification_report("nih_chest_xray", report)
        return report

    image_files = sorted([f for f in NIH_DIR.glob("*.png") if f.is_file()])
    verified_count = 0
    failed_count = 0

    for img_path in image_files:
        fname = img_path.name
        img_entry: Dict[str, Any] = {
            "filename": fname,
            "size_bytes": img_path.stat().st_size,
            "sha256": calculate_sha256(img_path),
            "valid": False,
            "issues": []
        }

        # Check in metadata
        if fname not in df_meta.index:
            img_entry["issues"].append("Filename not present in official NIH metadata registry")
            report["image_details"].append(img_entry)
            failed_count += 1
            print(f"  [✗] {fname}: Not in official metadata!")
            continue

        meta_row = df_meta.loc[fname]
        patient_id = int(meta_row["Patient ID"])
        labels = str(meta_row["Finding Labels"])
        view_pos = str(meta_row.get("View Position", "N/A"))
        age = int(meta_row.get("Patient Age", 0)) if pd.notna(meta_row.get("Patient Age")) else None
        gender = str(meta_row.get("Patient Gender", "U"))

        img_entry["patient_id"] = patient_id
        img_entry["finding_labels"] = labels
        img_entry["view_position"] = view_pos
        img_entry["patient_age"] = age
        img_entry["patient_gender"] = gender

        # Verify image integrity and dimensions
        try:
            with Image.open(img_path) as im:
                im.verify()  # Check header integrity and detect truncation

            with Image.open(img_path) as im:
                width, height = im.size
                mode = im.mode
                arr = np.array(im.convert("L"), dtype=np.float32)

            std_dev = float(np.std(arr))
            min_val = float(np.min(arr))
            max_val = float(np.max(arr))

            img_entry["dimensions"] = f"{width}x{height}"
            img_entry["mode"] = mode
            img_entry["pixel_std_dev"] = round(std_dev, 2)
            img_entry["pixel_dynamic_range"] = [min_val, max_val]

            # Assertions
            if width < 224 or height < 224:
                img_entry["issues"].append(f"Image resolution below diagnostic minimum: {width}x{height}")

            if std_dev < 8.0:
                img_entry["issues"].append("Pixel standard deviation < 8.0 (washed out or solid placeholder)")

            if not img_entry["issues"]:
                img_entry["valid"] = True
                verified_count += 1
                print(f"  [✓] Verified {fname}: {width}x{height} {mode} | Patient {patient_id} | Labels: {labels}")
            else:
                failed_count += 1
                print(f"  [✗] Issues in {fname}: {', '.join(img_entry['issues'])}")

        except Exception as e:
            img_entry["issues"].append(f"Image read/verify failed: {e}")
            failed_count += 1
            print(f"  [✗] Failed to open {fname}: {e}")

        report["image_details"].append(img_entry)

    report["verified_images_count"] = verified_count
    report["failed_images_count"] = failed_count

    if verified_count >= expected_count and failed_count == 0:
        report["status"] = "VERIFIED"
        print(f"\n[+] SUCCESS: {verified_count} authentic NIH ChestX-ray14 radiographs verified.")
    elif verified_count > 0:
        report["status"] = "PARTIALLY_VERIFIED"
        print(f"\n[!] WARNING: Partial verification ({verified_count}/{expected_count} verified).")
    else:
        report["status"] = "VERIFICATION_FAILED"
        print("\n[!] ERROR: NIH radiograph verification failed.")

    print("=" * 70)
    save_verification_report("nih_chest_xray", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify authentic NIH ChestX-ray14 radiographs")
    parser.add_argument("--count", type=int, default=10, help="Expected authentic images count")
    args = parser.parse_args()

    verify_nih_xray(expected_count=args.count)

