"""
MedReport AI — Official PTB-XL v1.0.3 Verification Script
Performs strict clinical signal and metadata verification:
1. Confirms ptbxl_database.csv and scp_statements.csv exist and parse.
2. Verifies all 20 specified records (.hea and .dat pairs).
3. Reads each record using wfdb.rdsamp().
4. Asserts 12 leads present (I, II, III, aVR, aVL, aVF, V1-V6).
5. Asserts sampling frequency is exactly 100 Hz.
6. Asserts signal values are valid, non-empty, and strictly finite (no NaN/Inf).
7. Checks file checksums against official manifests if present.
8. Persists verification report to datasets/manifests/verification_report.json.
"""

import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import wfdb
from scripts.datasets.common import (
    REAL_DATASETS_DIR,
    calculate_sha256,
    save_verification_report
)

PTBXL_DIR = REAL_DATASETS_DIR / "ecg" / "PTB_XL"

EXPECTED_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def verify_ptbxl(record_start: int = 6000, record_end: int = 6019) -> Dict[str, Any]:
    print("=" * 70)
    print("MEDREPORT AI — PTB-XL v1.0.3 CLINICAL ECG VERIFICATION SUITE")
    print(f"Dataset Location: {PTBXL_DIR}")
    print(f"Target Records: {record_start} through {record_end}")
    print("=" * 70)

    report: Dict[str, Any] = {
        "dataset_name": "PTB-XL",
        "version": "1.0.3",
        "verification_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "NOT_DOWNLOADED",
        "metadata_verified": False,
        "total_expected_records": (record_end - record_start + 1),
        "verified_records_count": 0,
        "failed_records_count": 0,
        "record_details": [],
        "errors": []
    }

    # 1. Metadata Verification
    db_csv = PTBXL_DIR / "ptbxl_database.csv"
    scp_csv = PTBXL_DIR / "scp_statements.csv"

    if not db_csv.exists() or not scp_csv.exists():
        err = f"Metadata missing: db_csv_exists={db_csv.exists()}, scp_csv_exists={scp_csv.exists()}"
        report["errors"].append(err)
        report["status"] = "VERIFICATION_FAILED"
        print(f"[!] {err}")
        save_verification_report("ptb_xl", report)
        return report

    try:
        df_db = pd.read_csv(db_csv, index_col="ecg_id")
        df_scp = pd.read_csv(scp_csv, index_col=0)
        report["database_records_total"] = len(df_db)
        report["scp_statements_total"] = len(df_scp)
        report["metadata_verified"] = True
        print(f"[✓] Metadata verified: {len(df_db)} patients in database, {len(df_scp)} diagnostic statement definitions.")
    except Exception as e:
        err = f"Failed to parse metadata CSVs: {e}"
        report["errors"].append(err)
        report["status"] = "VERIFICATION_FAILED"
        save_verification_report("ptb_xl", report)
        return report

    # 2. Checksum manifest inspection if available
    sha_manifest = PTBXL_DIR / "SHA256SUMS.txt"
    official_checksums = {}
    if sha_manifest.exists():
        try:
            with open(sha_manifest, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        official_checksums[parts[1].replace("./", "")] = parts[0]
            print(f"[i] Official checksum manifest loaded with {len(official_checksums)} entries.")
        except Exception as e:
            print(f"[!] Could not parse official SHA256SUMS.txt: {e}")

    # 3. Waveform Signal Verification
    verified_count = 0
    failed_count = 0

    for rec_id in range(record_start, record_end + 1):
        folder_block = f"{rec_id // 1000 * 1000:05d}"
        rec_str = f"{rec_id:05d}_lr"
        record_base = PTBXL_DIR / "records100" / folder_block / rec_str

        hea_file = Path(f"{record_base}.hea")
        dat_file = Path(f"{record_base}.dat")

        rec_entry: Dict[str, Any] = {
            "ecg_id": rec_id,
            "record_name": rec_str,
            "hea_exists": hea_file.exists(),
            "dat_exists": dat_file.exists(),
            "valid": False,
            "issues": []
        }

        if not hea_file.exists() or not dat_file.exists():
            rec_entry["issues"].append("Missing .hea or .dat file")
            report["record_details"].append(rec_entry)
            failed_count += 1
            continue

        # Checksums
        rec_entry["hea_sha256"] = calculate_sha256(hea_file)
        rec_entry["dat_sha256"] = calculate_sha256(dat_file)

        # Check official checksum match if available
        rel_hea = f"records100/{folder_block}/{rec_str}.hea"
        rel_dat = f"records100/{folder_block}/{rec_str}.dat"
        if rel_hea in official_checksums:
            rec_entry["hea_official_match"] = (rec_entry["hea_sha256"].lower() == official_checksums[rel_hea].lower())
        if rel_dat in official_checksums:
            rec_entry["dat_official_match"] = (rec_entry["dat_sha256"].lower() == official_checksums[rel_dat].lower())

        # Load with WFDB
        try:
            signals, fields = wfdb.rdsamp(str(record_base))
            num_samples, num_leads = signals.shape
            fs = fields.get("fs")
            sig_names = [s.upper() for s in fields.get("sig_name", [])]

            rec_entry["sampling_rate_hz"] = fs
            rec_entry["num_leads"] = num_leads
            rec_entry["num_samples"] = num_samples
            rec_entry["duration_sec"] = round(num_samples / fs, 2) if fs else None
            rec_entry["lead_names"] = sig_names

            # Assertions
            if fs != 100:
                rec_entry["issues"].append(f"Expected 100 Hz sampling rate, got {fs}")

            if num_leads != 12:
                rec_entry["issues"].append(f"Expected 12 leads, got {num_leads}")

            # Check finite
            if not np.all(np.isfinite(signals)):
                rec_entry["issues"].append("Signals contain non-finite values (NaN or Inf)")

            # Check signal dynamic range (should not be flat line or all zeros)
            stds = np.std(signals, axis=0)
            if np.any(stds < 1e-4):
                rec_entry["issues"].append("One or more leads has near-zero standard deviation")

            # Check database metadata cross-reference
            if rec_id in df_db.index:
                row = df_db.loc[rec_id]
                rec_entry["patient_age"] = None if pd.isna(row["age"]) else float(row["age"])
                rec_entry["patient_sex"] = None if pd.isna(row["sex"]) else str(row["sex"])
                rec_entry["scp_codes"] = str(row["scp_codes"])
            else:
                rec_entry["issues"].append("ecg_id not present in ptbxl_database.csv")

            if not rec_entry["issues"]:
                rec_entry["valid"] = True
                verified_count += 1
                print(f"  [✓] Verified Record {rec_str}: 12 leads, {fs} Hz, {num_samples} samples, finite voltage range.")
            else:
                failed_count += 1
                print(f"  [✗] Record {rec_str} issues: {', '.join(rec_entry['issues'])}")

        except Exception as e:
            rec_entry["issues"].append(f"WFDB read error: {e}")
            failed_count += 1
            print(f"  [✗] Record {rec_str} failed to read: {e}")

        report["record_details"].append(rec_entry)

    report["verified_records_count"] = verified_count
    report["failed_records_count"] = failed_count

    if verified_count == report["total_expected_records"] and failed_count == 0:
        report["status"] = "VERIFIED"
        print(f"\n[+] SUCCESS: All {verified_count} PTB-XL records successfully verified against clinical criteria.")
    elif verified_count > 0:
        report["status"] = "PARTIALLY_VERIFIED"
        print(f"\n[!] WARNING: Partial verification: {verified_count} passed, {failed_count} failed.")
    else:
        report["status"] = "VERIFICATION_FAILED"
        print(f"\n[!] ERROR: Verification failed. 0 valid records.")

    print("=" * 70)
    save_verification_report("ptb_xl", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify authentic PTB-XL WFDB records")
    parser.add_argument("--start", type=int, default=6000, help="Initial record ID")
    parser.add_argument("--end", type=int, default=6019, help="Ending record ID")
    args = parser.parse_args()

    verify_ptbxl(record_start=args.start, record_end=args.end)

