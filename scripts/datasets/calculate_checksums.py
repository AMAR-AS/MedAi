"""
MedReport AI — Cryptographic Checksum Auditor
Recursively scans all authentic medical data in datasets/real/,
generates SHA-256 hashes, and records them in datasets/manifests/file_checksums.csv.
"""

import sys
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.datasets.common import (
    REAL_DATASETS_DIR,
    CHECKSUMS_CSV_PATH,
    calculate_sha256,
    append_checksum_record
)

def run_checksum_audit():
    print("=" * 70)
    print("MEDREPORT AI — REAL DATASET CRYPTOGRAPHIC CHECKSUM AUDIT")
    print("=" * 70)

    if not REAL_DATASETS_DIR.exists():
        print(f"[!] Target directory {REAL_DATASETS_DIR} does not exist.")
        return

    records = []
    total_files = 0
    total_bytes = 0

    # Clean existing CSV to avoid duplicates on full run
    if CHECKSUMS_CSV_PATH.exists():
        CHECKSUMS_CSV_PATH.unlink()

    for path in REAL_DATASETS_DIR.rglob("*"):
        if path.is_file():
            # Skip temporary or cache files
            if path.name.endswith(".part") or path.name.endswith(".tmp"):
                continue

            rel_path = path.relative_to(PROJECT_ROOT).as_posix()
            dataset_name = path.relative_to(REAL_DATASETS_DIR).parts[0] if len(path.relative_to(REAL_DATASETS_DIR).parts) > 0 else "unknown"
            
            sha = calculate_sha256(path)
            size = path.stat().st_size
            total_files += 1
            total_bytes += size

            append_checksum_record(path, dataset_name)
            records.append({
                "dataset": dataset_name,
                "file": path.name,
                "size_kb": round(size / 1024, 2),
                "sha256": sha
            })

    print(f"\n[+] Total authentic files hashed: {total_files}")
    print(f"[+] Total volume audited: {total_bytes / (1024*1024):.2f} MB")
    print(f"[+] Checksums persisted to: {CHECKSUMS_CSV_PATH.relative_to(PROJECT_ROOT)}")
    print("=" * 70)

if __name__ == "__main__":
    run_checksum_audit()

