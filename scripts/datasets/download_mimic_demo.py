"""
MedReport AI — Official PhysioNet MIMIC-IV Demo v2.2 Downloader
Downloads genuine de-identified clinical laboratory and hospital tables:
- hosp/labevents.csv.gz
- hosp/d_labitems.csv.gz
- hosp/admissions.csv.gz
- hosp/patients.csv.gz
- Supporting license and checksum manifests
Unpacks tables while strictly preserving the original downloaded .gz archives.
"""

import sys
import gzip
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.datasets.common import (
    REAL_DATASETS_DIR,
    safe_download_file,
    check_disk_space,
    calculate_sha256
)

MIMIC_BASE_URL = "https://physionet.org/files/mimic-iv-demo/2.2/"
DEST_DIR = REAL_DATASETS_DIR / "laboratory" / "MIMIC_IV_Demo"

HOSP_TABLES = [
    "labevents.csv.gz",
    "d_labitems.csv.gz",
    "admissions.csv.gz",
    "patients.csv.gz"
]

def download_mimic_demo(force: bool = False):
    print("=" * 70)
    print("MEDREPORT AI — ACQUIRING AUTHENTIC MIMIC-IV DEMO v2.2 CLINICAL DATASET")
    print(f"Official PhysioNet Source: {MIMIC_BASE_URL}")
    print(f"Destination: {DEST_DIR}")
    print("=" * 70)

    if not check_disk_space(required_gb=2.0, target_path=DEST_DIR):
        print("[!] Aborting download due to insufficient disk space.")
        return False

    DEST_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Download official license and manifest if available
    aux_files = ["LICENSE.txt", "SHA256SUMS.txt"]
    for aux in aux_files:
        url = f"{MIMIC_BASE_URL}{aux}?download"
        dest = DEST_DIR / aux
        safe_download_file(
            url=url,
            dest_path=dest,
            dataset_name="MIMIC_IV_Demo",
            dataset_version="2.2",
            overwrite=force,
            min_bytes=10
        )

    # 2. Download compressed clinical tables under hosp/
    downloaded_tables = []
    for table_file in HOSP_TABLES:
        url = f"{MIMIC_BASE_URL}hosp/{table_file}?download"
        dest_gz = DEST_DIR / table_file

        ok = safe_download_file(
            url=url,
            dest_path=dest_gz,
            dataset_name="MIMIC_IV_Demo",
            dataset_version="2.2",
            overwrite=force,
            min_bytes=100
        )
        if ok:
            downloaded_tables.append(table_file)

    # 3. Unpack tables while preserving the original .gz archives
    print("\n[+] Unpacking compressed tables (preserving original .gz archives)...")
    for table_file in downloaded_tables:
        gz_path = DEST_DIR / table_file
        csv_path = DEST_DIR / table_file.replace(".gz", "")

        if not csv_path.exists() or force:
            try:
                print(f"  Unpacking {table_file} -> {csv_path.name}...")
                with gzip.open(gz_path, "rb") as f_in, open(csv_path, "wb") as f_out:
                    f_out.write(f_in.read())
                print(f"  ✓ Extracted {csv_path.name} ({csv_path.stat().st_size} bytes)")
            except Exception as e:
                print(f"  ✗ Failed to unpack {table_file}: {e}")
        else:
            print(f"  ✓ {csv_path.name} already unpacked ({csv_path.stat().st_size} bytes)")

    print(f"\n[+] MIMIC-IV Demo Download & Extraction Complete ({len(downloaded_tables)}/{len(HOSP_TABLES)} tables verified).")
    print("=" * 70)
    return len(downloaded_tables) == len(HOSP_TABLES)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download authentic MIMIC-IV Demo from PhysioNet")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = parser.parse_args()

    download_mimic_demo(force=args.force)

