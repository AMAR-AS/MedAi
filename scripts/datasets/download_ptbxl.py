"""
MedReport AI — Official PhysioNet PTB-XL v1.0.3 Downloader
Downloads official metadata, statement dictionaries, licenses, checksum manifests,
and 20 genuine 12-lead ECG records (100 Hz) spanning records 6000 through 6019.
"""

import sys
import argparse
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.datasets.common import (
    REAL_DATASETS_DIR,
    safe_download_file,
    check_disk_space,
    calculate_sha256
)

PTBXL_BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"
DEST_DIR = REAL_DATASETS_DIR / "ecg" / "PTB_XL"

def download_ptbxl(record_start: int = 6000, record_end: int = 6019, force: bool = False):
    print("=" * 70)
    print("MEDREPORT AI — ACQUIRING AUTHENTIC PTB-XL v1.0.3 12-LEAD ECG BENCHMARK")
    print(f"Official PhysioNet Source: {PTBXL_BASE_URL}")
    print(f"Target Record Range: {record_start} through {record_end} (100 Hz WFDB)")
    print("=" * 70)

    if not check_disk_space(required_gb=1.0, target_path=DEST_DIR):
        print("[!] Aborting download due to insufficient disk space.")
        return False

    DEST_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Download official metadata and statement dictionary
    metadata_files = [
        "ptbxl_database.csv",
        "scp_statements.csv"
    ]
    for meta_file in metadata_files:
        url = f"{PTBXL_BASE_URL}{meta_file}?download"
        dest = DEST_DIR / meta_file
        safe_download_file(
            url=url,
            dest_path=dest,
            dataset_name="PTB_XL",
            dataset_version="1.0.3",
            overwrite=force,
            min_bytes=1000
        )

    # 2. Check and attempt optional official license and checksum files
    aux_files = ["LICENSE.txt", "SHA256SUMS.txt", "MD5SUMS.txt"]
    for aux in aux_files:
        url = f"{PTBXL_BASE_URL}{aux}?download"
        dest = DEST_DIR / aux
        safe_download_file(
            url=url,
            dest_path=dest,
            dataset_name="PTB_XL",
            dataset_version="1.0.3",
            overwrite=force,
            min_bytes=10
        )

    # 3. Download the 20 requested records (06000 to 06019) at 100 Hz
    success_count = 0
    total_requested = (record_end - record_start + 1)

    for rec_id in range(record_start, record_end + 1):
        # Format: records100/06000/06000_lr.hea and .dat
        folder_block = f"{rec_id // 1000 * 1000:05d}"
        rec_str = f"{rec_id:05d}_lr"
        rel_subpath = f"records100/{folder_block}/{rec_str}"

        hea_url = f"{PTBXL_BASE_URL}{rel_subpath}.hea?download"
        dat_url = f"{PTBXL_BASE_URL}{rel_subpath}.dat?download"

        hea_dest = DEST_DIR / f"records100/{folder_block}/{rec_str}.hea"
        dat_dest = DEST_DIR / f"records100/{folder_block}/{rec_str}.dat"

        h_ok = safe_download_file(
            url=hea_url,
            dest_path=hea_dest,
            dataset_name="PTB_XL",
            dataset_version="1.0.3",
            overwrite=force,
            min_bytes=100
        )
        d_ok = safe_download_file(
            url=dat_url,
            dest_path=dat_dest,
            dataset_name="PTB_XL",
            dataset_version="1.0.3",
            overwrite=force,
            min_bytes=10000
        )

        if h_ok and d_ok:
            success_count += 1
            print(f"  ✓ [{success_count:02d}/{total_requested}] Downloaded pair: {rec_str}.hea + {rec_str}.dat")
        else:
            print(f"  ✗ Failed to download complete pair for record {rec_id}")

    print(f"\n[+] PTB-XL Download Complete: {success_count}/{total_requested} authentic records verified on disk.")
    print("=" * 70)
    return success_count == total_requested


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download authentic PTB-XL records from PhysioNet")
    parser.add_argument("--start", type=int, default=6000, help="Initial record ID (default: 6000)")
    parser.add_argument("--end", type=int, default=6019, help="Ending record ID (default: 6019)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = parser.parse_args()

    download_ptbxl(record_start=args.start, record_end=args.end, force=args.force)

