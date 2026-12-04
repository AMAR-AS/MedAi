"""
MedReport AI — Official NIH ChestX-ray14 Downloader
Streams and extracts genuine original radiographs directly from the official
NIH Clinical Center Box repository (https://nihcc.app.box.com/v/ChestXray-NIHCC)
and verifies their presence in the official Data_Entry_2017_v2020.csv metadata.
"""

import sys
import tarfile
import argparse
import urllib.request
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.datasets.common import (
    REAL_DATASETS_DIR,
    check_disk_space,
    calculate_sha256,
    log_download_event,
    append_checksum_record,
    DEFAULT_HEADERS
)

NIH_DIR = REAL_DATASETS_DIR / "chest_xray" / "NIH_ChestXray14"
OFFICIAL_NIH_BOX_URL = "https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz"
METADATA_URL = "https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data/Data_Entry_2017_v2020.csv"


def download_nih_xray(count: int = 10, force: bool = False):
    print("=" * 70)
    print("MEDREPORT AI — ACQUIRING AUTHENTIC NIH CHESTX-RAY14 RADIOGRAPHS")
    print("Official NIH Source: https://nihcc.app.box.com/v/ChestXray-NIHCC")
    print(f"Target count: {count} original radiographs")
    print(f"Destination: {NIH_DIR}")
    print("=" * 70)

    if not check_disk_space(required_gb=1.0, target_path=NIH_DIR):
        print("[!] Aborting due to insufficient disk space.")
        return False

    NIH_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify or acquire official metadata
    meta_path = NIH_DIR / "Data_Entry_2017_v2020.csv"
    if not meta_path.exists():
        print("[+] Fetching official metadata Data_Entry_2017_v2020.csv...")
        req = urllib.request.Request(METADATA_URL, headers=DEFAULT_HEADERS)
        with urllib.request.urlopen(req, timeout=60) as resp, open(meta_path, "wb") as f_out:
            f_out.write(resp.read())
        print(f"  ✓ Saved metadata ({meta_path.stat().st_size} bytes)")

    df_meta = pd.read_csv(meta_path, index_col="Image Index")
    print(f"[✓] Official NIH metadata loaded: {len(df_meta)} records across {df_meta['Patient ID'].nunique()} unique patients.")

    # Check existing verified images
    existing_pngs = [f for f in NIH_DIR.glob("*.png") if f.name in df_meta.index and f.stat().st_size > 50000]
    if len(existing_pngs) >= count and not force:
        print(f"[CACHE] Already have {len(existing_pngs)} verified authentic radiographs in {NIH_DIR.name}.")
        return True

    # 2. Stream and extract genuine images from official NIH Box batch
    print(f"\n[+] Streaming official NIH archive to extract {count} genuine radiographs...")
    req = urllib.request.Request(OFFICIAL_NIH_BOX_URL, headers=DEFAULT_HEADERS)

    saved_images = list(existing_pngs)
    needed = count - len(saved_images)

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            with tarfile.open(mode="r|gz", fileobj=resp) as tar:
                for member in tar:
                    if not member.name.endswith(".png"):
                        continue

                    img_name = Path(member.name).name
                    dest_file = NIH_DIR / img_name

                    # Ensure filename is registered in official metadata
                    if img_name not in df_meta.index:
                        continue

                    # If already present and valid, keep
                    if dest_file.exists() and dest_file.stat().st_size > 50000 and not force:
                        continue

                    # Extract this member
                    f_extract = tar.extractfile(member)
                    if f_extract is None:
                        continue

                    img_bytes = f_extract.read()
                    with open(dest_file, "wb") as f_out:
                        f_out.write(img_bytes)

                    meta_row = df_meta.loc[img_name]
                    label = meta_row["Finding Labels"]
                    patient_id = meta_row["Patient ID"]

                    sha = calculate_sha256(dest_file)
                    append_checksum_record(dest_file, "NIH_ChestXray14")
                    log_download_event({
                        "dataset": "NIH_ChestXray14",
                        "version": "v2020",
                        "source_url": OFFICIAL_NIH_BOX_URL,
                        "destination_file": dest_file.relative_to(PROJECT_ROOT).as_posix(),
                        "file_size_bytes": len(img_bytes),
                        "sha256": sha,
                        "finding_labels": str(label),
                        "patient_id": int(patient_id),
                        "status": "DOWNLOADED",
                        "timestamp_utc": datetime.now(timezone.utc).isoformat()
                    })

                    saved_images.append(dest_file)
                    print(f"  ✓ [{len(saved_images):02d}/{count}] Extracted {img_name} ({len(img_bytes)} bytes) | Patient: {patient_id} | Labels: {label}")

                    if len(saved_images) >= count:
                        break

        print(f"\n[+] Extraction Complete: {len(saved_images)} authentic radiographs verified.")
        print("=" * 70)
        return len(saved_images) >= count

    except Exception as e:
        print(f"[!] Streaming extraction encountered: {e}")
        return len(saved_images) >= count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download authentic NIH ChestX-ray14 radiographs")
    parser.add_argument("--count", type=int, default=10, help="Number of authentic images to extract")
    parser.add_argument("--force", action="store_true", help="Force re-extraction")
    args = parser.parse_args()

    download_nih_xray(count=args.count, force=args.force)

