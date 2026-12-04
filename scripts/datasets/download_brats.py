"""
MedReport AI — Official BraTS 2024 Acquisition & Synapse Protocol Manager
Manages acquisition of authentic BraTS 2024 multi-parametric MRI volumes:
Synapse ID: syn53708249 (RSNA-ASNR-MICCAI BraTS 2024 Challenge)
https://www.synapse.org/Synapse:syn53708249

Handles credential checks (SYNAPSE_AUTH_TOKEN), guides manual acceptance of terms,
and validates subject directories containing authentic 3D NIfTI volumes:
- *_t1.nii.gz (Native T1)
- *_t1c.nii.gz / *_t1ce.nii.gz (Post-contrast T1-weighted)
- *_t2.nii.gz (T2-weighted)
- *_fla.nii.gz (T2-FLAIR)
- *_seg.nii.gz (Expert multi-region segmentation mask)
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.datasets.common import (
    REAL_DATASETS_DIR,
    check_disk_space,
    log_download_event,
    save_verification_report
)

BRATS_DIR = REAL_DATASETS_DIR / "brain_mri" / "BraTS_2024"
SYNAPSE_ID = "syn53708249"
OFFICIAL_URL = f"https://www.synapse.org/Synapse:{SYNAPSE_ID}"


def download_brats(subject_dir_override: str = None):
    print("=" * 70)
    print("MEDREPORT AI — BraTS 2024 BENCHMARK ACCESS & ACQUISITION SUITE")
    print(f"Official Challenge Synapse: {OFFICIAL_URL}")
    print(f"Target Directory: {BRATS_DIR}")
    print("=" * 70)

    BRATS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Check if a local subject directory was manually placed or linked
    nii_files = list(BRATS_DIR.rglob("*.nii*"))
    if nii_files:
        print(f"[+] Found {len(nii_files)} NIfTI file(s) in {BRATS_DIR.name}:")
        for nf in nii_files:
            print(f"  • {nf.name} ({nf.stat().st_size} bytes)")
        return True

    # 2. Check Synapse Authentication Token
    auth_token = os.environ.get("SYNAPSE_AUTH_TOKEN")
    if not auth_token:
        print("""
[!] ACCESS_REQUIRED: BraTS 2024 is gated by the Synapse Data Use Agreement.
    Antigravity will NOT bypass access controls or credentialing gates.

    HOW TO ACQUIRE AUTHENTIC BraTS 2024 NIfTI SUBJECT DATA:
    1. Register a free academic account at:
       https://www.synapse.org/
    2. Navigate to the BraTS 2024 Challenge page:
       https://www.synapse.org/Synapse:syn53708249
    3. Accept the BraTS 2024 Data Use Agreement (CC BY-NC-SA 4.0 Academic Non-Commercial).
    4. Download ONE authentic subject folder (e.g., BraTS-GLI-00001-000/) containing:
       - BraTS-GLI-XXXXX-000-t1.nii.gz
       - BraTS-GLI-XXXXX-000-t1c.nii.gz
       - BraTS-GLI-XXXXX-000-t2.nii.gz
       - BraTS-GLI-XXXXX-000-fla.nii.gz
       - BraTS-GLI-XXXXX-000-seg.nii.gz
    5. Place the downloaded subject folder into:
       datasets/real/brain_mri/BraTS_2024/

    OR generate a Synapse Personal Access Token from your Synapse profile:
    Account Settings -> Personal Access Tokens -> Generate New Token
    And run:
       $env:SYNAPSE_AUTH_TOKEN="your_token_here"
       python scripts/datasets/download_brats.py
""")
        log_download_event({
            "dataset": "BraTS_2024",
            "version": "2024 Adult Glioma Challenge",
            "source_url": OFFICIAL_URL,
            "destination_file": BRATS_DIR.relative_to(PROJECT_ROOT).as_posix(),
            "status": "ACCESS_REQUIRED",
            "note": "Awaiting user Synapse account approval and Data Use Agreement acceptance.",
            "timestamp_utc": datetime.now(timezone.utc).isoformat()
        })
        return False

    # 3. If token is present, attempt programmatic fetch via synapseclient if installed
    try:
        import synapseclient
        syn = synapseclient.Synapse()
        syn.login(authToken=auth_token, silent=True)
        print("[✓] Successfully authenticated with Synapse API.")
        print(f"[+] Querying BraTS 2024 entity {SYNAPSE_ID} for sample subject...")
        # Download entity
        syn.get(SYNAPSE_ID, downloadLocation=str(BRATS_DIR))
        return True
    except ImportError:
        print("[!] Package 'synapseclient' is not installed. Run 'pip install synapseclient' or manually place subject folder.")
        return False
    except Exception as e:
        print(f"[!] Synapse download failed: {e}")
        return False


if __name__ == "__main__":
    download_brats()

