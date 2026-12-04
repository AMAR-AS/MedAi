"""
MedReport AI — Master Dataset Verification Orchestrator
Executes strict clinical verification across all 4 authentic modality subsets:
1. PTB-XL 12-lead ECG
2. MIMIC-IV Demo v2.2 Clinical Laboratory
3. NIH ChestX-ray14 Radiographs
4. BraTS 2024 Brain MRI
Updates datasets/manifests/verification_report.json and synchronizes dataset_manifest.json.
"""

import sys
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.datasets.verify_ptbxl import verify_ptbxl
from scripts.datasets.verify_mimic_demo import verify_mimic_demo
from scripts.datasets.verify_nih_xray import verify_nih_xray
from scripts.datasets.verify_brats import verify_brats
from scripts.datasets.generate_dataset_manifest import main as refresh_manifest
from scripts.datasets.calculate_checksums import run_checksum_audit


def verify_all():
    print("=" * 80)
    print("MEDREPORT AI — MULTIMODAL AUTHENTIC CLINICAL DATASET VERIFICATION")
    print(f"Executed at: {datetime.now(timezone.utc).isoformat()} UTC")
    print("=" * 80)

    # 1. Checksums
    run_checksum_audit()

    # 2. Modality Verifications
    print("\n>>> 1/4 VERIFYING PTB-XL ECG BENCHMARK...")
    r_ecg = verify_ptbxl(record_start=6000, record_end=6019)

    print("\n>>> 2/4 VERIFYING MIMIC-IV DEMO CLINICAL LABORATORY BENCHMARK...")
    r_lab = verify_mimic_demo()

    print("\n>>> 3/4 VERIFYING NIH CHESTX-RAY14 RADIOLOGY BENCHMARK...")
    r_cxr = verify_nih_xray(expected_count=10)

    print("\n>>> 4/4 VERIFYING BraTS 2024 NEURO-ONCOLOGY MRI BENCHMARK...")
    r_mri = verify_brats()

    # 3. Synchronize Master Manifest
    print("\n>>> SYNCHRONIZING MASTER MANIFEST...")
    refresh_manifest()

    print("\n" + "=" * 80)
    print("FINAL MODALITY VERIFICATION SUMMARY:")
    print(f"  • PTB-XL ECG:       [{r_ecg.get('status')}] (Records verified: {r_ecg.get('verified_records_count')}/20)")
    print(f"  • MIMIC-IV Lab:     [{r_lab.get('status')}] (Obs: {r_lab.get('total_observations')}, Patients: {r_lab.get('distinct_patients')})")
    print(f"  • NIH ChestX-ray14: [{r_cxr.get('status')}] (Images verified: {r_cxr.get('verified_images_count')}/10)")
    print(f"  • BraTS 2024 MRI:   [{r_mri.get('status')}] (Synapse DUA Access Required)")
    print("=" * 80)


if __name__ == "__main__":
    verify_all()

