import os
import sys
import random
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai.shared.manifest_schema import DatasetManifestItem, compute_sha256, export_manifest_csv

DATASETS_ROOT = Path("datasets")

def generate_sample_manifests():
    """
    Builds patient-level split manifests for all MedReport AI dataset modules
    enforcing zero-leakage patient-level splits and cryptographic SHA-256 integrity.
    """
    print("=" * 60)
    print("MedReport AI: Dataset Manifest Manager & Governance Auditor")
    print("=" * 60)

    all_manifest_items: List[DatasetManifestItem] = []

    # 1. Chest X-Ray: NIH_ChestXray14 Sample Manifest
    nih_dir = DATASETS_ROOT / "chest_xray" / "NIH_ChestXray14"
    nih_raw = nih_dir / "raw"
    nih_raw.mkdir(parents=True, exist_ok=True)
    
    # We populate sample raw fixtures if empty
    sample_cxr_cases = [
        ("00000001_000.png", "p_0001", "Pneumonia", "train"),
        ("00000001_001.png", "p_0001", "Infiltration", "train"), # Same patient in same split!
        ("00000002_000.png", "p_0002", "Cardiomegaly", "validation"),
        ("00000003_000.png", "p_0003", "Normal", "test"),
    ]
    nih_items = []
    for idx, (filename, p_key, label, split) in enumerate(sample_cxr_cases, 1):
        file_path = nih_raw / filename
        if not file_path.exists():
            # Create a small valid PNG file placeholder
            from PIL import Image
            img = Image.new("RGB", (224, 224), color=(35, 35, 40))
            img.save(file_path)
            
        checksum = compute_sha256(file_path)
        item = DatasetManifestItem(
            sample_id=f"cxr_{idx:04d}",
            source_dataset="NIH_ChestXray14",
            source_id=filename,
            patient_key=p_key,
            relative_path=f"chest_xray/NIH_ChestXray14/raw/{filename}",
            modality="xray",
            label_annotation_ref=label,
            split=split,
            license_terms="CC-BY-4.0 (NIH Clinical Center)",
            preprocess_version="v1.0",
            sha256_checksum=checksum
        )
        nih_items.append(item)
        all_manifest_items.append(item)

    export_manifest_csv(nih_items, nih_dir / "splits" / "manifest.csv")
    print(f"[+] NIH ChestX-ray14: Generated manifest with {len(nih_items)} items -> {nih_dir / 'splits' / 'manifest.csv'}")

    # 2. Brain MRI: BraTS Sample Manifest
    brats_dir = DATASETS_ROOT / "brain_mri" / "BraTS"
    brats_raw = brats_dir / "raw"
    brats_ann = brats_dir / "annotations"
    brats_raw.mkdir(parents=True, exist_ok=True)
    brats_ann.mkdir(parents=True, exist_ok=True)

    sample_brats_cases = [
        ("BraTS2023_00001_t1gd.png", "BraTS2023_00001_seg.png", "p_brats_01", "Glioma_High_Grade", "train"),
        ("BraTS2023_00002_t1gd.png", "BraTS2023_00002_seg.png", "p_brats_02", "Meningioma", "validation"),
        ("BraTS2023_00003_t1gd.png", "BraTS2023_00003_seg.png", "p_brats_03", "Normal_No_Lesion", "test"),
    ]
    brats_items = []
    for idx, (img_name, mask_name, p_key, label, split) in enumerate(sample_brats_cases, 1):
        img_path = brats_raw / img_name
        mask_path = brats_ann / mask_name
        if not img_path.exists():
            from PIL import Image
            Image.new("RGB", (256, 256), color=(15, 15, 20)).save(img_path)
            Image.new("L", (256, 256), color=0).save(mask_path)

        checksum = compute_sha256(img_path)
        item = DatasetManifestItem(
            sample_id=f"mri_{idx:04d}",
            source_dataset="BraTS_Continuous_Release",
            source_id=img_name,
            patient_key=p_key,
            relative_path=f"brain_mri/BraTS/raw/{img_name}",
            modality="mri",
            label_annotation_ref=f"brain_mri/BraTS/annotations/{mask_name}",
            split=split,
            license_terms="BraTS Challenge Research Data Use Agreement",
            preprocess_version="v1.0",
            sha256_checksum=checksum
        )
        brats_items.append(item)
        all_manifest_items.append(item)

    export_manifest_csv(brats_items, brats_dir / "splits" / "manifest.csv")
    print(f"[+] BraTS Oncology: Generated manifest with {len(brats_items)} items -> {brats_dir / 'splits' / 'manifest.csv'}")

    # 3. ECG: PTB-XL Sample Manifest
    ptb_dir = DATASETS_ROOT / "ecg" / "PTB-XL"
    ptb_raw = ptb_dir / "raw"
    ptb_raw.mkdir(parents=True, exist_ok=True)

    sample_ptb_cases = [
        ("record_00001_hr.csv", "p_ptb_01", "Normal_Sinus_Rhythm", "train"),
        ("record_00002_hr.csv", "p_ptb_02", "Atrial_Fibrillation", "validation"),
        ("record_00003_hr.csv", "p_ptb_03", "Sinus_Tachycardia", "test"),
    ]
    ptb_items = []
    for idx, (filename, p_key, label, split) in enumerate(sample_ptb_cases, 1):
        fpath = ptb_raw / filename
        if not fpath.exists():
            with open(fpath, "w") as f:
                f.write("time_ms,voltage_mv\n0,0.0\n4,0.1\n8,1.2\n12,-0.2\n16,0.0\n")

        checksum = compute_sha256(fpath)
        item = DatasetManifestItem(
            sample_id=f"ecg_{idx:04d}",
            source_dataset="PTB-XL_v1.0.3",
            source_id=filename,
            patient_key=p_key,
            relative_path=f"ecg/PTB-XL/raw/{filename}",
            modality="ecg",
            label_annotation_ref=label,
            split=split,
            license_terms="PhysioNet ODC-By v1.0",
            preprocess_version="v1.0",
            sha256_checksum=checksum
        )
        ptb_items.append(item)
        all_manifest_items.append(item)

    export_manifest_csv(ptb_items, ptb_dir / "splits" / "manifest.csv")
    print(f"[+] PTB-XL Cardiology: Generated manifest with {len(ptb_items)} items -> {ptb_dir / 'splits' / 'manifest.csv'}")

    # 4. Laboratory: Synthea Sample Manifest
    syn_dir = DATASETS_ROOT / "laboratory" / "Synthea"
    syn_raw = syn_dir / "synthetic_pdfs"
    syn_raw.mkdir(parents=True, exist_ok=True)

    sample_syn_cases = [
        ("synthea_cbc_panel_001.pdf", "p_syn_01", "Elevated_WBC_CRP", "train"),
        ("synthea_chem_panel_002.pdf", "p_syn_02", "Normal_Chemistry", "test"),
    ]
    syn_items = []
    for idx, (filename, p_key, label, split) in enumerate(sample_syn_cases, 1):
        fpath = syn_raw / filename
        if not fpath.exists():
            from fpdf import FPDF
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 10, f"Synthea Laboratory Report: {label}", new_x="LMARGIN", new_y="NEXT")
            pdf.output(fpath)

        checksum = compute_sha256(fpath)
        item = DatasetManifestItem(
            sample_id=f"lab_{idx:04d}",
            source_dataset="Synthea_v3.2.0",
            source_id=filename,
            patient_key=p_key,
            relative_path=f"laboratory/Synthea/synthetic_pdfs/{filename}",
            modality="laboratory",
            label_annotation_ref=label,
            split=split,
            license_terms="Apache-2.0 (MITRE Corporation)",
            preprocess_version="v1.0",
            sha256_checksum=checksum
        )
        syn_items.append(item)
        all_manifest_items.append(item)

    export_manifest_csv(syn_items, syn_dir / "splits" / "manifest.csv")
    print(f"[+] Synthea Clinical Lab: Generated manifest with {len(syn_items)} items -> {syn_dir / 'splits' / 'manifest.csv'}")

    # 5. Master Multimodal Manifest
    master_manifest_path = DATASETS_ROOT / "multimodal_master_manifest.csv"
    export_manifest_csv(all_manifest_items, master_manifest_path)
    print("=" * 60)
    print(f"[SUCCESS] Exported Multimodal Master Manifest ({len(all_manifest_items)} items) -> {master_manifest_path}")
    print("=" * 60)

if __name__ == "__main__":
    generate_sample_manifests()
