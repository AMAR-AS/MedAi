# Authentic Clinical Dataset Verification Protocols
**Platform:** MedReport AI Research Platform  
**Standard:** Automated Multi-Tier Clinical Integrity & Cryptographic Validation  
**Verification Results Location:** `datasets/manifests/verification_report.json` & `datasets/manifests/file_checksums.csv`

---

## 1. Overview & Verification Strategy

Verification in MedReport AI operates on three distinct levels to prevent corrupted, unauthenticated, or simulated medical data from entering clinical AI pipelines:

1. **Cryptographic Integrity:** SHA-256 hash comparison against institutional release manifests (`SHA256SUMS.txt`).
2. **Metadata & Referential Integrity:** Cross-referencing subject IDs, diagnostic codes, timestamps, and foreign keys against official registries.
3. **Clinical Domain Validity:** Ensuring physiological waveforms, radiographic resolutions, volumetric geometries, and laboratory units satisfy clinical standards.

---

## 2. Modality-Specific Verification Protocols

### A. ECG Benchmark — PhysioNet PTB-XL v1.0.3

Verification script: `scripts/datasets/verify_ptbxl.py`

| Criterion | Specification | Pass Condition |
| :--- | :--- | :--- |
| **Metadata Presence** | `ptbxl_database.csv`, `scp_statements.csv` | Both present; 21,799 patients indexed; 71 diagnostic statements defined |
| **WFDB Structure** | Paired `.hea` and `.dat` files | Header and binary waveform exist for all records (6000–6019) |
| **Lead Count** | Standard 12-lead clinical ECG | Exactly 12 signals: I, II, III, aVR, aVL, aVF, V1–V6 |
| **Sampling Rate** | 100 Hz (`_lr` release) | Exactly 100 samples/second (1,000 samples for standard 10-second ECG) |
| **Signal Physics** | Voltage range in mV | All values finite numbers; non-flatline; standard baseline Wander within limits |
| **Checksum Manifest** | PhysioNet official `SHA256SUMS.txt` | Local SHA-256 matches official release checksum |

### B. Clinical Laboratory Benchmark — MIMIC-IV Demo v2.2

Verification script: `scripts/datasets/verify_mimic_demo.py`

| Criterion | Specification | Pass Condition |
| :--- | :--- | :--- |
| **Archive Integrity** | Preserved `.csv.gz` archives | GZIP magic bytes verified; uncorrupted archive decompression |
| **Table Schema** | `labevents`, `d_labitems`, `admissions`, `patients` | Expected columns present (`labevent_id`, `itemid`, `hadm_id`, `subject_id`, `valuenum`, `valueuom`) |
| **Referential Integrity** | Foreign key consistency | 100% of `itemid` entries in `labevents` resolve to valid definitions in `d_labitems` |
| **Observation Volume** | 100 de-identified ICU patients | Total observations: 107,727; unique lab items: 1,622; unique admissions: 275 |
| **Clinical Ranges** | Non-fabricated measurements | Real timestamps, genuine flags (`abnormal`), and standard units (`mEq/L`, `mg/dL`, `10^3/uL`) |

### C. Radiology Benchmark — NIH ChestX-ray14

Verification script: `scripts/datasets/verify_nih_xray.py`

| Criterion | Specification | Pass Condition |
| :--- | :--- | :--- |
| **Metadata Audit** | `Data_Entry_2017_v2020.csv` | Valid CSV; 112,120 radiographs indexed across 30,805 unique patients |
| **Image Presence** | Official Box PNG files | Image filename exists verbatim in official metadata |
| **Image Format & Bits** | Grayscale radiograph | 8-bit PNG; grayscale mode (`L`) or RGB convertible; valid dimensions (1024x1024 or 512x512) |
| **Label Alignment** | NIH 14 Pathologies | Pathology labels (e.g., `Cardiomegaly`, `Infiltration`, `Pneumonia`, `No Finding`) accurately mapped |
| **Image Integrity** | Non-corrupt decompression | Pillow image decoder validates full pixel matrix without EOF errors |

### D. Neuro-Oncology MRI Benchmark — BraTS 2024

Verification script: `scripts/datasets/verify_brats.py`

| Criterion | Specification | Pass Condition |
| :--- | :--- | :--- |
| **Synapse Provenance** | Challenge ID `syn53708249` | Authenticated Synapse download with active Data Use Agreement |
| **Sequence Completeness**| 4 MRI modalities + segmentation | Native T1 (`t1n`), T1ce (`t1c`), T2-weighted (`t2w`), FLAIR (`t2f`), and Expert Mask (`seg`) |
| **Volumetric Geometry**| NIfTI 3D / 4D | Valid nibabel NIfTI volume; non-zero dimensions (e.g. `(240, 240, 155)`); affine matrix verified |
| **Spatial Spacing** | Isotropic voxel spacing | 1.0 mm × 1.0 mm × 1.0 mm isotropic grid |
| **Label Semantics** | Segmentation ground truth | Labels match BraTS standards: Label 1 (Necrotic Core), Label 2 (Edema), Label 3 (Enhancing Tumor) |
| **Restricted Status** | Absence of credentials | Strict `ACCESS_REQUIRED` status triggered; synthetic data substitution strictly prohibited |

---

## 3. Cryptographic Checksum Registry

MedReport AI maintains a master SHA-256 cryptographic registry at `datasets/manifests/file_checksums.csv`:

```csv
file_path,sha256,size_bytes,dataset
datasets\real\ecg\PTB_XL\LICENSE.txt,d1b54a2a11b65e90dfa19ba08f86bb9c2409f53e6b7d27e77b4202d5a3ec5cb2,15155,ptb_xl
datasets\real\ecg\PTB_XL\records100\06000\06000_lr.dat,c7ae70f20cbb7dbfa21ec8c2da54992dc7a77e2ff4099d0c644c1d4764b85da8,24000,ptb_xl
datasets\real\laboratory\MIMIC_IV_Demo\labevents.csv,b9fe558d1fa8fe3d4faef48e9c6095ec2ee0dc05a8b79f835b62b08388ee0cb4,11545620,mimic_iv_demo
datasets\real\chest_xray\NIH_ChestXray14\00000001_000.png,fa2aa2730da13e3bc2fe8276f8ab100a9d99723528b8cf9ff0007fe12b07d61c,182547,nih_chest_xray
```

### Re-verification Command
```powershell
python scripts/datasets/verify_all_datasets.py
```
Outputs status to console and updates `datasets/manifests/verification_report.json`.

