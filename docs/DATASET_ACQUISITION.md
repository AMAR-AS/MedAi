# Authentic Clinical Dataset Acquisition Guide
**Platform:** MedReport AI Research Platform  
**Standard:** 100% Genuine Clinical Research Datasets Only (Zero Synthetic Tolerance)  
**Target Environment:** Windows 11 (Intel Core 5 210H, 16 GB DDR5, CPU-compatible) & Google Colab

---

## 1. Overview & Policy Statement

MedReport AI strictly prohibits the use of synthetic patients, simulated waveforms, artificial chest radiographs, generated brain MRIs, or fabricated PDFs in active training, evaluation, and clinical reporting workflows.

This guide provides exact acquisition procedures, URLs, commands, and requirements for downloading authentic clinical research datasets directly from authorized institutional sources:

| Modality | Dataset | Version | Source Institution | License |
| :--- | :--- | :--- | :--- | :--- |
| **ECG** | **PTB-XL** | v1.0.3 | PhysioNet / PTB | ODC-By 1.0 |
| **Laboratory** | **MIMIC-IV Demo** | v2.2 | PhysioNet / Beth Israel Deaconess | PhysioNet Open Access |
| **Chest X-ray**| **NIH ChestX-ray14** | v2020 | NIH Clinical Center | Public Research License |
| **Brain MRI** | **BraTS 2024** | 2024 | RSNA-MICCAI / Synapse (`syn53708249`) | Synapse Research DUA |

---

## 2. Prerequisites & Python Environment

Ensure the Python environment is activated and required dependencies are installed:

```powershell
pip install wfdb pandas numpy pillow nibabel requests tqdm
```

Pre-download disk safety checks are integrated into all scripts: downloads automatically check free disk space before streaming or writing to disk.

---

## 3. Dataset A: PTB-XL v1.0.3 (Clinical 12-Lead ECG)

### Official Source
- **PhysioNet Repository:** https://physionet.org/content/ptb-xl/1.0.3/
- **Characteristics:** 21,837 genuine clinical 12-lead ECGs recorded at 100 Hz and 500 Hz with expert diagnostic statements (`scp_statements.csv`) and patient demographic metadata (`ptbxl_database.csv`).

### Acquisition Command
To download metadata and official initial record pairs (IDs 6000–6019 at 100 Hz):

```powershell
python scripts/datasets/download_ptbxl.py --start-id 6000 --count 20
```

### Destination Layout
```
datasets/real/ecg/PTB_XL/
├── LICENSE.txt
├── SHA256SUMS.txt
├── ptbxl_database.csv
├── scp_statements.csv
└── records100/
    └── 06000/
        ├── 06000_lr.hea
        ├── 06000_lr.dat
        ├── ...
        ├── 06019_lr.hea
        └── 06019_lr.dat
```

---

## 4. Dataset B: MIMIC-IV Demo v2.2 (Clinical Laboratory)

### Official Source
- **PhysioNet Repository:** https://physionet.org/content/mimic-iv-demo/2.2/
- **Characteristics:** Structured relational clinical laboratory observations covering 100 genuine ICU/ED patients, including laboratory item dictionaries, admission records, and patient timelines.

### Acquisition Command
To download official demo tables, unpack CSVs, and preserve original `.csv.gz` archives:

```powershell
python scripts/datasets/download_mimic_demo.py
```

### Destination Layout
```
datasets/real/laboratory/MIMIC_IV_Demo/
├── LICENSE.txt
├── SHA256SUMS.txt
├── admissions.csv.gz
├── admissions.csv
├── patients.csv.gz
├── patients.csv
├── d_labitems.csv.gz
├── d_labitems.csv
├── labevents.csv.gz
└── labevents.csv
```

---

## 5. Dataset C: NIH ChestX-ray14 (Clinical Radiographs)

### Official Source
- **NIH Clinical Center Box Repository:** https://nihcc.app.box.com/v/ChestXray-NIHCC
- **Direct Tar Archive Stream:** `https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz`
- **Metadata Document:** `Data_Entry_2017_v2020.csv` (112,120 radiographs, 30,805 unique patients)

### Acquisition Command
To download official metadata and stream authentic radiographs matching NIH metadata:

```powershell
python scripts/datasets/download_nih_xray.py --count 10
```

### Destination Layout
```
datasets/real/chest_xray/NIH_ChestXray14/
├── Data_Entry_2017_v2020.csv
├── 00000001_000.png (Cardiomegaly)
├── 00000089_000.png (Infiltration)
├── 00000245_001.png (Fibrosis | Pleural Thickening)
└── ... (10 authentic radiographs)
```

---

## 6. Dataset D: BraTS 2024 (Glioma Multi-Parametric MRI)

### Official Source
- **Synapse Challenge Repository:** https://www.synapse.org/Synapse:syn53708249
- **Attribution:** RSNA-ASNR-MICCAI BraTS Challenge 2024
- **Characteristics:** 3D multi-sequence NIfTI volumes: Native T1, Contrast-Enhanced T1 (T1ce), T2-weighted (T2), T2 Fluid-Attenuated Inversion Recovery (FLAIR), and expert segmentation masks (Enhancing Tumor, Non-Enhancing Core, Peritumoral Edema).

### Access Procedure & Authentication
Because BraTS data contains clinical neuro-oncology imaging, researchers must agree to the BraTS Data Use Agreement on Synapse. MedReport AI enforces this ethical governance and **refuses to substitute fake/synthetic volumes**.

1. Create a free account at [Synapse.org](https://www.synapse.org/).
2. Request and accept access to the BraTS 2024 Challenge (`syn53708249`).
3. Generate a Personal Access Token in Synapse Settings.
4. Export the token into your shell session:
   ```powershell
   $env:SYNAPSE_AUTH_TOKEN="<your_personal_access_token>"
   ```
5. Execute the acquisition script:
   ```powershell
   python scripts/datasets/download_brats.py --subject-count 1
   ```

### Destination Layout
```
datasets/real/brain_mri/BraTS_2024/
├── SYNAPSE_ACCESS_INFO.md
└── BraTS-GLI-XXXXX-000/
    ├── BraTS-GLI-XXXXX-000-t1n.nii.gz
    ├── BraTS-GLI-XXXXX-000-t1c.nii.gz
    ├── BraTS-GLI-XXXXX-000-t2w.nii.gz
    ├── BraTS-GLI-XXXXX-000-t2f.nii.gz
    └── BraTS-GLI-XXXXX-000-seg.nii.gz
```

---

## 7. Master Verification & Manifest Generation

Following any acquisition step, update the master manifest and cryptographic checksum registry:

```powershell
# Run complete verification across all four clinical datasets
python scripts/datasets/verify_all_datasets.py

# Re-hash all authentic files to file_checksums.csv
python scripts/datasets/calculate_checksums.py

# Refresh master dataset_manifest.json
python scripts/datasets/generate_dataset_manifest.py
```

