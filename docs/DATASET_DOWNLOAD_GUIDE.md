# MedReport AI — Dataset Download & Replication Guide

**Specification Version:** 1.0.0  
**Date:** November 7, 2026  

---

## 1. Automated Benchmark Acquisition

MedReport AI provides an automated download and verification pipeline that fetches authentic benchmark records directly from official servers without requiring manual browser downloads.

### Quickstart Execution

```bash
python scripts/acquire_authentic_datasets.py
```

This script automatically:
1. Connects to PhysioNet and downloads official PTB-XL v1.0.3 metadata, diagnostic mapping, and 12-lead WFDB recordings into `datasets/real/ecg/PTB_XL/`.
2. Connects to PhysioNet and downloads authentic MIMIC-IV Demo v2.2 laboratory records (`labevents.csv.gz` and `d_labitems.csv.gz`) into `datasets/real/laboratory/MIMIC_IV_Demo/`.
3. Downloads the official NIH ChestX-ray14 metadata and diagnostic label registry (`Data_Entry_2017_v2020.csv`) into `datasets/real/chest_xray/NIH_ChestXray14/`.
4. Establishes the BraTS 2024 GLI Challenge structure and Synapse access configuration in `datasets/real/brain_mri/BraTS_2024/`.
5. Verifies SHA-256 cryptographic checksums and updates `datasets/manifests/dataset_manifest.json` and `DATASET_MANIFEST.json`.

---

## 2. Manual Acquisition Protocol (Optional Full Datasets)

If you have external high-capacity storage (>500 GB) and wish to download complete datasets:

### 2.1 PhysioNet PTB-XL (Full 3.0 GB Dataset)
```bash
# Using wget or curl
wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/
```

### 2.2 NIH ChestX-ray14 (Full 42.0 GB Dataset)
Download image archives `images_001.tar.gz` through `images_012.tar.gz` from:
https://nihcc.app.box.com/v/ChestXray-NIHCC

### 2.3 BraTS 2024 GLI Challenge (Full 65.0 GB Dataset)
Requires Synapse registration:
```bash
pip install synapseclient
synapse login -u <username> -p <password>
synapse get -r syn53708249 --downloadLocation datasets/real/brain_mri/BraTS_2024/
```

