# MedReport AI — Authentic Medical Research Dataset Sources

**Specification Version:** 1.0.0  
**Date:** November 7, 2026  
**Status:** Verified Authentic Sources Integrated  

---

## 1. Overview of Integrated Authentic Datasets

In strict compliance with clinical AI research standards, all active evaluation datasets within MedReport AI have been sourced from official, verifiable international open benchmarks:

| Modality | Primary Dataset | Official Sponsoring Institution | Version | Access Tier | Format |
|---|---|---|---|---|---|
| **Cardiology (ECG)** | PhysioNet PTB-XL | Physikalisch-Technische Bundesanstalt (PTB) / PhysioNet | 1.0.3 | Open Access (CC BY 4.0) | 12-Lead WFDB (`.dat`, `.hea`) + CSV |
| **Laboratory Analysis** | PhysioNet MIMIC-IV Demo | MIT Laboratory for Computational Physiology / PhysioNet | 2.2 | Open Access Demo DUA | Relational CSV (`labevents`, `d_labitems`) |
| **Radiology (CXR)** | NIH ChestX-ray14 | NIH Clinical Center (Wang et al., CVPR 2017) | v2020 | Public Domain / CC0 | 1024x1024 PNG + CSV labels |
| **Neuro-Oncology (MRI)**| RSNA-ASNR-MICCAI BraTS | University of Pennsylvania (CBICA) / Synapse | 2024 GLI | Open DUA (`syn53708249`) | Multi-parametric 3D NIfTI (`.nii.gz`) |

---

## 2. Detailed Dataset Profiles

### 2.1 PhysioNet PTB-XL (Cardiology)
- **Official Portal:** https://physionet.org/content/ptb-xl/1.0.3/
- **Description:** A clinical dataset of 21,837 12-lead ECGs of 10 seconds duration from 18,885 patients, with rich demographic information, validated diagnostic SCP-ECG statements, and official patient-stratified cross-validation folds.
- **Local Storage Path:** `datasets/real/ecg/PTB_XL/`
- **Citation:** Wagner, P., Strodthoff, N., Bousseljot, R. D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7(1), 154.

### 2.2 PhysioNet MIMIC-IV Demo (Clinical Laboratory)
- **Official Portal:** https://physionet.org/content/mimic-iv-demo/2.2/
- **Description:** A de-identified subset of 100 hospital admissions from Beth Israel Deaconess Medical Center, providing 107,727 structured laboratory observations with hospital-validated reference intervals, units, and timestamps.
- **Local Storage Path:** `datasets/real/laboratory/MIMIC_IV_Demo/`
- **Citation:** Johnson, A., Bulgarelli, L., Pollard, T., Horng, S., Celi, L. A., & Mark, R. (2023). MIMIC-IV Clinical Database Demo (version 2.2). *PhysioNet*.

### 2.3 NIH ChestX-ray14 (Radiology)
- **Official Portal:** https://nihcc.app.box.com/v/ChestXray-NIHCC
- **Documentation:** https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest
- **Description:** 112,120 frontal-view X-ray images of 30,805 unique patients with 14 disease labels text-mined from corresponding radiological reports.
- **Local Storage Path:** `datasets/real/chest_xray/NIH_ChestXray14/`
- **Citation:** Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017). ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks. *IEEE CVPR 2017*.

### 2.4 BraTS 2024 GLI (Neuro-Oncology)
- **Official Portal:** https://www.synapse.org/Synapse:syn53708249
- **Description:** Multi-institutional pre-operative multiparametric MRI (mpMRI) scans of diffuse glioma patients with co-registered, skull-stripped volumes across T1, T1-Gd, T2, and T2-FLAIR sequences, with manual tumor sub-region segmentation masks.
- **Local Storage Path:** `datasets/real/brain_mri/BraTS_2024/`
- **Citation:** Baid, U., et al. (2021). The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification. *arXiv preprint arXiv:2107.02314*.

