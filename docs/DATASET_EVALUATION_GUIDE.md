# MedReport AI — Dataset Evaluation & Benchmark Protocol

**Specification Version:** 1.0.0  
**Date:** November 7, 2026  

---

## 1. Evaluation Protocol by Modality

Every model evaluation in MedReport AI must use authentic medical research datasets. Synthetic demo fixtures are segregated in `tests/fixtures/synthetic/` and strictly excluded from benchmark evaluation.

### 1.1 12-Lead ECG Evaluation (PTB-XL Standard)
- **Data Source:** `datasets/real/ecg/PTB_XL/`
- **Evaluation Set:** Official PTB-XL Fold 10 (2,198 test recordings).
- **Leakage Prevention:** Folds 1–8 are training, fold 9 is validation, fold 10 is reserved strictly for evaluation.
- **Evaluation Command:**
  ```bash
  pytest tests/test_ecg_evaluation.py -v
  ```
- **Target Metrics:** Macro AUROC, Macro AUPRC, Multilabel F1-score, Precision, Recall, and Per-Class Confusion Matrices.

### 1.2 Chest Radiography Evaluation (NIH ChestX-ray14)
- **Data Source:** `datasets/real/chest_xray/NIH_ChestXray14/`
- **Evaluation Set:** Official test split from `Data_Entry_2017_v2020.csv`.
- **Evaluation Command:**
  ```bash
  pytest tests/test_cxr_evaluation.py -v
  ```
- **Target Metrics:** Mean AUROC across 14 findings, Specificity at 85% Sensitivity threshold, and Grad-CAM localized bounding-box IoU.

### 1.3 Brain MRI Segmentation Evaluation (BraTS Benchmark)
- **Data Source:** `datasets/real/brain_mri/BraTS_2024/`
- **Evaluation Set:** Multi-parametric NIfTI volumes with expert reference masks.
- **Evaluation Command:**
  ```bash
  pytest tests/test_mri_evaluation.py -v
  ```
- **Target Metrics:** Dice Similarity Coefficient (DSC), 95% Hausdorff Distance (HD95), Sensitivity, and Specificity across sub-regions:
  - Enhancing Tumor (ET)
  - Tumor Core (TC = ET + NCR)
  - Whole Tumor (WT = TC + ED)

### 1.4 Clinical Laboratory Observation Evaluation (MIMIC-IV)
- **Data Source:** `datasets/real/laboratory/MIMIC_IV_Demo/`
- **Evaluation Set:** Authentic hospital observations from `labevents.csv`.
- **Evaluation Command:**
  ```bash
  pytest tests/test_lab_evaluation.py -v
  ```
- **Target Metrics:** Parameter extraction accuracy, reference boundary alignment, critical alert precision/recall, and abnormal flag concordance.

