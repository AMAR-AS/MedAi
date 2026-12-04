# Model Evaluation & Diagnostic Benchmark Protocols
**Platform:** MedReport AI Research Platform  
**Target Environment:** Local Windows 11 (CPU-only) & Google Colab (GPU Cloud Training)  
**Standard:** Rigorous Multimodal Evaluation on Authentic Clinical Benchmarks

---

## 1. Multimodal Diagnostic Architectures

MedReport AI deploys specialized, state-of-the-art deep learning architectures tailored to each medical modality, synthesized by a fine-tuned clinical Large Language Model:

```
[Authentic Input Data]
    ├── PTB-XL WFDB ECG (12-Lead)      ──> [1D ResNet ECG Rhythm Classifier]
    ├── MIMIC-IV Structured Lab CSV    ──> [Relational Extraction & Reference Normalizer]
    ├── NIH ChestX-ray14 PNG           ──> [DenseNet-121 Multi-Label + Grad-CAM]
    └── BraTS 2024 NIfTI Multi-MRI     ──> [MONAI 3D U-Net Segmentation]
                                                    │
                                                    ▼
                                   [Clinical Feature Synthesis]
                                                    │
                                                    ▼
                             [Fine-Tuned Qwen3-4B LoRA Adapter]
                                                    │
                                                    ▼
                         [Preliminary Clinical Report (DRAFT)]
                                                    │
                                                    ▼
                            [Rule-Based Clinical QA Validation]
```

---

## 2. Modality Evaluation Suites

### A. Chest X-Ray: DenseNet-121 & Grad-CAM Visual Attribution

- **Model Backbone:** DenseNet-121 pre-trained on TorchXRayVision unified representations (`nih`, `chex`, `mimic_ch`, `padchest`).
- **Evaluation Engine:** `ai/chest_xray/evaluation/evaluator.py`
- **Benchmark Dataset:** NIH ChestX-ray14 authentic radiographs and `Data_Entry_2017_v2020.csv`.
- **Metrics Computed:**
  - Multi-label AUROC across 14 pathologies (e.g. Cardiomegaly, Infiltration, Pneumonia).
  - Class-specific Sensitivity, Specificity, Precision, Recall, and F1-Score.
  - Grad-CAM heatmap localization fidelity and estimated opacity coverage percentage.
- **Run Evaluation:**
  ```powershell
  pytest tests/test_cxr_evaluation.py -v
  ```

---

### B. Electrocardiography: 1D ResNet & Signal Processing

- **Model Backbone:** 1D Deep Residual Convolutional Network (1D ResNet) with Pan-Tompkins QRS peak detection and Butterworth bandpass filtering (0.5–45 Hz).
- **Evaluation Engine:** `ai/ecg/evaluation/evaluator.py`
- **Benchmark Dataset:** PhysioNet PTB-XL v1.0.3 (12-lead, 100 Hz recordings 6000–6019).
- **Metrics Computed:**
  - Rhythm classification accuracy, macro-averaged F1 across 5 primary categories (Normal Sinus, Atrial Fibrillation, Sinus Tachycardia, Sinus Bradycardia, Ventricular Arrhythmias).
  - Interval calculation fidelity: PR interval (ms), QRS duration (ms), QT interval (ms), and Bazett-corrected QTc (ms).
  - Saliency energy distribution across all 12 clinical leads.
- **Run Evaluation:**
  ```powershell
  pytest tests/test_ecg_evaluation.py -v
  ```

---

### C. Clinical Laboratory: Structured Ingestion & OCR Extraction

- **Model Backbone:** Relational Clinical Normalizer with Reference Range Validation + EasyOCR CRAFT text detector and BiLSTM recognizer.
- **Evaluation Engine:** `ai/laboratory/validation/evaluator.py`
- **Benchmark Dataset:** PhysioNet MIMIC-IV Demo v2.2 (`labevents`, `d_labitems`, `admissions`).
- **Metrics Computed:**
  - Character Error Rate (CER) and Word Error Rate (WER) on scan text.
  - Field-level key-value extraction accuracy (analyte name, value, unit, reference range).
  - Abnormal flag sensitivity and clinical panic-value alert detection.
- **Run Evaluation:**
  ```powershell
  pytest tests/test_lab_evaluation.py -v
  ```

---

### D. Neuro-Oncology MRI: MONAI 3D U-Net

- **Model Backbone:** MONAI 3D U-Net with deep supervision trained on the BraTS multi-parametric glioma protocol.
- **Evaluation Engine:** `ai/brain_mri/evaluation/evaluator.py`
- **Benchmark Dataset:** RSNA-ASNR-MICCAI BraTS 2024 NIfTI volumes (`syn53708249`).
- **Metrics Computed:**
  - Dice Similarity Coefficient (DSC) for Whole Tumor (WT), Tumor Core (TC), and Enhancing Tumor (ET).
  - 95th Percentile Hausdorff Distance (HD95) in millimeters.
  - Volumetric quantification in cubic centimeters ($cm^3$) and spatial coordinates of tumor centroid.
- **Run Evaluation:**
  ```powershell
  pytest tests/test_mri_evaluation.py -v
  ```

---

## 3. Large Language Model: Qwen3-4B Clinical Report Synthesis

### LoRA Adapter Preservation
The fine-tuned PEFT LoRA adapter for **Qwen3-4B** (`models/llm/medreport-qwen3-4b/`) is preserved intact with original configuration:
- **Base Model:** `Qwen/Qwen2.5-3B-Instruct` / `Qwen/Qwen3-4B`
- **LoRA Configuration:** `r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], lora_dropout=0.05`
- **Quantization:** 4-bit NormalFloat (NF4) via `bitsandbytes`

### Clinical Safeguards & Governance
1. **Mandatory Disclaimer:** Every synthesized report carries:
   ```
   PRELIMINARY AI-GENERATED REPORT — REQUIRES QUALIFIED CLINICIAN REVIEW.
   ```
2. **Draft State Default:** Reports are generated exclusively in status `DRAFT` and cannot enter active medical records without explicit clinician sign-off (`APPROVED` or `MODIFIED`).
3. **Automated QA Validation:** Rule-based post-generation checks (`validate_clinical_report`) detect:
   - Contradictory clinical statements across modalities.
   - Uncited critical findings.
   - Hallucinated observations not present in raw modality extractions.

---

## 4. Local CPU vs Cloud Colab Workflow

- **Local Development (Windows 11, Intel Core 5 210H, 16 GB DDR5):**
  - CPU-compatible PyTorch runtime.
  - Lightweight subset downloads (e.g. 20 PTB-XL records, 10 NIH radiographs, MIMIC-IV demo).
  - Sequential inference execution (models loaded and unloaded modularly to conserve RAM).
- **Google Colab Free (Cloud GPU):**
  - Full dataset training and heavy fine-tuning.
  - CUDA-accelerated batch evaluation.
  - Model weights and adapter checkpoints synced via Google Drive or Hugging Face Hub.

