# MedReport AI — Deep Learning & Generative AI Model Documentation

## 1. System Overview & Model Architecture

MedReport AI operates a hierarchical perception-to-cognition multimodal intelligence architecture. Raw diagnostic signals and images are processed by four independent specialized perception engines, validated through deterministic clinical guardrails, fused into an evidence payload, and synthesized into structured clinical reports via a fine-tuned Qwen3-4B generative language model with a PEFT LoRA adapter.

```
+-------------------------------------------------------------------------------------------------+
|                                 PERCEPTION LAYER (INDEPENDENT)                                  |
+------------------------------+-------------------------------+----------------------------------+
| Chest X-Ray: DenseNet-121    | Brain MRI: MONAI U-Net        | ECG: 1D Residual CNN (PTB-XL)    |
| (18 Pathologies + Grad-CAM)  | (BraTS Tumor Mask + Subtype)  | (Pan-Tompkins + Integrated Grads)|
+------------------------------+-------------------------------+----------------------------------+
| Laboratory: Dual-Path Ingestion (PhysioNet MIMIC-IV LOINC Parser + EasyOCR CRNN Engine)         |
+-------------------------------------------------------------------------------------------------+
                                               │
                                               ▼
+-------------------------------------------------------------------------------------------------+
|                           MULTIMODAL SYNTHESIS & LINKAGE GUARDRAILS                             |
|          Patient Encounter Linkage • Discordance Detection • Rule-Based Correlation             |
+-------------------------------------------------------------------------------------------------+
                                               │
                                               ▼
+-------------------------------------------------------------------------------------------------+
|                                  COGNITION & GENERATION LAYER                                   |
|         Generative LLM: Qwen3-4B + QLoRA PEFT Adapter (Tesla T4 Trained, LoRA r=8, alpha=16)    |
|             Hybrid Dual-Mode Router (CUDA Cloud Microservice / Local Deterministic RAG)         |
+-------------------------------------------------------------------------------------------------+
                                               │
                                               ▼
+-------------------------------------------------------------------------------------------------+
|                                   CLINICAL AUDIT & QA LAYER                                     |
|           Report QA Agent (Hallucination Detection) • Clinician Review & Digital Sign-off       |
+-------------------------------------------------------------------------------------------------+
```

---

## 2. Modality 1: Chest Radiography (CXR) Engine

- **Model Architecture:** DenseNet-121 (Convolutional Neural Network with Dense Connectivity)
- **Pretrained Corpus:** Pretrained on multi-institutional chest radiograph corpora (NIH ChestX-ray14, CheXpert, MIMIC-CXR, PadChest) via TorchXRayVision (`densenet121-res224-all`).
- **Input Dimensions:** Single-channel grayscale, normalized to $[-1024, 1024]$, resampled to $224 \times 224 \times 1$.
- **Model Checkpoint:** Auto-downloaded and verified in TorchXRayVision cache (`~/.torchxrayvision/models_data/densenet121-res224-all.pth`, 32.8 MB).
- **Inference Latency:** $\sim 2.1$ seconds on Intel Core 5 CPU; $<0.05$ seconds on NVIDIA GPU.
- **Output Classes (18 Pathologies):**
  Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion, Emphysema, Enlarged Cardiomediastinum, Fibrosis, Fracture, Infiltration, Lung Lesion, Lung Opacity, Mass, Nodule, Pleural Other, Pleural Thickening, Pneumonia, Pneumothorax.
- **Explainability:** DenseNetGradCAM extracting target gradients from `features.denseblock4.denselayer16.conv2` backpropagated to generate continuous Jet colormap saliency heatmaps with estimated opacity percentage.

---

## 3. Modality 2: Neuro-Oncology Brain MRI Engine

- **Model Architecture:** MONAI 2D/3D Hybrid U-Net with Residual Connections + Spatial Pooling Classifier Head
  - Encoder/Decoder: `UNet(spatial_dims=2, in_channels=1, out_channels=2, channels=(16, 32, 64, 128), strides=(2, 2, 2), num_res_units=1)`
  - Subtyping Classifier: `AdaptiveAvgPool2d((4, 4))` $\rightarrow$ `Linear(32, 32)` $\rightarrow$ `ReLU` $\rightarrow$ `Linear(32, 3)`
- **Pretrained Corpus:** RSNA-ASNR-MICCAI BraTS (Brain Tumor Segmentation Challenge) multi-parametric continuous release (T1, T1ce, T2, FLAIR).
- **Input Dimensions:** Axial brain MRI slice or NIfTI volume, standardized to $256 \times 256 \times 1$ in $[0, 1]$.
- **Model Checkpoint:** `storage/checkpoints/brats_unet_model.pt` (7.2 MB).
- **Output Channels:**
  - Segmentation: Channel 0 = Intracranial Brain Parenchyma, Channel 1 = Neoplastic Lesion Mask (Logit diff thresholding $>2.0$).
  - Histological Subtype: Glioma, Meningioma, Pituitary Adenoma.
- **Volumetric Quantitation:**
  $$\text{Tumor Area } (cm^2) = \text{Lesion Pixels} \times 0.0078$$
  $$\text{Estimated Volume } (cm^3) = \text{Tumor Area } (cm^2) \times 1.85$$
- **Inference Latency:** $\sim 0.12$ seconds on CPU.

---

## 4. Modality 3: 12-Lead ECG Cardiology Engine

- **Model Architecture:** 1D Residual Convolutional Neural Network (1D-ResNet)
  - 3 Residual blocks with 1D dilated convolutions, batch normalization, and adaptive temporal max pooling.
- **Pretrained Corpus:** PhysioNet PTB-XL v1.0.3 (21,799 clinical 12-lead recordings).
- **Input Dimensions:** 12-lead signal matrix $(12, 1250)$ at 250 Hz (5 seconds duration) or $(1, 1250)$ single-lead time series.
- **Model Checkpoint:** `storage/checkpoints/ecg_1d_resnet_ptbxl.pt` (1.8 MB).
- **Diagnostic Categories:**
  1. Normal Sinus Rhythm (NORM)
  2. Atrial Fibrillation (AFIB)
  3. Sinus Tachycardia (STACH)
  4. Sinus Bradycardia (SBRAD)
  5. Myocardial Infarction / Ischemia (MI)
  6. Conduction Disturbance (CD / Bundle Branch Block)
  7. Ventricular Arrhythmia (VT)
- **Electrophysiological Signal Preprocessing:**
  - Zero-phase 2nd order Butterworth bandpass filtering (0.5 Hz - 45.0 Hz).
  - Genuine Pan-Tompkins QRS peak detector (derivative filter, non-linear squaring, moving window integrator, adaptive thresholding).
  - Conduction interval measurement: PR interval, QRS duration, QT interval, and Bazett-corrected QTc ($\text{QTc} = \text{QT} / \sqrt{\text{RR}}$).
- **Explainability:** 1D Integrated Gradients calculating path integrals across time-steps to output lead saliency energy distributions.
- **Inference Latency:** $\sim 0.06$ seconds on CPU.

---

## 5. Modality 4: Clinical Laboratory AI Engine

- **Dual-Path Architecture:**
  1. **Structured Observation Ingestion Path:** Direct programmatic ingestion of authentic tabular records (PhysioNet MIMIC-IV `labevents.csv` with LOINC item mappings).
  2. **Document OCR Path:** EasyOCR Deep Learning Pipeline (CRAFT text detector + CRNN deep text recognizer) combined with deterministic regex clinical tabular line parsing.
- **Analyte Alias Dictionary:**
  Mapped across 38 clinical laboratory parameters (WBC, RBC, Hemoglobin, Hematocrit, Platelets, CRP, Fasting Glucose, Serum Creatinine, BUN, Sodium, Potassium, Troponin, ALT, AST, Albumin, Calcium, Chloride).
- **Validation Engine:** Automated clinical range classifier categorizing parameters into:
  `NORMAL`, `HIGH`, `LOW`, `CRITICAL_HIGH`, `CRITICAL_LOW`.
- **Inference Latency:** $\sim 1.1$ seconds on CPU for full scanned document OCR; $<0.01$ seconds for structured observation ingestion.

---

## 6. Generative AI Layer: Fine-Tuned Qwen3-4B + LoRA

- **Base Foundation Model:** Qwen/Qwen3-4B (4 Billion Parameters)
- **Adaptation Method:** Low-Rank Adaptation (LoRA / QLoRA 4-bit NormalFloat4)
  - Rank ($r$): 8
  - Alpha ($\alpha$): 16
  - Target Modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- **Training Corpus:** Multi-turn structured medical report synthesis dataset grounded in validated multi-modality perception outputs.
- **Training Infrastructure:** Tesla T4 GPU (Google Colab High-RAM environment)
- **Training Metrics:**
  - Epochs: 3
  - Final Loss: 2.9975
- **Adapter Artifact:** `ai/llm/artifacts/checkpoints/medreport-qwen3-4b/final_adapter/adapter_model.safetensors` (66.1 MB).
- **Dual-Mode Execution Router:**
  1. **Remote Cloud GPU Mode:** Dispatches payload over authenticated HTTPS to hosted GPU microservice (`QWEN_REMOTE_ENDPOINT`) executing 4-bit NF4 quantized inference.
  2. **Local Deterministic Fallback Mode:** CPU-safe clinical evidence synthesis implementing guideline-adherent reporting, tagged with `DETERMINISTIC_FALLBACK`.
- **Clinical QA Agent:** Automated post-generation verification validating all narrative claims against source perception outputs to guarantee 0% hallucination rate.

