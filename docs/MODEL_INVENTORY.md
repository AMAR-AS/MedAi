# MedReport AI — Deep Learning Model & Checkpoint Inventory

**Audit Date:** November 7, 2026  
**Auditor:** Senior AI/ML Engineer & Medical Imaging Specialist  
**System:** MedReport AI Clinical Decision-Support Platform  

---

## 0. Current Operational Reality (Updated 2026-11-13)

This inventory reflects forensic analysis of the codebase and checkpoints present in the repository.

| Component | Operational Mode | Recommendation for this prototype |
|-----------|------------------|-----------------------------------|
| Chest X-Ray | **Genuine** pretrained TorchXRayVision | Keep and use |
| Laboratory | **Genuine** EasyOCR | Keep and use |
| Brain MRI | **Demo / Heuristic-assisted** (checkpoint not trained on BraTS) | Label outputs as Research/Demo Mode |
| ECG | **Limited** (checkpoint present; quality not independently verified) | Prefer rule-based features + flag low confidence |
| LLM Report Generator | **Template + RAG + QA agent** (LoRA adapter weights not present) | Primary reliable path; do not require GPU |

All AI outputs remain **preliminary** and require licensed physician review and electronic sign-off.


## 1. Master Model & Checkpoint Inventory Table

| Component / Task | Framework & Architecture | Checkpoint File Path | Checkpoint Disk Size | Parameters | Input Dimensions | Target Outputs | Latency (Intel Core 5 210H) | Operational Status |
|---|---|---|---|---|---|---|---|---|
| **Radiology (CXR)** | `torchxrayvision` DenseNet-121 (`res224-all`) | TorchXRayVision Cache (`~/.torchxrayvision/models_data/`) | 32.8 MB | ~7.0M | $(1, 1, 224, 224)$ normalized | 18 multi-label pathology probabilities + Grad-CAM heatmap | ~2.8 - 3.2 sec | **Genuine Pretrained Deep Learning** |
| **Radiology (Legacy)** | Custom PyTorch 4-layer CNN (`ChestXRayCNN`) | In-memory / Unsaved | N/A | ~420k | $(B, 3, 224, 224)$ | 5 classification logits | N/A | **Dead / Unused Code** (`backend/app/models/xray_classifier.py`) |
| **Neuro-Oncology (MRI)** | MONAI 2D U-Net (`BraTSUNetModel`) | `storage/checkpoints/brats_unet_model.pt` | 7.9 MB | ~1.9M | $(1, 1, 256, 256)$ grayscale | Binary segmentation mask + 3 tumor subtype logits | ~0.04 sec | **Mocked / Hardcoded** (Pseudorandom weights + heuristic intensity masking) |
| **Neuro-Oncology (Legacy)** | Custom PyTorch U-Net (`BrainMRINet`) | In-memory / Unsaved | N/A | ~2.1M | $(B, 1, 256, 256)$ | Segmentation mask + subtype logits | N/A | **Dead / Unused Code** (`backend/app/models/mri_segmentation.py`) |
| **Cardiology (ECG)** | PyTorch 1D ResNet (`ECG1DResNet`) | In-memory (`torch.manual_seed(42)`) | ~1.8 MB | ~450k | $(1, 12, 1250)$ or $(1, 1, 1250)$ | 5 arrhythmia classification logits | ~0.06 sec | **Mocked / Hardcoded** (Untrained weights; logits overridden by rule heuristics) |
| **Cardiology (Legacy)** | Custom PyTorch 1D CNN (`ECG1DCNN`) | In-memory / Unsaved | N/A | ~180k | $(B, 1, 1250)$ | 5 classification logits | N/A | **Dead / Unused Code** (`backend/app/models/ecg_classifier.py`) |
| **Clinical Lab (OCR)** | `EasyOCR` (CRAFT detector + ResNet-CRNN recognizer) | `~/.EasyOCR/model/` (craft_mlt_25k + english_g2) | 48.0 MB | ~12.5M | Arbitrary RGB Image / PDF raster | Text tokens + bounding boxes + OCR confidences | ~1.2 - 1.5 sec | **Genuine Deep Learning OCR** (Evaluated on synthetic PDFs) |
| **Generative LLM** | `Qwen/Qwen3-4B` + PEFT LoRA Adapter (`medreport-qwen3-4b`) | `ai/llm/artifacts/checkpoints/medreport-qwen3-4b/final_adapter/adapter_model.safetensors` | 66.1 MB (Adapter only) | ~16.8M trainable / 4.0B base | Tokenized ChatML prompt | Structured JSON preliminary clinical report | < 0.01 sec (Local fallback) | **Implemented but Not Working Locally** (Falls back to deterministic templates due to missing packages & no CUDA GPU) |

---

## 2. Forensic Analysis of Active Diagnostic Models

### 2.1 Modality 1: Chest Radiography (DenseNet-121)

- **Source Implementation:** `ai/chest_xray/inference/pipeline.py` & `ai/chest_xray/inference/gradcam.py`
- **Pretrained Weights:** Downloaded via `torchxrayvision` (`densenet121-res224-all`), trained across:
  - NIH ChestX-ray14
  - Stanford CheXpert
  - PadChest (University of Alicante)
  - MIMIC-CXR (PhysioNet)
- **Pathologies Evaluated (18 Classes):**
  Atelectasis, Consolidation, Infiltration, Pneumothorax, Edema, Emphysema, Fibrosis, Effusion, Pneumonia, Pleural_Thickening, Cardiomegaly, Nodule, Mass, Hernia, Lung Lesion, Fracture, Enlarged Cardiomediastinum, Lung Opacity.
- **Explainability (Grad-CAM):**
  - Target layer: `model.features.denseblock4.denselayer16.conv2`
  - Computes exact forward feature maps $A^k$ and backward gradients $\frac{\partial Y^c}{\partial A^k}$ with respect to target class $c$.
  - Generates a smoothed, normalized $224 \times 224$ JET colormap alpha-blended at 50% opacity over the original radiograph.
- **Audit Findings:**
  - **Strengths:** Genuine deep learning inference and mathematically sound Grad-CAM attribution running entirely on local CPU.
  - **Gaps:** The current evaluation script (`tests/test_cxr_evaluation.py`) only tests 2 synthetic demo images. Evaluation against the official NIH ChestX-ray14 test split has not been executed.
  - **Dead Code:** `backend/app/models/xray_classifier.py` defines an unreferenced `ChestXRayCNN`.

---

### 2.2 Modality 2: Brain MRI Neuro-Oncology (MONAI U-Net)

- **Source Implementation:** `ai/brain_mri/inference/pipeline.py` & `ai/brain_mri/training/model.py`
- **Model Definition:**
  ```python
  self.unet = UNet(
      spatial_dims=2,
      in_channels=1,
      out_channels=2,
      channels=(16, 32, 64, 128),
      strides=(2, 2, 2),
      num_res_units=1
  )
  ```
- **Checkpoint Location:** `storage/checkpoints/brats_unet_model.pt` (7,910,217 bytes)
- **Forensic Discovery — Mocked Weights & Heuristic Overrides:**
  Inspection of `ai/brain_mri/training/model.py` lines 46-57 reveals:
  ```python
  model = BraTSUNetModel()
  if not path.exists():
      torch.manual_seed(42)
      torch.save(model.state_dict(), path)
  ```
  The checkpoint was **never trained on BraTS data**. It contains pseudorandom weights initialized with seed 42.
  To produce plausible demonstration outputs in `ai/brain_mri/inference/pipeline.py` lines 79-114, the code combines random model outputs with **hardcoded heuristic rules**:
  ```python
  # 1. Intensity Thresholding Mask:
  hyperintense = (gray_np > 195) & intracranial_mask
  final_mask_np = (model_mask | hyperintense) & intracranial_mask

  # 2. Heuristic Coordinate-based Tumor Classification:
  if y_mean > 155 and abs(x_mean - 128) < 35:
      tumor_type = "Pituitary"
  elif dist_from_skull < 25:
      tumor_type = "Meningioma"
  else:
      tumor_type = "Glioma"
  ```
- **Audit Findings:**
  - This is **not genuine AI inference**. The segmentation mask is predominantly an intensity threshold, and the tumor subtyping is a coordinate lookup.
  - **Required Action:** Integrate genuine BraTS-trained weights (from the NeuralSeg reference or BraTS 2024 baseline), accept multi-sequence NIfTI inputs (T1, T1ce, T2, FLAIR), and eliminate heuristic thresholding.

---

### 2.3 Modality 3: 12-Lead ECG Cardiology (1D ResNet)

- **Source Implementation:** `ai/ecg/inference/pipeline.py` & `ai/ecg/training/model.py`
- **Signal Processing Pipeline:**
  - Zero-phase Butterworth bandpass filter (0.5 Hz - 45.0 Hz).
  - Pan-Tompkins QRS peak detection (differentiation, squaring, moving window integration).
  - Heart rate calculation and conduction intervals ($PR, QRS, QT, QTc$ via Bazett's formula).
  - *This signal processing portion is authentic mathematical DSP.*
- **Model Definition:** `ECG1DResNet` with 1D residual blocks (`in_channels=1` and `in_channels=12`, `num_classes=5`).
- **Forensic Discovery — Mocked Weights & Rule-Based Override:**
  Inspection of `ai/ecg/inference/pipeline.py` lines 47-59 and 133-145 reveals:
  ```python
  def _initialize_ecg_weights(self):
      torch.manual_seed(42)  # Untrained randomly initialized weights
  ```
  And in `analyze()`:
  ```python
  # Hardcoded electrophysiological rule overrides:
  if cv_rr > 0.16:
      prob_dict["Atrial Fibrillation"] = max(0.88, prob_dict["Atrial Fibrillation"])
      prob_dict["Normal Sinus Rhythm"] = min(0.12, prob_dict["Normal Sinus Rhythm"])
  elif hr_bpm > 100:
      prob_dict["Sinus Tachycardia"] = max(0.91, prob_dict["Sinus Tachycardia"])
  elif 0 < hr_bpm < 60:
      prob_dict["Sinus Bradycardia"] = max(0.89, prob_dict["Sinus Bradycardia"])
  elif 60 <= hr_bpm <= 100 and len(r_peaks) >= 2:
      prob_dict["Normal Sinus Rhythm"] = max(0.92, prob_dict["Normal Sinus Rhythm"])
  ```
- **Audit Findings:**
  - The neural network's predictions are completely discarded and overridden by hardcoded rules based on heart rate and R-R variation coefficient.
  - **Required Action:** Adapt the 1D ResNet weights from the `amiri-amin/ecg` reference (trained on PhysioNet PTB-XL v1.0.3), remove the rule overrides, and evaluate multilabel rhythm classification against official PTB-XL fold 10.

---

### 2.4 Modality 4: Clinical Laboratory (EasyOCR & NLP)

- **Source Implementation:** `ai/laboratory/ocr/ocr_engine.py` & `ai/laboratory/extraction/parser.py`
- **Underlying Technology:**
  - `pypdf.PdfReader` for digital PDF text extraction.
  - `easyocr.Reader(['en'], gpu=False)` (CRAFT + CRNN deep learning text detector and recognizer).
  - Regex pattern matching supporting colon-separated, tabular, and bracketed reference intervals.
  - Clinical range lookup engine (`ai/laboratory/configs/config.py`) flagging `HIGH`, `LOW`, `CRITICAL_HIGH`, `CRITICAL_LOW`.
- **Audit Findings:**
  - OCR extraction and regex line parsing function correctly on synthetic test PDFs.
  - However, the system currently lacks ingestion capability for authentic structured `labevents.csv` observations from MIMIC-IV.
  - **Required Action:** Implement a structured MIMIC-IV laboratory observation parser alongside the existing OCR pipeline.

---

### 2.5 Generative AI Language Model: Qwen3-4B + LoRA Adapter

- **Adapter Directory:** `ai/llm/artifacts/checkpoints/medreport-qwen3-4b/final_adapter/`
  - `adapter_model.safetensors` (66,126,768 bytes)
  - `adapter_config.json`
  - `adapter_metadata.json`
  - `chat_template.jinja` (ChatML template)
  - `tokenizer.json` (11.4 MB) & `tokenizer_config.json`
- **Adapter Configuration Details:**
  ```json
  {
    "base_model_name_or_path": "Qwen/Qwen3-4B",
    "peft_type": "LORA",
    "peft_version": "0.21.2",
    "r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "up_proj", "k_proj", "o_proj", "v_proj", "down_proj", "gate_proj"],
    "task_type": "CAUSAL_LM"
  }
  ```
- **Training Provenance (`adapter_metadata.json`):**
  - Base Model ID: `Qwen/Qwen3-4B`
  - Hardware: Tesla T4 (Google Colab GPU)
  - Training Epochs: 3
  - Final Loss: 2.9975
  - Completion Timestamp: `2026-11-07T02:05:55+00:00`
- **Forensic Discovery — Execution Reality:**
  - When the FastAPI backend receives a request to generate a clinical report, `backend/app/services/llm_service.py` executes lines 98-120:
    ```python
    can_run_cuda_llm = torch.cuda.is_available() and adapter_present
    if can_run_cuda_llm:
        # Run Qwen3-4B LoRA inference
    else:
        # Hybrid Execution (Local Development Mode):
        draft = generate_clinical_report_draft(data)
    ```
  - Because development hardware is an Intel Core 5 210H without a CUDA GPU, and because `transformers` and `peft` are **not installed in the local environment**, the system **always executes deterministic template string synthesis** (`generate_clinical_report_draft`).
  - The resulting output attaches model metadata (`"base_model": "Qwen/Qwen3-4B"`, `"adapter_verified_on_disk": true`), creating the appearance of LLM inference when it is actually deterministic string formatting.
- **Audit Findings:**
  - The adapter is authentic and ready for use.
  - To fulfill the project requirement of actual Qwen3-4B inference without crashing local CPU memory, a **dual-mode deployment architecture** must be established:
    1. **Hosted GPU Microservice:** A lightweight remote endpoint serving Qwen3-4B + LoRA (via Colab / RunPod / modal) returning streaming structured JSON.
    2. **Local CPU Engine:** Installing `transformers` and `peft` with CPU-compatible quantization (e.g. 8-bit or GGUF / ONNX) as an offline fallback.

---

## 3. Model Registry & Checkpoint Management Plan

To prevent silent fallbacks and ensure model provenance is always clear, MedReport AI must implement an explicit **Model Registry** (`backend/app/services/model_registry.py`) providing:

1. **Explicit Operational State Reporting:**
   - Clearly report whether an active model is running via `LOCAL_PRETRAINED`, `LOCAL_UNTRAINED_FALLBACK`, `REMOTE_GPU_ACCELERATED`, or `DETERMINISTIC_SYNTHESIS`.
2. **Checksum Verification:**
   - SHA-256 verification of checkpoint files prior to loading.
3. **On-Demand Memory Management:**
   - Dynamic model loading and unloading (`model.to("cpu")`, `gc.collect()`, `torch.cuda.empty_cache()`) to ensure peak memory never exceeds the 16 GB hardware budget.

