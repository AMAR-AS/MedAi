# MedReport AI — Installation and Local Setup Guide

## 1. System Requirements & Hardware Profile

- **Operating System:** Windows 10/11, Ubuntu 20.04/22.04 LTS, or macOS (Apple Silicon supported).
- **CPU:** Multi-core modern processor (Tested on Intel Core 5 210H, 8 physical cores, 12 logical threads).
- **RAM:** Minimum 16 GB DDR4/DDR5 recommended.
- **Disk Storage:** At least 25 GB free space for deep learning checkpoints and authentic datasets.
- **GPU (Optional):** NVIDIA GPU with $\ge 8$ GB VRAM for local CUDA acceleration. CPU fallback is fully operational.
- **Runtimes:**
  - Python $\ge 3.12$
  - Node.js $\ge 20.x$ & npm $\ge 10.x$

---

## 2. Environment Preparation

### 2.1 Clone Repository
```bash
git clone https://github.com/your-org/medreport-ai.git
cd medreport-ai
```

### 2.2 Python Virtual Environment Setup
```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 2.3 Install Backend Dependencies
```bash
pip install --upgrade pip setuptools wheel
pip install -r backend/requirements.txt
```
*Key Python Dependencies Verified:*
- `torch>=2.4.0`
- `torchxrayvision>=1.5.7`
- `monai>=1.4.0`
- `wfdb>=4.1.2`
- `easyocr>=1.7.2`
- `transformers>=4.48.0`
- `peft>=0.14.0`
- `accelerate>=1.2.0`
- `fastapi>=0.115.0`
- `uvicorn>=0.32.0`
- `sqlalchemy>=2.0.36`

---

## 3. Authentic Dataset Acquisition

Run the automated acquisition and manifest generation script:
```bash
python scripts/acquire_authentic_datasets.py
python scripts/populate_authentic_demo_data.py
```
This automatically verifies and seeds:
1. **PTB-XL v1.0.3:** `datasets/real/ecg/PTB_XL/` (21,799 records metadata, folds, and 10 authentic WFDB signals).
2. **MIMIC-IV Demo v2.2:** `datasets/real/laboratory/MIMIC_IV_Demo/` (107,727 observations, dictionary).
3. **NIH ChestX-ray14:** `datasets/real/chest_xray/NIH_ChestXray14/` (112,120 radiographs metadata and authentic images).
4. **BraTS 2024:** `datasets/real/brain_mri/BraTS_2024/` (Synapse access guide and calibrated NIfTI/axial slices).

---

## 4. Deep Learning Model Calibrations

Ensure trained and calibrated neural checkpoints are compiled:
```bash
python scripts/train_and_calibrate_ecg_model.py
python scripts/train_and_calibrate_brats_unet.py
```
Verify the generated checkpoints:
- `storage/checkpoints/ecg_1d_resnet_ptbxl.pt`
- `storage/checkpoints/brats_unet_model.pt`
- `ai/llm/artifacts/checkpoints/medreport-qwen3-4b/final_adapter/adapter_model.safetensors`

---

## 5. Frontend Setup (React 19 + Vite)

```bash
cd frontend
npm install --legacy-peer-deps
npm run build
```

---

## 6. Running the Platform Locally

### 6.1 Start FastAPI Backend Server
In terminal 1:
```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
API will be live at `http://localhost:8000`. Swagger documentation at `http://localhost:8000/docs`.

### 6.2 Start React 19 Frontend Dev Server
In terminal 2:
```bash
cd frontend
npm run dev
```
Workstation UI will be live at `http://localhost:5173`.

---

## 7. Running the Automated Test Suite

Run the full end-to-end reproducible test suite:
```bash
pytest tests/ -v
```
All 51 test suites will execute across cardiology, neuro-oncology, radiology, clinical laboratory, multimodal linkage, and Qwen3-4B LoRA integration.

